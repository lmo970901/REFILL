#!/usr/bin/env python3
"""
Several questions about one image arrive together. Does knowing the whole
question set let a SHARED pool be more accurate than the question-agnostic
CLS pool at the same budget -- or as accurate at a smaller one?

Per image:
  1. the whole image is prefilled once (dense, diagnostic only), and every
     question's last-row attention over the image, averaged over all LLM
     layers, gives that question's importance s_q (expensive on purpose: this
     asks whether recovery is possible at all, not how to get it cheaply)
  2. for a group of G questions (G = 2, 4, 8, the image's first G) and a
     budget p (share of visual tokens), shared pools are built:
        cls   : top CLS attention (question-agnostic, the current baseline)
        mean  : top of the mean of the per-question normalised s_q
        max   : top of the max of the per-question normalised s_q
        rr    : round-robin -- each question takes its next best token in
                turn until the budget is full (a guaranteed share per question)
        indep : (reference) every question gets its OWN top-p pool -- no
                sharing, the image is recomputed per question
  3. each shared pool's cache is built ONCE (K=0 path, original positions)
     and every question of the group is answered on it separately, reading
     the whole pool (no decode masking at this stage)

Recorded: per-question ANLS for every pool, the group's worst question, and
the overlap |union of per-question top-p sets| / budget.

Usage:
    python qset_pool.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 80 \\
        --groups 2,4,8 --budgets 0.5,0.25 --out qs_doc.csv
"""

import argparse

import pandas as pd
import torch

import frozen_eval as fe
from pool_timing import LastRowGrab, build_pool_cache, lastrow_scores
from prune_accuracy import (FastVScorer, LLM_PATHS, anls, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, install_qwen, load_groups,
                            make_pool_scorer, prompt_pieces, to_pil, topk_set)
from selection_timing import logits_kwarg


def norm(v):
    v = v.float().clamp(min=0)
    return v / v.sum().clamp(min=1e-12)


@torch.inference_mode()
def question_importance(model, grab, scorers, cache, clen, orig_len, n_pre,
                        suffix):
    """last-row attention of one question over the image span of a dense
    cache, normalised per layer and averaged; cache is cropped back"""
    dev = suffix.device
    n = suffix.shape[0]
    grab.install()
    try:
        model(inputs_embeds=suffix[None],
              attention_mask=torch.ones(1, clen + n, dtype=torch.long,
                                        device=dev),
              position_ids=torch.arange(orig_len, orig_len + n,
                                        device=dev)[None],
              past_key_values=cache, use_cache=True, **fe.LAST_ONLY)
    finally:
        grab.remove()
    sc = lastrow_scores(grab, scorers, cache, n_pre, clen)
    cache.crop(clen)
    return torch.stack([norm(v) for _, v in sorted(sc.items())])  # [L, n]


def round_robin(S, B):
    """S [G, n]: each row a question's importance. Take each question's next
    best unused token in turn until B tokens."""
    order = [torch.argsort(s, descending=True).tolist() for s in S]
    ptr = [0] * len(order)
    chosen, seen = [], set()
    while len(chosen) < B:
        moved = False
        for g in range(len(order)):
            while ptr[g] < len(order[g]) and order[g][ptr[g]] in seen:
                ptr[g] += 1
            if ptr[g] < len(order[g]) and len(chosen) < B:
                t = order[g][ptr[g]]
                chosen.append(t)
                seen.add(t)
                ptr[g] += 1
                moved = True
        if not moved:
            break
    return torch.tensor(sorted(chosen), device=S.device)


def coverage_select(S, B, chunks=64):
    """S [G, n]: per-question importance. Repeatedly give the question with
    the least importance mass covered so far its best unused tokens (B/chunks
    at a time); every chosen token counts for EVERY question's coverage, so
    a token useful to several questions is taken once."""
    Sn = torch.stack([norm(s) for s in S])                 # rows sum to 1
    G, n = Sn.shape
    B = min(B, n)
    m = max(1, -(-B // chunks))
    taken = torch.zeros(n, dtype=torch.bool, device=S.device)
    cov = torch.zeros(G, device=S.device)
    picked = 0
    while picked < B:
        j = int(torch.argmin(cov))
        cand = Sn[j].masked_fill(taken, float("-inf"))
        k = min(m, B - picked)
        idx = torch.topk(cand, k).indices
        taken[idx] = True
        cov += Sn[:, idx].sum(1)
        picked += k
    return taken.nonzero().squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=80)
    ap.add_argument("--min-questions", type=int, default=2)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=8)
    ap.add_argument("--groups", default="2,4,8")
    ap.add_argument("--budgets", default="0.5,0.25")
    ap.add_argument("--imp-layers", default="all",
                    help="importance from the first L LLM layers only, for "
                         "each L listed (e.g. all,20,14,8). 'all' keeps the "
                         "pool names mean/max/rr; others become max@L20 ...")
    ap.add_argument("--imp-rules", default="max,rr",
                    help="combination rules built for the non-'all' L")
    ap.add_argument("--recv-block", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--out", default="qset.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    Gs = [int(x) for x in args.groups.split(",") if x.strip()]
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa").eval()
    install_qwen(model, processor)
    if args.recv_block is not None:
        import prune_accuracy as _pa
        _pa.RECV_BLOCK = args.recv_block
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    if lk:
        fe.LAST_ONLY[lk] = 1
    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    n_layers = len(layers)
    attns = [find_attn(l) for l in layers]
    grab = LastRowGrab(attns)
    scorers = {li: FastVScorer(model, li, verbose=False)
               for li in range(n_layers)}
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    groups = load_groups(args)
    rows, ov_rows = [], []

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        qs = []
        for r_ in group:
            p_ = prompt_pieces(model, processor, img, r_["question"],
                               args.tiles, img_tok, args.answer_hint)
            g_ = [str(a) for a in r_["answers"]]
            if p_ is not None and g_:
                qs.append((r_["question"], p_, g_))
        if len(qs) < min(Gs):
            continue
        p0 = qs[0][1]
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"],
                                        image_extra(p0["enc"]))
        if not cd or cd.get("mean") is None:
            continue
        cls_s = cd["mean"]
        n_vis = vis.shape[0]
        prefix = p0["prefix"]
        n_pre = prefix.shape[0]
        doc = group[0]["docId"]
        dev = vis.device
        allv = torch.arange(n_vis, device=dev)

        # 1. per-question importance on a dense image cache (diagnostic)
        dc, orig_len, kp, *_ = build_pool_cache(
            model, llm, lpath, layers, n_layers, 0, prefix, vis, allv, lk)
        dclen = int(kp.numel())
        SL = torch.stack([question_importance(model, grab, scorers, dc,
                                              dclen, orig_len, n_pre,
                                              p["suffix"])
                          for _, p, _ in qs])            # [Q, layers, n_vis]
        S = SL.mean(1)                                   # all layers
        imp_Ls = []
        for x in [x.strip() for x in args.imp_layers.split(",") if x.strip()]:
            if x != "all":
                imp_Ls.append(min(int(x), SL.shape[1]))
        rules_L = [r.strip() for r in args.imp_rules.split(",") if r.strip()]
        # dense answers (reference): whole image, every token read
        dense = {}
        for qi, (_, p, gold) in enumerate(qs):
            a, _, _ = fe.answer_turn(model, tok, grab, scorers, dc, dclen,
                                     orig_len, n_pre, p["suffix"], n_vis,
                                     args.max_new_tokens)
            dense[qi] = anls(a, gold)
        del dc

        cache_memo = {}

        def answers_on(pool, qids, tag, G, b):
            key = tuple(pool.tolist())
            if key not in cache_memo:
                cache_memo.clear()
                cache_memo[key] = build_pool_cache(
                    model, llm, lpath, layers, n_layers, 0, prefix, vis,
                    pool, lk)
            pc, ol, kp_, *_ = cache_memo[key]
            clen = int(kp_.numel())
            for qi in qids:
                _, p, gold = qs[qi]
                a, _, _ = fe.answer_turn(model, tok, grab, scorers, pc, clen,
                                         ol, n_pre, p["suffix"],
                                         pool.numel(), args.max_new_tokens)
                rows.append({"doc": doc, "G": G, "budget": b, "pool": tag,
                             "qidx": qi, "question": qs[qi][0],
                             "anls": anls(a, gold), "dense": dense[qi],
                             "n_vis": n_vis})

        for G in Gs:
            if len(qs) < G:
                continue
            qids = list(range(G))
            Sg = S[:G]
            Sn = torch.stack([norm(s) for s in Sg])
            for b in budgets:
                B = max(1, int(round(n_vis * b)))
                tops = [set(topk_set(s, B).tolist()) for s in Sg]
                union = set().union(*tops)
                inter = set.intersection(*tops)
                ov_rows.append({"doc": doc, "G": G, "budget": b, "B": B,
                                "union_over_B": len(union) / B,
                                "inter_over_B": len(inter) / B})
                pools = {"cls": topk_set(cls_s, B),
                         "mean": topk_set(Sn.mean(0), B),
                         "max": topk_set(Sn.max(0).values, B),
                         "rr": round_robin(Sg, B)}
                for Lq in imp_Ls:                     # first-L importance
                    SgL = SL[:G, :Lq].mean(1)
                    SnL = torch.stack([norm(s) for s in SgL])
                    for r_ in rules_L:
                        if r_ == "mean":
                            pools[f"mean@L{Lq}"] = topk_set(SnL.mean(0), B)
                        elif r_ == "max":
                            pools[f"max@L{Lq}"] = topk_set(
                                SnL.max(0).values, B)
                        elif r_ == "rr":
                            pools[f"rr@L{Lq}"] = round_robin(SgL, B)
                for tag, pool in pools.items():
                    answers_on(pool.sort().values, qids, tag, G, b)
                for qi in qids:                       # reference: no sharing
                    answers_on(topk_set(S[qi], B).sort().values, [qi],
                               "indep", G, b)
        cache_memo.clear()
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} q={len(qs)}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows)
    ov = pd.DataFrame(ov_rows)
    df.to_csv(args.out, index=False)
    ov.to_csv(args.out.replace(".csv", "_overlap.csv"), index=False)
    report(df, ov)


def report(df, ov):
    print("\n" + "=" * 78)
    print(f"qset_pool  images={df.doc.nunique()}")
    print("=" * 78)
    extra = sorted([p for p in df["pool"].unique() if "@L" in p],
                   key=lambda p: (p.split("@L")[0],
                                  -int(p.split("@L")[1])))
    pools = ["cls", "mean", "max", "rr", "indep"] + extra
    for b, x in df.groupby("budget"):
        print(f"\n##### budget {b:.2f}")
        t = x.pivot_table(index="G", columns="pool", values="anls",
                          aggfunc="mean").reindex(columns=pools)
        t.insert(0, "dense", x.groupby("G").dense.mean())
        print("  mean ANLS per question")
        print(t.round(4).to_string())
        # the worst question of each group, as loss vs dense
        x = x.assign(loss=(x.anls - x.dense) * 100)
        w = x.groupby(["G", "doc", "pool"]).loss.min().groupby(
            ["G", "pool"]).mean().unstack().reindex(columns=pools)
        print("  worst question in the group, loss vs dense (points, mean "
              "over groups)")
        print(w.round(2).to_string())
        # paired difference vs cls, per question
        c = x[x.pool == "cls"].set_index(["G", "doc", "qidx"]).anls
        d = {}
        for pl in [p for p in pools if p != "cls"]:
            y = x[x.pool == pl].set_index(["G", "doc", "qidx"]).anls
            j = y.index.intersection(c.index)
            d[pl] = ((y[j] - c[j]) * 100).groupby(level=0).mean()
        print("  pool - cls (points, mean per question)")
        print(pd.DataFrame(d).round(2).to_string())
    print("\n  overlap of per-question top-B sets")
    print(ov.groupby(["budget", "G"])[["union_over_B", "inter_over_B"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    with torch.inference_mode():
        main()
