#!/usr/bin/env python3
"""
Real multi-turn dialogue evaluation (real_dialogue_plan.md), InternVL3 / 3.5.

One growing cache per method and dialogue: [prefix | image | history]. Every
method answers with its OWN history (SciGraphQA: its generated answers;
VisDial: the ground-truth answers ('gt', main, the official protocol) or its
own top-ranked option ('self', auxiliary)); text KV stays as computed when it
was appended, nothing is removed, only image rows are gated (RowGate, eager
attention), positions continue. Image rows that a method does not keep are
hidden from every row, as removal with original positions would.

Methods (pool = the ViT-before pixel pool, --blank-rule, as mt25_*_ours):
  dense    whole image, every turn
  vz       VisionZip at --vz-ratio of the image, removed before the LLM
  caf      Compute-all-first: first turn the whole pool at every layer; later turns
           the question sees the pool, the answer reads the question's top --k-later
  frozen   first turn ours; later turns the first turn's reduced view
           (pool below L, the first question's selection from L) -- no completion
  ours     first turn: pool below L, the question's top --k-first from L; then the
           image rows are completed (pool at every layer); later turns as caf
  ours_rt  ours, and after completion the first turn's text rows (q1, a1) are
           recomputed over the completed image (the extra cost is the variant)
Later-turn signal: the question's last row attention to the pool's image keys,
per layer normalised, averaged over layers (frozen_eval.answer_turn); the
question rows themselves see the whole pool (and the history), the answer the
selection.

Data: scigraph_<split>.parquet (generation, --max-new-tokens, scored later with
CIDEr / BLEU-4 / ROUGE-L by analyze_dialog.py) or visdial_<split>.parquet
(100-option ranking by mean token log-likelihood; MRR, R@k, mean rank, NDCG).

    VLM_METRIC unused; PREVIT_SDPA=1 for the pool as in the accuracy runs
    python dialog_eval.py --model OpenGVLab/InternVL3-8B-hf --L 20 \\
        --data scigraph_sel.parquet --methods dense,caf,frozen,ours,ours_rt,vz --vz-ratio 0.43 \\
        --out dlgq_sci_sel3.csv
    python dialog_eval.py ... --selfcheck        # plan section 9 checks on the first dialogues
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import fastv_inllm as fi
from pool_timing import LastRowGrab
from prune_accuracy import (FastVScorer, LLM_PATHS, anls, apply_rope, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, make_pool_scorer, norm_pe, prompt_pieces,
                            repeat_kv)
from qset_pool import norm
from selection_timing import _cache_layers, logits_kwarg

METHODS = ("dense", "vz", "caf", "frozen", "ours", "ours_rt")


# ----------------------------------------------------------------- gating
class Gates:
    """per-layer key-hiding plans over one cache: [prefix | n_vis image rows | text]"""

    def __init__(self, n_layers, L, vs, n_vis, dev):
        self.NL, self.L, self.vs, self.n_vis, self.dev = n_layers, L, vs, n_vis, dev

    def hide(self, total, visible):
        """bool [total]: image rows not in `visible` (image-token indices) hidden"""
        h = torch.zeros(total, dtype=torch.bool, device=self.dev)
        h[self.vs:self.vs + self.n_vis] = True
        h[self.vs + visible] = False
        return h

    def same(self, total, visible):
        if visible is None:
            return [None] * self.NL
        sp = ("all", self.hide(total, visible))
        return [sp] * self.NL

    def split(self, total, below, above):
        """`below` visible in layers < L, `above` from L on"""
        b, a = ("all", self.hide(total, below)), ("all", self.hide(total, above))
        return [b if li < self.L else a for li in range(self.NL)]


class Dialogue:
    """one method's cache and history"""

    def __init__(self, cache, length):
        self.cache, self.len = cache, length       # cache rows == positions so far
        self.text = []                              # (start, embeds) of every text segment


def fwd(model, emb, start, cache, total_mask_len, logits_all=False):
    pos = torch.arange(start, start + emb.shape[0], device=emb.device)[None]
    kw = {} if logits_all else dict(LAST)
    return model(inputs_embeds=emb[None], attention_mask=torch.ones(1, total_mask_len, dtype=torch.long,
                                                                   device=emb.device),
                 position_ids=pos, past_key_values=cache, use_cache=True, **kw)


LAST = {}


@torch.inference_mode()
def prefill(model, rgate, plan_fn, emb, logits_all=False):
    """prefix + image + first question from scratch under plan_fn(total)"""
    T = emb.shape[0]
    rgate.install(plan_fn(T))
    try:
        out = fwd(model, emb, 0, None, T, logits_all)
    finally:
        rgate.remove()
    return out


@torch.inference_mode()
def extend(model, rgate, plan_fn, d, emb, logits_all=False):
    """append text rows to d's cache under plan_fn(total)"""
    T = d.len + emb.shape[0]
    rgate.install(plan_fn(T))
    try:
        out = fwd(model, emb, d.len, d.cache, T, logits_all)
    finally:
        rgate.remove()
    d.cache = out.past_key_values
    d.text.append((d.len, emb))
    d.len = T
    return out


@torch.inference_mode()
def generate(model, tok, rgate, plan_fn, d, first_logits, max_new):
    """greedy decode from first_logits; every generated token (not the final
    end token) is appended to d's cache under plan_fn"""
    emb_l = model.get_input_embeddings()
    eos = {tok.eos_token_id} - {None}
    ids, nxt = [], int(first_logits.argmax())
    start = d.len
    for _ in range(max_new):
        if nxt in eos:
            break
        ids.append(nxt)
        T = d.len + 1
        rgate.install(plan_fn(T))
        try:
            out = fwd(model, emb_l(torch.tensor([nxt], device=first_logits.device)), d.len, d.cache, T)
        finally:
            rgate.remove()
        d.cache, d.len = out.past_key_values, T
        nxt = int(out.logits[0, -1].argmax())
    if ids:
        d.text.append((start, emb_l(torch.tensor(ids, device=first_logits.device))))
    return tok.decode(ids, skip_special_tokens=True).strip(), ids


def expand_cache(cache, B):
    from transformers import DynamicCache
    c = DynamicCache()
    for li, (k, v) in enumerate(_cache_layers(cache)):
        c.update(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous(), li)
    return c


@torch.inference_mode()
def rank_options(model, rgate, plan_fn, d, first_logits, opt_ids, chunk):
    """mean token log-likelihood of every option (ids incl. the end token) after
    the question; d's cache is not changed"""
    lp0 = torch.log_softmax(first_logits.float(), -1)
    emb_l = model.get_input_embeddings()
    dev = first_logits.device
    scores = []
    for c0 in range(0, len(opt_ids), chunk):
        grp = opt_ids[c0:c0 + chunk]
        n = max(len(o) for o in grp)
        B = len(grp)
        s = torch.stack([lp0[o[0]] for o in grp])
        if n > 1:
            pad = torch.tensor([o + [o[-1]] * (n - len(o)) for o in grp], device=dev)
            cache = expand_cache(d.cache, B)
            T = d.len + n - 1
            rgate.install(plan_fn(T))
            try:
                out = model(inputs_embeds=emb_l(pad[:, :-1]),
                            attention_mask=torch.ones(B, T, dtype=torch.long, device=dev),
                            position_ids=torch.arange(d.len, T, device=dev)[None].expand(B, -1),
                            past_key_values=cache, use_cache=True)
            finally:
                rgate.remove()
            lp = torch.log_softmax(out.logits.float(), -1)
            tgt = pad[:, 1:]
            tl = lp.gather(-1, tgt[..., None])[..., 0]                     # [B, n-1]
            lens = torch.tensor([len(o) for o in grp], device=dev)
            valid = torch.arange(n - 1, device=dev)[None] < (lens[:, None] - 1)
            s = s + (tl * valid).sum(1)
            del cache, out
        scores.append(s / torch.tensor([len(o) for o in grp], device=dev, dtype=torch.float32))
    return torch.cat(scores).cpu().numpy()


def ndcg(scores, rel):
    """VisDial NDCG: k = number of options with relevance > 0"""
    rel = np.asarray(rel, dtype=float)
    k = int((rel > 0).sum())
    if k == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.sort(rel)[::-1][:k]
    return float((rel[order] * disc).sum() / (ideal * disc).sum())


# ----------------------------------------------------------------- signals
@torch.inference_mode()
def pool_signal(grab, scorers, cache, vs, pool):
    """frozen_eval.lastrow_scores restricted to the pool's image keys, each layer
    normalised to one, averaged over layers -> [len(pool)]"""
    per = []
    kv = _cache_layers(cache)
    keys = vs + pool
    for li, (h, pe) in sorted(grab.rows.items()):
        fv = scorers[li]
        nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
        q = fv.q(h) if fv.mode == "split" else fv.qkv(h)[..., :nh * hd]
        q = q.reshape(1, 1, nh, hd).transpose(1, 2)
        if fv.q_norm is not None:
            q = fv.q_norm(q)
        if pe is not None:
            q, _ = apply_rope(q, q, pe[0], pe[1])
        k = repeat_kv(kv[li][0][:, :, keys], nh // nkv).float()
        a = torch.softmax((q.float() @ k.transpose(-1, -2)) / hd ** 0.5, dim=-1)[0, :, 0].sum(0)
        per.append(a / a.sum().clamp(min=1e-12))
    return torch.stack(per).mean(0)


# ----------------------------------------------------------------- prompts
class Prompts:
    def __init__(self, model, processor, tiles, img_tok):
        self.model, self.proc, self.tiles, self.img_tok = model, processor, tiles, img_tok
        tk = processor.tokenizer
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q1"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ANSWERX"}]},
                {"role": "user", "content": [{"type": "text", "text": "QUESTIONX"}]}]
        s = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        self.between = s.split("ANSWERX", 1)[1]            # '<|im_end|>\n<|im_start|>user\nQUESTIONX<|im_end|>\n...'
        self.tk = tk

    def first(self, img, q):
        return prompt_pieces(self.model, self.proc, img, q, self.tiles, self.img_tok, answer_hint=False)

    def later_ids(self, q):
        return self.tk(self.between.replace("QUESTIONX", q), add_special_tokens=False).input_ids

    def embed(self, ids):
        dev = self.model.get_input_embeddings().weight.device
        return self.model.get_input_embeddings()(torch.tensor(ids, device=dev))

    def option_ids(self, text):
        return self.tk(text, add_special_tokens=False).input_ids + [self.tk.eos_token_id]


# ----------------------------------------------------------------- main
def load_dialogues(path, max_turns):
    x = pd.read_parquet(path)
    out = []
    for doc, g in x.groupby("docId", sort=False):
        g = g.sort_values("turn").head(max_turns)
        out.append((str(doc), g.to_dict("records")))
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--data", default="", help="scigraph_*.parquet or visdial_*.parquet")
    ap.add_argument("--local-parquet", default="",
                    help="vark.py-style QA parquet (e.g. docvqa_holdout.parquet): the same images, questions and "
                         "question order as vark.py (load_groups); every question of an image becomes a turn")
    ap.add_argument("--limit-images", type=int, default=300)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--per-image", type=int, default=8)
    ap.add_argument("--answer-hint", action="store_true",
                    help="append vark.py's short-answer instruction (ANSWER_HINT) to every turn's question")
    ap.add_argument("--show-prompt", action="store_true",
                    help="print the tokens of the second turn's context (first dialogue, method ours)")
    ap.add_argument("--methods", default="dense,caf,frozen,ours,ours_rt")
    ap.add_argument("--history", default="gt,self", help="VisDial history modes")
    ap.add_argument("--k-first", type=float, default=0.25)
    ap.add_argument("--k-later", type=float, default=0.25)
    ap.add_argument("--vz-ratio", type=float, default=None)
    ap.add_argument("--blank-rule", default="grads:0.04")
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--max-turns", type=int, default=None, help="default: 4 (SciGraphQA), 10 (VisDial)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--instruction", default="",
                    help="appended to every question on its own line (same for every method), "
                         "e.g. 'Answer concisely in one paragraph.' for SciGraphQA")
    ap.add_argument("--option-chunk", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N dialogues (to split one run over GPUs; dialogues are independent)")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m}")
    if "vz" in methods and args.vz_ratio is None:
        raise SystemExit("--vz-ratio is required with vz")
    if not (args.data or args.local_parquet):
        raise SystemExit("--data or --local-parquet is required")
    if args.answer_hint:
        from prune_accuracy import ANSWER_HINT
        args.instruction = ANSWER_HINT.strip()      # q + "\n" + hint == vark.py's question + ANSWER_HINT
    visdial = "visdial" in args.data
    max_turns = args.max_turns or (10 if visdial else (args.per_image if args.local_parquet else 4))
    modes = [h for h in args.history.split(",") if h] if visdial else ["self"]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    import previt as pvt
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    # Qwen2.5-VL (2026-11-18): M-RoPE adapter, max_pixels 1280*28*28, fp32 eager with QWEN_EAGER_FP32=1, as vark.py;
    # InternVL: only QWEN_EAGER_FP32=1 -> internvl_eager_fp32 (InternVL3, 2026-11-06), as before
    from prune_accuracy import install_qwen
    is_qwen = install_qwen(model, processor)
    lk = logits_kwarg(model)
    if lk:
        LAST[lk] = 1
    img_tok = image_token_id(model.config, processor)
    _p, llm = find_first(model, LLM_PATHS)
    _lp, layers = find_layers(llm)
    attns = [find_attn(l) for l in layers]
    NL = len(attns)
    rgate = fi.RowGate(attns)
    glhook = fi.GatedLastRow(attns, {li: FastVScorer(model, li, verbose=False) for li in range(NL)})
    grab = LastRowGrab(attns)
    scorers = {li: FastVScorer(model, li, verbose=False) for li in range(NL)}
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    P = Prompts(model, processor, args.tiles, img_tok)
    if args.local_parquet:
        from types import SimpleNamespace
        from prune_accuracy import load_groups
        ga = SimpleNamespace(local_parquet=args.local_parquet, limit_images=args.limit_images,
                             min_questions=args.min_questions, max_questions=1000, target_questions=8,
                             per_image=args.per_image, dataset=None, subset=None, split=None, tiles=args.tiles)
        dialogues = [(str(g[0]["docId"]),
                      [{"question": r_["question"], "answers": [str(a) for a in r_["answers"]], "image": g[0]["image"]}
                       for r_ in g if r_["answers"]][:min(args.per_image, max_turns)])
                     for g in load_groups(ga)][:args.limit]
        dialogues = [dd for dd in dialogues if dd[1]]
    else:
        dialogues = load_dialogues(args.data, max_turns)
        dialogues = dialogues[args.offset:][:args.limit]
    rows, checks, checked = [], [], False
    for di, (doc, turns) in enumerate(dialogues):
        from prune_accuracy import to_pil
        img = to_pil(turns[0]["image"])
        ask = (lambda q: f"{q}\n{args.instruction}") if args.instruction else (lambda q: q)
        q1 = ask(turns[0]["question"])
        if visdial:
            q1 = f"{turns[0]['caption']}.\n{q1}"
        p0 = P.first(img, q1)
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"], image_extra(p0["enc"]))
        n_vis, dev = vis.shape[0], vis.device
        prefix, sfx1, vs = p0["prefix"], p0["suffix"], p0["vis_start"]
        n_pre = prefix.shape[0]
        # ViT-before pixel pool, as vark.py --front blankcls:1.0 --previt
        pv0 = p0["enc"]["pixel_values"]
        if is_qwen:
            # Qwen2.5-VL, as vark.py --front blankcls:1.0 --previt --blank-rule grads:0.03: CPU mask
            # (qwen_blank_keep), the kept patches alone through the ViT (qwen_vit_pruned)
            grid = p0["enc"]["image_grid_thw"]
            keep = pvt.qwen_blank_keep(img, grid[0], float(args.blank_rule.split(":")[1]), dev)
            if keep.numel() != n_vis:
                raise SystemExit(f"Qwen blank mask has {keep.numel()} tokens, image has {n_vis}")
            if int(keep.sum()) == 0:
                keep = torch.ones_like(keep)
            vt = pvt.qwen_visual(model)
            if not checked:
                ok = torch.equal(pvt.qwen_vit_pruned(vt, pv0, grid, torch.ones_like(keep)).to(vis.dtype), vis)
                print(f"  previt self-check (Qwen, keep all = original ViT, bitwise): {'PASS' if ok else 'FAIL'}",
                      flush=True)
                if not ok:
                    raise SystemExit("previt self-check failed")
            pool = torch.nonzero(keep).squeeze(1)
            vis_pool = torch.zeros_like(vis)
            vis_pool[pool] = pvt.qwen_vit_pruned(vt, pv0, grid, keep).to(vis.dtype)
        else:
            pvt.ORIG_SIZE = img.size
            keep = pvt.blank_mask(pv0, processor, dev, args.blank_rule)
            if int(keep.sum()) == 0:
                keep = torch.ones_like(keep)
            if not checked:
                check = pvt.selfcheck_sdpa if pvt.FORCE_SDPA else pvt.selfcheck
                if not check(model, cls, pv0, vis, cd["mean"], -2):
                    raise SystemExit("previt self-check failed")
            vis_pool, _ = pvt.previt_embeds_and_scores(model, pv0, keep, -2)
            vis_pool = vis_pool.to(vis.dtype)
            pool = torch.nonzero(keep).squeeze(1)
        G = Gates(NL, args.L, vs, n_vis, dev)
        kf, kl = int(round(args.k_first * n_vis)), int(round(args.k_later * n_vis))
        everything = torch.arange(n_vis, device=dev)
        vz_keep = vis_vz = None
        if "vz" in methods:
            kz = int(round(args.vz_ratio * n_vis))
            vz_keep, merged = fi.qa_visionzip(norm(cd["mean"].to(dev)), vis, kz)
            vis_vz = vis.clone()
            if merged is not None:
                vis_vz[merged[0]] = merged[1]
        for mode in modes:
            for m in methods:
                img_emb = {"dense": vis, "vz": vis_vz}.get(m, vis_pool)
                emb1 = torch.cat([prefix, img_emb, sfx1], 0)
                T1 = emb1.shape[0]
                info = {}
                hist_ids = []
                # ---------------- first turn
                if m in ("ours", "ours_rt", "frozen"):
                    # the gate first, then the signal hook, so the signal is read under the pool
                    # mask (fastv_inllm.early_generate's order; GatedLastRow must follow RowGate)
                    rgate.install(G.same(T1, pool))
                    glhook.install(vs + pool, T1)
                    try:
                        model(inputs_embeds=emb1[None], attention_mask=torch.ones(1, T1, dtype=torch.long, device=dev),
                              position_ids=torch.arange(T1, device=dev)[None], use_cache=False, **LAST)
                    finally:
                        glhook.remove()
                        rgate.remove()
                    agg = torch.stack([glhook.scores[i] / glhook.scores[i].sum().clamp(min=1e-12)
                                       for i in range(args.L) if i in glhook.scores]).mean(0)
                    keep0 = pool[torch.topk(agg, min(kf, pool.numel())).indices]
                    plan1 = lambda T, _k=keep0: G.split(T, pool, _k)
                    info["k_first"] = keep0.numel() / n_vis
                else:
                    vis1 = {"dense": None, "vz": vz_keep}.get(m, pool)
                    plan1 = lambda T, _v=vis1: G.same(T, _v)
                # share of the image the first answer reads from L on (dense 1, vz its budget, caf the pool)
                view1 = info.get("k_first", {"dense": 1.0, "vz": (vz_keep.numel() / n_vis) if vz_keep is not None
                                             else None}.get(m, pool.numel() / n_vis))
                out = prefill(model, rgate, plan1, emb1)
                d = Dialogue(out.past_key_values, T1)
                d.text.append((n_pre + n_vis, sfx1))
                logits = out.logits[0, -1]
                if m == "frozen":
                    later_q = later_a = plan1                      # the first turn's view throughout
                elif m in ("dense", "vz"):
                    later_q = later_a = plan1
                else:
                    later_q = lambda T: G.same(T, pool)
                    later_a = None                                 # per question (selection)
                if args.selfcheck and not checked and m in ("ours", "caf", "dense"):
                    # (a) the first answer equals fastv_inllm.early_generate on the same embeddings
                    # caf / dense: selection layer = depth (the "keep" is the whole view, never applied)
                    ref_k = min(kf, pool.numel()) if m == "ours" else (pool.numel() if m == "caf" else n_vis)
                    ref = fi.early_generate(model, tok, rgate, glhook, NL, args.L if m == "ours" else NL,
                                            emb1[None], vs, n_vis, ref_k, args.max_new_tokens, "avg",
                                            pool_idx=None if m == "dense" else pool)
                    info["_ref1"] = ref
                for t, r in enumerate(turns):
                    if t > 0:
                        if m in ("ours", "ours_rt") and t == 1:
                            complete(model, rgate, G, d, prefix, img_emb, pool, n_pre, n_vis,
                                     recompute_text=(m == "ours_rt"))
                        q_ids = P.later_ids(ask(r["question"]))
                        grab.install()
                        try:
                            o = extend(model, rgate, later_q, d, P.embed(q_ids))
                        finally:
                            grab.remove()
                        logits = o.logits[0, -1]
                        if later_a is None:
                            sig = pool_signal(grab, scorers, d.cache, vs, pool)
                            sel = pool[torch.topk(sig, min(kl, pool.numel())).indices]
                            plan_a = lambda T, _s=sel: G.same(T, _s)
                            k_frac = sel.numel() / n_vis
                        else:
                            plan_a, k_frac = later_a, view1 if m != "frozen" else info["k_first"]
                    else:
                        plan_a, k_frac = plan1, view1
                    base = {"doc": doc, "turn": t, "method": m, "history": mode, "n_vis": n_vis,
                            "pool_frac": pool.numel() / n_vis, "k_frac": k_frac, "ctx": d.len,
                            "question": r["question"], "gold": r["answers"][0]}
                    if visdial:
                        opts = [P.option_ids(o_) for o_ in r["options"]]
                        sc = rank_options(model, rgate, plan_a, d, logits, opts, args.option_chunk)
                        gt = int(r["gt_index"])
                        rank = int((sc > sc[gt]).sum()) + 1
                        top = int(np.argmax(sc))
                        rel = r["dense_rel"]
                        rows.append({**base, "rank": rank, "rr": 1.0 / rank, "top": top,
                                     "pred": r["options"][top],
                                     "ndcg": ndcg(sc, rel) if rel is not None else float("nan")})
                        hist = r["answers"][0] if mode == "gt" else r["options"][top]
                        if t + 1 < len(turns):
                            # the chosen answer joins the history (end token not cached, as when generating)
                            extend(model, rgate, plan_a, d, P.embed(P.option_ids(hist)[:-1]))
                    else:
                        pred, ids = generate(model, tok, rgate, plan_a, d, logits, args.max_new_tokens)
                        extra = {"anls": anls(pred, r["answers"])} if args.local_parquet else {}
                        if t > 0 and m in ("ours", "ours_rt") and later_a is None:
                            # share of this question's selection that the first question also chose
                            extra["overlap_first"] = float(torch.isin(sel, keep0).float().mean())
                        rows.append({**base, "pred": pred, "n_gen": len(ids), **extra})
                        if args.show_prompt and not checked and m == "ours" and t <= 1:
                            hist_ids.append(ids)
                            if t == 1:
                                ii = p0["enc"]["input_ids"][0].tolist()
                                last_img = max(i for i, v in enumerate(ii) if v == img_tok)
                                ctx_ids = ii[last_img + 1:] + hist_ids[0] + q_ids + ids
                                print("  second-turn context after the image (first question, first answer, "
                                      "second question, second answer):\n" + tok.decode(ctx_ids), flush=True)
                        if t == 0 and "_ref1" in info:
                            ref1 = info["_ref1"]
                            at = next((i for i, (x, y) in enumerate(zip(pred, ref1)) if x != y),
                                      min(len(pred), len(ref1)))
                            checks.append({"check": f"first answer = early_generate ({m})", "ok": pred == ref1,
                                           "a": pred[max(0, at - 30):at + 50], "b": ref1[max(0, at - 30):at + 50],
                                           "detail": "" if pred == ref1 else f"first difference at character {at}"})
                del d
                torch.cuda.empty_cache()
        if args.selfcheck and not checked:
            checks += completion_check(model, rgate, G, prefix, vis_pool, sfx1, pool, n_pre, n_vis, P, img,
                                       turns, grab, scorers, vs, kl, tok, args.max_new_tokens, llm, _lp, layers, ask)
        checked = True
        print(f"  [{di + 1}/{len(dialogues)}] vis={n_vis} pool={pool.numel() / n_vis:.0%} turns={len(turns)}  "
              f"{eta(di + 1, len(dialogues))}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    if checks:
        print("\nself-checks")
        for c in checks:
            print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}  {c.get('a', '')!r} / {c.get('b', '')!r}"
                  f"{'  ' + c['detail'] if 'detail' in c else ''}")
    summary(df, visdial)


@torch.inference_mode()
def complete(model, rgate, G, d, prefix, img_emb, pool, n_pre, n_vis, recompute_text):
    """completion between turns: the image rows at every layer over the whole pool
    (one prefill of prefix + image), spliced into d's cache; with recompute_text the
    first turn's text rows (q1, a1) are recomputed over the completed image"""
    emb = torch.cat([prefix, img_emb], 0)
    T = emb.shape[0]
    out = prefill(model, rgate, lambda t: G.same(t, pool), emb)
    full = _cache_layers(out.past_key_values)
    if not recompute_text:
        for li, (k, v) in enumerate(_cache_layers(d.cache)):
            k[:, :, :T] = full[li][0]
            v[:, :, :T] = full[li][1]
        return
    c = out.past_key_values
    text = torch.cat([e for _, e in d.text], 0)
    tot = T + text.shape[0]
    rgate.install(G.same(tot, pool))
    try:
        o = fwd(model, text, T, c, tot)
    finally:
        rgate.remove()
    d.cache, d.len = o.past_key_values, tot


@torch.inference_mode()
def completion_check(model, rgate, G, prefix, vis_pool, sfx1, pool, n_pre, n_vis, P, img, turns,
                     grab, scorers, vs, kl, tok, max_new, llm, lpath, layers, ask=lambda q: q):
    """plan section 9 on the first dialogue:
    (b) the completed image rows (prefix + image prefill over the pool) against a
        joint prefill of prefix + image + q1 (same rows; 0 = bit-identical)
    (c) no history: the gated later turn here gives the same answer as
        frozen_eval.answer_turn on the gathered pool cache (vark.py's later turn)"""
    import frozen_eval as fe
    from pool_timing import build_pool_cache
    out = []
    emb = torch.cat([prefix, vis_pool], 0)
    T = emb.shape[0]
    a = _cache_layers(prefill(model, rgate, lambda t: G.same(t, pool), emb).past_key_values)
    b = _cache_layers(prefill(model, rgate, lambda t: G.same(t, pool), torch.cat([emb, sfx1], 0)).past_key_values)
    rows = n_pre + pool
    rel = max(float((a[li][0][:, :, rows] - b[li][0][:, :, rows]).float().norm()
                    / b[li][0][:, :, rows].float().norm().clamp(min=1e-12)) for li in range(len(a)))
    out.append({"check": "completed image rows vs joint prefill with q1 (max rel. K diff)", "ok": rel < 5e-2,
                "detail": f"{rel:.2e} (0 = bit-identical; small = prefill composition, as in core_*)"})
    if len(turns) < 2:
        return out
    sfx = P.first(img, ask(turns[1]["question"]))["suffix"]  # the question as a fresh turn, no history
    d = Dialogue(prefill(model, rgate, lambda t: G.same(t, pool), emb).past_key_values, T)
    grab.install()
    try:
        o = extend(model, rgate, lambda t: G.same(t, pool), d, sfx)
    finally:
        grab.remove()
    sig = pool_signal(grab, scorers, d.cache, vs, pool)
    sel = pool[torch.topk(sig, min(kl, pool.numel())).indices]
    pred, _ = generate(model, tok, rgate, lambda t: G.same(t, sel), d, o.logits[0, -1], max_new)
    fe.LAST_ONLY.update(LAST)
    fe.KRULE, fe.KRULE_POOL = None, None
    pc, ol, kp, *_ = build_pool_cache(model, llm, lpath, layers, len(layers), 0, prefix, vis_pool, pool,
                                      next(iter(LAST), None))
    ref, _, _ = fe.answer_turn(model, tok, grab, scorers, pc, int(kp.numel()), ol, n_pre, sfx, kl, max_new)
    mine = set(torch.searchsorted(pool, sel.sort().values).tolist())
    theirs = set(fe.KSTATE["sel"].tolist())
    out.append({"check": "gated later turn (no history) = gathered answer_turn", "ok": pred == ref,
                "a": pred[:80], "b": ref[:80],
                "detail": f"selection overlap {len(mine & theirs) / max(1, len(theirs)):.3f} "
                          f"({len(mine ^ theirs) // 2} of {len(theirs)} tokens differ; the two caches differ "
                          f"by bf16 rounding)"})
    return out


def summary(df, visdial):
    if df.empty:
        return
    if visdial:
        g = df.groupby(["history", "method"], sort=False).agg(rounds=("rank", "size"), mrr=("rr", "mean"),
                                                             r1=("rank", lambda r: (r <= 1).mean()),
                                                             r5=("rank", lambda r: (r <= 5).mean()),
                                                             r10=("rank", lambda r: (r <= 10).mean()),
                                                             mean_rank=("rank", "mean"), ndcg=("ndcg", "mean"),
                                                             k=("k_frac", "mean"))
    else:
        g = df.groupby(["method", "turn"], sort=False).agg(n=("pred", "size"), gen=("n_gen", "mean"),
                                                         k=("k_frac", "mean"))
    print("\n" + g.round(4).to_string())


if __name__ == "__main__":
    main()
