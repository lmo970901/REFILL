#!/usr/bin/env python3
"""
Latency of the CLS-pool pipeline, measured on the path it would really run.

fastv_inllm.py measures accuracy with an eager mask gate, which still
computes every dropped token and forgoes the fast attention kernel, so its
timings mean nothing. This executes the pipeline for real, with sdpa:

  per image (question-agnostic, computed once and cacheable)
    vit        vision tower + projector
    cls        CLS attention (a second tower pass here; it can be fused
               into the first, so it is reported separately)
    prefill_A  decoder layers 0..K-1 over the prompt prefix and all visual
               tokens -- the decoder stack is sliced so only those layers run
    prefill_B  decoder layers K..L-1 over the prefix and the CLS pool only,
               fed layer K's hidden states and the ORIGINAL position ids.
               Tokens outside the pool are never computed here: this is the
               row skip, executed rather than simulated
    pool_cache one dense cache of length prefix + pool, gathered from A for
               layers < K and taken from B for layers >= K

  per turn
    score      FastV scores from the pool cache: the question runs to the
               FastV layer and stops there
    select     top-k inside the pool (and the CPU MMR, timed alongside)
    gather     the selected entries into a compact dense cache
    answer     question prefill plus D forced decode steps

The same image and questions also time FastV as published -- a full-prompt
forward to its layer for scoring, then a fresh prefill of the survivors and
decoding -- so both sit in one table.

A self-test runs first: slicing at K with the pool set to EVERY token must
reproduce an ordinary full prefill, key for key. If it does not, the slicing
mechanism is wrong and nothing after it can be trusted.

Run it alone on its GPU.

Usage:
    python pool_timing.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 20 \\
        --pool-ratios 0.33,0.5 --pool-layers 0,2,14,28 --keep 0.25 \\
        --out pool_timing.csv
"""

import argparse

import pandas as pd
import torch
from prune_accuracy import eta
from prune_accuracy import norm_pe

from prune_accuracy import (ClsScorer, FastVScorer, LLM_PATHS, apply_rope,
                            find_attn, find_first, find_layers,
                            get_vision_embeds,
                            image_token_id, load_groups, prompt_pieces,
                            repeat_kv, to_pil, topk_set)
from qk_score import rank_norm
from prune_accuracy import repeat_kv
from selection_timing import (_cache_layers, fresh_prefill_and_decode,
                              gathered_answer, logits_kwarg, mmr_select_cpu,
                              timed)


# ==========================================================================
# Running a slice of the decoder stack
# ==========================================================================

class DecoderSlice:
    """Temporarily replace the decoder's layer list with layers[lo:hi].

    Each layer keeps its own layer_idx, so its keys and values land at the
    right index of whatever cache is passed in.
    """

    def __init__(self, llm, path, lo, hi):
        parts = path.split(".")
        self.parent = llm
        for p in parts[:-1]:
            self.parent = getattr(self.parent, p)
        self.name = parts[-1]
        self.lo, self.hi = lo, hi

    def __enter__(self):
        self.orig = getattr(self.parent, self.name)
        setattr(self.parent, self.name,
                torch.nn.ModuleList(list(self.orig)[self.lo:self.hi]))
        return self

    def __exit__(self, *exc):
        setattr(self.parent, self.name, self.orig)
        return False


@torch.inference_mode()
def run_slice(model, llm, lpath, layers, lo, hi, embeds, pos, lk):
    """Layers lo..hi-1 over `embeds`; returns (cache, hidden after hi-1)."""
    from transformers import DynamicCache
    dev = embeds.device
    cache = DynamicCache()
    got = {}
    h = layers[hi - 1].register_forward_hook(
        lambda _m, _a, out: got.__setitem__(
            "h", (out[0] if isinstance(out, tuple) else out).detach()))
    try:
        with DecoderSlice(llm, lpath, lo, hi):
            kw = {"inputs_embeds": embeds,
                  "attention_mask": torch.ones(1, embeds.shape[1],
                                               dtype=torch.long, device=dev),
                  "position_ids": pos, "past_key_values": cache,
                  "use_cache": True}
            if lk:
                kw[lk] = 1
            model(**kw)
    finally:
        h.remove()
    return cache, got.get("h")


@torch.inference_mode()
def build_pool_cache(model, llm, lpath, layers, n_layers, K, prefix, vis,
                     pool_idx, lk):
    """The pooled prefill: A over everything below K, B over the pool from K.

    Returns the dense pool cache (prefix + pool, in that order) and the two
    timings. Positions are original throughout, so the pool tokens carry the
    same RoPE phases they would in an unpruned run.
    """
    dev = vis.device
    n_pre = prefix.shape[0]
    full = torch.cat([prefix, vis], 0)[None]
    L = full.shape[1]
    pool_sorted = pool_idx.sort().values
    keep = torch.cat([torch.arange(n_pre, device=dev), n_pre + pool_sorted])

    cA, hK, tA = None, full, 0.0
    if K > 0:
        (cA, hK), tA = timed(lambda: run_slice(
            model, llm, lpath, layers, 0, K, full,
            torch.arange(L, device=dev)[None], lk))
    cB, tB = None, 0.0
    if K < n_layers:
        (cB, _), tB = timed(lambda: run_slice(
            model, llm, lpath, layers, K, n_layers,
            hK.index_select(1, keep), keep[None], lk))

    def assemble():
        from transformers import DynamicCache
        out = DynamicCache()
        la = _cache_layers(cA) if cA is not None else []
        lb = _cache_layers(cB) if cB is not None else []
        for li in range(n_layers):
            if li < K:
                k, v = la[li]
                out.update(k.index_select(2, keep), v.index_select(2, keep),
                           li)
            else:
                k, v = lb[li]
                out.update(k, v, li)
        return out
    pc, tC = timed(assemble)
    return pc, L, keep, tA, tB, tC


class _Stop(Exception):
    pass


@torch.inference_mode()
def fastv_on_pool(fv, model, cache, cache_len, orig_len, suffix, layer):
    """FastV scores over the pool cache, stopping at the FastV layer.

    As in selection_timing.fastv_from_cache, but the question keeps its
    ORIGINAL positions (orig_len onward) rather than continuing from the
    shorter pool cache's length.
    """
    dev = suffix.device
    n_suf = suffix.shape[0]
    got = {}

    def hook(_m, args, kwargs):
        got["h"] = (args[0] if args else kwargs["hidden_states"]).detach()
        got["pe"] = norm_pe(kwargs.get("position_embeddings"))
        raise _Stop

    handle = fv.attn.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(inputs_embeds=suffix[None],
              attention_mask=torch.ones(1, cache_len + n_suf,
                                        dtype=torch.long, device=dev),
              position_ids=torch.arange(orig_len, orig_len + n_suf,
                                        device=dev)[None],
              past_key_values=cache, use_cache=True)
    except _Stop:
        pass
    finally:
        handle.remove()
    k_cache = _cache_layers(cache)[layer][0][:, :, :cache_len]
    cache.crop(cache_len)

    h = got["h"]
    B, S, _ = h.shape
    nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
    if fv.mode == "split":
        q, kq = fv.q(h), fv.k(h)
    else:
        q, kq, _ = fv.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
    q = q.reshape(B, S, nh, hd).transpose(1, 2)
    kq = kq.reshape(B, S, nkv, hd).transpose(1, 2)
    if fv.q_norm is not None:
        q = fv.q_norm(q)
    if fv.k_norm is not None:
        kq = fv.k_norm(kq)
    pe = got.get("pe")
    if pe is not None and len(pe) == 2:
        q, kq = apply_rope(q, kq, pe[0], pe[1])
    keys = repeat_kv(torch.cat([k_cache, kq], dim=2), nh // nkv).float()
    att = torch.softmax((q[:, :, -1:].float() @ keys.transpose(-1, -2))
                        / hd ** 0.5, dim=-1)[:, :, 0].mean(1)[0]
    return att


@torch.inference_mode()
def pool_question_answer(model, pool_cache, clen, orig_len, n_pre,
                         sel_in_pool, suffix, decode):
    """The question is prefilled against the WHOLE pool; generation then
    runs on a compact cache of prefix + selection + question.

    The question's K/V are written into the pool cache by the prefill, so
    they are computed with the full pool in view. They are then gathered
    together with the selected visual entries; the pool cache is cropped
    back afterwards so the next turn starts clean.
    """
    from transformers import DynamicCache
    dev = suffix.device
    n_suf = suffix.shape[0]
    out = model(inputs_embeds=suffix[None],
                attention_mask=torch.ones(1, clen + n_suf, dtype=torch.long,
                                          device=dev),
                position_ids=torch.arange(orig_len, orig_len + n_suf,
                                          device=dev)[None],
                past_key_values=pool_cache, use_cache=True)
    keep = torch.cat([torch.arange(n_pre, device=dev),
                      n_pre + sel_in_pool.sort().values,
                      torch.arange(clen, clen + n_suf, device=dev)])
    comp = DynamicCache()
    for li, (k, v) in enumerate(_cache_layers(pool_cache)):
        comp.update(k.index_select(2, keep), v.index_select(2, keep), li)
    pool_cache.crop(clen)

    emb = model.get_input_embeddings()
    ctx = int(keep.numel())
    mask = torch.ones(1, ctx, dtype=torch.long, device=dev)
    last = orig_len + n_suf - 1
    nxt = int(out.logits[0, -1].argmax())
    ids = []
    for _ in range(decode):
        ids.append(nxt)
        last += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                  attention_mask=mask,
                  position_ids=torch.tensor([[last]], device=dev),
                  past_key_values=comp, use_cache=True)
        nxt = int(o.logits[0, -1].argmax())
    del comp
    return ids


class LastRowGrab:
    """Keeps each attention layer's input for the final prompt row during
    the question prefill -- one row per layer, so nearly free -- plus the
    rotary phases for that position. Scoring happens after the prefill,
    from these rows and the cache's keys, because sdpa never materialises
    attention weights."""

    def __init__(self, attns):
        self.attns = attns
        self.handles = []

    def install(self):
        self.remove()
        self.rows = {}

        def make(i):
            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                pe = norm_pe(kwargs.get("position_embeddings"))
                if h is not None:
                    self.rows[i] = (h[:, -1:].detach(),
                                    None if pe is None else
                                    (pe[0][:, -1:], pe[1][:, -1:]))
                return None
            return pre_hook

        for i, a in enumerate(self.attns):
            self.handles.append(a.register_forward_pre_hook(
                make(i), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.inference_mode()
def lastrow_scores(grab, scorers, cache, n_pre, clen):
    """Per layer: the last row's attention over every cached key, softmax,
    mass on the pool's visual keys, summed over heads -> [n_pool]."""
    out = {}
    layers_kv = _cache_layers(cache)
    for li, (h, pe) in grab.rows.items():
        fv = scorers[li]
        nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
        q = fv.q(h) if fv.mode == "split" else \
            fv.qkv(h)[..., :nh * hd]
        q = q.reshape(1, 1, nh, hd).transpose(1, 2)
        if fv.q_norm is not None:
            q = fv.q_norm(q)
        if pe is not None:
            q, _ = apply_rope(q, q, pe[0], pe[1])
        k = repeat_kv(layers_kv[li][0], nh // nkv).float()
        att = torch.softmax((q.float() @ k.transpose(-1, -2)) / hd ** 0.5,
                            dim=-1)
        out[li] = att[0, :, 0, n_pre:clen].sum(0)
    return out


@torch.inference_mode()
def signal_turn(model, grab, scorers, pool_cache, clen, orig_len, n_pre,
                suffix, k, mode, decode):
    """One turn with the all-layer last-row signal, timed by component.

    mode 'gl': scores normalised per layer, averaged, one top-k shared by
    every layer. mode 'pl': top-k taken per layer. Both then gather, per
    layer, the prefix + the selected visual entries + the question's own
    entries into a compact cache and decode from it.
    """
    from transformers import DynamicCache
    dev = suffix.device
    n_suf = suffix.shape[0]
    t = {}
    grab.install()
    try:
        out, t["q_prefill"] = timed(lambda: model(
            inputs_embeds=suffix[None],
            attention_mask=torch.ones(1, clen + n_suf, dtype=torch.long,
                                      device=dev),
            position_ids=torch.arange(orig_len, orig_len + n_suf,
                                      device=dev)[None],
            past_key_values=pool_cache, use_cache=True))
    finally:
        grab.remove()
    sc, t["signal"] = timed(lambda: lastrow_scores(grab, scorers,
                                                   pool_cache, n_pre, clen))
    n_pool = clen - n_pre
    kk = min(k, n_pool)

    def select():
        if mode == "gl":
            agg = torch.stack([v / v.sum().clamp(min=1e-12)
                               for _, v in sorted(sc.items())]).mean(0)
            idx = torch.topk(agg, kk).indices.sort().values
            return {li: idx for li in sc}
        return {li: torch.topk(v, kk).indices.sort().values
                for li, v in sc.items()}
    sel, t["select"] = timed(select)

    q_pos = torch.arange(clen, clen + n_suf, device=dev)
    pre = torch.arange(n_pre, device=dev)

    def gather():
        comp = DynamicCache()
        for li, (kc, vc) in enumerate(_cache_layers(pool_cache)):
            keep = torch.cat([pre, n_pre + sel[li], q_pos])
            comp.update(kc.index_select(2, keep), vc.index_select(2, keep),
                        li)
        return comp
    comp, t["gather"] = timed(gather)
    pool_cache.crop(clen)

    def dec():
        emb = model.get_input_embeddings()
        ctx = n_pre + kk + n_suf
        mask = torch.ones(1, ctx, dtype=torch.long, device=dev)
        last = orig_len + n_suf - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(decode):
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                      attention_mask=mask,
                      position_ids=torch.tensor([[last]], device=dev),
                      past_key_values=comp, use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
    _, t["decode"] = timed(dec)
    del comp
    return t


@torch.inference_mode()
def compact_from_pool(pool_cache, n_pre, sel_in_pool):
    from transformers import DynamicCache
    dev = sel_in_pool.device
    keep = torch.cat([torch.arange(n_pre, device=dev),
                      n_pre + sel_in_pool.sort().values])
    out = DynamicCache()
    for li, (k, v) in enumerate(_cache_layers(pool_cache)):
        out.update(k.index_select(2, keep), v.index_select(2, keep), li)
    return out, int(keep.numel())


# ==========================================================================

@torch.inference_mode()
def self_test(model, llm, lpath, layers, n_layers, prefix, vis, lk):
    """Slicing at the middle with a pool of everything must equal a plain
    prefill. Compares the last layer's keys."""
    from transformers import DynamicCache
    dev = vis.device
    full = torch.cat([prefix, vis], 0)[None]
    L = full.shape[1]
    ref = DynamicCache()
    model(inputs_embeds=full,
          attention_mask=torch.ones(1, L, dtype=torch.long, device=dev),
          position_ids=torch.arange(L, device=dev)[None],
          past_key_values=ref, use_cache=True,
          **({lk: 1} if lk else {}))
    everything = torch.arange(vis.shape[0], device=dev)
    pc, *_ = build_pool_cache(model, llm, lpath, layers, n_layers,
                              n_layers // 2, prefix, vis, everything, lk)
    a = _cache_layers(ref)[n_layers - 1][0].float()
    b = _cache_layers(pc)[n_layers - 1][0].float()
    rel = float((a - b).abs().max() / a.abs().max().clamp(min=1e-6))
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--fastv-layer", type=int, default=2)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--pool-ratios", default="0.33,0.5")
    ap.add_argument("--pool-layers", default="0,2,14,28")
    ap.add_argument("--mmr-lambda", type=float, default=1.0)
    ap.add_argument("--signal-modes", default="gl,pl",
                    help="all-layer last-row signal turns to time: gl "
                         "(one shared set) and/or pl (per-layer sets)")
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--turns", default="1,4,8")
    ap.add_argument("--limit-images", type=int, default=20)
    ap.add_argument("--min-questions", type=int, default=3)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--out", default="pool_timing.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    pools = [float(p) for p in args.pool_ratios.split(",") if p.strip()]
    turns = [int(t) for t in args.turns.split(",")]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)

    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    n_layers = len(layers)
    Ks = [int(c) for c in args.pool_layers.split(",")
          if c.strip() and 0 <= int(c) <= n_layers]
    fv = FastVScorer(model, args.fastv_layer, verbose=True)
    sig_modes = [m.strip() for m in args.signal_modes.split(",")
                 if m.strip()]
    grab = LastRowGrab([find_attn(l) for l in layers])
    lscorers = {li: FastVScorer(model, li, verbose=False)
                for li in range(n_layers)}
    cls = ClsScorer(model, verbose=True, layer_index=-2)
    if not (fv.ok and cls.ok):
        raise SystemExit("needs FastV and CLS scorers (InternVL)")

    groups = load_groups(args)
    print(f"  {len(groups)} images, {n_layers} layers, pools={pools}, "
          f"K={Ks}, keep={args.keep}, decode={args.decode}")

    img_rows, turn_rows, sig_rows = [], [], []
    tested = False
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok, args.answer_hint)
        if first is None:
            continue
        pv = first["enc"]["pixel_values"]
        vis, t_vit = timed(lambda: get_vision_embeds(
            model, pv, first["enc"].get("image_sizes")))
        n_vis = vis.shape[0]
        prefix = first["prefix"]
        n_pre = prefix.shape[0]
        k = max(1, int(round(n_vis * args.keep)))
        cls_s, t_cls = timed(lambda: cls.scores(pv, n_vis))
        if cls_s is None:
            continue

        if not tested:
            rel = self_test(model, llm, lpath, layers, n_layers, prefix,
                            vis, lk)
            print(f"  self-test: sliced prefill vs plain, last-layer keys, "
                  f"max relative error {rel:.2e}")
            if rel > 5e-2:
                raise SystemExit("sliced prefill does not reproduce the "
                                 "plain one -- stopping")
            tested = True

        for p in pools:
            n_pool = max(k, int(round(n_vis * p)))
            pool_idx = topk_set(cls_s, n_pool)
            for K in Ks:
                pc, orig_len, keep_pos, tA, tB, tC = build_pool_cache(
                    model, llm, lpath, layers, n_layers, K, prefix, vis,
                    pool_idx, lk)
                clen = int(keep_pos.numel())
                img_rows.append({"doc": group[0]["docId"], "pool": p, "K": K,
                                 "vit": t_vit, "cls": t_cls,
                                 "prefill_A": tA, "prefill_B": tB,
                                 "pool_cache": tC, "n_vis": n_vis,
                                 "n_pool": n_pool})
                for rec in group:
                    pieces = prompt_pieces(model, processor, img,
                                           rec["question"], args.tiles,
                                           img_tok, args.answer_hint)
                    if pieces is None:
                        continue
                    suf = pieces["suffix"]
                    att, t_sc = timed(lambda: fastv_on_pool(
                        fv, model, pc, clen, orig_len, suf,
                        args.fastv_layer))
                    fsp = att[n_pre:clen]                 # over the pool
                    sel, t_top = timed(lambda: topk_set(fsp, k))
                    _, t_mmr = timed(lambda: mmr_select_cpu(
                        rank_norm(fsp), vis.index_select(
                            0, keep_pos[n_pre:] - n_pre), k,
                        args.mmr_lambda))
                    (comp, clen2), t_g = timed(lambda: compact_from_pool(
                        pc, n_pre, sel))
                    _, t_ans = timed(lambda: gathered_answer(
                        model, comp, clen2, orig_len, suf, args.decode))
                    del comp
                    _, t_qp = timed(lambda: pool_question_answer(
                        model, pc, clen, orig_len, n_pre, sel, suf,
                        args.decode))
                    turn_rows.append({"doc": rec["docId"], "pool": p, "K": K,
                                      "score": t_sc, "sel_topk": t_top,
                                      "sel_mmr_cpu": t_mmr, "gather": t_g,
                                      "answer": t_ans, "answer_qpool": t_qp})
                    for sm in sig_modes:
                        tt = signal_turn(model, grab, lscorers, pc, clen,
                                         orig_len, n_pre, suf, k, sm,
                                         args.decode)
                        tt.update({"doc": rec["docId"], "pool": p, "K": K,
                                   "mode": sm})
                        sig_rows.append(tt)
                del pc

        # FastV as published, same questions
        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok, args.answer_hint)
            if pieces is None:
                continue
            emb = torch.cat([prefix, vis, pieces["suffix"]], 0)[None]
            vs = pieces["vis_start"]
            fs, t_fs = timed(lambda: fv.scores(emb, slice(vs, vs + n_vis)))
            del emb
            if fs is None:
                continue
            idx = topk_set(fs, k)
            pe = torch.cat([prefix, vis.index_select(0, idx),
                            pieces["suffix"]], 0)[None]
            _, t_ap = timed(lambda: fresh_prefill_and_decode(
                model, pe, args.decode))
            del pe
            turn_rows.append({"doc": rec["docId"], "pool": -1, "K": -1,
                              "score": t_fs, "sel_topk": 0.0,
                              "sel_mmr_cpu": 0.0, "gather": 0.0,
                              "answer": t_ap, "answer_qpool": float("nan")})

        del vis, cls_s
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} k={k}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    di = pd.DataFrame(img_rows)
    dt = pd.DataFrame(turn_rows)
    first_doc = di["doc"].iloc[0]
    di, dt = di[di["doc"] != first_doc], dt[dt["doc"] != first_doc]
    di.to_csv(args.out.replace(".csv", "_image.csv"), index=False)
    dt.to_csv(args.out, index=False)
    report(di, dt, turns)
    if sig_rows:
        ds = pd.DataFrame(sig_rows)
        ds = ds[ds["doc"] != first_doc]
        ds.to_csv(args.out.replace(".csv", "_signal.csv"), index=False)
        print("\n" + "=" * 78)
        print("all-layer last-row signal, per turn (ms, medians)")
        print("=" * 78)
        cols = ["q_prefill", "signal", "select", "gather", "decode"]
        print(f"  {'setting':>14} " + "".join(f"{c:>10}" for c in cols)
              + f"{'turn':>10}")
        for (p, K, m), g in ds.groupby(["pool", "K", "mode"]):
            med = g[cols].median()
            name = f"p{int(p * 100)} K{K} {m}"
            print(f"  {name:>14} " + "".join(f"{med[c]:10.2f}" for c in cols)
                  + f"{med.sum():10.1f}")
        print("  gl = one set shared by all layers, pl = a set per layer; "
              "both gather per layer.\n  Compare 'turn' with the FastV-"
              "signal turn above (score + topk + turn(q->pool)).")


def report(di, dt, turns):
    mi = di.groupby(["pool", "K"]).median(numeric_only=True)
    mt = dt.groupby(["pool", "K"]).median(numeric_only=True)
    vit = di["vit"].median()
    cls_t = di["cls"].median()

    print("\n" + "=" * 78)
    print("per image, once (ms, medians) -- question-agnostic, cacheable")
    print("=" * 78)
    print(f"  vit {vit:.1f}   cls {cls_t:.1f} (a second tower pass; fusable)")
    print(f"  {'setting':>10} {'prefill_A':>10} {'prefill_B':>10} "
          f"{'pool_cache':>11} {'total':>8}")
    for (p, K), r in mi.iterrows():
        tot = r["prefill_A"] + r["prefill_B"] + r["pool_cache"]
        print(f"  {'p' + str(int(p * 100)) + ' K' + str(K):>10} "
              f"{r['prefill_A']:10.1f} {r['prefill_B']:10.1f} "
              f"{r['pool_cache']:11.2f} {tot:8.1f}")

    print("\n" + "=" * 78)
    print("per turn (ms, medians)")
    print("=" * 78)
    print(f"  {'setting':>10} {'score':>7} {'topk':>6} {'mmr':>6} "
          f"{'gather':>7} {'answer':>8} {'turn':>8} {'turn(q->pool)':>14}")
    per_turn, per_turn_qp = {}, {}
    for (p, K), r in mt.iterrows():
        name = "FastV" if p < 0 else f"p{int(p * 100)} K{K}"
        turn = r["score"] + r["sel_topk"] + r["gather"] + r["answer"]
        per_turn[(p, K)] = turn
        qp = r.get("answer_qpool", float("nan"))
        turn_qp = r["score"] + r["sel_topk"] + qp if qp == qp else \
            float("nan")
        per_turn_qp[(p, K)] = turn_qp
        print(f"  {name:>10} {r['score']:7.1f} {r['sel_topk']:6.2f} "
              f"{r['sel_mmr_cpu']:6.1f} {r['gather']:7.2f} "
              f"{r['answer']:8.1f} {turn:8.1f} {turn_qp:14.1f}")
    print("  turn(q->pool): the question prefilled against the whole pool, "
          "generation on the selection (SparseVILA-style)")

    print("\n" + "=" * 78)
    print("multi-turn latency (ms); 'image first' assumes the image arrives")
    print("before the question, so the per-image work is already done")
    print("=" * 78)
    head = "".join(f"{'T=' + str(t):>9}" for t in turns)
    print(f"  {'setting':>24} {head}")
    for (p, K), turn in per_turn.items():
        if p < 0:
            f = lambda T: vit + T * turn
            print(f"  {'FastV (remove)':>24} "
                  + "".join(f"{f(t):9.1f}" for t in turns))
            continue
        r = mi.loc[(p, K)]
        once = vit + r["prefill_A"] + r["prefill_B"] + r["pool_cache"]
        name = f"pool {int(p * 100)}% cut@{K}"
        print(f"  {name:>24} "
              + "".join(f"{once + cls_t + t * turn:9.1f}" for t in turns))
        print(f"  {'  + CLS fused':>24} "
              + "".join(f"{once + t * turn:9.1f}" for t in turns))
        print(f"  {'  + image first':>24} "
              + "".join(f"{t * turn:9.1f}" for t in turns))
        tq = per_turn_qp.get((p, K), float("nan"))
        if tq == tq:
            print(f"  {'  q->pool, CLS fused':>24} "
                  + "".join(f"{once + t * tq:9.1f}" for t in turns))
    print("""
Reading this:
  The self-test at the top must pass, or none of the pooled numbers stand.
  prefill_B is the row skip made real: tokens outside the pool are never
  computed above layer K. Its cost should scale with the pool share.
  Pair each setting with its accuracy from fastv_inllm.py (same pool, same
  K) -- latency here, accuracy there, same configuration.""")


if __name__ == "__main__":
    main()
