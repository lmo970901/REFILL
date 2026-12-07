#!/usr/bin/env python3
"""
First turn with ONE prefill, for every method, on the same execution base.

frozen_eval.py measures the pooled methods the way a multi-turn server runs
them: the image prefix is prefilled once and cached, then each question is
prefilled on top of it. On the first turn that means two passes over the
weights (image, then question), while Dense and FastV were timed with one.
This script times the first turn of every method with the image and the
question in a single pass, so the first-turn column compares like with like.

Later turns keep the cached path (that is how they would really run), and
the pool-first early selection gets its own later-turn path:

  early (pool p, layer L, budget k)
    first turn : prefix + pool + question through layers 0..L-1, the last
                 prompt row's attention to the pool read at each of them,
                 averaged -> top k; then prefix + k + question alone
                 through layers L..27. First token from that pass.
    later turn : the image's layer 0..L-1 KV and its layer-L hidden states
                 are cached. The question alone goes through 0..L-1 on top
                 of that cache, the signal picks k, and prefix + k + question
                 go through L..27 again.
    decoding   : layers 0..L-1 read the whole pool, layers L..27 the k.
                 The KV lengths differ by layer, which a single-query decode
                 step handles without a mask.

Run alone on its GPU.

Usage:
    python onepass_timing.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet infovqa_holdout.parquet --limit-images 40 \\
        --ratios 0.1 --qa fastervlm,divprune,vispruner,visionzip \\
        --qa-ratios 0.1,0.5 --ctx 256 --early-layers 8 \\
        --early-ratios 0.25,0.1 --out onepass_info.csv
"""

import argparse

import pandas as pd
import torch
from prune_accuracy import eta
from prune_accuracy import norm_pe, repeat_kv
from transformers import DynamicCache

import frozen_eval as fe
import lnx
from fastv_inllm import QA_METHODS, pc_context
from pool_timing import DecoderSlice, LastRowGrab, build_pool_cache, \
    lastrow_scores
from prune_accuracy import (image_extra, install_qwen, make_pool_scorer,
                            ClsScorer, FastVScorer, LLM_PATHS, anls,
                            find_attn, find_first, find_layers,
                            image_token_id, load_groups, project_tokens,
                            prompt_pieces, to_pil, topk_set)
from selection_timing import _cache_layers, logits_kwarg, timed


# ---------------------------------------------------------------- helpers
SKIP = None     # VisFFNSkip for the first turn (--vis-ffn-skip)


@torch.inference_mode()
def run_part(model, llm, lpath, layers, lo, hi, embeds, pos, cache, lk):
    """Layers lo..hi-1 over `embeds` (on top of `cache` if it has entries).
    Returns (model output, cache, hidden state leaving layer hi-1)."""
    got = {}
    h = layers[hi - 1].register_forward_hook(
        lambda _m, _a, out: got.__setitem__(
            "h", (out[0] if isinstance(out, tuple) else out).detach()))
    try:
        with DecoderSlice(llm, lpath, lo, hi):
            kw = {"inputs_embeds": embeds, "position_ids": pos,
                  "past_key_values": cache, "use_cache": True}
            if lk:
                kw[lk] = 1
            out = model(**kw)
    finally:
        h.remove()
    return out, cache, got.get("h")


@torch.inference_mode()
def decode_loop(model, tok, cache, first_logits, last_pos, max_new, mask_len):
    """Greedy decode. mask_len=None: no mask (ragged per-layer caches)."""
    dev = first_logits.device
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    nxt = int(first_logits.argmax())
    ids, last = [], last_pos
    mask = None if mask_len is None else \
        torch.ones(1, mask_len, dtype=torch.long, device=dev)
    for _ in range(max_new):
        if nxt in eos:
            break
        ids.append(nxt)
        last += 1
        if mask is not None:
            mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype,
                                               device=dev)], 1)
        o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                  attention_mask=mask,
                  position_ids=torch.tensor([[last]], device=dev),
                  past_key_values=cache, use_cache=True)
        nxt = int(o.logits[0, -1].argmax())
    return ids


def agg_topk(sc, k):
    per = [v / v.sum().clamp(min=1e-12) for _, v in sorted(sc.items())]
    agg = torch.stack(per).mean(0)
    return torch.topk(agg, min(k, agg.numel())).indices.sort().values


def gather_cache(cache, keep):
    out = DynamicCache()
    for li, (kc, vc) in enumerate(_cache_layers(cache)):
        out.update(kc.index_select(2, keep), vc.index_select(2, keep), li)
    return out


def seq_of(prefix, vis_like, rows, suffix, n_vis, dev):
    """prefix + chosen visual rows + suffix, with ORIGINAL positions."""
    n_pre, n_suf = prefix.shape[0], suffix.shape[0]
    rows = rows.sort().values
    emb = torch.cat([prefix, vis_like.index_select(0, rows), suffix], 0)[None]
    orig_len = n_pre + n_vis
    pos = torch.cat([torch.arange(n_pre, device=dev), n_pre + rows,
                     torch.arange(orig_len, orig_len + n_suf,
                                  device=dev)])[None]
    return emb, pos, rows, orig_len


class TailRowsGrab(fe.AllRowsGrab):
    """AllRowsGrab for a single prefill over image + question: keeps only the
    last n rows (the question) and their rotary phases, so allrows_colsum,
    which takes the captured rows to be the cache's last rows, scores the
    question exactly as it does after a separate question prefill."""

    def install(self, n_tail):
        self.remove()
        self.rows = {}

        def make(i):
            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                pe = norm_pe(kwargs.get("position_embeddings"))
                if h is not None:
                    self.rows[i] = (
                        h[:, -n_tail:].detach(),
                        None if pe is None else
                        (pe[0][:, -n_tail:], pe[1][:, -n_tail:]))
                return None
            return pre_hook

        for i, a in enumerate(self.attns):
            self.handles.append(a.register_forward_pre_hook(
                make(i), with_kwargs=True))


@torch.inference_mode()
def svila_first_onepass(model, tok, tgrab, scorers, prefix, vis, pool, suffix,
                        k, max_new, origpos=False):
    """origpos=True (2026-11-18): the kept tokens keep their original positions (no renumbering, no compact
    M-RoPE grid on Qwen; the question starts at n_pre + n_vis)"""
    ad = getattr(model, "_mrope_adapter", None)
    if ad is None or origpos:
        return _svila_first_onepass(model, tok, tgrab, scorers, prefix, vis,
                                    pool, suffix, k, max_new, origpos)
    ad.compact_on(prefix.shape[0], pool, vis.shape[0])   # Qwen: M-RoPE grid
    try:
        return _svila_first_onepass(model, tok, tgrab, scorers, prefix, vis,
                                    pool, suffix, k, max_new)
    finally:
        ad.compact_off()


@torch.inference_mode()
def _svila_first_onepass(model, tok, tgrab, scorers, prefix, vis, pool,
                         suffix, k, max_new, origpos=False):
    """SparseVILA, first turn in one prefill: prefix + pool (renumbered
    contiguously, as the paper describes) + question; every question row's
    attention to the pool per layer; a top-k and a gather per layer."""
    dev = suffix.device
    n_pre, n_suf = prefix.shape[0], suffix.shape[0]
    ps = pool.sort().values
    emb = torch.cat([prefix, vis.index_select(0, ps), suffix], 0)[None]
    Lq = n_pre + ps.numel()
    if origpos:
        pos = torch.cat([torch.arange(n_pre, device=dev), n_pre + ps,
                         n_pre + vis.shape[0] + torch.arange(n_suf, device=dev)])[None]
    else:
        pos = torch.arange(emb.shape[1], device=dev)[None]
    t = {}
    tgrab.install(n_suf)
    try:
        out, t["prefill"] = timed(lambda: model(
            inputs_embeds=emb, position_ids=pos, use_cache=True,
            **fe.LAST_ONLY))
    finally:
        tgrab.remove()
    cache = out.past_key_values
    sc, t["signal"] = timed(lambda: fe.allrows_colsum(tgrab, scorers, cache,
                                                      n_pre, Lq))
    kk = min(k, Lq - n_pre)
    sel, t["select"] = timed(lambda: {
        li: torch.topk(v, kk).indices.sort().values for li, v in sc.items()})
    pre = torch.arange(n_pre, device=dev)
    qpos = torch.arange(Lq, Lq + n_suf, device=dev)

    def gather():
        c = DynamicCache()
        for li, (kc, vc) in enumerate(_cache_layers(cache)):
            keep = torch.cat([pre, n_pre + sel[li], qpos])
            c.update(kc.index_select(2, keep), vc.index_select(2, keep), li)
        return c
    comp, t["gather"] = timed(gather)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, out.logits[0, -1], int(pos[0, -1]), max_new,
        n_pre + kk + n_suf))
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


# ---------------------------------------------------------------- first turns
@torch.inference_mode()
def first_onepass(model, tok, grab, scorers, prefix, vis_like, rows, suffix,
                  n_vis, k, max_new, select):
    """One prefill over prefix + rows + question; select k inside the rows
    from the all-layer last-row signal (select=True) or decode over all of
    them (select=False)."""
    dev = suffix.device
    n_pre, n_suf = prefix.shape[0], suffix.shape[0]
    emb, pos, rows, orig_len = seq_of(prefix, vis_like, rows, suffix, n_vis,
                                      dev)
    clen = n_pre + rows.numel()
    t = {}
    if select:
        grab.install()
    try:
        out, t["prefill"] = timed(lambda: model(
            inputs_embeds=emb, position_ids=pos, use_cache=True,
            **fe.LAST_ONLY))
    finally:
        if select:
            grab.remove()
    cache = out.past_key_values
    if select:
        sc, t["signal"] = timed(lambda: lastrow_scores(
            grab, scorers, cache, n_pre, clen))
        sel, t["select"] = timed(lambda: agg_topk(sc, k))
        keep = torch.cat([torch.arange(n_pre, device=dev), n_pre + sel,
                          torch.arange(clen, clen + n_suf, device=dev)])
        comp, t["gather"] = timed(lambda: gather_cache(cache, keep))
        mlen = keep.numel()
    else:
        comp, mlen = cache, emb.shape[1]
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, out.logits[0, -1], orig_len + n_suf - 1, max_new,
        mlen))
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


@torch.inference_mode()
def early_first(model, tok, llm, lpath, layers, n_layers, lk, grab, scorers,
                prefix, vis_like, pool_rows, suffix, n_vis, L, k, max_new, keep_b=False):
    dev = suffix.device
    n_pre, n_suf = prefix.shape[0], suffix.shape[0]
    emb, pos, rows, orig_len = seq_of(prefix, vis_like, pool_rows, suffix,
                                      n_vis, dev)
    clen = n_pre + rows.numel()
    sub = {li: scorers[li] for li in range(L)}
    t = {}
    hS, S0 = None, None
    grab.install()
    try:
        if SKIP is not None and SKIP.first < L:
            S0 = SKIP.first

            def part_a():
                c = DynamicCache()
                h = emb
                if S0 > 0:
                    _, c, h = run_part(model, llm, lpath, layers, 0, S0, emb,
                                       pos, c, lk)
                with SKIP.on(n_pre, clen):          # image rows of the pool
                    o, c, hl = run_part(model, llm, lpath, layers, S0, L, h,
                                        pos, c, lk)
                return o, c, hl, h
            (_, cA, hL, hS), t["prefill_A"] = timed(part_a)
        else:
            (_, cA, hL), t["prefill_A"] = timed(lambda: run_part(
                model, llm, lpath, layers, 0, L, emb, pos, DynamicCache(),
                lk))
    finally:
        grab.remove()
    sc, t["signal"] = timed(lambda: lastrow_scores(grab, sub, cA, n_pre,
                                                   clen))
    sel, t["select"] = timed(lambda: agg_topk(sc, k))
    keep = torch.cat([torch.arange(n_pre, device=dev), n_pre + sel,
                      torch.arange(clen, clen + n_suf, device=dev)])
    (outB, cB, _), t["prefill_B"] = timed(lambda: run_part(
        model, llm, lpath, layers, L, n_layers, hL.index_select(1, keep),
        pos[:, keep], DynamicCache(), lk))

    def assemble():
        c = DynamicCache()
        la, lb = _cache_layers(cA), _cache_layers(cB)
        for li in range(n_layers):
            kv = la[li] if li < L else lb[li]
            c.update(kv[0], kv[1], li)
        return c
    comp, t["gather"] = timed(assemble)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, outB.logits[0, -1], orig_len + n_suf - 1, max_new,
        None))
    # what later turns reuse: the image's layer 0..L-1 KV, its layer-L input
    cA.crop(clen)
    state = {"cA": cA, "hL": hL[:, :clen].clone(), "pos": pos[:, :clen],
             "clen": clen, "orig_len": orig_len, "sel": sel.clone(), "n_pre": n_pre}
    if S0 is not None:            # completion must restart where skipping did
        state["S"], state["hS"] = S0, hS[:, :clen].clone()
    if keep_b:                    # Frozen reuse: layers >= L of prefix + the first question's selection
        nb = n_pre + int(sel.numel())
        lb = _cache_layers(cB)
        state["cB_img"] = {li: (lb[li][0][:, :, :nb].clone(), lb[li][1][:, :, :nb].clone())
                           for li in range(L, n_layers)}
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t, \
        state


@torch.inference_mode()
def early_later(model, tok, llm, lpath, layers, n_layers, lk, grab, scorers,
                state, n_pre, suffix, L, k, max_new):
    dev = suffix.device
    n_suf = suffix.shape[0]
    cA, clen, orig_len = state["cA"], state["clen"], state["orig_len"]
    qpos = torch.arange(orig_len, orig_len + n_suf, device=dev)[None]
    sub = {li: scorers[li] for li in range(L)}
    t = {}
    grab.install()
    try:
        (_, cA, hq), t["prefill_A"] = timed(lambda: run_part(
            model, llm, lpath, layers, 0, L, suffix[None], qpos, cA, lk))
    finally:
        grab.remove()
    sc, t["signal"] = timed(lambda: lastrow_scores(grab, sub, cA, n_pre,
                                                   clen))
    sel, t["select"] = timed(lambda: agg_topk(sc, k))
    keep_img = torch.cat([torch.arange(n_pre, device=dev), n_pre + sel])
    embB = torch.cat([state["hL"].index_select(1, keep_img), hq], 1)
    posB = torch.cat([state["pos"][:, keep_img], qpos], 1)
    (outB, cB, _), t["prefill_B"] = timed(lambda: run_part(
        model, llm, lpath, layers, L, n_layers, embB, posB, DynamicCache(),
        lk))

    def assemble():
        c = DynamicCache()
        la, lb = _cache_layers(cA), _cache_layers(cB)
        for li in range(n_layers):
            kv = la[li] if li < L else lb[li]
            c.update(kv[0], kv[1], li)
        return c
    comp, t["gather"] = timed(assemble)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, outB.logits[0, -1], orig_len + n_suf - 1, max_new,
        None))
    cA.crop(clen)                          # the next question starts clean
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


@torch.inference_mode()
def _kv(cache, li):
    """(keys, values) of layer li for either DynamicCache layout"""
    if hasattr(cache, "key_cache"):
        return cache.key_cache[li], cache.value_cache[li]
    return cache.layers[li].keys, cache.layers[li].values


COMPLETE_CHECK = {"done": False}
PEAK_FIRST = {}


def peak_reset():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def peak_mb():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


def early_complete(model, llm, lpath, layers, n_layers, lk, state, L):
    """After the first answer: run the WHOLE pool (prefix + pool) through
    layers L..end from its cached layer-L input, and join it to the cached
    layers 0..L-1. The pool precedes every question, so under causal
    attention this is exactly the K=0 pool cache -- later turns then only
    mask, as K=0 does. Meant to run between turns (the user reading the
    answer), so its time is reported apart from any turn."""
    cA = state["cA"]
    lo = state.get("S", L)                  # restart where the first turn
    hin = state["hS"] if "S" in state else state["hL"]   # stopped being exact
    (_, cB, _), t_b = timed(lambda: run_part(
        model, llm, lpath, layers, lo, n_layers, hin, state["pos"],
        DynamicCache(), lk))

    def assemble():
        c = DynamicCache()
        la, lb = _cache_layers(cA), _cache_layers(cB)
        for li in range(n_layers):
            kv = la[li] if li < lo else lb[li]
            c.update(kv[0], kv[1], li)
        return c
    pc, t_a = timed(assemble)
    return pc, t_b + t_a


class SliceCache(DynamicCache):
    """DynamicCache for a slice of layers lo..: the model sizes the causal
    mask and the cache positions from layer 0, which a slice cache does not
    hold, so report layer lo's length instead (every layer of the slice has
    the same length)."""

    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def get_seq_length(self, layer_idx=0):
        return super().get_seq_length(self.ref)

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return super().get_mask_sizes(cache_position, self.ref)


@torch.inference_mode()
def frozen_later(model, tok, llm, lpath, layers, n_layers, lk, state, suffix, L,
                 max_new):
    """Frozen reuse (no completion): a later question over the first turn's
    REDUCED cache -- layers 0..L-1 hold prefix + the whole pool, layers
    L..end prefix + the first question's selection only (state["cB_img"]).
    The question goes through layers 0..L-1 over the pool cache, then through
    L..end over the selection cache (original positions), and the answer
    decodes over the ragged per-layer cache. Caches are restored afterwards."""
    dev = suffix.device
    n_suf = suffix.shape[0]
    cA, clen, orig_len = state["cA"], state["clen"], state["orig_len"]
    qpos = torch.arange(orig_len, orig_len + n_suf, device=dev)[None]
    cb = SliceCache(L)
    for li, (kk, vv) in state["cB_img"].items():
        cb.update(kk, vv, li)
    t = {}
    (_, cA, hq), t["prefill_A"] = timed(lambda: run_part(
        model, llm, lpath, layers, 0, L, suffix[None], qpos, cA, lk))
    (outB, cb, _), t["prefill_B"] = timed(lambda: run_part(
        model, llm, lpath, layers, L, n_layers, hq, qpos, cb, lk))

    def assemble():
        c = DynamicCache()
        la, lb = _cache_layers(cA), _cache_layers(cb)
        for li in range(n_layers):
            kv = la[li] if li < L else lb[li]
            c.update(kv[0], kv[1], li)
        return c
    comp, t["gather"] = timed(assemble)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, outB.logits[0, -1], orig_len + n_suf - 1, max_new,
        None))
    cA.crop(clen)                          # the next question starts from the same cache
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


# ------------------------------------------------- FastV / PyramidDrop (official selection)
class _StopAt(Exception):
    pass


@torch.inference_mode()
def run_until(model, llm, lpath, layers, attns, lo, s, embeds, pos, cache, lk):
    """Layers lo..s-1 over `embeds` into `cache`, then stop on entering layer
    s's attention. Returns the residual stream entering layer s and that
    attention's (layer-normed) input with its rotary phases -- what the
    official PyramidDrop scores with (self.layers[rank_layer])."""
    got = {}

    def pre_layer(_m, args, kwargs):
        got["res"] = (args[0] if args else kwargs["hidden_states"]).detach()

    def pre_attn(_m, args, kwargs):
        got["h"] = (args[0] if args else kwargs["hidden_states"]).detach()
        got["pe"] = norm_pe(kwargs.get("position_embeddings"))
        raise _StopAt

    h1 = layers[s].register_forward_pre_hook(pre_layer, with_kwargs=True)
    h2 = attns[s].register_forward_pre_hook(pre_attn, with_kwargs=True)
    try:
        with DecoderSlice(llm, lpath, lo, s + 1):
            kw = {"inputs_embeds": embeds, "position_ids": pos, "past_key_values": cache,
                  "use_cache": True}
            if lk:
                kw[lk] = 1
            model(**kw)
    except _StopAt:
        pass
    finally:
        h1.remove()
        h2.remove()
    return got["res"], (got["h"], got["pe"])


def fastv_choose(grab, scorer, n_pre, n_vis, k):
    """FastV: layer K-1's last-row attention as eager computes it (matmul in the
    model dtype, float32 softmax, cast back) from the grabbed last row and the
    layer's cached keys, then the official selection lines."""
    from official_select import fastv_select

    def choose(j, s, seq, res, hs, segs):
        from fastv_inllm import qk_states
        h_last, pe = grab.rows[s - 1]
        q, _ = qk_states(scorer, h_last, pe)
        kc = _cache_layers(segs[-1][2])[s - 1][0]
        kc = repeat_kv(kc, scorer.heads // scorer.kv_heads)
        w = torch.matmul(q, kc.transpose(2, 3)) * scorer.head_dim ** -0.5
        att = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        top = fastv_select(att, n_pre, n_vis, k).sort().values      # positions in seq (full here)
        return torch.cat([seq[:n_pre], seq[top], seq[n_pre + n_vis:]])
    return choose


def pdrop_choose(scorers, ratio_list, n_pre, n_vis):
    """PyramidDrop: on entering stage-start layer s, layer s's own q/k over the
    current sequence into the official selection (official_select.pdrop_select)."""
    from official_select import pdrop_select, pdrop_stage_sizes

    def choose(j, s, seq, res, hs, segs):
        from fastv_inllm import qk_states
        h, pe = hs
        q, k = qk_states(scorers[s], h, pe)
        cq, ck = q[0], k[0]
        n_seq = seq.numel()
        image_tokens, keep_length = pdrop_stage_sizes(ratio_list, j, [n_vis])
        alive = image_tokens[0]                  # visual tokens alive entering stage j
        mask = torch.zeros(1, 1, n_seq, dtype=cq.dtype, device=cq.device).expand(1, n_seq, n_seq)
        top = pdrop_select(cq, cq, ck, mask, scorers[s].head_dim, [n_seq - image_tokens[0]],
                           image_tokens, keep_length, n_pre)
        return torch.cat([seq[:n_pre], seq[top], seq[n_pre + alive:]])
    return choose


@torch.inference_mode()
def staged_first(model, tok, llm, lpath, layers, attns, n_layers, lk, prefix, vis, suffix,
                 n_vis, starts, choose, max_new, grab=None):
    """Prefill over prefix + every visual token + question, removing visual
    tokens on entering each layer of `starts` (choose() picks the survivors,
    as ORIGINAL positions); each segment of layers keeps the KV of the
    tokens alive in it; the answer decodes over that ragged cache.
    Returns (text, n_gen, timings, state for later turns)."""
    dev = suffix.device
    n_pre, n_suf = prefix.shape[0], suffix.shape[0]
    h = torch.cat([prefix, vis, suffix], 0)[None]
    L = h.shape[1]
    orig_len = n_pre + n_vis
    seq = torch.arange(L, device=dev)
    segs, lo = [], 0
    t = {"prefill": 0.0, "select": 0.0}
    if grab is not None:
        grab.install()
    try:
        for j, s in enumerate(starts):
            c = DynamicCache()
            (res, hs), dt = timed(lambda: run_until(model, llm, lpath, layers, attns, lo, s, h,
                                                    seq[None], c, lk))
            t["prefill"] += dt
            segs.append((lo, s, c))
            new, dt = timed(lambda: choose(j, s, seq, res, hs, segs))
            t["select"] += dt
            local = torch.searchsorted(seq, new)
            h, seq, lo = res.index_select(1, local), new, s
    finally:
        if grab is not None:
            grab.remove()
    c = DynamicCache()
    (out, c, _), dt = timed(lambda: run_part(model, llm, lpath, layers, lo, n_layers, h, seq[None],
                                             c, lk))
    t["prefill"] += dt
    segs.append((lo, n_layers, c))

    def assemble():
        cc = DynamicCache()
        for a, b, sc in segs:
            ly = _cache_layers(sc)
            for li in range(a, b):
                cc.update(ly[li][0], ly[li][1], li)
        return cc
    comp, t["gather"] = timed(assemble)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, out.logits[0, -1], orig_len + n_suf - 1, max_new, None))
    # later turns reuse each segment's image part (prefix + its surviving visual tokens)
    state = {"segs": [], "orig_len": orig_len}
    for a, b, sc in segs:
        ly = _cache_layers(sc)
        state["segs"].append((a, b, {li: (ly[li][0][:, :, :-n_suf].clone(), ly[li][1][:, :, :-n_suf].clone())
                                     for li in range(a, b)}))
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t, state


@torch.inference_mode()
def staged_reuse_later(model, tok, llm, lpath, layers, n_layers, lk, state, suffix, max_new):
    """First-cache reuse: a later question over the first turn's reduced,
    ragged cache (each segment keeps the visual tokens that survived to it);
    the question itself is never pruned. Original positions."""
    dev = suffix.device
    n_suf = suffix.shape[0]
    orig_len = state["orig_len"]
    qpos = torch.arange(orig_len, orig_len + n_suf, device=dev)[None]
    h, t, segc = suffix[None], {"prefill": 0.0}, []
    out = None
    for a, b, kv in state["segs"]:
        cb = SliceCache(a)
        for li, (kk, vv) in kv.items():
            cb.update(kk, vv, li)
        (out, cb, h), dt = timed(lambda: run_part(model, llm, lpath, layers, a, b, h, qpos, cb, lk))
        t["prefill"] += dt
        segc.append((a, b, cb))

    def assemble():
        cc = DynamicCache()
        for a, b, sc in segc:
            ly = _cache_layers(sc)
            for li in range(a, b):
                cc.update(ly[li][0], ly[li][1], li)
        return cc
    comp, t["gather"] = timed(assemble)
    ids, t["decode"] = timed(lambda: decode_loop(
        model, tok, comp, out.logits[0, -1], orig_len + n_suf - 1, max_new, None))
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=40)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=8)
    ap.add_argument("--pool", type=float, default=0.5)
    ap.add_argument("--ratios", default="0.1",
                    help="budget for K=0, +ctx")
    ap.add_argument("--qa", default="fastervlm,divprune,vispruner,visionzip")
    ap.add_argument("--qa-ratios", default="0.1,0.5")
    ap.add_argument("--ctx", default="256")
    ap.add_argument("--early-layers", default="8")
    ap.add_argument("--early-ratios", default="0.25,0.1")
    ap.add_argument("--no-svila", action="store_true")
    ap.add_argument("--fastv-official", type=int, default=0,
                    help="FastV with the official selection (variant fastv_k<K>): every visual token "
                         "through layers 0..K-1, layer K-1's last-row attention ranks, the rest removed "
                         "from layer K; keep shares from --fastv-ratios. With --dialog: later turns by "
                         "first-cache reuse (stage later) and by re-prefill (variant <name>_reprefill)")
    ap.add_argument("--fastv-ratios", default="0.5")
    ap.add_argument("--pdrop-official", default="",
                    help="PyramidDrop with the official ranking, ';'-separated 'stage layers:ratio list' "
                         "(e.g. '7,14,21:0.5,0.25,0.125'), variants pdropo<s0>_<ratios x1000>; "
                         "later turns as --fastv-official")
    ap.add_argument("--svila-origpos", action="store_true",
                    help="with --svila-configs: also time each config with the kept tokens at their original "
                         "positions (no renumbering), variant svila_op_pf_p<pool>_r<decode> (2026-11-18)")
    ap.add_argument("--svila-configs", default="",
                    help="SparseVILA at several settings in one run, comma-separated pool:decode "
                         "(e.g. 0.55:0.05,0.40:0.25), decode share of the pool (paper); variants "
                         "svila_pf_p<pool>_r<decode>; replaces the --pool/--ratios svila block")
    ap.add_argument("--no-ours-schedules", action="store_true",
                    help="with --dialog: skip our schedule variants frozen_L* and reprefill_L* (the ablation "
                         "of tab_session); Dense later turns and ours (pv_bg) later turns are still timed")
    ap.add_argument("--qa-first-only", action="store_true",
                    help="question-agnostic methods (--qa): first turns only (a time-matching sweep)")
    ap.add_argument("--vz-merge", default="official", choices=["official", "mean"],
                    help="VisionZip contextual merge (see fastv_inllm.VZ_MERGE)")
    ap.add_argument("--vz-dominant", type=float, default=None,
                    help="VisionZip dominant share of the kept tokens (default 0.85; the official "
                         "Qwen2.5-VL setting 65%%+5%% is 0.929)")
    ap.add_argument("--svila-decode-of", default="image", choices=["image", "pool"],
                    help="SparseVILA decode share (--ratios) of all visual tokens (image, variant svila) or of "
                         "the tokens kept in the cache after the prefill, as the paper defines it (pool, "
                         "variant svila_pf); the pool is the CLS top --pool")
    ap.add_argument("--dialog-extra", action="store_true",
                    help="with --dialog: also pv_perturn_upper_L* (per-turn upper recompute, no "
                         "completion) and pv_bg_ondemand_L* (completion run when the second "
                         "question arrives; t_complete is part of that turn)")
    ap.add_argument("--recv-block", type=int, default=None,
                    help="Qwen-VL only: vision block for the pool signal")
    ap.add_argument("--vis-ffn-skip", default="",
                    help="first turn only: image rows bypass the FFN in "
                         "layers a-b (inclusive, below L); the background "
                         "completion restarts at layer a")
    ap.add_argument("--pool-adaptive-eps", type=float, default=0.0,
                    help="front rule: the non-blank tokens when they fit the "
                         "pool budget, else the CLS top (InternVL)")
    ap.add_argument("--early-bg", action="store_true",
                    help="also: after the early first turn, complete the pool "
                         "cache in the background and answer later turns on "
                         "it the K=0 way (variant early_bg_*)")
    ap.add_argument("--no-early-later", action="store_true",
                    help="skip the re-run-every-turn early later path")
    ap.add_argument("--no-ctx-later", action="store_true",
                    help="(kept for symmetry; ctx later turns are not run)")
    ap.add_argument("--previt-rule", default="",
                    help="also time the ViT-before blank pool (e.g. gradmin:0.04:0.5): blank "
                         "mask + ViT on the kept patches only, then the same early first "
                         "turn, completion and later turns as --early-bg (variant pv_bg_L*)")
    ap.add_argument("--previt-k0", action="store_true",
                    help="with --previt-rule: also time K=0 on the SAME blank pool (variant "
                         "pv_k0): one full-depth prefill over the pool, decode reading the top k "
                         "of it, later turns on that pool cache with the same k")
    ap.add_argument("--check-complete", action="store_true",
                    help="with --previt-rule: on the first image, compare the completed cache "
                         "(first turn + completion) with the full-depth pool cache layer by "
                         "layer, and the answers to the later questions from both")
    ap.add_argument("--check-all-layers", action="store_true",
                    help="with --check-detail: print every layer and save the per-layer K / V relative L2 "
                         "and max errors to <out>_layers.csv")
    ap.add_argument("--check-detail", action="store_true",
                    help="with --check-complete: per layer, K and V max abs error, relative L2 "
                         "error, share of elements off by more than 1%% of the reference max, "
                         "and which rows differ (text prefix / pool rows the first turn kept / "
                         "pool rows it did not keep)")
    ap.add_argument("--previt-pool-only", action="store_true",
                    help="with --previt-rule: also time the blank pool WITHOUT selection "
                         "(variant pv_pool): one full-depth prefill over the pool, decode over "
                         "all of it, later turns reading the whole pool")
    ap.add_argument("--previt-cap", type=float, default=0.0,
                    help="with --previt-rule: if more than this share of the image's tokens "
                         "survive the blank rule, keep only the CLS top that many (0 = no cap)")
    ap.add_argument("--qwen-previt", action="store_true",
                    help="Qwen2.5-VL with --previt-rule grads:<e>: time, in the same run, Dense "
                         "and our design with the pixel mask applied BEFORE the vision encoder "
                         "(pv_bg_L*, previt.qwen_vit_pruned; --qwen-post adds AFTER); encoder "
                         "time in t_vit (Dense too), mask time in t_mask (add --no-cls-early to "
                         "skip the CLS-pool early_* variants)")
    ap.add_argument("--dialog", action="store_true",
                    help="TASK_dialogue_turns.md: with the ViT-before pool, also time per later "
                         "question (column turn = question index, 0 = first): Dense later turns "
                         "over the whole dense cache; Re-prefill (our first-turn path from scratch "
                         "for every question, encoder output reused, encoder time in enc_ms); "
                         "Frozen reuse (the first turn's reduced cache: layers < L the whole pool, "
                         "layers >= L the first question's selection, real ragged caches)")
    ap.add_argument("--no-cls-early", action="store_true",
                    help="skip the CLS-pool early_* variants (e.g. an L sweep of pv_bg only)")
    ap.add_argument("--qwen-post", action="store_true",
                    help="with --qwen-previt: also time the same mask applied AFTER the vision "
                         "encoder (full tower, then our design on the kept tokens: qpost_bg_L*)")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--order", default="dense,k0,bg",
                    help="per-image order of Dense, compute-all-first (pv_k0, --previt-k0) and Ours "
                         "(pv_bg_L*): a permutation of dense,k0,bg with dense first or last; the ViT-before "
                         "mask and pruned tower are timed once before k0 / bg and shared (2026-11-06 repeats)")
    ap.add_argument("--out", default="onepass.csv")
    args = ap.parse_args()
    args.early_layers_first = int(str(args.early_layers).split(",")[0]) if args.early_layers else 0
    args.answer_hint = not args.no_answer_hint
    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    qa_ms = [x.strip() for x in args.qa.split(",") if x.strip()]
    qa_rs = [float(x) for x in args.qa_ratios.split(",") if x.strip()]
    ctx_ms = [int(x) for x in args.ctx.split(",") if x.strip()]
    e_Ls = [int(x) for x in args.early_layers.split(",") if x.strip()]
    e_rs = [float(x) for x in args.early_ratios.split(",") if x.strip()]
    ORDER = [x.strip() for x in args.order.split(",")]
    assert sorted(ORDER) == ["bg", "dense", "k0"] and ORDER[1] != "dense", args.order
    if ORDER[0] != "dense" and (args.fastv_official or args.pdrop_official or qa_ms or ratios
                                or not args.no_svila or args.svila_configs or args.qwen_post):
        raise SystemExit("--order with Dense last: only Dense, pv_k0 and pv_bg may run")
    pdo_specs = []
    for spec in [x.strip() for x in args.pdrop_official.split(";") if x.strip()]:
        sl, _, rl = spec.partition(":")
        st_ = [int(v) for v in sl.split(",") if v.strip()]
        rl_ = [float(v) for v in rl.split(",") if v.strip()]
        assert len(st_) == len(rl_), spec
        pdo_specs.append((st_, rl_, f"pdropo{st_[0]}_" + "_".join(f"{int(round(v * 1000))}" for v in rl_)))
    sv_cfgs = [tuple(float(v) for v in c.split(":")) for c in args.svila_configs.split(",") if c.strip()]
    import fastv_inllm as _fi
    _fi.VZ_MERGE = args.vz_merge
    if args.vz_dominant is not None:
        _fi.VZ_DOMINANT = args.vz_dominant

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=lnx.load_dtype(args.model), device_map="cuda",
        attn_implementation="sdpa").eval()
    is_lnx = lnx.is_llava_next(model)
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
    global SKIP
    if args.vis_ffn_skip:
        from vis_ffn_skip import VisFFNSkip
        SKIP = VisFFNSkip(layers, args.vis_ffn_skip)
    TAG = (SKIP.tag if SKIP is not None else "") + \
        ("ad" if args.pool_adaptive_eps > 0 else "")
    grab = LastRowGrab(attns)
    tgrab = TailRowsGrab(attns)
    grab_all = fe.AllRowsGrab(attns)
    scorers = {li: FastVScorer(model, li, verbose=False)
               for li in range(n_layers)}
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    groups = load_groups(args)
    rows = []
    cur = {}                       # image id and image-token count of the current group

    def rec(name, r, stage, text, n_gen, t, golds, extra_ms=0.0):
        rows.append({**cur, "variant": name, "ratio": r, "stage": stage,
                     "ms": extra_ms + sum(v for k_, v in t.items()),
                     "anls": round(anls(text, golds), 4), "tokens": n_gen, "pred": text[:200],
                     **{f"t_{k_}": v for k_, v in t.items()}})

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        pieces0 = prompt_pieces(model, processor, img, group[0]["question"],
                                args.tiles, img_tok, args.answer_hint)
        if pieces0 is None:
            continue
        pv = pieces0["enc"]["pixel_values"]
        # one tower pass gives the projected embeddings and the pool signal
        # (CLS attention, or received attention for Qwen-VL)
        (vis, cd), t_img = timed(lambda: cls.embeds_and_scores(
            model, pv, image_extra(pieces0["enc"]), pre_projector=False))
        cls_s = cd["mean"] if cd else None
        if cls_s is None:
            continue
        n_vis = vis.shape[0]
        cur.clear()
        cur.update({"doc": str(group[0].get("docId", gi)), "n_vis": int(n_vis)})
        prefix = pieces0["prefix"]
        n_pre = prefix.shape[0]
        n_pool = int(round(n_vis * args.pool))
        pool = topk_set(cls_s, n_pool)
        if args.pool_adaptive_eps > 0 and n_vis == pv.shape[0] * 256:
            from blank_diag import blank_keep, token_grad
            nb = torch.nonzero(blank_keep(token_grad(pv, processor),
                                          args.pool_adaptive_eps)).squeeze(1)
            k_max = max([int(round(n_vis * r_)) for r_ in e_rs] + [1])
            if k_max <= nb.numel() <= n_pool:
                pool = nb.to(cls_s.device)
                n_pool = pool.numel()
        qs = []
        for r_ in group:
            p_ = pieces0 if r_ is group[0] else prompt_pieces(
                model, processor, img, r_["question"], args.tiles, img_tok,
                args.answer_hint)
            g_ = [str(a) for a in r_["answers"]]
            if p_ is not None and g_:
                qs.append((p_["suffix"], g_))
        if not qs:
            continue
        suf0, gold0 = qs[0]

        # Qwen grid / vision tower handles (were set inside the Dense block; needed by the
        # ViT-before block also when Dense runs last, --order)
        qgrid = pieces0["enc"].get("image_grid_thw") if args.qwen_previt else None
        if qgrid is not None:
            import previt as pvt
            vt = pvt.qwen_visual(model)
            vdev = vt.patch_embed.proj.weight.device
        t_enc = t_img

        def dense_block():
            t_enc = t_img
            # Dense, one prefill
            allr = torch.arange(n_vis, device=vis.device)
            txt, ng, t = first_onepass(model, tok, grab, scorers, prefix, vis,
                                       allr, suf0, n_vis, n_vis, args.max_new_tokens,
                                       select=False)
            qgrid = pieces0["enc"].get("image_grid_thw") if args.qwen_previt else None
            if is_lnx:
                # LLaVA-NeXT: Dense pays the plain encoder (get_image_features, no [CLS] scoring)
                _, t_enc = timed(lambda: lnx.dense_vis(model, pieces0["enc"]))
                t["vit"] = t_enc
                rec("dense", 1.0, "first", txt, ng, t, gold0)
            elif qgrid is not None:
                import previt as pvt
                vt = pvt.qwen_visual(model)
                vdev = vt.patch_embed.proj.weight.device
                _, t_enc = timed(lambda: vt(pv.to(vdev).type(vt.dtype), grid_thw=qgrid.to(vdev)))
                t["vit"] = t_enc
                rec("dense", 1.0, "first", txt, ng, t, gold0)
            else:
                rec("dense", 1.0, "first", txt, ng, t, gold0, t_img)
            rows[-1]["turn"] = 0
            if args.dialog:
                # Dense later turns: every question over the whole dense cache
                pcd, old, kpd, *_ = build_pool_cache(
                    model, llm, lpath, layers, n_layers, 0, prefix, vis, allr, lk)
                for qi_, (suf, gold) in enumerate(qs):
                    if qi_ == 0:
                        continue
                    txt, ng, t = fe.plain_turn(model, tok, pcd, int(kpd.numel()), old, suf,
                                               args.max_new_tokens)
                    t.pop("active_kv_bytes", None)
                    rec("dense", 1.0, "later", txt, ng, t, gold)
                    rows[-1]["turn"] = qi_
                del pcd
                torch.cuda.empty_cache()
            return t_enc

        if ORDER[0] == "dense":
            t_enc = dense_block()

        # FastV / PyramidDrop with the official selection, over the whole image;
        # first turn pays the encoder as Dense does
        enc_dense = t_enc if (qgrid is not None or is_lnx) else t_img
        staged = []
        if args.fastv_official:
            K_ = args.fastv_official
            for r in [float(x) for x in args.fastv_ratios.split(",") if x.strip()]:
                kf = max(1, int(round(n_vis * r)))
                staged.append((f"fastv_k{K_}", r, [K_],
                               fastv_choose(grab, scorers[K_ - 1], n_pre, n_vis, kf), grab))
        for st_o, rl_o, tag_o in pdo_specs:
            staged.append((tag_o, 1.0, st_o, pdrop_choose(scorers, [1.0] + rl_o, n_pre, n_vis), None))
        for name_s, r, starts, choose, gr in staged:
            peak_reset()
            txt, ng, t, st_s = staged_first(model, tok, llm, lpath, layers, attns, n_layers, lk,
                                            prefix, vis, suf0, n_vis, starts, choose,
                                            args.max_new_tokens, grab=gr)
            rec(name_s, r, "first", txt, ng, t, gold0, enc_dense)
            rows[-1]["turn"] = 0
            rows[-1]["peak_mb"] = peak_mb()
            if args.dialog:
                for qi_, (suf, gold) in enumerate(qs):
                    if qi_ == 0:
                        continue
                    txt2, ng2, t2 = staged_reuse_later(model, tok, llm, lpath, layers, n_layers, lk,
                                                       st_s, suf, args.max_new_tokens)
                    rec(name_s, r, "later", txt2, ng2, t2, gold)
                    rows[-1]["turn"] = qi_
                    # re-prefill: the method's first-turn path for this question (encoder reused)
                    txt3, ng3, t3, st3 = staged_first(model, tok, llm, lpath, layers, attns, n_layers,
                                                      lk, prefix, vis, suf, n_vis, starts, choose,
                                                      args.max_new_tokens, grab=gr)
                    del st3
                    rec(f"{name_s}_reprefill", r, "later", txt3, ng3, t3, gold)
                    rows[-1]["turn"] = qi_
                    rows[-1]["enc_ms"] = enc_dense
            del st_s
            torch.cuda.empty_cache()

        # SparseVILA at the paper's settings (decode share of the pool), several in one run
        for (p_sv, r_sv), op_ in [(c, op) for c in sv_cfgs
                                  for op in ([False, True] if args.svila_origpos else [False])]:
            pool_c = topk_set(cls_s, max(1, int(round(n_vis * p_sv))))
            k_sv = max(1, int(round(pool_c.numel() * r_sv)))
            name_sv = f"svila{'_op' if op_ else ''}_pf_p{int(round(p_sv * 100))}_r{int(round(r_sv * 100))}"
            txt, ng, t = svila_first_onepass(model, tok, tgrab, scorers, prefix, vis, pool_c, suf0,
                                             k_sv, args.max_new_tokens, origpos=op_)
            rec(name_sv, r_sv, "first", txt, ng, t, gold0, t_img)
            rows[-1]["turn"] = 0
            if args.dialog:
                sc_, Lq = fe.svila_pool_cache(model, prefix, vis, pool_c, origpos=op_)
                for qi_, (suf, gold) in enumerate(qs):
                    if qi_ == 0:
                        continue
                    txt, ng, t = fe.svila_turn(model, tok, grab_all, scorers, sc_, Lq, n_pre, suf,
                                               k_sv, args.max_new_tokens,
                                               q_pos0=(n_pre + n_vis) if op_ else None)
                    t.pop("active_kv_bytes", None)
                    rec(name_sv, r_sv, "later", txt, ng, t, gold)
                    rows[-1]["turn"] = qi_
                del sc_
                torch.cuda.empty_cache()

        # ours K=0 (+ ctx): one prefill first turn, cached later turns
        for r in ratios:
            k = max(1, int(round(n_vis * r)))
            txt, ng, t = first_onepass(model, tok, grab, scorers, prefix, vis,
                                       pool, suf0, n_vis, k,
                                       args.max_new_tokens, select=True)
            rec("ours_k0", r, "first", txt, ng, t, gold0, t_img)
            # later turns on the cached pool, as frozen_eval measures them
            pc, orig_len, keep_pos, *_ = build_pool_cache(
                model, llm, lpath, layers, n_layers, 0, prefix, vis, pool, lk)
            clen = int(keep_pos.numel())
            for suf, gold in qs:
                txt, ng, t = fe.answer_turn(model, tok, grab, scorers, pc,
                                            clen, orig_len, n_pre, suf, k,
                                            args.max_new_tokens)
                t.pop("active_kv_bytes", None)
                rec("ours_k0", r, "later", txt, ng, t, gold)
            del pc
            torch.cuda.empty_cache()
            if not args.no_svila:
                k_sv, sv_name = k, "svila"
                if args.svila_decode_of == "pool":        # paper: a share of the tokens left in the cache
                    k_sv, sv_name = max(1, int(round(pool.numel() * r))), "svila_pf"
                txt, ng, t = svila_first_onepass(
                    model, tok, tgrab, scorers, prefix, vis, pool, suf0, k_sv,
                    args.max_new_tokens)
                rec(sv_name, r, "first", txt, ng, t, gold0, t_img)
                sc_, Lq = fe.svila_pool_cache(model, prefix, vis, pool)
                for suf, gold in qs:
                    txt, ng, t = fe.svila_turn(model, tok, grab_all, scorers,
                                               sc_, Lq, n_pre, suf, k_sv,
                                               args.max_new_tokens)
                    t.pop("active_kv_bytes", None)
                    rec(sv_name, r, "later", txt, ng, t, gold)
                del sc_
                torch.cuda.empty_cache()
            for m in ctx_ms:
                (p_ext, repl), t_m = timed(lambda: pc_context(
                    cls_s, vis, n_pool, m))
                vis_c = vis.clone()
                if repl is not None:
                    vis_c[repl[0]] = repl[1].to(vis_c.dtype)
                txt, ng, t = first_onepass(model, tok, grab, scorers, prefix,
                                           vis_c, p_ext, suf0, n_vis, k,
                                           args.max_new_tokens, select=True)
                rec(f"ours_ctx{m}", r, "first", txt, ng, t, gold0,
                    t_img + t_m)

        # question-agnostic: one prefill first turn, cached later turns
        for m in qa_ms:
            for r in qa_rs:
                if is_lnx and m == "visionzip":
                    # LLaVA-NeXT: the official per-crop VisionZip (full CLIP pass + selection + projector,
                    # all inside the timed call) -> a shorter image sequence, contiguous positions
                    pc_ = max(2, int(round(r * lnx.TOKS)))
                    (seq_, _i), t_vz = timed(lambda: lnx.visionzip_official(model, pieces0["enc"], pc_))
                    seq_ = seq_.to(vis.dtype)
                    n_s = seq_.shape[0]
                    all_s = torch.arange(n_s, device=vis.device)
                    txt, ng, t = first_onepass(model, tok, grab, scorers, prefix, seq_, all_s, suf0,
                                               n_s, n_s, args.max_new_tokens, select=False)
                    t["vit"] = t_vz
                    rec("qa_visionzip", r, "first", txt, ng, t, gold0)
                    rows[-1]["vz_tokens"] = n_s
                    if args.qa_first_only:
                        continue
                    pc, orig_len, keep_pos, *_ = build_pool_cache(
                        model, llm, lpath, layers, n_layers, 0, prefix, seq_, all_s, lk)
                    clen = int(keep_pos.numel())
                    for qi_, (suf, gold) in enumerate(qs):
                        txt, ng, t = fe.plain_turn(model, tok, pc, clen, orig_len, suf, args.max_new_tokens)
                        t.pop("active_kv_bytes", None)
                        rec("qa_visionzip", r, "later", txt, ng, t, gold)
                        rows[-1]["turn"] = qi_
                    del pc
                    torch.cuda.empty_cache()
                    continue
                kq = max(1, int(round(n_vis * r)))
                (kept, repl), t_sel = timed(lambda: QA_METHODS[m](
                    cls_s, vis, kq))
                vis_q = vis
                if repl is not None:
                    vis_q = vis.clone()
                    vis_q[repl[0]] = repl[1].to(vis_q.dtype)
                txt, ng, t = first_onepass(model, tok, grab, scorers, prefix,
                                           vis_q, kept, suf0, n_vis, kq,
                                           args.max_new_tokens, select=False)
                rec(f"qa_{m}", r, "first", txt, ng, t, gold0, t_img + t_sel)
                if args.qa_first_only:
                    continue
                pc, orig_len, keep_pos, *_ = build_pool_cache(
                    model, llm, lpath, layers, n_layers, 0, prefix, vis_q,
                    kept.sort().values, lk)
                clen = int(keep_pos.numel())
                for suf, gold in qs:
                    txt, ng, t = fe.plain_turn(model, tok, pc, clen, orig_len,
                                               suf, args.max_new_tokens)
                    t.pop("active_kv_bytes", None)
                    rec(f"qa_{m}", r, "later", txt, ng, t, gold)
                del pc
                torch.cuda.empty_cache()

        # pool-first early selection
        for L in ([] if args.no_cls_early else e_Ls):
            for r in e_rs:
                k = min(max(1, int(round(n_vis * r))), n_pool)
                txt, ng, t, state = early_first(
                    model, tok, llm, lpath, layers, n_layers, lk, grab,
                    scorers, prefix, vis, pool, suf0, n_vis, L, k,
                    args.max_new_tokens)
                rec(f"early_p{int(args.pool * 100)}{TAG}_L{L}", r, "first", txt,
                    ng, t, gold0, t_img)
                if args.early_bg:
                    name_bg = f"early_bg_p{int(args.pool * 100)}{TAG}_L{L}"
                    rec(name_bg, r, "first", txt, ng, t, gold0, t_img)
                    pc_bg, t_bg = early_complete(model, llm, lpath, layers,
                                                 n_layers, lk, state, L)
                    rows.append({**cur, "variant": name_bg, "ratio": r,
                                 "stage": "bg", "ms": t_bg, "anls": float("nan"),
                                 "tokens": 0})
                    clen_bg = state["clen"]
                    for suf, gold in qs:
                        txt2, ng2, t2 = fe.answer_turn(
                            model, tok, grab, scorers, pc_bg, clen_bg,
                            state["orig_len"], n_pre, suf, k,
                            args.max_new_tokens)
                        t2.pop("active_kv_bytes", None)
                        rec(name_bg, r, "later", txt2, ng2, t2, gold)
                    del pc_bg
                    torch.cuda.empty_cache()
                for suf, gold in ([] if args.no_early_later else qs):
                    txt, ng, t = early_later(
                        model, tok, llm, lpath, layers, n_layers, lk, grab,
                        scorers, state, n_pre, suf, L, k, args.max_new_tokens)
                    rec(f"early_p{int(args.pool * 100)}_L{L}", r, "later",
                        txt, ng, t, gold)
                del state
                torch.cuda.empty_cache()
        # ViT-before blank pool: mask from pixels, ViT on kept patches only.
        # InternVL: previt.blank_mask + previt_embeds_and_scores (tiles);
        # Qwen2.5-VL (--qwen-previt): qwen_blank_keep + qwen_vit_pruned
        # (kept merged tokens only); the rest of the block is shared.
        qpv = qgrid is not None and args.previt_rule.startswith("grads:")
        if qpv or (args.previt_rule and (is_lnx or n_vis == pv.shape[0] * 256)):
            import previt as pvt
            if qpv:
                eps = float(args.previt_rule.split(":")[1])
                # mask on the GPU from the processor's pixel_values (moved once,
                # reused by the pruned tower); qwen_blank_keep_pv
                def mask_gpu():
                    pv_g = pv.to(vdev)
                    return pv_g, pvt.qwen_blank_keep_pv(pv_g, qgrid[0], processor, img.size, eps, vdev)
                (pv_g, keep), t_mask = timed(mask_gpu)
                if int(keep.sum()) == 0:
                    keep = torch.ones_like(keep)
                pool_p = torch.nonzero(keep).squeeze(1).to(vis.device)

                def vit_pre():
                    z = torch.zeros_like(vis)
                    z[pool_p] = pvt.qwen_vit_pruned(vt, pv_g, qgrid, keep).to(vis.dtype)
                    return z
                vis_p, t_pv = timed(vit_pre)
                for L in (e_Ls if args.qwen_post else []):
                    # ViT-after: full tower (t_enc), the same mask on its output
                    for r in e_rs:
                        k = min(max(1, int(round(n_vis * r))), pool_p.numel())
                        cur["pool_frac"] = round(pool_p.numel() / n_vis, 4)
                        peak_reset()
                        txt, ng, t, state = early_first(
                            model, tok, llm, lpath, layers, n_layers, lk, grab,
                            scorers, prefix, vis, pool_p, suf0, n_vis, L, k,
                            args.max_new_tokens)
                        t["mask"], t["vit"] = t_mask, t_enc
                        rec(f"qpost_bg_L{L}", r, "first", txt, ng, t, gold0)
                        rows[-1]["peak_mb"] = peak_mb()
                        pc_bg, t_bg = early_complete(model, llm, lpath, layers,
                                                     n_layers, lk, state, L)
                        rows.append({**cur, "variant": f"qpost_bg_L{L}", "ratio": r, "stage": "bg",
                                     "ms": t_bg, "anls": float("nan"), "tokens": 0})
                        for suf, gold in qs:
                            txt2, ng2, t2 = fe.answer_turn(
                                model, tok, grab, scorers, pc_bg, state["clen"],
                                state["orig_len"], n_pre, suf, k, args.max_new_tokens)
                            t2.pop("active_kv_bytes", None)
                            rec(f"qpost_bg_L{L}", r, "later", txt2, ng2, t2, gold)
                        del pc_bg, state
                        torch.cuda.empty_cache()
            elif is_lnx:
                # LLaVA-NeXT (lnx.py): pixel rule on 14x14 tokens (base image and newline tokens kept);
                # only the kept patches present after unpad enter CLIP
                def mask_lnx():
                    lay_ = lnx.layout(model, pieces0["enc"])
                    kp_ = lnx.keep_patches(model, processor, pieces0["enc"], img.size, args.previt_rule,
                                           vis.device)
                    return lnx.llm_keep(lay_, kp_), lnx.encoded_patches(lay_, kp_, kp_.numel() // lnx.TOKS)
                (keep, ep_), t_mask = timed(mask_lnx)
                pool_p = torch.nonzero(keep).squeeze(1)

                def vit_lnx():
                    z = torch.zeros_like(vis)
                    # packed varlen CLIP (compute follows the kept count); the accuracy harness uses
                    # the bitwise padded path (lnx.vis_pruned), the two differ by fp16 rounding
                    z[pool_p] = lnx.vis_pruned_varlen(model, pieces0["enc"], ep_)[pool_p].to(vis.dtype)
                    return z
                vis_p, t_pv = timed(vit_lnx)
                if not COMPLETE_CHECK.get("lnx_self"):
                    ok_, d_ = lnx.selfcheck(model, pieces0["enc"], vis)
                    print(f"  previt self-check (LLaVA-NeXT, all patches kept = model's CLIP, bitwise): "
                          f"{'pass' if ok_ else 'FAIL'} (max diff {d_:.3g})", flush=True)
                    if not ok_:
                        raise SystemExit("previt self-check failed")
                    COMPLETE_CHECK["lnx_self"] = True
            else:
                pvt.ORIG_SIZE = img.size
                keep, t_mask = timed(lambda: pvt.blank_mask(pv, processor, vis.device, args.previt_rule))
                if int(keep.sum()) == 0:
                    keep = torch.ones_like(keep)                 # a rule removed every token: keep all
                (vis_p, _sc), t_pv = timed(lambda: pvt.previt_embeds_and_scores(model, pv, keep, -2))
                vis_p = vis_p.to(vis.dtype)
                pool_p = torch.nonzero(keep.to(vis.device)).squeeze(1)
                if args.previt_cap > 0:
                    kc = max(1, int(round(args.previt_cap * n_vis)))

                    def capped(pp=pool_p, sc=_sc.to(vis.device).float()):
                        if pp.numel() <= kc:
                            return pp
                        return pp[torch.topk(sc[pp], kc).indices].sort().values
                    pool_p, t_cap = timed(capped)
                    t_pv += t_cap
            cur["pool_frac"] = round(pool_p.numel() / n_vis, 4)
            def k0_block():
                # compute-all-first on the ViT-before pool (--order decides when it runs)
                if args.previt_k0:
                    kk0 = max(1, int(round(n_vis * e_rs[0])))
                    peak_reset()
                    txt, ng, t = first_onepass(model, tok, grab, scorers, prefix, vis_p,
                                               pool_p, suf0, n_vis, kk0, args.max_new_tokens,
                                               select=True)
                    t["mask"], t["vit"] = t_mask, t_pv
                    rec("pv_k0", e_rs[0], "first", txt, ng, t, gold0)
                    rows[-1]["peak_mb"] = peak_mb()
                    pc, orig_len, keep_pos, *_ = build_pool_cache(
                        model, llm, lpath, layers, n_layers, 0, prefix, vis_p, pool_p, lk)
                    clen = int(keep_pos.numel())
                    for qi_, (suf, gold) in enumerate(qs):
                        peak_reset()
                        txt, ng, t = fe.answer_turn(model, tok, grab, scorers, pc, clen,
                                                    orig_len, n_pre, suf, kk0,
                                                    args.max_new_tokens)
                        t.pop("active_kv_bytes", None)
                        rec("pv_k0", e_rs[0], "later", txt, ng, t, gold)
                        rows[-1]["turn"] = qi_
                        rows[-1]["peak_mb"] = peak_mb()
                    del pc
                    torch.cuda.empty_cache()
            if ORDER.index("k0") < ORDER.index("bg"):
                k0_block()
            if args.previt_pool_only:
                # ablation: blank removal only, no first-turn or later-turn selection
                kp = int(pool_p.numel())
                txt, ng, t = first_onepass(model, tok, grab, scorers, prefix, vis_p,
                                           pool_p, suf0, n_vis, kp,
                                           args.max_new_tokens, select=False)
                t["mask"], t["vit"] = t_mask, t_pv
                rec("pv_pool", 1.0, "first", txt, ng, t, gold0)
                pc, orig_len, keep_pos, *_ = build_pool_cache(
                    model, llm, lpath, layers, n_layers, 0, prefix, vis_p, pool_p, lk)
                clen = int(keep_pos.numel())
                for qi_, (suf, gold) in enumerate(qs):
                    txt, ng, t = fe.answer_turn(model, tok, grab, scorers, pc, clen,
                                                orig_len, n_pre, suf, kp,
                                                args.max_new_tokens)
                    t.pop("active_kv_bytes", None)
                    rec("pv_pool", 1.0, "later", txt, ng, t, gold)
                    rows[-1]["turn"] = qi_
                del pc
                torch.cuda.empty_cache()
            for L in e_Ls:
                for r in e_rs:
                    k = min(max(1, int(round(n_vis * r))), pool_p.numel())
                    peak_reset()
                    txt, ng, t, state = early_first(
                        model, tok, llm, lpath, layers, n_layers, lk, grab,
                        scorers, prefix, vis_p, pool_p, suf0, n_vis, L, k,
                        args.max_new_tokens, keep_b=args.dialog)
                    t["mask"], t["vit"] = t_mask, t_pv
                    PEAK_FIRST["mb"] = peak_mb()
                    name_pv = f"pv_bg_L{L}"
                    rec(name_pv, r, "first", txt, ng, t, gold0)
                    rows[-1]["peak_mb"] = PEAK_FIRST.get("mb", float("nan"))
                    rows[-1]["turn"] = 0
                    if args.dialog and not args.no_ours_schedules:
                        # Frozen reuse: later questions over the first turn's reduced cache
                        for qi_, (suf, gold) in enumerate(qs):
                            if qi_ == 0:
                                continue
                            txt2, ng2, t2 = frozen_later(model, tok, llm, lpath, layers, n_layers,
                                                         lk, state, suf, L, args.max_new_tokens)
                            rec(f"frozen_L{L}", r, "later", txt2, ng2, t2, gold)
                            rows[-1]["turn"] = qi_
                        state.pop("cB_img", None)
                        if args.dialog_extra:
                            # per-turn upper recompute: no completion; every later question reuses
                            # the first turn's layer 0..L-1 cache (whole pool) and layer-L input,
                            # reads layers 0..L-1, keeps its own top k and recomputes layers L..end
                            # for those image tokens + the question only (early_later crops back,
                            # so nothing of this turn's upper layers reaches the next turn)
                            for qi_, (suf, gold) in enumerate(qs):
                                if qi_ == 0:
                                    continue
                                txt2, ng2, t2 = early_later(
                                    model, tok, llm, lpath, layers, n_layers, lk, grab,
                                    scorers, state, n_pre, suf, L, k, args.max_new_tokens)
                                rec(f"pv_perturn_upper_L{L}", r, "later", txt2, ng2, t2, gold)
                                rows[-1]["turn"] = qi_
                    peak_reset()
                    pc_bg, t_bg = early_complete(model, llm, lpath, layers,
                                                 n_layers, lk, state, L)
                    rows.append({**cur, "variant": name_pv, "ratio": r,
                                 "stage": "bg", "ms": t_bg, "anls": float("nan"), "tokens": 0,
                                 "peak_mb": peak_mb()})
                    if args.check_complete and not COMPLETE_CHECK["done"]:
                        # the completed cache must equal the full-depth pool cache
                        ref, ref_ol, ref_kp, *_ = build_pool_cache(
                            model, llm, lpath, layers, n_layers, 0, prefix, vis_p, pool_p, lk)
                        worst, shapes_ok = 0.0, True
                        for li in range(n_layers):
                            (ka, va), (kb, vb) = _kv(pc_bg, li), _kv(ref, li)
                            if ka.shape != kb.shape:
                                shapes_ok = False
                                print(f"  completion check: layer {li} shape {tuple(ka.shape)} vs "
                                      f"{tuple(kb.shape)}", flush=True)
                                break
                            for x, y in ((ka, kb), (va, vb)):
                                rel = ((x.float() - y.float()).abs().max() /
                                       y.float().abs().max().clamp(min=1e-6)).item()
                                worst = max(worst, rel)
                        if args.check_detail and shapes_ok:
                            npre = state["n_pre"]
                            selm = torch.zeros(state["clen"] - npre, dtype=torch.bool, device=vis.device)
                            selm[state["sel"]] = True
                            impl = getattr(model.config, "_attn_implementation", None) or getattr(
                                getattr(model.config, "text_config", model.config), "_attn_implementation", "?")
                            print(f"  detail: image {cur.get('doc')}, rows {state['clen']} = prefix {npre} + "
                                  f"pool {state['clen'] - npre} (first turn kept {int(selm.sum())}), "
                                  f"attention backend {impl}", flush=True)
                            first_bad = None
                            layer_rows = []
                            for li in range(n_layers):
                                (ka, va), (kb, vb) = _kv(pc_bg, li), _kv(ref, li)
                                out = []
                                lr_ = {"doc": cur.get("doc"), "layer": li, "L": args.early_layers_first,
                                       "n_pre": npre, "rows": state["clen"]}
                                for nm, x, y in (("K", ka, kb), ("V", va, vb)):
                                    x, y = x.float(), y.float()
                                    d = (x - y).abs()
                                    mx = y.abs().max().clamp(min=1e-6)
                                    l2 = ((x - y).norm() / y.norm().clamp(min=1e-6)).item()
                                    frac = (d > 0.01 * mx).float().mean().item()
                                    rowd = d.amax(dim=(0, 1, 3))                      # per cache row
                                    bad = rowd > 0.01 * mx
                                    nb_pre = int(bad[:npre].sum())
                                    nb_kept = int((bad[npre:] & selm).sum())
                                    nb_rest = int((bad[npre:] & ~selm).sum())
                                    out.append(f"{nm} max {d.max().item():.3g} (ref max {mx.item():.3g}) "
                                               f"L2 {l2:.2e} >1% {frac:.2%} rows pre/kept/rest "
                                               f"{nb_pre}/{nb_kept}/{nb_rest}")
                                    if first_bad is None and l2 > 1e-3:
                                        first_bad = li
                                    lr_.update({f"{nm}_rel_l2": l2, f"{nm}_max_over_refmax": (d.max() / mx).item(),
                                                f"{nm}_frac_over_1pct": frac,
                                                f"{nm}_rows_pre_kept_rest": f"{nb_pre}/{nb_kept}/{nb_rest}"})
                                layer_rows.append(lr_)
                                if args.check_all_layers or li < 2 or li in (args.early_layers_first - 1, args.early_layers_first,
                                                    n_layers - 1) or (first_bad is not None and li <= first_bad + 1):
                                    print(f"    layer {li:2d}: " + " | ".join(out), flush=True)
                            if args.check_all_layers:
                                pd.DataFrame(layer_rows).to_csv(args.out[:-4] + "_layers.csv", index=False)
                            print(f"  detail: first layer with relative L2 > 1e-3: {first_bad} "
                                  f"(L = {args.early_layers_first})", flush=True)

                            # two-step diagnosis, same layer function, positions, causal mask, backend
                            def stat(ca, cb, lo, hi):
                                la, lb_ = _cache_layers(ca), _cache_layers(cb)
                                worst_l2, worst_max, first = 0.0, 0.0, None
                                for li in range(lo, hi):
                                    for x, y in zip(la[li], lb_[li]):
                                        x, y = x.float(), y.float()
                                        n_ = min(x.shape[2], y.shape[2])
                                        x, y = x[:, :, :n_], y[:, :, :n_]
                                        l2 = ((x - y).norm() / y.norm().clamp(min=1e-6)).item()
                                        mx = ((x - y).abs().max() / y.abs().max().clamp(min=1e-6)).item()
                                        worst_l2, worst_max = max(worst_l2, l2), max(worst_max, mx)
                                        if first is None and l2 > 0:
                                            first = li
                                return worst_l2, worst_max, first
                            Lc = args.early_layers_first
                            emb0, pos0, _r0, _ol0 = seq_of(prefix, vis_p, pool_p, suf0[:0], n_vis, vis.device)
                            _, cA2, hL2 = run_part(model, llm, lpath, layers, 0, Lc, emb0, pos0, DynamicCache(), lk)
                            a1 = stat(state["cA"], cA2, 0, Lc)
                            a2 = stat(cA2, ref, 0, Lc)
                            print(f"  (a) layers 0..{Lc - 1}: first-turn prefill (image + question) vs image-only "
                                  f"prefill: worst relative L2 {a1[0]:.2e}, worst max/refmax {a1[1]:.2e}, "
                                  f"first differing layer {a1[2]}", flush=True)
                            print(f"      image-only prefill (layer function) vs reference pool cache: worst "
                                  f"relative L2 {a2[0]:.2e}, worst max/refmax {a2[1]:.2e}, first differing layer "
                                  f"{a2[2]}", flush=True)
                            st2 = {"cA": cA2, "hL": hL2, "pos": pos0, "clen": state["clen"],
                                   "orig_len": state["orig_len"]}
                            pc2, _ = early_complete(model, llm, lpath, layers, n_layers, lk, st2, Lc)
                            _, cF, _ = run_part(model, llm, lpath, layers, 0, n_layers, emb0, pos0, DynamicCache(), lk)
                            b1 = stat(pc2, cF, 0, n_layers)
                            b2 = stat(pc2, ref, 0, n_layers)
                            print(f"  (b) completion function from the SAME layer-{Lc} input vs one pass over all "
                                  f"layers: worst relative L2 {b1[0]:.2e}, worst max/refmax {b1[1]:.2e}, first "
                                  f"differing layer {b1[2]}", flush=True)
                            print(f"      same completion vs reference pool cache: worst relative L2 {b2[0]:.2e}, "
                                  f"worst max/refmax {b2[1]:.2e}, first differing layer {b2[2]}", flush=True)
                            del cA2, hL2, pc2, cF
                        same = 0
                        for suf, gold in qs:
                            a1, _, _ = fe.answer_turn(model, tok, grab, scorers, pc_bg, state["clen"],
                                                      state["orig_len"], n_pre, suf, k, args.max_new_tokens)
                            a2, _, _ = fe.answer_turn(model, tok, grab, scorers, ref, int(ref_kp.numel()),
                                                      ref_ol, n_pre, suf, k, args.max_new_tokens)
                            same += int(a1 == a2)
                        print(f"  completion check: shapes {'match' if shapes_ok else 'DIFFER'}, "
                              f"positions {'match' if int(ref_kp.numel()) == state['clen'] else 'DIFFER'}, "
                              f"worst relative K/V difference {worst:.2e}, later answers equal "
                              f"{same}/{len(qs)}", flush=True)
                        COMPLETE_CHECK["done"] = True
                        del ref
                    for qi_, (suf, gold) in enumerate(qs):
                        peak_reset()
                        txt2, ng2, t2 = fe.answer_turn(
                            model, tok, grab, scorers, pc_bg, state["clen"],
                            state["orig_len"], n_pre, suf, k, args.max_new_tokens)
                        t2.pop("active_kv_bytes", None)
                        rec(name_pv, r, "later", txt2, ng2, t2, gold)
                        rows[-1]["peak_mb"] = peak_mb()
                        rows[-1]["turn"] = qi_
                    del pc_bg, state
                    if args.dialog_extra and len(qs) > 1:
                        # Ours with the completion NOT hidden (on-demand): the same first turn,
                        # then the completion runs only when the second question arrives, right
                        # before it is answered; its time is part of that turn (t_complete)
                        peak_reset()
                        txt, ng, t, st_od = early_first(
                            model, tok, llm, lpath, layers, n_layers, lk, grab,
                            scorers, prefix, vis_p, pool_p, suf0, n_vis, L, k,
                            args.max_new_tokens)
                        t["mask"], t["vit"] = t_mask, t_pv
                        rec(f"pv_bg_ondemand_L{L}", r, "first", txt, ng, t, gold0)
                        rows[-1]["turn"] = 0
                        pc_od = None
                        for qi_, (suf, gold) in enumerate(qs):
                            if qi_ == 0:
                                continue
                            t_c = 0.0
                            if pc_od is None:
                                torch.cuda.synchronize()
                                pc_od, t_c = early_complete(model, llm, lpath, layers,
                                                            n_layers, lk, st_od, L)
                            txt2, ng2, t2 = fe.answer_turn(
                                model, tok, grab, scorers, pc_od, st_od["clen"],
                                st_od["orig_len"], n_pre, suf, k, args.max_new_tokens)
                            t2.pop("active_kv_bytes", None)
                            t2["complete"] = t_c
                            rec(f"pv_bg_ondemand_L{L}", r, "later", txt2, ng2, t2, gold)
                            rows[-1]["turn"] = qi_
                        del pc_od, st_od
                    if args.dialog and not args.no_ours_schedules:
                        # Re-prefill per question: our first-turn path from scratch for
                        # every later question (encoder output reused; its time in enc_ms)
                        for qi_, (suf, gold) in enumerate(qs):
                            if qi_ == 0:
                                continue
                            txt2, ng2, t2, st2 = early_first(
                                model, tok, llm, lpath, layers, n_layers, lk, grab,
                                scorers, prefix, vis_p, pool_p, suf, n_vis, L, k,
                                args.max_new_tokens)
                            del st2
                            rec(f"reprefill_L{L}", r, "later", txt2, ng2, t2, gold)
                            rows[-1]["turn"] = qi_
                            rows[-1]["enc_ms"] = t_mask + t_pv
                    torch.cuda.empty_cache()
            if ORDER.index("k0") > ORDER.index("bg"):
                k0_block()
            cur.pop("pool_frac", None)
            del vis_p
        if ORDER[-1] == "dense":
            dense_block()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    report(df)


def report(df):
    # drop the first image's rows as warm-up is not tracked per image here;
    # medians are robust enough over 40 images
    print("\n" + "=" * 78)
    print("first turn with ONE prefill; later turns on the cached path (ms)")
    print("=" * 78)
    f = df[df.stage == "first"].groupby(["variant", "ratio"]).agg(
        first_ms=("ms", "median"), first_anls=("anls", "mean"),
        first_tok=("tokens", "median"))
    l = df[df.stage == "later"].groupby(["variant", "ratio"]).agg(
        later_ms=("ms", "median"), later_anls=("anls", "mean"),
        later_tok=("tokens", "median"))
    t = f.join(l, how="left")
    b = df[df.stage == "bg"].groupby(["variant", "ratio"]).ms.median()
    if len(b):
        t["bg_ms"] = b
    t["T4_ms"] = t.first_ms + 3 * t.later_ms
    t["T8_ms"] = t.first_ms + 7 * t.later_ms
    print(t.round(2).to_string())
    stages = [c for c in df.columns if c.startswith("t_")]
    print("\nfirst-turn pieces (ms, medians):")
    print(df[df.stage == "first"].groupby(["variant", "ratio"])[stages]
          .median().round(2).dropna(axis=1, how="all").to_string())
    print("\nlater-turn pieces (ms, medians):")
    print(df[df.stage == "later"].groupby(["variant", "ratio"])[stages]
          .median().round(2).dropna(axis=1, how="all").to_string())
    print("""
  ours_k0 and svila later turns run on their cached pools (svila keeps its
  renumbered pool). ours_ctx later turns are not run. early_* later turns
  re-run layers L..end for the new selection each question.""")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
