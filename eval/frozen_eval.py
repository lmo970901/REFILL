#!/usr/bin/env python3
"""
The frozen configuration, on the path it would be deployed with.

fastv_inllm.py measured accuracy through an eager mask gate; pool_timing.py
measured time on the real path but forced a fixed number of decode steps
and never scored an answer. This runs the frozen configuration end to end
on the real path and does both:

  per image (question-agnostic)
    ViT once, with the penultimate block's CLS attention read in the same
    pass; the top 50% of visual tokens by it form the pool; the decoder is
    sliced so layers 0..K-1 run over every token and K..27 over the pool
    only; the pool's entries are gathered into one dense cache.
      K = 0  : the pool alone enters the LLM
      K = 28 : every token runs every layer, then only the pool is kept --
               the pool's K/V were formed with the whole image in view
  per question
    the question is prefilled against the whole pool; each layer's input for
    the final prompt row is kept; that row's attention over the pool is
    computed per layer from the cached keys, normalised, averaged, and one
    top-k set chosen; prefix + that set + the question's own entries are
    gathered into a compact cache; the answer is decoded from it until EOS.

Positions are original throughout. Selection has no diversity term.

Each row records the answer, its score and the time of every component, so
the same file gives the accuracy to compare against the eager results (pair
it with pool_gap.py) and the latency of the configuration that produced it.

Run alone on its GPU if the timings are to be used.

Usage:
    python frozen_eval.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_holdout.parquet --limit-images 150 \\
        --ratios 0.25,0.1,0.0275 --pool-layers 0,28 --out real_doc.csv
"""

import argparse

import pandas as pd
import torch
from prune_accuracy import eta
from prune_accuracy import norm_pe

from prune_accuracy import (ClsScorer, FastVScorer, LLM_PATHS, anls,
                            apply_rope, exact_match, find_attn, find_first,
                            find_layers, image_token_id, load_groups,
                            project_tokens, prompt_pieces, repeat_kv, to_pil,
                            topk_set)
from pool_timing import LastRowGrab, build_pool_cache, lastrow_scores
from fastv_inllm import QA_METHODS, pc_context
from selection_timing import _cache_layers, logits_kwarg, timed


# Every prefill below asks the LM head for the LAST position only. Without
# this, a prefill of a few thousand tokens also computes a few thousand
# 151k-way logit rows -- time and a large transient allocation that the
# pooled path (build_pool_cache) never pays, which tilted first-turn time
# and image-stage peak memory against the dense and SparseVILA paths.
LAST_ONLY = {}


def cache_bytes(cache):
    """Bytes held by a KV cache's keys and values, all layers."""
    return int(sum(k.numel() * k.element_size() + v.numel() * v.element_size()
                   for k, v in _cache_layers(cache)))


class Peak:
    """Peak CUDA allocation during a stage, above what was allocated when the
    stage began -- transient activations and buffers included."""

    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.base = torch.cuda.memory_allocated()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.bytes = int(torch.cuda.max_memory_allocated() - self.base)
        return False


@torch.inference_mode()
def greedy_decode(model, tok, first_logits, cache, ctx_len, last_pos,
                  max_new_tokens):
    """Decode to EOS from given logits on a given cache (tokens appended)."""
    dev = first_logits.device
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    mask = torch.ones(1, ctx_len, dtype=torch.long, device=dev)
    nxt = int(first_logits.argmax())
    ids = []
    for _ in range(max_new_tokens):
        if nxt in eos:
            break
        ids.append(nxt)
        last_pos += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                  attention_mask=mask,
                  position_ids=torch.tensor([[last_pos]], device=dev),
                  past_key_values=cache, use_cache=True)
        nxt = int(o.logits[0, -1].argmax())
    return ids


class AllRowsGrab:
    """Keeps every question row's attention input per layer during the
    question prefill (SparseVILA scores with all of them)."""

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
                    self.rows[i] = (h.detach(), pe)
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
def allrows_colsum(grab, scorers, cache, n_pre, clen):
    """Per layer: every question row's causal attention over the cached
    keys, mass on the pool's visual keys summed over rows and heads."""
    out = {}
    layers_kv = _cache_layers(cache)
    for li, (h, pe) in grab.rows.items():
        fv = scorers[li]
        nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
        nq = h.shape[1]
        q = fv.q(h) if fv.mode == "split" else fv.qkv(h)[..., :nh * hd]
        q = q.reshape(1, nq, nh, hd).transpose(1, 2)
        if fv.q_norm is not None:
            q = fv.q_norm(q)
        if pe is not None:
            q, _ = apply_rope(q, q, pe[0], pe[1])
        k = repeat_kv(layers_kv[li][0], nh // nkv).float()
        T = k.shape[2]
        logit = (q.float() @ k.transpose(-1, -2)) / hd ** 0.5
        rows = torch.arange(T - nq, T, device=h.device)[:, None]
        cols = torch.arange(T, device=h.device)[None, :]
        logit = logit.masked_fill(cols > rows, float("-inf"))
        att = torch.softmax(logit, dim=-1)
        out[li] = att[0, :, :, n_pre:clen].sum(dim=(0, 1))
    return out


KRULE = None        # krule rule for later-turn masking (None: top k)
KRULE_POOL = None   # image-token index of each pool row, for tile rules
KSTATE = {"last_k": None}


@torch.inference_mode()
def answer_turn(model, tok, grab, scorers, pool_cache, clen, orig_len, n_pre,
                suffix, k, max_new_tokens):
    """One question on the frozen path. Returns (text, n_generated, times)."""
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
            past_key_values=pool_cache, use_cache=True, **LAST_ONLY))
    finally:
        grab.remove()

    sc, t["signal"] = timed(lambda: lastrow_scores(grab, scorers, pool_cache,
                                                   n_pre, clen))
    kk = min(k, clen - n_pre)

    def select():
        agg = torch.stack([v / v.sum().clamp(min=1e-12)
                           for _, v in sorted(sc.items())]).mean(0)
        if KRULE is None:
            return torch.topk(agg, kk).indices.sort().values
        pidx = KRULE_POOL if KRULE_POOL is not None else \
            torch.arange(agg.numel(), device=agg.device)
        return KRULE(agg, pidx).sort().values      # krule.py
    sel, t["select"] = timed(select)
    KSTATE["last_k"] = int(sel.numel())
    KSTATE["sel"] = sel.detach().cpu()          # pool-row indices (vark --dump-sel)
    KSTATE["n_pool"] = int(clen - n_pre)
    n_rows = clen - n_pre                       # pool rows in storage order
    for size in (16, 64):                       # KV pages the selection touches
        KSTATE[f"pages{size}"] = torch.unique(sel // size).numel() / \
            max(1, -(-n_rows // size))

    keep = torch.cat([torch.arange(n_pre, device=dev), n_pre + sel,
                      torch.arange(clen, clen + n_suf, device=dev)])

    def gather():
        comp = DynamicCache()
        for li, (kc, vc) in enumerate(_cache_layers(pool_cache)):
            comp.update(kc.index_select(2, keep), vc.index_select(2, keep),
                        li)
        return comp
    comp, t["gather"] = timed(gather)
    t["active_kv_bytes"] = cache_bytes(comp)
    pool_cache.crop(clen)                 # the next question starts clean

    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()

    def decode():
        ctx = int(keep.numel())
        mask = torch.ones(1, ctx, dtype=torch.long, device=dev)
        last = orig_len + n_suf - 1
        nxt = int(out.logits[0, -1].argmax())
        ids = []
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                      attention_mask=mask,
                      position_ids=torch.tensor([[last]], device=dev),
                      past_key_values=comp, use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
        return ids
    ids, t["decode"] = timed(decode)
    del comp
    text = tok.decode(ids, skip_special_tokens=True).strip()
    return text, len(ids), t


@torch.inference_mode()
@torch.inference_mode()
def plain_turn(model, tok, pool_cache, clen, orig_len, suffix,
               max_new_tokens):
    """One question over a question-agnostic cache, no per-question
    selection: the question is prefilled over the whole cache (original
    positions continue after the image), and the answer decodes over that
    same cache. The cache is cropped back afterwards so the next question
    starts clean. Timing keys match answer_turn (signal, select and gather
    are simply absent)."""
    dev = suffix.device
    n_suf = suffix.shape[0]
    t = {}
    out, t["q_prefill"] = timed(lambda: model(
        inputs_embeds=suffix[None],
        attention_mask=torch.ones(1, clen + n_suf, dtype=torch.long,
                                  device=dev),
        position_ids=torch.arange(orig_len, orig_len + n_suf,
                                  device=dev)[None],
        past_key_values=pool_cache, use_cache=True, **LAST_ONLY))
    t["active_kv_bytes"] = cache_bytes(pool_cache)
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()

    def decode():
        mask = torch.ones(1, clen + n_suf, dtype=torch.long, device=dev)
        last = orig_len + n_suf - 1
        nxt = int(out.logits[0, -1].argmax())
        ids = []
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                      attention_mask=mask,
                      position_ids=torch.tensor([[last]], device=dev),
                      past_key_values=pool_cache, use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
        return ids
    ids, t["decode"] = timed(decode)
    pool_cache.crop(clen)
    text = tok.decode(ids, skip_special_tokens=True).strip()
    return text, len(ids), t


@torch.inference_mode()
def dense_prefix_cache(model, prefix, vis):
    """The question-agnostic part of an unpruned prompt, prefilled once."""
    dev = vis.device
    pre = torch.cat([prefix, vis], 0)[None]
    Lp = pre.shape[1]
    out = model(inputs_embeds=pre,
                attention_mask=torch.ones(1, Lp, dtype=torch.long,
                                          device=dev),
                position_ids=torch.arange(Lp, device=dev)[None],
                use_cache=True, **LAST_ONLY)
    return out.past_key_values, Lp


@torch.inference_mode()
def dense_cached_turn(model, tok, cache, Lp, suffix, max_new_tokens):
    """No pruning, image prefix cached: only the question is prefilled, the
    answer decodes over every visual entry; the cache is cropped back."""
    dev = suffix.device
    n_suf = suffix.shape[0]
    t = {}
    out, t["q_prefill"] = timed(lambda: model(
        inputs_embeds=suffix[None],
        attention_mask=torch.ones(1, Lp + n_suf, dtype=torch.long,
                                  device=dev),
        position_ids=torch.arange(Lp, Lp + n_suf, device=dev)[None],
        past_key_values=cache, use_cache=True, **LAST_ONLY))
    t["active_kv_bytes"] = cache_bytes(cache)
    ids, t["decode"] = timed(lambda: greedy_decode(
        model, tok, out.logits[0, -1], cache, Lp + n_suf, Lp + n_suf - 1,
        max_new_tokens))
    cache.crop(Lp)
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


# ------------------------------------------------ SparseVILA re-implementation
@torch.inference_mode()
def svila_pool_cache(model, prefix, vis, pool_idx, origpos=False):
    """Pool removed before the LLM, kept tokens renumbered contiguously.
    origpos=True (2026-11-18): the kept tokens keep their original positions (no renumbering, no compact
    M-RoPE grid on Qwen); svila_turn then needs q_pos0 = n_pre + n_vis."""
    dev = vis.device
    ps = pool_idx.sort().values
    emb_ = torch.cat([prefix, vis.index_select(0, ps)], 0)[None]
    Lq = emb_.shape[1]
    if origpos:
        pos_ = torch.cat([torch.arange(prefix.shape[0], device=dev), prefix.shape[0] + ps])[None]
    else:
        pos_ = torch.arange(Lq, device=dev)[None]
    ad = None if origpos else getattr(model, "_mrope_adapter", None)
    if ad is not None:                       # Qwen: SparseVILA's M-RoPE grid
        ad.svila_spec = (prefix.shape[0], ps, vis.shape[0])
        ad.compact_on(*ad.svila_spec)
    try:
        out = model(inputs_embeds=emb_,
                    attention_mask=torch.ones(1, Lq, dtype=torch.long,
                                              device=dev),
                    position_ids=pos_,
                    use_cache=True, **LAST_ONLY)
    finally:
        if ad is not None:
            ad.compact_off()
    return out.past_key_values, Lq


@torch.inference_mode()
def svila_turn(model, tok, grab_all, scorers, cache, Lq, n_pre, suffix, k,
               max_new_tokens, q_pos0=None):
    """Question over the pool, every question row's attention summed per
    layer, a top-k per layer, a per-layer gather, decode to EOS.
    q_pos0 (2026-11-18, original-position variant): position of the first question token (n_pre + n_vis);
    None = right after the renumbered pool (Lq), with the compact grid on Qwen."""
    ad = getattr(model, "_mrope_adapter", None)
    if q_pos0 is not None:
        return _svila_turn(model, tok, grab_all, scorers, cache, Lq, n_pre,
                           suffix, k, max_new_tokens, q_pos0)
    if ad is not None and ad.svila_spec is not None:
        ad.compact_on(*ad.svila_spec)        # Qwen: the compact grid again
        try:
            return _svila_turn(model, tok, grab_all, scorers, cache, Lq,
                               n_pre, suffix, k, max_new_tokens)
        finally:
            ad.compact_off()
    return _svila_turn(model, tok, grab_all, scorers, cache, Lq, n_pre,
                       suffix, k, max_new_tokens)


@torch.inference_mode()
def _svila_turn(model, tok, grab_all, scorers, cache, Lq, n_pre, suffix, k,
                max_new_tokens, q_pos0=None):
    from transformers import DynamicCache
    dev = suffix.device
    n_suf = suffix.shape[0]
    p0 = Lq if q_pos0 is None else q_pos0
    t = {}
    grab_all.install()
    try:
        out, t["q_prefill"] = timed(lambda: model(
            inputs_embeds=suffix[None],
            attention_mask=torch.ones(1, Lq + n_suf, dtype=torch.long,
                                      device=dev),
            position_ids=torch.arange(p0, p0 + n_suf, device=dev)[None],
            past_key_values=cache, use_cache=True, **LAST_ONLY))
    finally:
        grab_all.remove()
    sc, t["signal"] = timed(lambda: allrows_colsum(grab_all, scorers, cache,
                                                   n_pre, Lq))
    kk = min(k, Lq - n_pre)
    sel, t["select"] = timed(lambda: {
        li: torch.topk(v, kk).indices.sort().values for li, v in sc.items()})
    pre = torch.arange(n_pre, device=dev)
    qpos = torch.arange(Lq, Lq + n_suf, device=dev)

    def gather():
        comp = DynamicCache()
        for li, (kc, vc) in enumerate(_cache_layers(cache)):
            keep = torch.cat([pre, n_pre + sel[li], qpos])
            comp.update(kc.index_select(2, keep), vc.index_select(2, keep),
                        li)
        return comp
    comp, t["gather"] = timed(gather)
    t["active_kv_bytes"] = cache_bytes(comp)
    cache.crop(Lq)
    ids, t["decode"] = timed(lambda: greedy_decode(
        model, tok, out.logits[0, -1], comp, n_pre + kk + n_suf,
        p0 + n_suf - 1, max_new_tokens))
    del comp
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


@torch.inference_mode()
def dense_turn(model, tok, prefix, vis, suffix, max_new_tokens):
    """No pruning, same path and stopping rule: the whole prompt prefilled
    with every visual token, then decoded to EOS. The reference both the
    accuracy and the latency of the frozen configuration are read against.
    """
    dev = vis.device
    emb_all = torch.cat([prefix, vis, suffix], 0)[None]
    L = emb_all.shape[1]
    t = {}
    out, t["prefill"] = timed(lambda: model(
        inputs_embeds=emb_all,
        attention_mask=torch.ones(1, L, dtype=torch.long, device=dev),
        position_ids=torch.arange(L, device=dev)[None], use_cache=True,
        **LAST_ONLY))
    cache = out.past_key_values
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()

    def decode():
        mask = torch.ones(1, L, dtype=torch.long, device=dev)
        last = L - 1
        nxt = int(out.logits[0, -1].argmax())
        ids = []
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                      attention_mask=mask,
                      position_ids=torch.tensor([[last]], device=dev),
                      past_key_values=cache, use_cache=True)
            nxt = int(o.logits[0, -1].argmax())
        return ids
    ids, t["decode"] = timed(decode)
    del cache
    return tok.decode(ids, skip_special_tokens=True).strip(), len(ids), t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--pool", type=float, default=0.5)
    ap.add_argument("--pool-layers", default="0,28")
    ap.add_argument("--ratios", default="0.25,0.1,0.0275")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit-images", type=int, default=150)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--no-dense", action="store_true",
                    help="skip the no-pruning references on the same path")
    ap.add_argument("--qa", default="",
                    help="question-agnostic pre-LLM baselines on the "
                         "deployed path: fastervlm, divprune, vispruner, "
                         "visionzip. Each keeps its tokens once per image and "
                         "answers every question over them, no per-question "
                         "selection")
    ap.add_argument("--qa-ratios", default="",
                    help="kept shares for --qa (default: --ratios); add 0.5 "
                         "for the FasterVLM-50%% row")
    ap.add_argument("--ctx", default="",
                    help="context-token counts for the K=0 pool, e.g. 256: "
                         "the non-pool tokens are merged into m tokens that "
                         "join the pool (same computation as fastv_inllm's "
                         "pc_ctx). Comma-separate for several")
    ap.add_argument("--no-svila", action="store_true",
                    help="skip the SparseVILA re-implementation")
    ap.add_argument("--out", default="frozen_eval.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    ratios = [float(r) for r in args.ratios.split(",")]
    ctx_ms = [int(x) for x in args.ctx.split(",") if x.strip()]
    qa_ms = [m.strip() for m in args.qa.split(",") if m.strip()]
    for m in qa_ms:
        if m not in QA_METHODS:
            raise SystemExit(f"unknown --qa {m}")
    qa_ratios = [float(r) for r in (args.qa_ratios or args.ratios).split(",")
                 if r.strip()]
    Ks = [int(k) for k in args.pool_layers.split(",")]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    print(f"loading {args.model} (attn=sdpa)")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa").eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    if lk:
        LAST_ONLY[lk] = 1
    print(f"  prefills compute last-position logits only ({lk or 'n/a'})")

    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    n_layers = len(layers)
    Ks = [k for k in Ks if 0 <= k <= n_layers]
    grab = LastRowGrab([find_attn(l) for l in layers])
    grab_all = AllRowsGrab([find_attn(l) for l in layers])
    scorers = {li: FastVScorer(model, li, verbose=False)
               for li in range(n_layers)}
    cls = ClsScorer(model, verbose=True, layer_index=-2)
    if not cls.ok:
        raise SystemExit("needs a CLS scorer (InternVL)")

    groups = load_groups(args)
    print(f"  {len(groups)} images, "
          f"{sum(len(g) for g in groups)} questions, pool {args.pool:.0%}, "
          f"K={Ks}, ratios={ratios}")

    rows = []
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok, args.answer_hint)
        if first is None:
            continue
        pv = first["enc"]["pixel_values"]
        # ViT + pixel shuffle only; the projector runs after the pool is
        # chosen, on the pool alone where the pool alone enters the LLM
        (pre, cls_d), t_pre = timed(lambda: cls.embeds_and_scores(
            model, pv, first["enc"].get("image_sizes"), pre_projector=True))
        cls_s = cls_d["mean"] if cls_d else None
        if cls_s is None:
            continue
        n_vis = pre.shape[0]
        prefix = first["prefix"]
        n_pre = prefix.shape[0]
        n_pool = int(round(n_vis * args.pool))
        pool_idx = topk_set(cls_s, n_pool)
        ps_ = pool_idx.sort().values
        vis_pool, t_proj_pool = timed(lambda: project_tokens(
            model, pre.index_select(0, ps_)))
        need_full = any(K > 0 for K in Ks) or not args.no_dense or \
            bool(ctx_ms) or bool(qa_ms)
        if need_full:
            vis_full, t_proj_full = timed(lambda: project_tokens(model, pre))
        else:
            vis_full, t_proj_full = None, 0.0
        # K=0 and SparseVILA read only the pool's rows; the others are never
        # used, so they are left zero rather than projected
        vis_k0 = vis_pool.new_zeros((n_vis, vis_pool.shape[-1]))
        vis_k0[ps_] = vis_pool
        if gi == 0 and vis_full is not None:
            dmax = float((vis_full[ps_].float() - vis_pool.float()).abs().max())
            print(f"  pre-projector pool vs full projection, max |diff| "
                  f"{dmax:.3e} (per-token MLP; nonzero only from GEMM "
                  f"shape-dependent bf16 rounding)")

        for K in Ks:
            vis = vis_k0 if K == 0 else vis_full
            t_vit = t_pre + (t_proj_pool if K == 0 else t_proj_full)
            with Peak() as pk_img:
                pc, orig_len, keep_pos, tA, tB, tC = build_pool_cache(
                    model, llm, lpath, layers, n_layers, K, prefix, vis,
                    pool_idx, lk)
            clen = int(keep_pos.numel())
            persist = cache_bytes(pc)
            for rec in group:
                pieces = prompt_pieces(model, processor, img, rec["question"],
                                       args.tiles, img_tok, args.answer_hint)
                if pieces is None:
                    continue
                golds = [str(a) for a in rec["answers"]]
                if not golds:
                    continue
                for ratio in ratios:
                    k = max(1, int(round(n_vis * ratio)))
                    with Peak() as pk_turn:
                        text, n_gen, t = answer_turn(
                            model, tok, grab, scorers, pc, clen, orig_len,
                            n_pre, pieces["suffix"], k, args.max_new_tokens)
                    t.update({"persist_kv_bytes": persist,
                              "peak_image_bytes": pk_img.bytes,
                              "peak_turn_bytes": pk_turn.bytes})
                    rows.append({
                        "doc": rec["docId"], "question": rec["question"],
                        "variant": f"real_gl_{K}", "keep_ratio": ratio,
                        "cut_layer": K, "vision_tokens": n_vis,
                        "pool_tokens": n_pool, "k": k,
                        "pred": text[:200], "gold": golds[0],
                        "anls": round(anls(text, golds), 4),
                        "exact_match": exact_match(text, golds),
                        "n_generated": n_gen,
                        "t_vit_cls": t_vit, "t_prefill_A": tA,
                        "t_prefill_B": tB, "t_pool_cache": tC, **t})
            del pc
        for m_ in ctx_ms:
            # merge on the projector outputs, exactly as the accuracy runs;
            # only the pool and the m merged tokens enter the LLM
            (p_ext, repl), t_merge = timed(lambda: pc_context(
                cls_s, vis_full, n_pool, m_))
            vis_c = vis_k0.clone()
            if repl is not None:
                vis_c[repl[0]] = repl[1].to(vis_c.dtype)
            t_vit = t_pre + t_proj_full + t_merge
            with Peak() as pk_img:
                pc, orig_len, keep_pos, tA, tB, tC = build_pool_cache(
                    model, llm, lpath, layers, n_layers, 0, prefix, vis_c,
                    p_ext, lk)
            clen = int(keep_pos.numel())
            persist = cache_bytes(pc)
            for rec in group:
                pieces = prompt_pieces(model, processor, img, rec["question"],
                                       args.tiles, img_tok, args.answer_hint)
                golds = [str(a) for a in rec["answers"]]
                if pieces is None or not golds:
                    continue
                for ratio in ratios:
                    k = max(1, int(round(n_vis * ratio)))
                    with Peak() as pk_turn:
                        text, n_gen, t = answer_turn(
                            model, tok, grab, scorers, pc, clen, orig_len,
                            n_pre, pieces["suffix"], k, args.max_new_tokens)
                    t.update({"persist_kv_bytes": persist,
                              "peak_image_bytes": pk_img.bytes,
                              "peak_turn_bytes": pk_turn.bytes})
                    rows.append({
                        "doc": rec["docId"], "question": rec["question"],
                        "variant": f"real_ctx{m_}_0", "keep_ratio": ratio,
                        "cut_layer": 0, "vision_tokens": n_vis,
                        "pool_tokens": int(p_ext.numel()), "k": k,
                        "pred": text[:200], "gold": golds[0],
                        "anls": round(anls(text, golds), 4),
                        "exact_match": exact_match(text, golds),
                        "n_generated": n_gen, "t_vit_cls": t_vit,
                        "t_merge": t_merge, "t_prefill_A": tA,
                        "t_prefill_B": tB, "t_pool_cache": tC, **t})
            del pc
        if gi == 0:
            print(f"  mem before qa: {torch.cuda.memory_allocated() / 2**30:.2f}"
                  f" GiB allocated", flush=True)
        for qm_ in qa_ms:
            for r_ in qa_ratios:
                kq = max(1, int(round(n_vis * r_)))
                # token choice is once per image, so it joins the image stage
                (kept, repl), t_sel = timed(lambda: QA_METHODS[qm_](
                    cls_s, vis_full, kq))
                kept = kept.sort().values        # positions stay in order
                vis_q = vis_full
                if repl is not None:
                    vis_q = vis_full.clone()
                    vis_q[repl[0]] = repl[1].to(vis_q.dtype)
                t_vit = t_pre + t_proj_full + t_sel
                with Peak() as pk_img:
                    pc, orig_len, keep_pos, tA, tB, tC = build_pool_cache(
                        model, llm, lpath, layers, n_layers, 0, prefix, vis_q,
                        kept, lk)
                clen = int(keep_pos.numel())
                persist = cache_bytes(pc)
                for rec in group:
                    pieces = prompt_pieces(model, processor, img,
                                           rec["question"], args.tiles,
                                           img_tok, args.answer_hint)
                    golds = [str(a) for a in rec["answers"]]
                    if pieces is None or not golds:
                        continue
                    with Peak() as pk_turn:
                        text, n_gen, t = plain_turn(
                            model, tok, pc, clen, orig_len, pieces["suffix"],
                            args.max_new_tokens)
                    t.update({"persist_kv_bytes": persist,
                              "peak_image_bytes": pk_img.bytes,
                              "peak_turn_bytes": pk_turn.bytes})
                    rows.append({
                        "doc": rec["docId"], "question": rec["question"],
                        "variant": f"real_qa_{qm_}", "keep_ratio": r_,
                        "cut_layer": 0, "vision_tokens": n_vis,
                        "pool_tokens": int(kept.numel()), "k": kq,
                        "pred": text[:200], "gold": golds[0],
                        "anls": round(anls(text, golds), 4),
                        "exact_match": exact_match(text, golds),
                        "n_generated": n_gen, "t_vit_cls": t_vit,
                        "t_select_image": t_sel, "t_prefill_A": tA,
                        "t_prefill_B": tB, "t_pool_cache": tC, **t})
                del pc, kept, repl, vis_q
                torch.cuda.empty_cache()
                if gi == 0:
                    print(f"  mem after qa {qm_} {r_}: "
                          f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB "
                          f"allocated", flush=True)
        if not args.no_dense:
            vis, t_vit = vis_full, t_pre + t_proj_full
            with Peak() as pk_img:
                (dc, Lp), t_dimg = timed(lambda: dense_prefix_cache(
                    model, prefix, vis))
            persist = cache_bytes(dc)
            for rec in group:
                pieces = prompt_pieces(model, processor, img, rec["question"],
                                       args.tiles, img_tok, args.answer_hint)
                golds = [str(a) for a in rec["answers"]]
                if pieces is None or not golds:
                    continue
                with Peak() as pk_turn:
                    text, n_gen, t = dense_cached_turn(
                        model, tok, dc, Lp, pieces["suffix"],
                        args.max_new_tokens)
                rows.append({
                    "doc": rec["docId"], "question": rec["question"],
                    "variant": "real_dense_cached", "keep_ratio": 1.0,
                    "cut_layer": -1, "vision_tokens": n_vis,
                    "pool_tokens": n_vis, "k": n_vis,
                    "pred": text[:200], "gold": golds[0],
                    "anls": round(anls(text, golds), 4),
                    "exact_match": exact_match(text, golds),
                    "n_generated": n_gen, "t_vit_cls": t_vit,
                    "t_image_prefill": t_dimg, "persist_kv_bytes": persist,
                    "peak_image_bytes": pk_img.bytes,
                    "peak_turn_bytes": pk_turn.bytes, **t})
            del dc
        if not args.no_svila:
            vis, t_vit = vis_k0, t_pre + t_proj_pool
            with Peak() as pk_img:
                (sc_, Lq), t_simg = timed(lambda: svila_pool_cache(
                    model, prefix, vis, pool_idx))
            persist = cache_bytes(sc_)
            for rec in group:
                pieces = prompt_pieces(model, processor, img, rec["question"],
                                       args.tiles, img_tok, args.answer_hint)
                golds = [str(a) for a in rec["answers"]]
                if pieces is None or not golds:
                    continue
                for ratio in ratios:
                    k = max(1, int(round(n_vis * ratio)))
                    with Peak() as pk_turn:
                        text, n_gen, t = svila_turn(
                            model, tok, grab_all, scorers, sc_, Lq, n_pre,
                            pieces["suffix"], k, args.max_new_tokens)
                    rows.append({
                        "doc": rec["docId"], "question": rec["question"],
                        "variant": "real_svila", "keep_ratio": ratio,
                        "cut_layer": 0, "vision_tokens": n_vis,
                        "pool_tokens": n_pool, "k": k,
                        "pred": text[:200], "gold": golds[0],
                        "anls": round(anls(text, golds), 4),
                        "exact_match": exact_match(text, golds),
                        "n_generated": n_gen, "t_vit_cls": t_vit,
                        "t_image_prefill": t_simg,
                        "persist_kv_bytes": persist,
                        "peak_image_bytes": pk_img.bytes,
                        "peak_turn_bytes": pk_turn.bytes, **t})
            del sc_
        vis, t_vit = vis_full, t_pre + t_proj_full
        if not args.no_dense:
            for rec in group:
                pieces = prompt_pieces(model, processor, img, rec["question"],
                                       args.tiles, img_tok, args.answer_hint)
                golds = [str(a) for a in rec["answers"]]
                if pieces is None or not golds:
                    continue
                with Peak() as pk_turn:
                    text, n_gen, t = dense_turn(
                        model, tok, pieces["prefix"], vis, pieces["suffix"],
                        args.max_new_tokens)
                rows.append({
                    "doc": rec["docId"], "question": rec["question"],
                    "variant": "real_dense", "keep_ratio": 1.0,
                    "cut_layer": -1, "vision_tokens": n_vis,
                    "pool_tokens": n_vis, "k": n_vis,
                    "pred": text[:200], "gold": golds[0],
                    "anls": round(anls(text, golds), 4),
                    "exact_match": exact_match(text, golds),
                    "n_generated": n_gen, "t_vit_cls": t_vit,
                    "t_dense_prefill": t["prefill"],
                    "decode": t["decode"],
                    "peak_turn_bytes": pk_turn.bytes})
        del vis, vis_full, vis_k0, vis_pool, pre
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} pool={n_pool} "
              f"rows={len(rows)}  {eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    report(df)


def summary(df):
    """One table, same execution base: accuracy, first-turn and later-turn
    latency (medians), and KV memory. First image excluded from timings."""
    first = df["doc"].iloc[0]
    tm = df[df["doc"] != first].copy()
    for c in ["q_prefill", "signal", "select", "gather", "decode",
              "t_prefill_A", "t_prefill_B", "t_pool_cache", "t_image_prefill",
              "t_dense_prefill", "t_vit_cls"]:
        if c not in tm.columns:
            tm[c] = 0.0
    tm = tm.fillna({c: 0.0 for c in ["q_prefill", "signal", "select",
                                     "gather", "t_prefill_A", "t_prefill_B",
                                     "t_pool_cache", "t_image_prefill",
                                     "t_dense_prefill"]})
    tm["later_turn"] = tm[["q_prefill", "signal", "select", "gather",
                           "decode"]].sum(axis=1)
    tm.loc[tm["variant"] == "real_dense", "later_turn"] = \
        tm["t_dense_prefill"] + tm["decode"]
    tm["image_stage"] = tm["t_vit_cls"] + tm["t_prefill_A"] + \
        tm["t_prefill_B"] + tm["t_pool_cache"] + tm["t_image_prefill"]
    tm.loc[tm["variant"] == "real_dense", "image_stage"] = tm["t_vit_cls"]
    tm["first_turn"] = tm["image_stage"] + tm["later_turn"]
    mb = 1 / 2 ** 20
    g = tm.groupby(["variant", "keep_ratio"])
    t = pd.DataFrame({
        "anls": df.groupby(["variant", "keep_ratio"])["anls"].mean(),
        "first_turn_ms": g["first_turn"].median(),
        "later_turn_ms": g["later_turn"].median(),
        "tokens": g["n_generated"].median(),
        "persist_MB": g["persist_kv_bytes"].median() * mb
        if "persist_kv_bytes" in tm else float("nan"),
        "active_MB": g["active_kv_bytes"].median() * mb
        if "active_kv_bytes" in tm else float("nan"),
        "peak_image_MB": g["peak_image_bytes"].median() * mb
        if "peak_image_bytes" in tm else float("nan"),
        "peak_turn_MB": g["peak_turn_bytes"].median() * mb
        if "peak_turn_bytes" in tm else float("nan"),
    })
    print("\n" + "=" * 78)
    print("same execution base -- accuracy, latency, KV memory")
    print("=" * 78)
    print(t.round(2).to_string())
    print("""  first_turn = the image and the question arrive together; later_turn =
  the image stage is already done. real_dense re-prefills the whole prompt
  every question (no prefix cache); real_dense_cached prefills the image
  prefix once. persist = KV kept between questions; active = KV the answer
  decodes over (dense_cached: the full cache); peaks are above what was
  allocated when the stage began.""")


def report(df):
    summary(df)
    first = df["doc"].iloc[0]
    tm = df[df["doc"] != first]                 # first image: warm-up
    print("\naccuracy (ANLS) on the real path:")
    print(df.groupby(["keep_ratio", "variant"])["anls"].mean().unstack()
          .round(4).to_string())
    img = tm.drop_duplicates(["doc", "variant"]).groupby("variant")[
        ["t_vit_cls", "t_prefill_A", "t_prefill_B", "t_pool_cache"]].median()
    print("\nper image, once (ms, medians; first image excluded):")
    print(img.round(1).to_string())
    dn = tm[tm["variant"] == "real_dense"]
    if not dn.empty:
        print("\nno pruning, same path (ms, medians): ViT "
              f"{dn['t_vit_cls'].median():.1f}, prefill "
              f"{dn['t_dense_prefill'].median():.1f}, decode "
              f"{dn['decode'].median():.1f} ({dn['n_generated'].median():.0f}"
              f" tokens). A question with the image already cached costs "
              f"the whole prefill again here -- the prompt changes with it.")
    tm = tm[tm["variant"] != "real_dense"]
    turn_cols = ["q_prefill", "signal", "select", "gather", "decode"]
    turn = tm.groupby(["variant", "keep_ratio"])[turn_cols].median()
    turn["turn"] = turn.sum(axis=1)
    turn["tokens"] = tm.groupby(["variant", "keep_ratio"])[
        "n_generated"].median()
    print("\nper question (ms, medians; decode runs to EOS, so it depends "
          "on answer length -- 'tokens'):")
    print(turn.round(2).to_string())
    print("""
Pair against the eager results on the same images:
  python pool_gap.py real_X.csv hold_X_a.csv hold_X_b.csv \\
      --pooled real_gl_0 --full pool50pengqp_0
An interval containing zero with most answers tied means the deployed path
reproduces the gated measurement.""")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
