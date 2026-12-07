#!/usr/bin/env python3
"""
FastV as it actually runs, and how deep the cut has to be.

The gap this closes. The accuracy tables compared against prune_seq, which
removes the unselected tokens before the LLM and renumbers positions. Real
FastV does not: it runs the first K decoder layers (K=2) on every token,
ranks by the attention at that point, and only then drops tokens for the
remaining layers. Survivors' K/V at layers < K are therefore full-context;
only layers >= K lose the dropped tokens. prune_seq under-represents FastV,
and a reviewer will ask for the real thing.

The sweep this adds. "Cut at layer K" moves continuously between FastV
(K=2) and our uncut masking (no cut at all). First-turn prefill cost rises
with K -- K layers over every token, the rest over the survivors -- so
measuring accuracy against K says how much of the gain needs the full
depth. If most of it arrives by K=14, the first turn can be halved and most
of the accuracy kept.

Variants, all with the SAME selection (FastV's layer-2 top-k), so only the
execution differs:

  no_prune     nothing dropped
  prune_seq    dropped before the LLM, positions renumbered (the old
               baseline)
  cut_K        layers < K see every token; from layer K the dropped tokens'
               keys are hidden from every row, visual rows included --
               exactly what FastV's removal does to attention. cut_2 is
               FastV. Positions stay original, as FastV keeps them
  ours         visual tokens prefilled uncut through every layer; only the
               question and answer are restricted to the selection. No layer
               ever computes a survivor without the dropped tokens present

Holding the selection fixed at layer 2 isolates cut depth. Real FastV at a
deeper K would also rank at K; that is a different experiment.

Per-layer gating needs eager attention: sdpa drops the 4D mask when it is
all ones and the gate then silently does nothing.

Usage:
    python fastv_inllm.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 150 \\
        --ratios 0.25,0.1 --cut-layers 2,8,14,20 --out fastv_cut_doc.csv
"""

import argparse

import pandas as pd
import torch

import lnx
from prune_accuracy import eta

from prune_accuracy import (norm_pe, make_pool_scorer, install_qwen,
                            image_extra, ClsScorer, FastVScorer, LLM_PATHS, anls,
                            apply_rope, exact_match, repeat_kv,
                            find_attn, find_first, find_layers,
                            get_vision_embeds, image_token_id, load_groups,
                            prompt_pieces, to_pil, topk_set)
from perlayer_mask import PerLayerGate
from oracle_score import OracleScorer, build_teacher_forced
from qk_score import (answer as masked_answer, mmr_select, rank_norm,
                      resolve_logits_kwarg)


class RowGate:
    """Per-layer key hiding, optionally only for rows from a given index.

    spec per layer: None (nothing hidden), ("all", hide),
    ("rows", start, hide) or ("both", start, hide_all, hide_rows) -- the
    last hides hide_all from every row and hide_rows from the rows at or
    after start. ("rows", ...) hides the keys only from query rows
    at or after `start` -- the question and answer -- leaving the visual
    rows free to see everything. During decoding every query row is an
    answer token, so ("rows", ...) then applies to all of them.
    """

    def __init__(self, layers):
        self.layers = layers
        self.handles = []
        self.spec = None
        self.failed = 0

    def install(self, spec):
        self.remove()
        self.spec = spec

        def make(i):
            def pre_hook(_m, args, kwargs):
                am = kwargs.get("attention_mask")
                if am is None or am.dim() != 4 or not am.is_floating_point():
                    self.failed += 1
                    return None
                sp = self.spec[i]
                if sp is None:
                    return None
                am = am.clone()
                neg = torch.finfo(am.dtype).min
                if am.shape[2] == 1:
                    # Decoding: the only query row is an answer token, so
                    # the question-side (largest) hiding set applies.
                    am[..., sp[-1]] = neg
                elif sp[0] == "all":
                    am[..., sp[1]] = neg
                elif sp[0] == "rows":
                    am[:, :, sp[1]:, :][..., sp[2]] = neg
                else:                               # ("both", start, all, rows)
                    am[..., sp[2]] = neg
                    am[:, :, sp[1]:, :][..., sp[3]] = neg
                kw = dict(kwargs)
                kw["attention_mask"] = am
                return (args, kw)
            return pre_hook

        for i, l in enumerate(self.layers):
            self.handles.append(l.register_forward_pre_hook(
                make(i), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.inference_mode()
def vcut_generate(model, tok, rgate, n_layers, cut, embeds, vis_start, n_vis,
                  keep_idx, max_new_tokens):
    """The question sees only the selection at EVERY layer; visual tokens see
    each other in full below `cut` and lose the dropped ones from `cut` on.

    This holds the question's attention budget fixed at k for every cut, so
    the only thing that varies is how many layers compute the survivors' K/V
    with the dropped tokens present. From `cut` upward nobody reads a
    dropped token, so its rows could be skipped there -- the cost column.
    cut = n_layers must reproduce the uncut method exactly.
    """
    dev = embeds.device
    L = embeds.shape[1]
    q_start = vis_start + n_vis

    def hide_vec(total):
        h = torch.zeros(total, dtype=torch.bool, device=dev)
        h[vis_start:vis_start + n_vis] = True
        h[vis_start + keep_idx] = False
        return h

    def plan(total):
        h = hide_vec(total)
        return [("rows", q_start, h) if li < cut else ("all", h)
                for li in range(n_layers)]

    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    pos = torch.arange(L, device=dev)[None]
    rgate.install(plan(L))
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=pos, use_cache=True)
        cache = out.past_key_values
        eos = {tok.eos_token_id}
        eos.discard(None)
        emb = model.get_input_embeddings()
        ids, last = [], L - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            rgate.install(plan(last + 1))
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask,
                        position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        rgate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip()


VIS_SKIP = None     # VisFFNSkip, first turn only (--vis-ffn-skip)
EARLY_KRULE = None  # krule rule for the first-turn selection (None: top k)
EARLY_STATE = {"last_k": None}


@torch.inference_mode()
def early_generate(model, tok, rgate, glhook, n_layers, L_sel, embeds,
                   vis_start, n_vis, k, max_new_tokens, signal="avg",
                   pool_idx=None):
    """--vis-ffn-skip: image rows bypass the FFN in the chosen layers below
    L during this first-turn call only (later turns read the exactly
    completed pool, i.e. the K=0 pool)."""
    if VIS_SKIP is None:
        return _early_generate(model, tok, rgate, glhook, n_layers, L_sel,
                               embeds, vis_start, n_vis, k, max_new_tokens,
                               signal, pool_idx)
    with VIS_SKIP.on(vis_start, vis_start + n_vis):
        return _early_generate(model, tok, rgate, glhook, n_layers, L_sel,
                               embeds, vis_start, n_vis, k, max_new_tokens,
                               signal, pool_idx)


@torch.inference_mode()
def _early_generate(model, tok, rgate, glhook, n_layers, L_sel, embeds,
                    vis_start, n_vis, k, max_new_tokens, signal="avg",
                    pool_idx=None):
    """Question-aware selection INSIDE the image+question prefill.

    Layers 0 .. L_sel-1: nothing hidden -- visual tokens, the question and
    the answer all see the whole image. Over those layers the last prompt
    row's attention to each visual token is read (per layer, normalised to
    one), then averaged ('avg') or taken from layer L_sel-1 alone
    ('single'), and the top k visual tokens are kept. From layer L_sel on,
    every row sees only those k, so the other visual rows need not be
    computed there -- one prefill, no second pass.

    The harness reads the signal in a first ungated pass and generates in a
    second; below L_sel the two are the same computation, so the result is
    what a single pass would give.
    """
    dev = embeds.device
    Ltot = embeds.shape[1]
    mask = torch.ones(1, Ltot, dtype=torch.long, device=dev)
    pos = torch.arange(Ltot, device=dev)[None]
    # candidates: the whole image, or a question-agnostic pool removed before
    # the LLM (hidden from every row at every layer, original positions kept)
    cand = torch.arange(n_vis, device=dev) if pool_idx is None \
        else pool_idx.sort().values

    def hide_except(total, visible):
        h = torch.zeros(total, dtype=torch.bool, device=dev)
        h[vis_start:vis_start + n_vis] = True
        h[vis_start + visible] = False
        return h

    # 1) signal over layers < L_sel, all candidates visible
    pre_plan = None if pool_idx is None else \
        [("all", hide_except(Ltot, cand)) for _ in range(n_layers)]
    if pre_plan is not None:
        rgate.install(pre_plan)
    glhook.install(vis_start + cand, Ltot)
    try:
        try:
            model(inputs_embeds=embeds, attention_mask=mask,
                  position_ids=pos, use_cache=False, logits_to_keep=1)
        except TypeError:
            model(inputs_embeds=embeds, attention_mask=mask,
                  position_ids=pos, use_cache=False)
    finally:
        glhook.remove()
        if pre_plan is not None:
            rgate.remove()
    use = list(range(L_sel)) if signal == "avg" else [L_sel - 1]
    per = [glhook.scores[i] / glhook.scores[i].sum().clamp(min=1e-12)
           for i in use if i in glhook.scores]
    agg = torch.stack(per).mean(0)
    if EARLY_KRULE is None:
        keep = cand[torch.topk(agg, min(k, cand.numel())).indices]
    else:                               # question-dependent budget (krule.py)
        keep = cand[EARLY_KRULE(agg, cand)]
    EARLY_STATE["last_k"] = int(keep.numel())
    EARLY_STATE["keep"] = keep.detach().clone()          # image-token indices kept from L on
    EARLY_STATE["cand"] = cand.detach().clone()          # visible below L (the pool)

    # 2) generate: candidates visible below L_sel, only the k from L_sel on
    def plan(total):
        below = None if pool_idx is None else ("all", hide_except(total, cand))
        above = ("all", hide_except(total, keep))
        return [below if li < L_sel else above for li in range(n_layers)]

    rgate.install(plan(Ltot))
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=pos, use_cache=True)
        cache = out.past_key_values
        eos = {tok.eos_token_id}
        eos.discard(None)
        emb = model.get_input_embeddings()
        ids, last = [], Ltot - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            rgate.install(plan(last + 1))
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask,
                        position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        rgate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Question-agnostic pre-LLM baselines. Each picks k projector tokens once per
# image; every question and every answer token then sees exactly those k,
# removed before the LLM with ORIGINAL positions (the convention that favours
# pruning baselines). Selection is at the pixel-shuffled token level, the
# only level InternVL can prune at. Similarities use the projector outputs;
# the papers use ViT-side keys or features, which InternVL's pixel shuffle
# does not keep per token -- a stated deviation.
# ---------------------------------------------------------------------------
def _unit(x):
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def qa_fastervlm(cls_s, feats, k):
    """FasterVLM: the k tokens with the highest [CLS] attention."""
    return topk_set(cls_s, k), None


def qa_divprune(cls_s, feats, k):
    """DivPrune: greedy max-min diversity (farthest point) on cosine
    distance; starts from the token farthest from the mean."""
    f = _unit(feats)
    n = f.shape[0]
    k = min(k, n)
    first = int((f @ f.mean(0)).argmin())
    chosen = [first]
    mind = 1 - f @ f[first]
    for _ in range(k - 1):
        mind[chosen] = -1.0
        j = int(mind.argmax())
        chosen.append(j)
        mind = torch.minimum(mind, 1 - f @ f[j])
    return torch.tensor(sorted(chosen), device=feats.device), None


def qa_vispruner(cls_s, feats, k, important=0.5):
    """VisPruner: 'important' tokens by [CLS] attention, then 'diverse' ones
    from the rest by removing near-duplicates (repeatedly drop the token
    most similar to another remaining one) until the budget is met."""
    n_imp = max(1, int(round(k * important)))
    imp = topk_set(cls_s, n_imp)
    keep = torch.ones(feats.shape[0], dtype=torch.bool, device=feats.device)
    keep[imp] = False
    rest = torch.nonzero(keep, as_tuple=True)[0]
    need = k - n_imp
    if need <= 0 or rest.numel() == 0:
        return imp.sort().values, None
    f = _unit(feats[rest])
    idx = torch.arange(rest.numel(), device=feats.device)
    # drop the most redundant tokens in batches (a quarter of the excess
    # each round) instead of one at a time: same criterion, few rounds
    while idx.numel() > need:
        sub = f[idx]
        sim = sub @ sub.T
        sim.fill_diagonal_(-1.0)
        red = sim.max(dim=1).values
        excess = idx.numel() - need
        m = max(1, min(excess, (excess + 3) // 4))
        drop = torch.topk(red, m).indices
        keep_m = torch.ones(idx.numel(), dtype=torch.bool, device=idx.device)
        keep_m[drop] = False
        idx = idx[keep_m]
    div = rest[idx]
    return torch.cat([imp, div]).sort().values, None


VZ_DOMINANT = 0.85      # dominant share of the kept tokens (--vz-dominant; Qwen official 65+5% -> 0.929)
# contextual merge (--vz-merge): "official" (default since 2026-10-27) = the official VisionZip lines
# (official_select.visionzip_clip_select): target + mean of the non-target tokens assigned to it;
# "mean" = the earlier reimplementation (mean over the target and its assigned tokens), kept for
# reproducing the results produced before 2026-10-27
VZ_MERGE = "official"


def qa_visionzip(cls_s, feats, k, dominant=None):
    """VisionZip: 'dominant' tokens by [CLS] attention; the remaining tokens
    are merged into 'contextual' tokens -- targets sampled uniformly among
    them, every other token averaged into its most similar target. Merged
    vectors sit at their target's original position."""
    if dominant is None:
        dominant = VZ_DOMINANT
    n_dom = max(1, int(round(k * dominant)))
    n_ctx = k - n_dom
    if VZ_MERGE == "official" and n_ctx > 0:
        return _visionzip_official(cls_s, feats, n_dom, n_ctx)
    dom = topk_set(cls_s, n_dom)
    if n_ctx <= 0:
        return dom.sort().values, None
    keep = torch.ones(feats.shape[0], dtype=torch.bool, device=feats.device)
    keep[dom] = False
    rest = torch.nonzero(keep, as_tuple=True)[0]
    step = max(1, rest.numel() // n_ctx)
    tgt_pos = torch.arange(0, rest.numel(), step, device=feats.device)[:n_ctx]
    tgt = rest[tgt_pos]
    f_rest = _unit(feats[rest])
    assign = (f_rest @ _unit(feats[tgt]).T).argmax(dim=1)     # [n_rest]
    merged = torch.zeros(n_ctx, feats.shape[1], device=feats.device,
                         dtype=torch.float32)
    merged.index_add_(0, assign, feats[rest].float())
    cnt = torch.bincount(assign, minlength=n_ctx).clamp(min=1).float()
    merged = (merged / cnt[:, None]).to(feats.dtype)
    kept = torch.cat([dom, tgt])
    return kept.sort().values, (tgt, merged)


def _visionzip_official(cls_s, feats, n_dom, n_ctx):
    """VisionZip through the official lines (visionzip_clip_select): our per-token
    scores stand in for the [CLS] row (index 0 a zero stand-in token, the
    official code drops it from the merge), the projector outputs serve as
    hidden states and as the similarity metric (InternVL's pixel shuffle and
    Qwen's merger keep no per-token ViT keys -- the stated deviation).
    Returns (kept indices, (contextual target indices, merged vectors))."""
    from official_select import visionzip_clip_select
    n, D = feats.shape
    aw = torch.zeros(1, 1, 1, n + 1, dtype=torch.float32, device=feats.device)
    aw[0, 0, 0, 1:] = cls_s.float()
    hs = torch.cat([torch.zeros(1, D, dtype=feats.dtype, device=feats.device), feats], 0)[None]
    all_i, tgt_i, saved = visionzip_clip_select(aw, hs, hs, n_dom, n_ctx)
    dom = all_i[0, 1:] - 1
    rest = torch.ones(n, dtype=torch.bool, device=feats.device)
    rest[dom] = False
    rest = torch.nonzero(rest, as_tuple=True)[0]
    tgt = rest[tgt_i]                                   # ascending, the order of saved's contextual rows
    merged = saved[0, n_dom + 1:].to(feats.dtype)
    return torch.cat([dom, tgt]).sort().values, (tgt, merged)


# ---------------------------------------------------------------------------
# Pool constructions for the K=0 operating point. Only how the 50% pool is
# built changes; the question still sees the whole pool, the all-layer last-
# row signal still picks k inside it, positions stay original.
# ---------------------------------------------------------------------------
def pc_coverage(cls_s, n_pool, cov_frac=0.2, tile=256, side=16, cell=4):
    """CLS importance + spatial coverage. (1 - cov_frac) of the pool by CLS
    score; the rest fills spatial cells (cell x cell token blocks of each
    InternVL tile) that are least covered so far, taking each cell's best
    unselected token, round after round until the budget is met."""
    n = cls_s.numel()
    n_top = int(round(n_pool * (1 - cov_frac)))
    chosen = torch.zeros(n, dtype=torch.bool, device=cls_s.device)
    chosen[topk_set(cls_s, n_top)] = True
    idx = torch.arange(n, device=cls_s.device)
    per_tile = (side // cell) ** 2
    within = idx % tile
    cid = (idx // tile) * per_tile + ((within // side) // cell) * \
        (side // cell) + (within % side) // cell
    n_cells = int(cid.max()) + 1
    need = n_pool - n_top
    while need > 0:
        cnt = torch.bincount(cid[chosen], minlength=n_cells)
        sc = cls_s.float().masked_fill(chosen, float("-inf"))
        best = torch.full((n_cells,), float("-inf"), device=cls_s.device)
        best = best.scatter_reduce(0, cid, sc, reduce="amax")
        ok = torch.isfinite(best)
        if not bool(ok.any()):
            break
        # least-covered cells first, ties broken by their best score
        order = sorted([c for c in range(n_cells) if bool(ok[c])],
                       key=lambda c: (int(cnt[c]), -float(best[c])))
        for c in order[:need]:
            m = (cid == c) & ~chosen
            j = int(torch.nonzero(m, as_tuple=True)[0][
                cls_s[m].float().argmax()])
            chosen[j] = True
        need = n_pool - int(chosen.sum())
    return torch.nonzero(chosen, as_tuple=True)[0]


def pc_multilayer(scores, n_pool):
    """Average of per-layer CLS rank scores, then top-n. Ranks, not raw
    attention, so layers with different score scales weigh the same."""
    agg = torch.stack([rank_norm(s_.float()) for s_ in scores]).mean(0)
    return topk_set(agg, n_pool)


def pc_context(cls_s, feats, n_pool, m):
    """CLS top-n pool plus m context tokens that summarise the rest: targets
    spread evenly (in token order, hence across tiles and rows) over the
    non-pool tokens, every non-pool token averaged into its most similar
    target. Returns the enlarged pool and the (targets, merged vectors) to
    write into the embeddings."""
    pool = topk_set(cls_s, n_pool)
    keep = torch.ones(feats.shape[0], dtype=torch.bool, device=feats.device)
    keep[pool] = False
    rest = torch.nonzero(keep, as_tuple=True)[0]
    m = min(m, rest.numel())
    if m <= 0:
        return pool, None
    step = rest.numel() / m
    tgt = rest[(torch.arange(m, device=feats.device) * step).long()]
    assign = (_unit(feats[rest]) @ _unit(feats[tgt]).T).argmax(dim=1)
    merged = torch.zeros(m, feats.shape[1], device=feats.device,
                         dtype=torch.float32)
    merged.index_add_(0, assign, feats[rest].float())
    cnt = torch.bincount(assign, minlength=m).clamp(min=1).float()
    merged = (merged / cnt[:, None]).to(feats.dtype)
    return torch.cat([pool, tgt]).sort().values, (tgt, merged)


def pc_spatial(cls_s, feats, n_pool, block, tile=256, side=16):
    """CLS top-n pool plus spatial context tokens: the LLM-token grid of each
    InternVL tile (side x side) is cut into block x block squares, and the
    non-pool tokens inside each square are averaged into ONE token. The
    number of context tokens therefore follows the number of dropped tokens
    and their layout, instead of being fixed. Each merged token sits at the
    position of the highest-CLS dropped token in its square."""
    n = cls_s.numel()
    pool = topk_set(cls_s, n_pool)
    dropped = torch.ones(n, dtype=torch.bool, device=cls_s.device)
    dropped[pool] = False
    idx = torch.arange(n, device=cls_s.device)
    per_side = side // block
    within = idx % tile
    bid = (idx // tile) * per_side * per_side + \
        ((within // side) // block) * per_side + (within % side) // block
    d_idx = torch.nonzero(dropped, as_tuple=True)[0]
    if d_idx.numel() == 0:
        return pool, None
    d_bid = bid[d_idx]
    uniq, inv = torch.unique(d_bid, return_inverse=True)
    m = uniq.numel()
    merged = torch.zeros(m, feats.shape[1], device=feats.device,
                         dtype=torch.float32)
    merged.index_add_(0, inv, feats[d_idx].float())
    cnt = torch.bincount(inv, minlength=m).clamp(min=1).float()
    merged = (merged / cnt[:, None]).to(feats.dtype)
    # representative position: the dropped token with the highest CLS score
    sc = cls_s.float()[d_idx]
    best = torch.full((m,), float("-inf"), device=cls_s.device)
    best = best.scatter_reduce(0, inv, sc, reduce="amax")
    is_best = sc == best[inv]
    rep_pos = torch.full((m,), -1, dtype=torch.long, device=cls_s.device)
    rep_pos[inv[is_best]] = d_idx[is_best]
    return torch.cat([pool, rep_pos]).sort().values, (rep_pos, merged)


QA_METHODS = {"fastervlm": qa_fastervlm, "divprune": qa_divprune,
              "vispruner": qa_vispruner, "visionzip": qa_visionzip}


class GatedLastRow:
    """All-layer last-row relevance read DURING a gated prefill.

    Registered after RowGate, so each layer's pre-hook receives the mask the
    gate installed; the last prompt row's attention is computed from that
    layer's own q/k under that mask, and its mass on each pool token kept.
    This is the 'gl' signal of the SparseVILA path, but on the path where
    the pool can be cut at any layer K -- so K is the only thing that
    differs between the two when K=0.
    """

    def __init__(self, attns, scorers):
        self.attns = attns
        self.scorers = scorers
        self.handles = []

    def install(self, pool_abs, prefill_len):
        self.remove()
        self.scores = {}

        def make(i):
            fv = self.scorers[i]

            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                am = kwargs.get("attention_mask")
                if h is None or h.shape[1] != prefill_len or am is None \
                        or am.dim() != 4:
                    return None
                pe = norm_pe(kwargs.get("position_embeddings"))
                B, S, _ = h.shape
                nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
                if fv.mode == "split":
                    q, k = fv.q(h[:, -1:]), fv.k(h)
                else:
                    q = fv.qkv(h[:, -1:])[..., :nh * hd]
                    k = fv.qkv(h)[..., nh * hd:(nh + nkv) * hd]
                q = q.reshape(B, 1, nh, hd).transpose(1, 2)
                k = k.reshape(B, S, nkv, hd).transpose(1, 2)
                if fv.q_norm is not None:
                    q = fv.q_norm(q)
                if fv.k_norm is not None:
                    k = fv.k_norm(k)
                if pe is not None and len(pe) == 2:
                    q, _ = apply_rope(q, q, pe[0][:, -1:], pe[1][:, -1:])
                    _, k = apply_rope(k, k, pe[0], pe[1])
                k = repeat_kv(k, nh // nkv).float()
                logit = (q.float() @ k.transpose(-1, -2)) / hd ** 0.5
                logit = logit + am[:, :, -1:, :].float()
                att = torch.softmax(logit, dim=-1)
                self.scores[i] = att[0, :, 0, pool_abs].sum(0)
                return None
            return pre_hook

        for i, a in enumerate(self.attns):
            self.handles.append(a.register_forward_pre_hook(
                make(i), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class FreezeHook:
    """Hold the dropped tokens' residual stream at its layer-K value.

    From layer K on, each decoder layer's input at the dropped positions is
    overwritten with h_K, the input they had entering layer K. Their keys
    and values at every later layer are therefore projected from h_K --
    what a real implementation would compute with only the K/V projections,
    skipping the dropped tokens' query rows, attention output and FFN. Their
    own outputs are discarded by the next overwrite, so nothing they compute
    beyond K/V can leak. Only the prefill is touched: during decoding the
    dropped keys are hidden anyway.
    """

    def __init__(self, layers):
        self.layers = layers
        self.handles = []
        self.h = None

    def install(self, cut, positions, prefill_len):
        self.remove()
        self.h = None
        pos = positions

        def capture(_m, args, kwargs):
            hs = args[0] if args else kwargs.get("hidden_states")
            if hs is not None and hs.shape[1] == prefill_len:
                self.h = hs[:, pos].clone()
            return None

        def overwrite(_m, args, kwargs):
            hs = args[0] if args else kwargs.get("hidden_states")
            if hs is None or self.h is None or hs.shape[1] != prefill_len:
                return None
            hs = hs.clone()
            hs[:, pos] = self.h
            if args:
                return ((hs,) + tuple(args[1:]), kwargs)
            kw = dict(kwargs)
            kw["hidden_states"] = hs
            return (args, kw)

        # capture must run before the overwrite on the same layer
        self.handles.append(self.layers[cut].register_forward_pre_hook(
            capture, with_kwargs=True))
        for li in range(cut, len(self.layers)):
            self.handles.append(self.layers[li].register_forward_pre_hook(
                overwrite, with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.inference_mode()
def pool_generate(model, tok, rgate, n_layers, cut, embeds, vis_start, n_vis,
                  pool_idx, keep_idx, max_new_tokens, q_mode="sel",
                  freeze=None, fhook=None, gl_hook=None, k_sel=None,
                  decode_specs=None, check=False):
    """A question-agnostic CLS pool cut inside the LLM, a question-dependent
    selection inside the pool.

      layers <  cut : every visual token sees every other; the question sees
                      only its selection
      layers >= cut : tokens outside the pool are hidden from every row --
                      nobody reads them again, so their rows could be
                      skipped from here on -- and the question still sees
                      only its selection

    Because the pool does not depend on the question, everything up to the
    answer can be computed once per image and cached. cut=0 drops the
    non-pool tokens before the first layer (SparseVILA's structure); cut=
    n_layers never drops them.

    q_mode decides what the QUESTION's own tokens see while it is
    prefilled. The question always sees all of the text.
      "sel"  : only the k selected visual tokens (our default)
      "pool" : the whole pool, as SparseVILA's query prefill does; only the
               generated tokens are restricted to the selection. The
               question's cached K/V are then computed with the whole pool
               in view, and every answer token reads them.
      "all"  : every visual token still present at that layer. With
               cut = n_layers this equals a 100% pool for the question, so
               a 50% pool at cut 28 with q_mode all differs from a 100% pool
               ONLY in which tokens the selection may pick.
    """
    dev = embeds.device
    L = embeds.shape[1]
    q_start = vis_start + n_vis

    def vec(total, keep):
        h = torch.zeros(total, dtype=torch.bool, device=dev)
        h[vis_start:vis_start + n_vis] = True
        h[vis_start + keep] = False
        return h

    # With freezing, the dropped tokens stay visible to the visual rows for
    # `freeze` layers past the cut -- as stale K/V -- and are hidden from
    # every row only after that. The question's view is unchanged.
    hide_from = cut if not freeze else min(n_layers, cut + freeze)

    def plan(total):
        h_pool = vec(total, pool_idx)          # outside the pool
        # when the selection comes from this very prefill (gl_hook), it does
        # not exist yet; question modes 'pool'/'all' never read h_sel here
        h_sel = vec(total, keep_idx) if keep_idx is not None else h_pool
        if q_mode == "all":
            # question rows: nothing hidden while the non-pool tokens still
            # exist; after the cut they are gone for everyone
            return [None if li < hide_from else ("all", h_pool)
                    for li in range(n_layers)]
        if q_mode == "pool":
            # question rows: hide only what is outside the pool
            return [("rows", q_start, h_pool) if li < hide_from
                    else ("all", h_pool) for li in range(n_layers)]
        return [("rows", q_start, h_sel) if li < hide_from
                else ("both", q_start, h_pool, h_sel)
                for li in range(n_layers)]

    def plan_decode(total, full_below=None, keep=None):
        # generated tokens see only the selection, at every layer; keep_idx
        # is read at call time, so a selection made during the prefill
        # (gl_hook) is the one used here. full_below=Lb: layers < Lb read
        # the whole pool instead (decode-range probe); Lb = n_layers is the
        # whole-pool reference
        h_k = vec(total, keep_idx if keep is None else keep)
        if not full_below:
            return [("all", h_k) for _ in range(n_layers)]
        h_p = vec(total, pool_idx)
        return [("all", h_p) if li < full_below else ("all", h_k)
                for li in range(n_layers)]

    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    pos = torch.arange(L, device=dev)[None]
    rgate.install(plan(L))
    pool_sorted = pool_idx.sort().values
    if gl_hook is not None:
        if q_mode == "sel":
            raise ValueError("gl selection needs q_mode pool or all")
        gl_hook.install(vis_start + pool_sorted, L)    # after the gate
    if freeze and fhook is not None and cut < n_layers:
        keep = torch.zeros(n_vis, dtype=torch.bool, device=dev)
        keep[pool_idx] = True
        dropped = vis_start + torch.nonzero(~keep, as_tuple=True)[0]
        fhook.install(cut, dropped, L)
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=pos, use_cache=True)
        if fhook is not None:
            fhook.remove()
        if gl_hook is not None:
            gl_hook.remove()
            sc = gl_hook.scores
            agg = torch.stack([sc[li].float() / sc[li].float().sum().clamp(
                min=1e-12) for li in sorted(sc)]).mean(0)
            keep_idx = pool_sorted[torch.topk(
                agg, min(k_sel, pool_sorted.numel())).indices]
        cache = out.past_key_values
        eos = {tok.eos_token_id}
        eos.discard(None)
        emb = model.get_input_embeddings()
        first = int(out.logits[0, -1].argmax())   # same for every spec

        def fingerprint():
            # the prefill part of every layer's K and V, reduced
            from selection_timing import _cache_layers
            return torch.stack([torch.stack([kk[..., :L, :].float().sum(),
                                             vv[..., :L, :].float().sum()])
                                for kk, vv in _cache_layers(cache)])

        audit = {}

        def audit_hooks():
            # count, per layer, the visual columns the decode row may read
            hs = []
            # rgate.layers are the attention modules; this hook is registered
            # after the gate's, so it sees the mask the gate installed
            for li, attn in enumerate(rgate.layers):

                def mk(i):
                    def pre(_m, args, kwargs):
                        am = kwargs.get("attention_mask")
                        if am is None or am.dim() != 4 or am.shape[2] != 1:
                            return None
                        row = am[0, 0, -1, vis_start:vis_start + n_vis]
                        audit[i] = int((row > torch.finfo(am.dtype).min / 2)
                                       .sum())
                        return None
                    return pre
                hs.append(attn.register_forward_pre_hook(mk(li),
                                                         with_kwargs=True))
            return hs

        def reselect(tok_id, last, m_):
            """diagnostic: the CURRENT decode row's attention over every
            pool key (non-pool visual hidden), per layer, normalised and
            averaged -> a new top-k. Costs an extra forward whose KV is
            cropped away afterwards."""
            from pool_timing import LastRowGrab
            from selection_timing import _cache_layers as _cl
            g_ = LastRowGrab(gl_hook.attns)
            rgate.install(plan_decode(last + 1, n_layers))   # whole pool
            g_.install()
            try:
                model(inputs_embeds=emb(torch.tensor([[tok_id]], device=dev)),
                      attention_mask=m_,
                      position_ids=torch.tensor([[last]], device=dev),
                      past_key_values=cache, use_cache=True)
            finally:
                g_.remove()
            hide = vec(last + 1, pool_idx)                   # non-pool visual
            pabs = vis_start + pool_sorted
            kvs = _cl(cache)
            per = []
            for li, (h, pe) in g_.rows.items():
                fv = gl_hook.scorers[li]
                nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
                q = fv.q(h) if fv.mode == "split" else \
                    fv.qkv(h)[..., :nh * hd]
                q = q.reshape(1, 1, nh, hd).transpose(1, 2)
                if fv.q_norm is not None:
                    q = fv.q_norm(q)
                if pe is not None:
                    q, _ = apply_rope(q, q, pe[0], pe[1])
                kk = repeat_kv(kvs[li][0], nh // nkv).float()
                lg = (q.float() @ kk.transpose(-1, -2)) / hd ** 0.5
                lg[..., hide] = float("-inf")
                a = torch.softmax(lg, dim=-1)[0, :, 0, pabs].sum(0)
                per.append(a / a.sum().clamp(min=1e-12))
            cache.crop(last)                 # drop the scoring token's KV
            agg = torch.stack(per).mean(0)
            return pool_sorted[torch.topk(
                agg, min(keep_idx.numel(), agg.numel())).indices]

        def decode(full_below, do_audit=False):
            mode = full_below if full_below in ("R1", "Rt") else None
            if mode:
                full_below = None
            cur = keep_idx
            ids, last = [], L - 1
            m_ = mask
            nxt = first
            step = 0
            for _ in range(max_new_tokens):
                if nxt in eos:
                    break
                ids.append(nxt)
                last += 1
                m_ = torch.cat(
                    [m_, torch.ones(1, 1, dtype=m_.dtype, device=dev)], 1)
                if mode == "Rt" or (mode == "R1" and step == 0):
                    cur = reselect(nxt, last, m_)
                rgate.install(plan_decode(last + 1, full_below, cur))
                hs = audit_hooks() if (do_audit and step == 0) else []
                try:
                    o = model(inputs_embeds=emb(torch.tensor([[nxt]],
                                                             device=dev)),
                              attention_mask=m_,
                              position_ids=torch.tensor([[last]], device=dev),
                              past_key_values=cache, use_cache=True)
                finally:
                    for h_ in hs:
                        h_.remove()
                step += 1
                nxt = int(o.logits[0, -1].argmax())
            cache.crop(L)          # back to the shared prefill for the next
            return tok.decode(ids, skip_special_tokens=True).strip()

        if decode_specs:
            # one prefill, one selection, one first token; only the layers
            # the generated tokens may read differ between the specs
            if not check:
                return {name: decode(fb) for name, fb in decode_specs}
            fp0, f0 = fingerprint(), rgate.failed
            n_pool, n_k = int(pool_idx.numel()), int(keep_idx.numel())
            fwd = {}
            for name, fb in decode_specs:
                audit.clear()
                fwd[name] = decode(fb, do_audit=True)
                if audit:                       # an answer longer than 1
                    fbn = fb if isinstance(fb, int) else None
                    want = [n_pool if (fbn and li < fbn) else n_k
                            for li in range(n_layers)]
                    got = [audit.get(li) for li in range(n_layers)]
                    if got != want:
                        raise RuntimeError(f"decode probe {name}: layers read "
                                           f"{got}, expected {want}")
                d_fp = float((fingerprint() - fp0).abs().max())
                if d_fp != 0.0:
                    raise RuntimeError(f"decode probe {name}: prefill cache "
                                       f"changed after restore ({d_fp})")
            rev = {name: decode(fb) for name, fb in reversed(decode_specs)}
            if rev != fwd:
                raise RuntimeError(f"decode probe: order changes answers "
                                   f"{fwd} vs {rev}")
            if rgate.failed != f0:
                raise RuntimeError("decode probe: the row gate missed layers")
            return fwd
        return decode(None)
    finally:
        rgate.remove()
        if fhook is not None:
            fhook.remove()


class PDropGate:
    """PyramidDrop-style progressive removal, ranked inside the forward pass.

    At the last layer of each stage, the final prompt token's attention over
    the still-visible visual tokens is computed from that layer's own q/k
    (softmax over every visible key, averaged over heads -- FastV's recipe),
    and only the top `lam` share of them survive into the next stage. From
    then on the dropped tokens are hidden from EVERY row: this is removal,
    as PyramidDrop does it, not masking. Original positions are kept.

    Per-layer hidden sets are recorded during the prefill and replayed while
    decoding, so each generated token sees, at each layer, exactly the
    visual tokens that survived to that layer.
    """

    def __init__(self, layers, scorers):
        self.layers = layers          # attention modules, one per layer
        self.scorers = scorers        # {layer: FastVScorer for that layer}
        self.handles = []
        self.failed = 0

    def install(self, stages, lam, vis_start, n_vis, prefill_len,
                init_hide=None, replay=None):
        """init_hide: visual-span bool [n_vis], tokens hidden from the start
        (a question-agnostic pool removed before the LLM). replay: {layer:
        visual-span bool [n_vis]} recorded on an EARLIER question -- the
        per-layer survivors are reused instead of re-ranked, which is what
        reusing a PyramidDrop-pruned cache for a new question amounts to."""
        self.remove()
        dev = next(self.layers[0].parameters()).device
        self.hide = torch.zeros(prefill_len, dtype=torch.bool, device=dev)
        if init_hide is not None:
            self.hide[vis_start:vis_start + n_vis] = init_hide.to(dev)
        self.replay = replay
        self.vis_span = (vis_start, n_vis)
        self.hide_at = {}
        self.visible_count = {}
        self.decoding = False
        rank_after = {s_ - 1 for s_ in stages}     # last layer of each stage

        def make(i):
            def pre_hook(_m, args, kwargs):
                am = kwargs.get("attention_mask")
                if am is None or am.dim() != 4 or not am.is_floating_point():
                    self.failed += 1
                    return None
                am = am.clone()
                neg = torch.finfo(am.dtype).min
                if am.shape[2] == 1:                      # decoding
                    h = self.hide_at.get(i)
                    if h is not None:
                        full = torch.zeros(am.shape[-1], dtype=torch.bool,
                                           device=am.device)
                        full[:h.numel()] = h
                        am[..., full] = neg
                    kw = dict(kwargs)
                    kw["attention_mask"] = am
                    return (args, kw)

                if self.replay is not None and i in self.replay:
                    self.hide = torch.zeros_like(self.hide)
                    self.hide[vis_start:vis_start + n_vis] = \
                        self.replay[i].to(self.hide.device)
                self.hide_at[i] = self.hide.clone()
                vis_mask = torch.zeros_like(self.hide)
                vis_mask[vis_start:vis_start + n_vis] = True
                self.visible_count[i] = int((vis_mask & ~self.hide).sum())
                am[..., self.hide] = neg
                if self.replay is None and i in rank_after and \
                        i in self.scorers:
                    self._rank(i, args, kwargs, am, vis_mask, lam)
                kw = dict(kwargs)
                kw["attention_mask"] = am
                return (args, kw)
            return pre_hook

        for i, l in enumerate(self.layers):
            self.handles.append(l.register_forward_pre_hook(
                make(i), with_kwargs=True))

    @torch.inference_mode()
    def _rank(self, i, args, kwargs, am, vis_mask, lam):
        fv = self.scorers[i]
        h = args[0] if args else kwargs.get("hidden_states")
        pe = norm_pe(kwargs.get("position_embeddings"))
        B, S, _ = h.shape
        nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
        if fv.mode == "split":
            q, k = fv.q(h), fv.k(h)
        else:
            q, k, _ = fv.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
        q = q.reshape(B, S, nh, hd).transpose(1, 2)
        k = k.reshape(B, S, nkv, hd).transpose(1, 2)
        if fv.q_norm is not None:
            q = fv.q_norm(q)
        if fv.k_norm is not None:
            k = fv.k_norm(k)
        if pe is not None and len(pe) == 2:
            q, k = apply_rope(q, k, pe[0], pe[1])
        k = repeat_kv(k, nh // nkv).float()
        logit = (q[:, :, -1:].float() @ k.transpose(-1, -2)) / hd ** 0.5
        logit = logit[:, :, 0] + am[:, :, -1].float()     # this row's mask
        att = torch.softmax(logit, dim=-1).mean(1)[0]      # [S]
        alive = vis_mask & ~self.hide
        n_alive = int(alive.sum())
        n_keep = max(1, int(round(lam * n_alive)))
        sc = att.masked_fill(~alive, float("-inf"))
        keep = torch.topk(sc, n_keep).indices
        drop = alive.clone()
        drop[keep] = False
        self.hide |= drop

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def qk_states(fv, h, pe):
    """q, k of the layer `fv` scores (its input h, already layer-normed), in
    the model's dtype as eager attention has them: projections, q/k norms,
    rotary with the given phases, keys repeated to the query heads."""
    B, S, _ = h.shape
    nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
    if fv.mode == "split":
        q, k = fv.q(h), fv.k(h)
    else:
        q, k, _ = fv.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
    q = q.reshape(B, S, nh, hd).transpose(1, 2)
    k = k.reshape(B, S, nkv, hd).transpose(1, 2)
    if fv.q_norm is not None:
        q = fv.q_norm(q)
    if fv.k_norm is not None:
        k = fv.k_norm(k)
    if pe is not None and len(pe) == 2:
        q, k = apply_rope(q, k, pe[0], pe[1])
    return q, repeat_kv(k, nh // nkv)


@torch.inference_mode()
def fastv_lastrow_attention(fv, embeds):
    """The attention weights official FastV reads (layer_outputs[1] of layer
    AGG_LAYER-1, eager): matmul in the model dtype, softmax in float32, cast
    back -- only the last query row, the one the official code keeps
    ([-1]). Returns [1, heads, 1, S]."""
    from prune_accuracy import _StopForward
    got = {}

    def pre_hook(_m, args, kwargs):
        got["h"] = (args[0] if args else kwargs["hidden_states"]).detach()
        got["pe"] = norm_pe(kwargs.get("position_embeddings"))
        raise _StopForward

    # original 1-D positions passed explicitly (Qwen: mapped to M-RoPE by the
    # adapter), the positions cut_generate prefills with
    hd_ = fv.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        L = embeds.shape[1]
        fv.model(inputs_embeds=embeds,
                 attention_mask=torch.ones(1, L, dtype=torch.long, device=embeds.device),
                 position_ids=torch.arange(L, device=embeds.device)[None], use_cache=False)
    except _StopForward:
        pass
    finally:
        hd_.remove()
    q, k = qk_states(fv, got["h"], got.get("pe"))
    w = torch.matmul(q[:, :, -1:], k.transpose(2, 3)) * fv.head_dim ** -0.5
    return torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)


def fastv_official_idx(fv, embeds, vis_start, n_vis, k):
    """FastV's official selection (official_select.fastv_select, verbatim) on
    layer fv's last-row attention; visual-span indices, sorted."""
    from official_select import fastv_select
    att = fastv_lastrow_attention(fv, embeds)
    top = fastv_select(att, vis_start, n_vis, k)
    return (top - vis_start).sort().values


class PDropOfficialGate(PDropGate):
    """PyramidDrop as the official code ranks: on ENTERING each stage-start
    layer s, from layer s's own q/k (official pdrop_rank_drop uses
    self.layers[rank_layer] with rank_layer = s), the selection made by the
    official function (official_select.pdrop_select, verbatim) over the
    current reduced sequence; layer s and every later layer then lose the
    dropped tokens. Stage sizes from the official ratio list (relative to the
    ORIGINAL image-token count, int()). Positions stay original (user
    decision), so the scoring rotary is that of the original positions.
    The dropped tokens are hidden from every row (removal), decoding replays
    the per-layer survivors -- the official decoding reads the reduced KV."""

    def __init__(self, layers, scorers, ratio_list):
        super().__init__(layers, scorers)
        self.ratio_list = list(ratio_list)
        self.audit = []

    def install(self, stages, lam, vis_start, n_vis, prefill_len,
                init_hide=None, replay=None):
        self.remove()
        dev = next(self.layers[0].parameters()).device
        self.hide = torch.zeros(prefill_len, dtype=torch.bool, device=dev)
        if init_hide is not None:
            self.hide[vis_start:vis_start + n_vis] = init_hide.to(dev)
        self.replay = replay
        self.vis_span = (vis_start, n_vis)
        self.hide_at, self.visible_count = {}, {}
        self.audit = []
        stage_of = {s_: j for j, s_ in enumerate(stages)}

        def make(i):
            def pre_hook(_m, args, kwargs):
                am = kwargs.get("attention_mask")
                if am is None or am.dim() != 4 or not am.is_floating_point():
                    self.failed += 1
                    return None
                am = am.clone()
                neg = torch.finfo(am.dtype).min
                if am.shape[2] == 1:                      # decoding
                    h = self.hide_at.get(i)
                    if h is not None:
                        full = torch.zeros(am.shape[-1], dtype=torch.bool,
                                           device=am.device)
                        full[:h.numel()] = h
                        am[..., full] = neg
                    kw = dict(kwargs)
                    kw["attention_mask"] = am
                    return (args, kw)
                if self.replay is not None and i in self.replay:
                    self.hide = torch.zeros_like(self.hide)
                    self.hide[vis_start:vis_start + n_vis] = \
                        self.replay[i].to(self.hide.device)
                elif self.replay is None and i in stage_of and i in self.scorers:
                    self._rank_official(i, stage_of[i], args, kwargs)
                self.hide_at[i] = self.hide.clone()
                vis_mask = torch.zeros_like(self.hide)
                vis_mask[vis_start:vis_start + n_vis] = True
                self.visible_count[i] = int((vis_mask & ~self.hide).sum())
                am[..., self.hide] = neg
                kw = dict(kwargs)
                kw["attention_mask"] = am
                return (args, kw)
            return pre_hook

        for i, l in enumerate(self.layers):
            self.handles.append(l.register_forward_pre_hook(
                make(i), with_kwargs=True))

    @torch.inference_mode()
    def _rank_official(self, i, cur_num, args, kwargs):
        from official_select import pdrop_select, pdrop_stage_sizes
        vis_start, n_vis = self.vis_span
        h = args[0] if args else kwargs.get("hidden_states")
        q, k = qk_states(self.scorers[i], h, norm_pe(kwargs.get("position_embeddings")))
        seq = torch.nonzero(~self.hide, as_tuple=True)[0]      # current (reduced) sequence
        alive = seq[(seq >= vis_start) & (seq < vis_start + n_vis)]
        image_tokens, keep_length = pdrop_stage_sizes(self.ratio_list, cur_num, [n_vis])
        assert image_tokens[0] == alive.numel(), (image_tokens, alive.numel())
        n_seq = seq.numel()
        cq, ck = q[0][:, seq], k[0][:, seq]                   # [heads, seq, head_dim]
        # the official additive causal mask, read only at the last prompt row,
        # whose causal row is all zeros: one zero row, expanded
        mask = torch.zeros(1, 1, n_seq, dtype=cq.dtype, device=cq.device).expand(1, n_seq, n_seq)
        prompt_len = [n_seq - image_tokens[0]]
        top = pdrop_select(cq, cq, ck, mask, self.scorers[i].head_dim, prompt_len,
                           image_tokens, keep_length, vis_start)
        kept = alive[top - vis_start]                           # original sequence indices
        drop = torch.zeros_like(self.hide)
        drop[alive] = True
        drop[kept] = False
        self.hide |= drop
        self.audit.append({"layer": i, "stage": cur_num, "alive": int(alive.numel()),
                           "kept": int(kept.numel())})


def pdrop_lambda(stages, n_layers, target):
    """lambda making the layer-averaged visible share equal `target`.

    Stage j spans [s_j, s_{j+1}) and keeps lam**j of the tokens, so the
    average is sum_j len_j * lam**j / n_layers -- monotone in lam, solved by
    bisection. Returns None when even lam -> 0 overshoots (the first stage
    alone already exceeds the target).
    """
    bounds = [0] + list(stages) + [n_layers]
    lens = [bounds[j + 1] - bounds[j] for j in range(len(bounds) - 1)]

    def avg(lam):
        return sum(L_ * lam ** j for j, L_ in enumerate(lens)) / n_layers

    if avg(0.0) > target + 1e-9:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if avg(mid) < target else (lo, mid)
    return (lo + hi) / 2


def pdrop_lambda_final(stages, start_share, target):
    """lambda making the LAST stage keep `target` of all visual tokens,
    starting from `start_share` (1.0, or the pool share)."""
    if target >= start_share:
        return 1.0
    return (target / start_share) ** (1.0 / len(stages))


@torch.inference_mode()
def pdrop_generate(model, tok, pgate, stages, lam, embeds, vis_start, n_vis,
                   max_new_tokens, init_hide=None, replay=None):
    dev = embeds.device
    L = embeds.shape[1]
    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    pgate.install(stages, lam, vis_start, n_vis, L, init_hide=init_hide,
                  replay=replay)
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=torch.arange(L, device=dev)[None],
                    use_cache=True)
        counts = dict(pgate.visible_count)
        # per-layer visual survivors of this prefill, for replay on later
        # questions about the same image
        kept_vis = {li: h[vis_start:vis_start + n_vis].clone()
                    for li, h in pgate.hide_at.items()}
        cache = out.past_key_values
        eos = {tok.eos_token_id}
        eos.discard(None)
        emb = model.get_input_embeddings()
        ids, last = [], L - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask,
                        position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        pgate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip(), counts, \
        kept_vis


class ColSumHook:
    """Per-layer question-to-visual attention mass during the prefill.

    SparseVILA scores each cached visual token by the aggregate attention the
    query's tokens pay it, computed alongside the prefill, and selects in
    every layer separately. Here each attention layer's pre-hook recomputes
    that layer's q/k from its own input (FastV's projections, RoPE from the
    position ids actually passed), takes a causal softmax for the question
    rows over every key, and sums the mass landing on the visual columns
    over question rows and heads -- a column sum of the attention map.
    The hook only reads; the prefill itself runs dense and unchanged.
    """

    def __init__(self, attns, scorers):
        self.attns = attns
        self.scorers = scorers
        self.handles = []

    def install(self, q_start, vis_lo, vis_hi, prefill_len):
        self.remove()
        self.scores = {}
        self.last = {}
        self.rows_mass = {}

        def make(i):
            fv = self.scorers[i]

            def pre_hook(_m, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                if h is None or h.shape[1] != prefill_len:
                    return None
                pe = norm_pe(kwargs.get("position_embeddings"))
                B, S, _ = h.shape
                nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
                if fv.mode == "split":
                    q, k = fv.q(h), fv.k(h)
                else:
                    q, k, _ = fv.qkv(h).split([nh * hd, nkv * hd, nkv * hd],
                                              -1)
                q = q.reshape(B, S, nh, hd).transpose(1, 2)
                k = k.reshape(B, S, nkv, hd).transpose(1, 2)
                if fv.q_norm is not None:
                    q = fv.q_norm(q)
                if fv.k_norm is not None:
                    k = fv.k_norm(k)
                if pe is not None and len(pe) == 2:
                    q, k = apply_rope(q, k, pe[0], pe[1])
                k = repeat_kv(k, nh // nkv).float()
                qq = q[:, :, q_start:].float()             # question rows
                logit = (qq @ k.transpose(-1, -2)) / hd ** 0.5
                rows = torch.arange(q_start, S, device=h.device)[:, None]
                cols = torch.arange(S, device=h.device)[None, :]
                logit = logit.masked_fill(cols > rows, float("-inf"))
                att = torch.softmax(logit, dim=-1)
                vis_att = att[..., vis_lo:vis_hi]           # [B,H,nq,nv]
                # all question rows, summed over rows and heads
                self.scores[i] = vis_att.sum(dim=(1, 2))[0]
                # per question row, summed over heads: [n_rows, n_vis] --
                # lets the row set and row weighting be chosen afterwards
                self.rows_mass[i] = vis_att.sum(dim=1)[0]
                # the last prompt row only -- FastV's query
                self.last[i] = vis_att[:, :, -1].sum(dim=1)[0]
                return None
            return pre_hook

        for i, l in enumerate(self.attns):
            self.handles.append(l.register_forward_pre_hook(
                make(i), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.inference_mode()
def _norm(x):
    x = x.float()
    return x / x.sum().clamp(min=1e-12)


def signal_scores(chook, signal, fastv_layer):
    """One shared score vector over the pool.

    signal = <layers><rows>:
      f? -> the FastV layer only;  g? -> every layer, each normalised then
      averaged;  p? -> every layer, but selected per layer (handled in
      svila_generate, not here)
      ?l -> the last prompt row;   ?a -> every question row, summed
    """
    src = chook.last if signal[1] == "l" else chook.scores
    if signal[0] == "f":
        return _norm(src[fastv_layer])
    return torch.stack([_norm(src[li]) for li in sorted(src)]).mean(0)


def audit_gate(model, cache, mask, last, nxt, n_pre_vis, n_vis_span, n_layers):
    """Run ONE decode step with attention weights returned and report, per
    layer, how many visual keys receive any attention and how much mass
    lands on the visual keys that should be blocked. Read-only: the step's
    cache is discarded."""
    import copy
    dev = mask.device
    emb = model.get_input_embeddings()
    c2 = copy.deepcopy(cache)
    m2 = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
    o = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
              attention_mask=m2,
              position_ids=torch.tensor([[last + 1]], device=dev),
              past_key_values=c2, use_cache=True, output_attentions=True)
    lo, hi = n_pre_vis, n_pre_vis + n_vis_span
    counts, mass = [], []
    for a in (o.attentions or []):
        if a is None:
            continue
        v = a[0, :, -1, lo:hi].float()                 # [H, n_vis_span]
        counts.append(int((v.max(0).values > 1e-9).sum()))
        mass.append(float(v.sum(-1).mean()))
    return counts, mass


@torch.inference_mode()
def svila_generate(model, tok, rgate, chook, n_layers, prefix, vis, suffix,
                   pool_idx, k, renumber, per_layer, max_new_tokens, **kw):
    """renumber=True on Qwen: SparseVILA's compact M-RoPE grid (see
    MRopeAdapter.compact_on); otherwise unchanged."""
    ad = getattr(model, "_mrope_adapter", None)
    if not renumber or ad is None:
        return _svila_generate(model, tok, rgate, chook, n_layers, prefix,
                               vis, suffix, pool_idx, k, renumber, per_layer,
                               max_new_tokens, **kw)
    ad.compact_on(prefix.shape[0], pool_idx, vis.shape[0])
    try:
        return _svila_generate(model, tok, rgate, chook, n_layers, prefix,
                               vis, suffix, pool_idx, k, renumber, per_layer,
                               max_new_tokens, **kw)
    finally:
        ad.compact_off()


def _svila_generate(model, tok, rgate, chook, n_layers, prefix, vis, suffix,
                    pool_idx, k, renumber, per_layer, max_new_tokens,
                    signal=None, fastv_layer=2, audit=None, mmr_lambda=1.0,
                    mmr_pool=2.0, rows_upto=None, row_norm=False):
    """SparseVILA as described: pool removed before the LLM, the question
    prefilled densely against the pool, then k visual tokens kept for
    decoding -- chosen per layer (per_layer=True, the paper) or as one set
    shared by all layers (the ablation that isolates that choice).

    renumber=True gives the kept tokens contiguous positions, as the paper
    does for unified RoPE; renumber=False keeps their original positions,
    as our method does.
    """
    dev = vis.device
    pool_sorted = pool_idx.sort().values
    n_pre, n_pool, n_suf = prefix.shape[0], pool_sorted.numel(), \
        suffix.shape[0]
    n_vis = vis.shape[0]
    embeds = torch.cat([prefix, vis.index_select(0, pool_sorted), suffix],
                       0)[None]
    L = embeds.shape[1]
    if renumber:
        pos = torch.arange(L, device=dev)
    else:
        pos = torch.cat([torch.arange(n_pre, device=dev),
                         n_pre + pool_sorted,
                         n_pre + n_vis + torch.arange(n_suf, device=dev)])
    q_start = n_pre + n_pool
    chook.install(q_start, n_pre, n_pre + n_pool, L)
    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=pos[None], use_cache=True)
    finally:
        chook.remove()
    sc = chook.scores
    k = min(k, n_pool)
    if signal == "gm":
        # all-layer last-row relevance, then the redundancy penalty over
        # the pool's projector features; lambda is the dev-fixed value
        rel = rank_norm(signal_scores(chook, "gl", fastv_layer))
        shared = mmr_select(rel, vis.index_select(0, pool_sorted), k,
                            mmr_lambda, mmr_pool)
        keep = {li: shared for li in range(n_layers)}
    elif signal is not None and signal[0] == "p":
        # per-layer top-k from the chosen rows' attention in that layer
        src = chook.last if signal[1] == "l" else chook.scores
        keep = {li: torch.topk(src[li].float(), k).indices
                for li in range(n_layers) if li in src}
    elif signal is not None:
        shared = torch.topk(signal_scores(chook, signal, fastv_layer),
                            k).indices
        keep = {li: shared for li in range(n_layers)}
    elif per_layer and (rows_upto is not None or row_norm):
        # SparseVILA fidelity grid: which question rows count, and whether
        # each row's visual mass is normalised before rows are summed
        keep = {}
        for li in range(n_layers):
            if li not in chook.rows_mass:
                continue
            M = chook.rows_mass[li].float()
            if rows_upto is not None:
                M = M[:max(1, rows_upto)]
            if row_norm:
                M = M / M.sum(-1, keepdim=True).clamp(min=1e-12)
            keep[li] = torch.topk(M.sum(0), k).indices
    elif per_layer:
        keep = {li: torch.topk(sc[li].float(), k).indices
                for li in range(n_layers) if li in sc}
    else:
        agg = torch.stack([sc[li].float() / sc[li].float().sum().clamp(
            min=1e-12) for li in sorted(sc)]).mean(0)
        shared = torch.topk(agg, k).indices
        keep = {li: shared for li in range(n_layers)}

    def plan(total):
        spec = []
        for li in range(n_layers):
            h = torch.zeros(total, dtype=torch.bool, device=dev)
            h[n_pre:n_pre + n_pool] = True
            if li in keep:
                h[n_pre + keep[li]] = False
            spec.append(("all", h))
        return spec

    cache = out.past_key_values
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    ids, last = [], int(pos[-1])
    nxt = int(out.logits[0, -1].argmax())
    if audit is not None:
        rgate.install(plan(mask.shape[1] + 1))
        try:
            cnt, ms = audit_gate(model, cache, mask, last, nxt, n_pre,
                                 n_pool, n_layers)
        finally:
            rgate.remove()
        audit.append({"k": k, "n_pool": n_pool, "visible": cnt,
                      "vis_mass": ms})
    try:
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            rgate.install(plan(mask.shape[1]))
            out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask,
                        position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        rgate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip()


@torch.inference_mode()
def cut_generate(model, tok, gate, n_layers, cut, embeds, vis_start, n_vis,
                 keep_idx, max_new_tokens):
    """Single-pass prefill and decode with the dropped keys hidden from
    every row at layers >= cut. Layers below the cut see everything, both
    during prefill and for each generated token, as FastV's cache does."""
    dev = embeds.device
    L = embeds.shape[1]

    def hide_vec(total):
        h = torch.zeros(total, dtype=torch.bool, device=dev)
        h[vis_start:vis_start + n_vis] = True
        h[vis_start + keep_idx] = False
        return h

    def plan(total):
        h = hide_vec(total)
        return [None if li < cut else h for li in range(n_layers)]

    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    pos = torch.arange(L, device=dev)[None]
    gate.install(plan(L))
    try:
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=pos, use_cache=True)
        cache = out.past_key_values
        eos = {tok.eos_token_id}
        eos.discard(None)
        emb = model.get_input_embeddings()
        ids, last = [], L - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new_tokens):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            total = last + 1
            gate.install(plan(total))
            mask = torch.cat(
                [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask,
                        position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        gate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip()


@torch.inference_mode()
def removal_generate(model, tok, prefix, vis_embeds, suffix, keep_idx,
                     max_new_tokens):
    """Tokens removed before the LLM, positions renumbered."""
    dev = vis_embeds.device
    embeds = torch.cat([prefix, vis_embeds.index_select(0, keep_idx),
                        suffix], 0)[None]
    L = embeds.shape[1]
    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    out = model(inputs_embeds=embeds, attention_mask=mask,
                position_ids=torch.arange(L, device=dev)[None],
                use_cache=True)
    cache = out.past_key_values
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    ids, last = [], L - 1
    nxt = int(out.logits[0, -1].argmax())
    for _ in range(max_new_tokens):
        if nxt in eos:
            break
        ids.append(nxt)
        last += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last]], device=dev),
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
    return tok.decode(ids, skip_special_tokens=True).strip()


# ==========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--attn", default="eager",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--fastv-layer", type=int, default=2)
    ap.add_argument("--cut-layers", default="2",
                    help="FastV-style cuts: the question also sees every "
                         "token below the cut. Only 2 is FastV as published; "
                         "deeper cuts hand the question extra budget and do "
                         "not compare with the other variants")
    ap.add_argument("--vcut-layers", default="0,4,8,14,20,28",
                    help="cuts of the visual tokens only, the question held "
                         "to the selection at every layer. 28 must match "
                         "'ours'")
    ap.add_argument("--ratios", default="0.25,0.1")
    ap.add_argument("--pool-ratios", default="",
                    help="CLS pool sizes as a share of the visual tokens, "
                         "e.g. 0.33,0.5; empty skips the pooled variants")
    ap.add_argument("--svila", default="",
                    help="SparseVILA-style runs as comma-separated pool "
                         "shares kept before the LLM, e.g. 0.5,0.55 (the "
                         "paper uses prefill sparsity .45 -> 0.55 for "
                         "InternVL3.5). Decode keeps each --ratios share of "
                         "ALL visual tokens, chosen inside the pool")
    ap.add_argument("--svila-decode-of", default="image", choices=["image", "pool"],
                    help="what the decode share (--ratios) is a share of: image (all visual tokens, the "
                         "original reimplementation, variants svila<p>) or pool (the visual tokens kept "
                         "in the cache after the prefill, as the SparseVILA paper defines decoding "
                         "sparsity; variants svila<p>pf)")
    ap.add_argument("--svila-variants", default="paper",
                    help="paper (renumbered positions, per-layer "
                         "selection), origpos (original positions, "
                         "per-layer), shared (renumbered, one set for all "
                         "layers); comma-separate")
    ap.add_argument("--recv-block", type=int, default=None,
                    help="Qwen-VL only: vision block the pool signal reads "
                         "(absolute index, e.g. 23 or 15; default = last "
                         "full-attention block)")
    ap.add_argument("--decode-probe", default="",
                    help="layers Lb for decode-range probes on the K=0 "
                         "gl/pool path (e.g. 23): from ONE prefill, decode "
                         "with A = k at every layer, B = whole pool below Lb "
                         "and k above, C = whole pool at every layer")
    ap.add_argument("--vis-score", default="cls", choices=["cls", "recv"],
                    help="vision-encoder pool signal for towers with a CLS "
                         "token: cls (the CLS row's attention) or recv (the "
                         "mean attention each patch receives from the other "
                         "patches). Variant names gain 'rcv'")
    ap.add_argument("--pool-source", default="cls",
                    choices=["cls", "divprune", "vispruner"],
                    help="how the question-agnostic pool of the K=0 path is "
                         "chosen: cls (top [CLS] attention), divprune "
                         "(diversity), vispruner (half importance, half "
                         "diversity). Variant names gain the source tag")
    ap.add_argument("--decode-reselect", action="store_true",
                    help="with --decode-probe: also R1 (re-select k once at "
                         "the first decode step from that row's attention "
                         "over the whole pool) and Rt (re-select every "
                         "step). Diagnostic: the re-selection reads every "
                         "pool key")
    ap.add_argument("--decode-probe-check", action="store_true",
                    help="smoke-test the probes: audit the visual columns "
                         "each layer reads, the restored prefill cache, and "
                         "order independence; any mismatch raises")
    ap.add_argument("--early-layers", default="",
                    help="question-aware selection inside the prefill: read "
                         "the last prompt row's image attention over layers "
                         "< L, keep the top k, and hide the rest from layer "
                         "L on (e.g. 4,8,14)")
    ap.add_argument("--vis-ffn-skip", default="",
                    help="first turn (early selection) only: image rows "
                         "bypass the FFN in layers a-b (inclusive, below L); "
                         "variant names get 'f<a>-<b>'")
    ap.add_argument("--pool-adaptive-eps", type=float, default=0.0,
                    help="front-stage adaptive rule (InternVL): if removing "
                         "the blank tokens (edge density < eps) alone leaves "
                         "at most the pool budget, the pool is exactly the "
                         "non-blank tokens; otherwise the CLS top. Applies to "
                         "the K=0 pools and the early pool; variant names get "
                         "'ad'")
    ap.add_argument("--early-pool", type=float, default=0.0,
                    help="apply a CLS top-p pool before the LLM first (e.g. "
                         "0.5); the early selection then picks k inside it")
    ap.add_argument("--early-signal", default="avg,single",
                    help="avg (mean over layers < L) and/or single "
                         "(layer L-1 only)")
    ap.add_argument("--pool-construct", default="",
                    help="K=0 pool constructions to compare, comma-"
                         "separated: base (CLS top-50%%), cov (CLS + "
                         "spatial coverage), ml (multi-layer CLS rank "
                         "average), ctx (CLS top-50%% + m context tokens)")
    ap.add_argument("--pc-pool", type=float, default=0.5)
    ap.add_argument("--pc-cov-frac", type=float, default=0.2)
    ap.add_argument("--pc-ml-layers", default="12",
                    help="extra ViT blocks averaged with the penultimate")
    ap.add_argument("--pc-sp", default="2,4",
                    help="block sizes (LLM-token grid) for 'sp' spatial "
                         "context tokens")
    ap.add_argument("--pc-ctx", default="16,64,256",
                    help="numbers of context tokens for 'ctx'")
    ap.add_argument("--qa", default="",
                    help="question-agnostic pre-LLM baselines, comma-"
                         "separated: fastervlm, divprune, vispruner, "
                         "visionzip. Each keeps k (= --ratios share of all "
                         "visual tokens) chosen once per image; question and "
                         "answer both see only those k")
    ap.add_argument("--svila-rows", default="all",
                    help="SparseVILA fidelity: which question rows score the "
                         "pool -- all (the whole suffix, template included) "
                         "and/or user (up to the last <|im_end|>: the "
                         "question and answer instruction, no assistant "
                         "header)")
    ap.add_argument("--svila-weight", default="raw",
                    help="raw (sum each row's attention probabilities) and/or "
                         "norm (normalise each row's visual mass to 1 first)")
    ap.add_argument("--svila-signals", default="",
                    help="selection-signal grid on the SparseVILA path "
                         "(pool removed, original positions, question over "
                         "the pool, no diversity): fl FastV layer + last "
                         "row, fa FastV layer + all question rows, gl all "
                         "layers + last row, ga all layers + all rows -- "
                         "these four share one set across layers; pl / pa "
                         "select per layer from the last row / all rows")
    ap.add_argument("--audit-gate", type=int, default=0,
                    help="for the first N questions, run one decode step "
                         "with attention weights and report per-layer "
                         "visible visual keys and their mass")
    ap.add_argument("--oracle-coverage", action="store_true",
                    help="record, for every pooled row, how much of the "
                         "answer's evidence the pool and the selection "
                         "contain. Evidence = the top --oracle-top visual "
                         "tokens by the gold answer's attention under "
                         "teacher forcing -- a proxy, not ground truth")
    ap.add_argument("--oracle-top", type=int, default=32)
    ap.add_argument("--oracle-rows", default="predict",
                    choices=["predict", "input"],
                    help="whose attention defines the evidence proxy: "
                         "'predict' = the rows that PREDICT each answer "
                         "token (the model has not yet seen it), 'input' = "
                         "the rows where the answer token is fed in (it "
                         "already has). Fixed for the whole run")
    ap.add_argument("--pdrop-pool", type=float, default=0.0,
                    help="start PyramidDrop from a CLS top-p pool removed "
                         "before the LLM (e.g. 0.5), the same pool as K=0")
    ap.add_argument("--pdrop-match", default="avg",
                    help="avg: layer-averaged visible share = budget; "
                         "final: last stage keeps the budget (final-k "
                         "matched); oursL (e.g. ours23): same prefill "
                         "compute as our L selection at layer L. "
                         "Comma-separated for several")
    ap.add_argument("--fastv-official", default="",
                    help="FastV as the official code (variants fastv_k<K>): rank by layer K-1's "
                         "last-row attention with the official selection lines "
                         "(official_select.fastv_select), drop from layer K (cut_generate); "
                         "keeps each --ratios share. Comma-separated K, e.g. 2")
    ap.add_argument("--fastv-reuse", action="store_true",
                    help="with --fastv-official: also <variant>_reuse, every question of an image "
                         "answered with the FIRST question's selection (a reused pruned cache)")
    ap.add_argument("--pdrop-official", default="",
                    help="PyramidDrop ranked as the official code (variants pdropo<s0>_<tag>): "
                         "';'-separated 'stage layers:ratio list', e.g. '7,14,21:0.5,0.25,0.125' "
                         "(ratios of the ORIGINAL image tokens kept from each stage on, the "
                         "official image_token_ratio_list); --pdrop-reuse adds _reuse")
    ap.add_argument("--vz-dominant", type=float, default=None,
                    help="VisionZip dominant share of the kept tokens (default 0.85; Qwen2.5-VL "
                         "official 65%%+5%% is 0.929)")
    ap.add_argument("--vz-merge", default="official", choices=["official", "mean"],
                    help="VisionZip contextual merge: official (target + mean of the others, the official "
                         "lines) or mean (the pre-2026-10-27 reimplementation)")
    ap.add_argument("--no-ours-mask", action="store_true",
                    help="skip the 'ours' variant (masked answer over the FastV top-k, an earlier comparison)")
    ap.add_argument("--no-dense", action="store_true",
                    help="skip no_prune (Dense); pair with the Dense of an earlier run on the same questions "
                         "(e.g. mt25_* / qpv_*: same images, questions, prompts and answers, checked 2026-10-27)")
    ap.add_argument("--no-prune-seq", action="store_true",
                    help="skip the prune_seq variant (FastV-scored removal before the LLM)")
    ap.add_argument("--pdrop-reuse", action="store_true",
                    help="also: later questions reuse the FIRST question's "
                         "per-layer survivors (a reused pruned cache)")
    ap.add_argument("--pdrop", default="",
                    help="PyramidDrop baselines, ';'-separated schedules of "
                         "stage-start layers, each optionally ':lam'. "
                         "'7,14,21:0.5' is the even 4-stage split with the "
                         "paper's ratio; '2,8,16' with no lam solves lam so "
                         "the layer-averaged visual share equals each keep "
                         "ratio. Confirm the stage layers against the "
                         "official config before reporting")
    ap.add_argument("--freeze", default="none",
                    help="dropped tokens past the pool cut: none (hidden "
                         "from layer K, the plain cut), boundary (stale K/V "
                         "for one layer), all (stale K/V to the last layer); "
                         "comma-separate to run several")
    ap.add_argument("--cls-layer", default="last",
                    help="ViT block whose CLS attention forms the pool: "
                         "'last' (InternVL feeds the LLM from it) or 'pen' "
                         "(penultimate, FasterVLM/VisPruner's choice for "
                         "LLaVA); 'last,pen' runs both. Words, not -1/-2: "
                         "argparse reads a value starting with '-' as a new "
                         "option unless written --cls-layer=-1,-2")
    ap.add_argument("--cls-agg", default="mean",
                    help="how each 2x2 patch group's CLS scores combine for "
                         "the pool: mean, max, or both as 'mean,max'")
    ap.add_argument("--pool-select", default="fastv",
                    help="how the selection is made inside the pool: fastv "
                         "(top-k), mmr (FastV + redundancy penalty), bmmr "
                         "(CLS/FastV blend + penalty); comma-separate to "
                         "run several")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="CLS weight in the bmmr blend (fixed on dev)")
    ap.add_argument("--mmr-lambda", type=float, default=1.0,
                    help="redundancy penalty (fixed on dev)")
    ap.add_argument("--mmr-pool", type=float, default=2.0)
    ap.add_argument("--q-mode", default="sel",
                    help="what the question sees while prefilled: sel (the "
                         "selection), pool (the whole pool, SparseVILA-"
                         "style), or both as 'sel,pool'")
    ap.add_argument("--pool-layers", default="0,2,14,28",
                    help="layer from which tokens outside the pool are "
                         "dropped for every row")
    ap.add_argument("--t-full", type=float, default=242.0,
                    help="measured prefill of every token through every "
                         "layer (ms), for the cost column")
    ap.add_argument("--t-reduced", type=float, default=74.0,
                    help="measured prefill of the survivors only (ms)")
    ap.add_argument("--limit-images", type=int, default=150)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--out", default="fastv_cut.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    cuts = [int(c) for c in args.cut_layers.split(",") if c.strip()]
    vcuts = [int(c) for c in args.vcut_layers.split(",") if c.strip()]
    pool_ratios = [float(p) for p in args.pool_ratios.split(",")
                   if p.strip()]
    # 'last' means the model's own depth (never cut): 28 for InternVL3-8B,
    # 36 for InternVL3.5-8B (Qwen3-8B); resolved once the model is loaded
    _pl_raw = [c.strip() for c in args.pool_layers.split(",") if c.strip()]
    pool_layers = [int(c) for c in _pl_raw if c != "last"]
    cls_aggs = [a.strip() for a in args.cls_agg.split(",") if a.strip()]
    pdrops = []
    for spec in [x.strip() for x in args.pdrop.split(";") if x.strip()]:
        sl, _, lm = spec.partition(":")
        st = [int(v) for v in sl.split(",") if v.strip()]
        pdrops.append((st, float(lm) if lm else None))
    freezes = [f.strip() for f in args.freeze.split(",") if f.strip()]
    qa_methods = [m.strip() for m in args.qa.split(",") if m.strip()]
    pcons = [m.strip() for m in args.pool_construct.split(",") if m.strip()]
    for m in pcons:
        if m not in ("base", "cov", "ml", "ctx", "sp", "size"):
            raise SystemExit(f"unknown --pool-construct {m}")
    pc_ml_layers = [int(x) for x in args.pc_ml_layers.split(",")
                    if x.strip()]
    pc_ctx = [int(x) for x in args.pc_ctx.split(",") if x.strip()]
    pc_sp = [int(x) for x in args.pc_sp.split(",") if x.strip()]
    dprobes = [int(x) for x in args.decode_probe.split(",") if x.strip()]
    early_layers = [int(x) for x in args.early_layers.split(",")
                    if x.strip()]
    early_sigs = [x.strip() for x in args.early_signal.split(",")
                  if x.strip()]
    for x in early_sigs:
        if x not in ("avg", "single"):
            raise SystemExit(f"unknown --early-signal {x}")
    for m in qa_methods:
        if m not in QA_METHODS:
            raise SystemExit(f"unknown --qa {m}")
    svila_pools = [float(x) for x in args.svila.split(",") if x.strip()]
    svila_vars = [x.strip() for x in args.svila_variants.split(",")
                  if x.strip()]
    svila_sigs = [x.strip() for x in args.svila_signals.split(",")
                  if x.strip()]
    svila_rows = [x.strip() for x in args.svila_rows.split(",") if x.strip()]
    svila_wts = [x.strip() for x in args.svila_weight.split(",") if x.strip()]
    for x in svila_rows:
        if x not in ("all", "user"):
            raise SystemExit(f"unknown --svila-rows {x}")
    for x in svila_wts:
        if x not in ("raw", "norm"):
            raise SystemExit(f"unknown --svila-weight {x}")
    for x in svila_sigs:
        if x not in ("fl", "fa", "gl", "ga", "pl", "pa", "gm"):
            raise SystemExit(f"unknown --svila-signals {x}")
    audits = []
    n_audited = [0]
    for x in svila_vars:
        if x not in ("paper", "origpos", "shared"):
            raise SystemExit(f"unknown --svila-variants {x}")
    for f in freezes:
        if f not in ("none", "boundary", "all"):
            raise SystemExit(f"unknown --freeze {f}")
    _names = {"last": -1, "pen": -2, "-1": -1, "-2": -2}
    cls_layers = []
    for x in [x.strip() for x in args.cls_layer.split(",") if x.strip()]:
        if x in _names:
            cls_layers.append(_names[x])
        elif x.lstrip("-").isdigit():
            cls_layers.append(int(x))           # a block index
        else:
            raise SystemExit("--cls-layer takes last, pen or a block index")
    if args.vis_score != "cls":
        import prune_accuracy as _pa
        _pa.VIS_SCORE = args.vis_score
    q_modes = [m.strip() for m in args.q_mode.split(",") if m.strip()]
    pool_sels = [m.strip() for m in args.pool_select.split(",") if m.strip()]
    for m in pool_sels:
        if m not in ("fastv", "mmr", "bmmr", "gl"):
            raise SystemExit(f"unknown --pool-select {m}")
    for m in q_modes:
        if m not in ("sel", "pool", "all"):
            raise SystemExit(f"unknown --q-mode {m}")
    for a in cls_aggs:
        if a not in ("mean", "max"):
            raise SystemExit(f"unknown --cls-agg {a}")
    ratios = [float(r) for r in args.ratios.split(",")]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    if args.attn != "eager":
        print("  [!] per-layer gating is unreliable without --attn eager")
    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=lnx.load_dtype(args.model), device_map="cuda",
        attn_implementation=args.attn).eval()
    install_qwen(model, processor)
    if args.recv_block is not None:
        import prune_accuracy as _pa
        _pa.RECV_BLOCK = args.recv_block
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    lk = resolve_logits_kwarg(model)

    _p, llm = find_first(model, LLM_PATHS)
    _lp, layers = find_layers(llm)
    attns = [find_attn(l) for l in layers]
    n_layers = len(attns)
    if args.vis_ffn_skip:
        global VIS_SKIP
        from vis_ffn_skip import VisFFNSkip
        VIS_SKIP = VisFFNSkip(list(layers), args.vis_ffn_skip)
    gate = PerLayerGate(attns)
    rgate = RowGate(attns)
    fhook = FreezeHook(list(layers))
    glhook = None
    if "gl" in pool_sels or pcons or early_layers:
        gsc = {li: FastVScorer(model, li, verbose=False)
               for li in range(len(attns))}
        glhook = GatedLastRow(attns, gsc)
    chook = None
    if svila_pools:
        colsc = {}
        for li in range(len(attns)):
            sc_ = FastVScorer(model, li, verbose=False)
            if not sc_.ok:
                raise SystemExit(f"no scorer for layer {li}")
            colsc[li] = sc_
        chook = ColSumHook(attns, colsc)
    orc = None
    if args.oracle_coverage:
        orc = OracleScorer(model, "mean", verbose=True)
        if not orc.ok:
            raise SystemExit("oracle scorer unavailable")
    pgate = None
    if pdrops:
        need = sorted({s_ - 1 for st, _ in pdrops for s_ in st})
        pscorers = {}
        for li in need:
            sc_ = FastVScorer(model, li, verbose=False)
            if not sc_.ok:
                raise SystemExit(f"no scorer for layer {li}")
            pscorers[li] = sc_
        pgate = PDropGate(attns, pscorers)
        for st, lm in pdrops:
            print(f"  pyramiddrop: stages start at {st}, "
                  f"lambda={'auto (budget-matched)' if lm is None else lm}")
    fv = FastVScorer(model, args.fastv_layer, verbose=True)
    if not fv.ok:
        raise SystemExit("FastV scorer unavailable")
    global VZ_DOMINANT, VZ_MERGE
    VZ_MERGE = args.vz_merge
    if args.vz_dominant is not None:
        VZ_DOMINANT = args.vz_dominant
    fvo = {}                     # official FastV: K -> scorer of layer K-1
    for K_ in [int(x) for x in args.fastv_official.split(",") if x.strip()]:
        fvo[K_] = FastVScorer(model, K_ - 1, verbose=False)
        if not fvo[K_].ok:
            raise SystemExit(f"no scorer for layer {K_ - 1}")
        print(f"  fastv official: rank at layer {K_ - 1} (last row, head mean), drop from {K_}")
    pdo = []                     # official PyramidDrop: (stages, ratio list, tag, gate)
    for spec in [x.strip() for x in args.pdrop_official.split(";") if x.strip()]:
        sl, _, rl = spec.partition(":")
        st = [int(v) for v in sl.split(",") if v.strip()]
        rl = [float(v) for v in rl.split(",") if v.strip()]
        assert len(rl) == len(st), spec
        sc_o = {}
        for li in st:
            sc_o[li] = FastVScorer(model, li, verbose=False)
            if not sc_o[li].ok:
                raise SystemExit(f"no scorer for layer {li}")
        tag = f"pdropo{st[0]}_" + "_".join(f"{int(round(v * 1000))}" for v in rl)
        pdo.append((st, [1.0] + rl, tag, PDropOfficialGate(attns, sc_o, [1.0] + rl)))
        print(f"  pyramiddrop official: rank on entering layers {st}, keep {rl} of the image ({tag})")
    cls = None
    clss = {}
    if pool_ratios or svila_pools or qa_methods or pcons or \
            args.early_pool > 0:          # the early pool needs CLS scores too
        for x in cls_layers:
            c_ = make_pool_scorer(model, verbose=True, layer_index=x)
            if not c_.ok:
                raise SystemExit("pooled variants need a CLS scorer; "
                                 "LLaVA-NeXT does not have one here")
            clss[x] = c_
        cls = clss[cls_layers[0]]
    pc_ml_scorers = {}
    if "ml" in pcons:
        for L_ in pc_ml_layers:
            c_ = ClsScorer(model, verbose=True, layer_index=L_)
            if not c_.ok:
                raise SystemExit(f"no CLS scorer for ViT block {L_}")
            pc_ml_scorers[L_] = c_
    cuts = [c for c in cuts if 0 < c < n_layers]
    vcuts = [c for c in vcuts if 0 <= c <= n_layers]
    if "last" in _pl_raw:
        pool_layers = sorted(set(pool_layers + [n_layers]))
    pool_layers = [c for c in pool_layers if 0 <= c <= n_layers]
    print(f"  {n_layers} layers, cuts={cuts}, ratios={ratios}")

    groups = load_groups(args)
    print(f"  {len(groups)} images, {sum(len(g) for g in groups)} questions")

    rows, gate_fail = [], 0
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok, args.answer_hint)
        if first is None:
            continue
        pv = first["enc"]["pixel_values"]
        vis = get_vision_embeds(model, pv, image_extra(first["enc"]))
        n_vis = vis.shape[0]
        for c_ in clss.values():
            if hasattr(c_, "grid"):
                c_.grid = first["enc"].get("image_grid_thw")
            if hasattr(c_, "image_sizes"):          # LLaVA-NeXT (lnx.LnxClsScorer)
                c_.image_sizes = first["enc"].get("image_sizes")
        cls_by = {}
        for x, c_ in clss.items():
            for a in cls_aggs:
                cls_by[(x, a)] = c_.scores(pv, n_vis, agg=a)
        if any(v is None for v in cls_by.values()):
            continue
        vz_memo = {}           # LLaVA-NeXT official VisionZip sequence per budget (question-agnostic)
        nonblank = None        # --pool-adaptive-eps: the non-blank tokens
        if args.pool_adaptive_eps > 0 and n_vis == pv.shape[0] * 256:
            from blank_diag import blank_keep, token_grad
            nonblank = torch.nonzero(blank_keep(
                token_grad(pv, processor), args.pool_adaptive_eps)).squeeze(1)

        def front_pool(cls_s, n_pool, k_min):
            """CLS top n_pool, or the non-blank tokens when they fit"""
            if nonblank is not None and \
                    k_min <= nonblank.numel() <= n_pool:
                return nonblank.to(cls_s.device)
            return topk_set(cls_s, n_pool)
        ad_tag = ("ad" if args.pool_adaptive_eps > 0 else "") + \
            (VIS_SKIP.tag if VIS_SKIP is not None else "")
        pd_first = {}          # (variant, ratio) -> first question's survivors
        pool_memo = {}         # (source, n_pool) -> pool, once per image

        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok, args.answer_hint)
            if pieces is None:
                continue
            golds = [str(a) for a in rec["answers"]]
            if not golds:
                continue
            emb = torch.cat([pieces["prefix"], vis, pieces["suffix"]], 0)[None]
            vs = pieces["vis_start"]
            fs = fv.scores(emb, slice(vs, vs + n_vis))
            if fs is None:
                continue
            evid = None
            if orc is not None:
                tf, ans_sl = build_teacher_forced(
                    model, tok, pieces["prefix"], vis, pieces["suffix"],
                    golds[0])
                if tf is not None:
                    if args.oracle_rows == "predict":
                        # row t-1 predicts answer token t
                        ans_sl = slice(ans_sl.start - 1, ans_sl.stop - 1)
                    os_ = orc.scores(tf, ans_sl, slice(vs, vs + n_vis))
                    del tf
                    if os_ is not None:
                        evid = set(topk_set(
                            os_, min(args.oracle_top, n_vis)).tolist())

            def add(name, ratio, pred, cut=None, pool=None, fz=0,
                    extra=None):
                if cut is None:
                    cost = args.t_full
                elif pool is not None:
                    # every token below the cut, the pool above it; frozen
                    # tokens add only their K/V projections (~1.6% of a
                    # layer per token on InternVL3-8B) for fz layers
                    fz_ = min(fz, n_layers - cut)
                    cost = args.t_full * (cut + (n_layers - cut) * pool
                                          + fz_ * (1 - pool) * 0.016) \
                        / n_layers
                else:
                    cost = (cut * args.t_full
                            + (n_layers - cut) * args.t_reduced) / n_layers
                rows.append({"doc": rec["docId"], "question": rec["question"],
                             "variant": name, "keep_ratio": ratio,
                             "cut_layer": cut if cut is not None else -1,
                             "prefill_est_ms": round(cost, 1),
                             "pred": pred[:200], "gold": golds[0],
                             "anls": round(anls(pred, golds), 4),
                             "exact_match": exact_match(pred, golds)})
                rows[-1].update(extra or {})

            if not args.no_dense:
                add("no_prune", 1.0, masked_answer(
                    model, tok, "no_prune", pieces["prefix"], vis,
                    pieces["suffix"], None, lk, args.max_new_tokens))

            # PyramidDrop, official ranking (one setting = one fixed ratio list)
            for st_o, rl_o, tag_o, gate_o in pdo:
                pred_, counts_, kept_ = pdrop_generate(
                    model, tok, gate_o, st_o, None, emb, vs, n_vis, args.max_new_tokens)
                fr = [counts_.get(li, n_vis) / n_vis for li in range(n_layers)]
                ext_ = {"pd_lambda": rl_o[1], "pd_avg_frac": round(sum(fr) / n_layers, 4),
                        "pd_final_frac": round(fr[-1], 4)}
                add(tag_o, 1.0, pred_, cut=0, pool=sum(fr) / n_layers, extra=ext_)
                if args.pdrop_reuse:
                    if tag_o not in pd_first:
                        pd_first[tag_o] = kept_            # the image's first question
                        pred_r = pred_
                    else:
                        pred_r, _, _ = pdrop_generate(
                            model, tok, gate_o, st_o, None, emb, vs, n_vis,
                            args.max_new_tokens, replay=pd_first[tag_o])
                    add(tag_o + "_reuse", 1.0, pred_r, cut=0, pool=sum(fr) / n_layers, extra=ext_)

            for ratio in ratios:
                k = max(1, int(round(n_vis * ratio)))
                idx = topk_set(fs, k)
                if not args.no_prune_seq:
                    add("prune_seq", ratio, removal_generate(
                        model, tok, pieces["prefix"], vis, pieces["suffix"], idx,
                        args.max_new_tokens), cut=0)
                # FastV, official selection on layer K-1, dropped from layer K
                for K_, sc_ in fvo.items():
                    idx_o = fastv_official_idx(sc_, emb, vs, n_vis, k)
                    name_o = f"fastv_k{K_}"
                    pred_o = cut_generate(
                        model, tok, gate, n_layers, K_, emb, vs, n_vis, idx_o,
                        args.max_new_tokens)
                    add(name_o, ratio, pred_o, cut=K_)
                    if args.fastv_reuse:
                        key_o = (name_o, ratio)
                        if key_o not in pd_first:
                            pd_first[key_o] = idx_o
                            pred_r = pred_o
                        else:
                            pred_r = cut_generate(
                                model, tok, gate, n_layers, K_, emb, vs, n_vis,
                                pd_first[key_o], args.max_new_tokens)
                        add(name_o + "_reuse", ratio, pred_r, cut=K_)
                for c in cuts:
                    add(f"cut_{c}", ratio, cut_generate(
                        model, tok, gate, n_layers, c, emb, vs, n_vis, idx,
                        args.max_new_tokens), cut=c)
                for (lay, agg), cls_s in cls_by.items():
                    tag = ("pen" if lay == -2 else "" if lay == -1
                           else f"b{lay}") + \
                        ("" if args.vis_score == "cls" else "rcv") + \
                        ("" if agg == "mean" else agg) + \
                        ("" if args.pool_source == "cls"
                         else args.pool_source[:3]) + ad_tag
                    for p in pool_ratios:
                        n_pool = max(k, int(round(n_vis * p)))
                        if args.pool_source == "cls":
                            pool_idx = front_pool(cls_s, n_pool, k)
                        else:
                            key_ = (args.pool_source, lay, agg, n_pool)
                            if key_ not in pool_memo:
                                pool_memo[key_] = QA_METHODS[
                                    args.pool_source](cls_s, vis,
                                                      n_pool)[0].sort().values
                            pool_idx = pool_memo[key_]
                        sels = {}
                        # Scores are ranked inside the pool only; tokens
                        # outside it get -inf and can never be chosen.
                        fs_pool = torch.full_like(fs.float(), float("-inf"))
                        fs_pool[pool_idx] = fs.float()[pool_idx]
                        if "fastv" in pool_sels:
                            sels[""] = topk_set(fs_pool, k)
                        if {"mmr", "bmmr"} & set(pool_sels):
                            rf = torch.full_like(fs.float(), float("-inf"))
                            rf[pool_idx] = rank_norm(fs.float()[pool_idx])
                            if "mmr" in pool_sels:
                                sels["m"] = mmr_select(
                                    rf, vis, k, args.mmr_lambda,
                                    args.mmr_pool)
                            if "bmmr" in pool_sels:
                                rb = torch.full_like(fs.float(),
                                                     float("-inf"))
                                rb[pool_idx] = (
                                    args.alpha
                                    * rank_norm(cls_s.float()[pool_idx])
                                    + (1 - args.alpha)
                                    * rank_norm(fs.float()[pool_idx]))
                                sels["b"] = mmr_select(
                                    rb, vis, k, args.mmr_lambda,
                                    args.mmr_pool)
                        pool_cov = (len(evid & set(pool_idx.tolist()))
                                    / len(evid)) if evid else None
                        if "gl" in pool_sels:
                            sels["g"] = None       # chosen inside the prefill
                        for stag, sel_idx in sels.items():
                            sel_cov = (len(evid & set(sel_idx.tolist()))
                                       / len(evid)) if (evid and sel_idx
                                                       is not None) else None
                            for c in pool_layers:
                                for qm in q_modes:
                                    qt = {"pool": "qp", "all": "qa"}.get(
                                        qm, "")
                                    for fz in freezes:
                                        if fz != "none" and c >= n_layers:
                                            continue   # nothing to freeze
                                        d_ = {"none": 0, "boundary": 1,
                                              "all": n_layers}[fz]
                                        ft = {"none": "", "boundary": "zb",
                                              "all": "za"}[fz]
                                        if stag == "g" and qm == "sel":
                                            continue   # needs question->pool
                                        add(f"pool{int(round(p * 100))}"
                                            f"{tag}{stag}{qt}{ft}_{c}",
                                            ratio,
                                            pool_generate(
                                                model, tok, rgate, n_layers,
                                                c, emb, vs, n_vis, pool_idx,
                                                sel_idx,
                                                args.max_new_tokens, qm, d_,
                                                fhook,
                                                glhook if stag == "g"
                                                else None, k),
                                            cut=c, pool=p, fz=d_,
                                            extra={"pool_cov": pool_cov,
                                                   "sel_cov": sel_cov,
                                                   "oracle_rows":
                                                   args.oracle_rows
                                                   if orc else None})
                                        if (dprobes and stag == "g"
                                                and qm == "pool" and c == 0
                                                and d_ == 0):
                                            specs_ = [("A", None)] + [
                                                (f"B{Lb}", Lb)
                                                for Lb in dprobes] + [
                                                ("C", n_layers)] + (
                                                [("R1", "R1"), ("Rt", "Rt")]
                                                if args.decode_reselect
                                                else [])
                                            outs_ = pool_generate(
                                                model, tok, rgate, n_layers,
                                                c, emb, vs, n_vis, pool_idx,
                                                sel_idx, args.max_new_tokens,
                                                qm, d_, fhook, glhook, k,
                                                decode_specs=specs_,
                                                check=args.decode_probe_check)
                                            for nm_, pr_ in outs_.items():
                                                add(f"dprobe{int(round(p * 100))}"
                                                    f"_{nm_}", ratio, pr_,
                                                    cut=c, pool=p, fz=d_)
                if pcons and cls_by:
                    cs_p = next(iter(cls_by.values()))
                    n_pool_ = int(round(n_vis * args.pc_pool))
                    runs = []
                    if "base" in pcons:
                        runs.append(("pc_base", topk_set(cs_p, n_pool_), None))
                    if "cov" in pcons:
                        runs.append(("pc_cov", pc_coverage(
                            cs_p, n_pool_, args.pc_cov_frac), None))
                    if "ml" in pcons:
                        if "ml_scores" not in locals() or ml_key != id(pv):
                            ml_scores = {L_: sc_.scores(pv, n_vis)
                                         for L_, sc_ in pc_ml_scorers.items()}
                            ml_key = id(pv)
                        for L_, s_ in ml_scores.items():
                            if s_ is not None:
                                runs.append((f"pc_ml{L_}", pc_multilayer(
                                    [cs_p, s_], n_pool_), None))
                    if "ctx" in pcons:
                        for m_ in pc_ctx:
                            p_, r_ = pc_context(cs_p, vis, n_pool_, m_)
                            runs.append((f"pc_ctx{m_}", p_, r_))
                    if "sp" in pcons:
                        for b_ in pc_sp:
                            p_, r_ = pc_spatial(cs_p, vis, n_pool_, b_)
                            runs.append((f"pc_sp{b_}", p_, r_))
                    if "size" in pcons:
                        # size-matched control for every merged variant: the
                        # same number of extra tokens, taken as the next CLS-
                        # ranked ORIGINAL tokens instead of merged summaries
                        for name_, pidx_, repl_ in list(runs):
                            if repl_ is None:
                                continue
                            n_same = int(pidx_.numel())
                            runs.append((name_.replace("pc_", "pc_size_"),
                                         topk_set(cs_p, n_same), None))
                    for name_, pidx_, repl_ in runs:
                        emb_p = emb
                        if repl_ is not None:
                            emb_p = emb.clone()
                            emb_p[0, vs + repl_[0]] = repl_[1].to(emb.dtype)
                        pred_ = pool_generate(
                            model, tok, rgate, n_layers, 0, emb_p, vs, n_vis,
                            pidx_, None, args.max_new_tokens, "pool",
                            None, None, glhook, k)
                        add(name_, ratio, pred_, cut=0,
                            pool=pidx_.numel() / n_vis)
                if qa_methods and cls_by:
                    cs_q = next(iter(cls_by.values()))
                    for qm_ in qa_methods:
                        if qm_ == "visionzip" and lnx.is_llava_next(model):
                            # LLaVA-NeXT: the official per-crop VisionZip sequence (lnx.visionzip_official),
                            # budget = ratio x 576 tokens per crop with the [CLS]; contiguous positions
                            pc_ = max(2, int(round(ratio * lnx.TOKS)))
                            key_vz = ("lnx_vz", pc_)
                            if key_vz not in vz_memo:
                                vz_memo[key_vz] = lnx.visionzip_official(model, first["enc"], pc_)[0]
                            seq_ = vz_memo[key_vz]
                            add("qa_visionzip", ratio, masked_answer(
                                model, tok, "no_prune", pieces["prefix"], seq_.to(vis.dtype),
                                pieces["suffix"], None, lk, args.max_new_tokens),
                                cut=0, pool=seq_.shape[0] / n_vis)
                            continue
                        kept_, repl_ = QA_METHODS[qm_](cs_q, vis, k)
                        emb_q = emb
                        if repl_ is not None:
                            tgt_, vec_ = repl_
                            emb_q = emb.clone()
                            emb_q[0, vs + tgt_] = vec_.to(emb.dtype)
                        pred_ = pool_generate(
                            model, tok, rgate, n_layers, 0, emb_q, vs, n_vis,
                            kept_, kept_, args.max_new_tokens, "pool")
                        add(f"qa_{qm_}", ratio, pred_, cut=0,
                            pool=kept_.numel() / n_vis)
                if svila_pools and cls_by:
                    cs_ = next(iter(cls_by.values()))
                    for p in svila_pools:
                        k_sv, pf_ = k, ""
                        n_pool = max(k, int(round(n_vis * p)))
                        if args.svila_decode_of == "pool":
                            # paper: decoding sparsity over the visual tokens left in the cache
                            n_pool = max(1, int(round(n_vis * p)))
                            k_sv, pf_ = max(1, int(round(n_pool * ratio))), "pf"
                        pidx_ = topk_set(cs_, n_pool)
                        do_audit = n_audited[0] < args.audit_gate
                        # rows up to the last <|im_end|> in the suffix
                        sfx_ids = pieces["enc"]["input_ids"][0][
                            pieces["vis_start"] + n_vis:].tolist()
                        im_end = tok.convert_tokens_to_ids("<|im_end|>")
                        u_end = (len(sfx_ids) - 1 - sfx_ids[::-1].index(
                            im_end)) if im_end in sfx_ids else None
                        grid = [(r_, w_) for r_ in svila_rows
                                for w_ in svila_wts]
                        for sv in svila_vars:
                          for r_, w_ in (grid if sv == "paper"
                                         else [("all", "raw")]):
                            if r_ == "user" and u_end is None:
                                continue          # no im_end: same as 'all'
                            ren = sv != "origpos"
                            pl = sv != "shared"
                            tag_ = {"paper": "", "origpos": "op",
                                    "shared": "sh"}[sv]
                            tag_ += ("u" if r_ == "user" else "") + \
                                ("n" if w_ == "norm" else "")
                            aud = [] if do_audit else None
                            pred_ = svila_generate(
                                model, tok, rgate, chook, n_layers,
                                pieces["prefix"], vis, pieces["suffix"],
                                pidx_, k_sv, ren, pl, args.max_new_tokens,
                                audit=aud,
                                rows_upto=(u_end if r_ == "user" else None),
                                row_norm=(w_ == "norm"))
                            if aud:
                                aud[0]["variant"] = f"svila{tag_}"
                                aud[0]["ratio"] = ratio
                                audits.extend(aud)
                            add(f"svila{int(round(p * 100))}{tag_}{pf_}", ratio,
                                pred_, cut=0, pool=p)
                        for sg in svila_sigs:
                            aud = [] if do_audit else None
                            pred_ = svila_generate(
                                model, tok, rgate, chook, n_layers,
                                pieces["prefix"], vis, pieces["suffix"],
                                pidx_, k, False, False, args.max_new_tokens,
                                signal=sg, fastv_layer=args.fastv_layer,
                                audit=aud, mmr_lambda=args.mmr_lambda,
                                mmr_pool=args.mmr_pool)
                            if aud:
                                aud[0]["variant"] = f"sig_{sg}"
                                aud[0]["ratio"] = ratio
                                audits.extend(aud)
                            add(f"svila{int(round(p * 100))}op{sg}", ratio,
                                pred_, cut=0, pool=p)
                        if do_audit and ratio == ratios[-1]:
                            n_audited[0] += 1
                pd_hide, pd_share, pd_ptag = None, 1.0, ""
                if args.pdrop_pool > 0 and cls_by:
                    cs_d = next(iter(cls_by.values()))
                    n_pp = int(round(n_vis * args.pdrop_pool))
                    pp_idx = topk_set(cs_d, n_pp)
                    pd_hide = torch.ones(n_vis, dtype=torch.bool,
                                         device=pp_idx.device)
                    pd_hide[pp_idx] = False
                    pd_share = n_pp / n_vis
                    pd_ptag = f"p{int(round(args.pdrop_pool * 100))}"
                pd_matches = [x.strip() for x in args.pdrop_match.split(",")
                              if x.strip()]
                for st, lm in pdrops:
                    for mt_ in (["fixed"] if lm is not None else pd_matches):
                        if lm is not None and ratio != ratios[0]:
                            continue      # a fixed lambda ignores the budget
                        if mt_ == "fixed":
                            lam_ = lm
                        elif mt_ == "final":
                            lam_ = pdrop_lambda_final(st, pd_share, ratio)
                        elif mt_.startswith("ours"):
                            # same layer-averaged visible share (prefill
                            # compute) as our L selection at L = int(mt_[4:])
                            Lm = int(mt_[4:])
                            tgt = (Lm * pd_share + (n_layers - Lm) * ratio) \
                                / n_layers
                            lam_ = pdrop_lambda(st, n_layers, tgt / pd_share)
                        else:
                            lam_ = pdrop_lambda(st, n_layers,
                                                ratio / pd_share)
                        # None: the first stage alone exceeds the budget. A
                        # near-zero lambda would keep a single token past
                        # the first stage -- degenerate, not a baseline.
                        if lam_ is None or lam_ < 0.05:
                            continue
                        tag_ = f"pdrop{st[0]}" + ("f" if lm is not None
                                                  else "") + pd_ptag + \
                            ("F" if mt_ == "final" else "") + \
                            (f"c{mt_[4:]}" if mt_.startswith("ours") else "")
                        pred_, counts_, kept_ = pdrop_generate(
                            model, tok, pgate, st, lam_, emb, vs, n_vis,
                            args.max_new_tokens, init_hide=pd_hide)
                        fr = [counts_.get(li, n_vis) / n_vis
                              for li in range(n_layers)]
                        avg_fr = sum(fr) / n_layers
                        ext_ = {"pd_lambda": round(lam_, 4),
                                "pd_avg_frac": round(avg_fr, 4),
                                "pd_final_frac": round(fr[-1], 4)}
                        add(tag_, ratio, pred_, cut=0, pool=avg_fr,
                            extra=ext_)
                        if args.pdrop_reuse:
                            key_ = (tag_, ratio)
                            if key_ not in pd_first:
                                pd_first[key_] = kept_    # first question
                                pred_r = pred_
                            else:
                                pred_r, _, _ = pdrop_generate(
                                    model, tok, pgate, st, lam_, emb, vs,
                                    n_vis, args.max_new_tokens,
                                    init_hide=pd_hide,
                                    replay=pd_first[key_])
                            add(tag_ + "_reuse", ratio, pred_r, cut=0,
                                pool=avg_fr, extra=ext_)
                for L_ in early_layers:
                    if not (0 < L_ <= n_layers) or glhook is None:
                        continue
                    kk_ = max(1, int(round(n_vis * ratio)))
                    ep_idx, ep_share, ep_tag = None, 1.0, ""
                    if args.early_pool > 0 and not cls_by:
                        raise SystemExit("--early-pool needs CLS scores")
                    if args.early_pool > 0 and cls_by:
                        cs_e = next(iter(cls_by.values()))
                        n_ep = int(round(n_vis * args.early_pool))
                        ep_idx = front_pool(cs_e, n_ep, kk_)
                        ep_share = ep_idx.numel() / n_vis
                        ep_tag = f"p{int(round(args.early_pool * 100))}" + \
                            ad_tag
                        kk_ = min(kk_, ep_idx.numel())
                    frac_ = (L_ * ep_share + (n_layers - L_) * kk_ / n_vis) \
                        / n_layers
                    for sg_ in early_sigs:
                        add(f"early{sg_}{ep_tag}_{L_}", ratio, early_generate(
                            model, tok, rgate, glhook, n_layers, L_, emb, vs,
                            n_vis, kk_, args.max_new_tokens, sg_,
                            pool_idx=ep_idx), cut=L_, pool=frac_)
                for c in vcuts:
                    add(f"vcut_{c}", ratio, vcut_generate(
                        model, tok, rgate, n_layers, c, emb, vs, n_vis, idx,
                        args.max_new_tokens), cut=c)
                if not args.no_ours_mask:
                    add("ours", ratio, masked_answer(
                        model, tok, "ours_mask", pieces["prefix"], vis,
                        pieces["suffix"], idx, lk, args.max_new_tokens))
            del emb
            gate_fail += gate.failed + rgate.failed + \
                (pgate.failed if pgate is not None else 0)
            if pgate is not None:
                pgate.failed = 0
            gate.failed = 0
            rgate.failed = 0

        del vis
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} rows={len(rows)}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    if gate_fail:
        print(f"  [!] {gate_fail} gate applications fell back to dense -- "
              f"with sdpa this is expected and the cut_* rows are invalid")
    if audits:
        print("\ngate audit (one decode step, attention weights read back):")
        for a in audits:
            vis_ = a["visible"]
            print(f"  {a['variant']:>10} r={a['ratio']}: k={a['k']} of pool "
                  f"{a['n_pool']}; visible visual keys per layer "
                  f"min {min(vis_) if vis_ else '-'} / max "
                  f"{max(vis_) if vis_ else '-'}; mean visual mass "
                  f"{sum(a['vis_mass']) / max(1, len(a['vis_mass'])):.3f}")
        print("  visible <= k in every layer means the gate is binding; a "
              "count near the pool size means it is not")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    try:
        report(df, n_layers)
    except Exception as e:          # the summary is optional (e.g. --no-dense has no no_prune rows)
        print(f"  (summary skipped: {type(e).__name__}: {e})")


def report(df, n_layers):
    order = (["prune_seq"]
             + sorted([v for v in df["variant"].unique()
                       if v.startswith("cut_")],
                      key=lambda v: int(v.split("_")[1]))
             + sorted([v for v in df["variant"].unique()
                       if v.startswith("vcut_")],
                      key=lambda v: int(v.split("_")[1]))
             + ["ours"])
    for metric in ("anls", "exact_match"):
        print(f"\n{'=' * 70}\n{metric}\n{'=' * 70}")
        print(f"reference (no pruning): "
              f"{df[df['variant'] == 'no_prune'][metric].mean():.4f}")
        sub = df[df["variant"] != "no_prune"]
        piv = sub.groupby(["keep_ratio", "variant"])[metric].mean().unstack()
        cols = [c for c in order if c in piv.columns]
        print(piv[cols].round(4).to_string())
        if "cut_2" in piv.columns:
            print("\nvs real FastV (cut_2):")
            for c in cols:
                if c == "cut_2":
                    continue
                d = (piv[c] - piv["cut_2"]) * 100
                print(f"  {c:>10}: "
                      + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))

    vc = sorted([v for v in df["variant"].unique() if v.startswith("vcut_")],
                key=lambda v: int(v.split("_")[1]))
    if vc:
        sub = df[df["variant"].isin(vc + ["ours"])]
        for metric in ("anls", "exact_match"):
            piv = sub.groupby(["keep_ratio", "variant"])[metric].mean() \
                .unstack()
            print(f"\nvisual-only cut, question held to the selection "
                  f"({metric}):")
            print(piv[[c for c in vc + ["ours"] if c in piv.columns]]
                  .round(4).to_string())
        last = f"vcut_{n_layers}"
        if last in vc:
            piv = sub.groupby(["keep_ratio", "variant"])["anls"].mean() \
                .unstack()
            d = (piv[last] - piv["ours"]) * 100
            print(f"  regression: {last} - ours = " + "  ".join(
                f"r={r}: {v:+.2f}pt" for r, v in d.items())
                + "   (should be ~0)")

    import re as _re

    def _pkey(v):
        m = _re.match(r"pool(\d+)([a-z]*)_(\d+)$", v)
        return (int(m.group(1)), m.group(2), int(m.group(3))) if m else \
            (0, "", 0)

    pv_ = sorted([v for v in df["variant"].unique()
                  if v.startswith("pool")], key=_pkey)
    if pv_:
        sub = df[df["variant"].isin(pv_ + ["ours"])]
        cost_ = sub.groupby("variant")["prefill_est_ms"].mean()
        for metric in ("anls", "exact_match"):
            piv = sub.groupby(["keep_ratio", "variant"])[metric].mean() \
                .unstack()
            print(f"\nCLS pool cut inside the LLM ({metric}); "
                  f"poolP_K = pool of P% dropped from layer K")
            print(piv[[c for c in pv_ + ["ours"] if c in piv.columns]]
                  .round(4).to_string())
        piv = sub.groupby(["keep_ratio", "variant"])["anls"].mean().unstack()
        groups_ = sorted({_pkey(v)[:2] for v in pv_})
        for p, agg in groups_:
            base = f"pool{p}{agg}_0"
            if base not in piv.columns:
                continue
            print(f"\n  pool {p}% ({agg or 'mean'}): gain over dropping it "
                  f"before the LLM (SparseVILA-style, {base}):")
            for v in [x for x in pv_ if _pkey(x)[:2] == (p, agg)
                      and x != base]:
                d = (piv[v] - piv[base]) * 100
                o = (piv[v] - piv["ours"]) * 100
                print(f"    {v:>10} (~{cost_[v]:.0f} ms): "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in d.items())
                      + "   | vs ours: "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in o.items()))

    def _split(suf):
        # suffix = [pen][max][m|b][qp][zb|za]; freeze tags are stripped here
        # and compared in their own block below
        if suf.endswith(("za", "zb")):
            suf = suf[:-2]
        pen = "pen" if suf.startswith("pen") else ""
        rest = suf[len(pen):]
        agg = "max" if rest.startswith("max") else ""
        rest = rest[len(agg):]
        qp = rest.endswith("qp")
        qa = rest.endswith("qa")
        sel = rest[:-2] if (qp or qa) else rest
        return pen + agg, sel, qp

    if pv_ and any(_split(_pkey(v)[1])[1] for v in pv_):
        piv = df[df["variant"].isin(pv_)].groupby(
            ["keep_ratio", "variant"])["anls"].mean().unstack()
        print("\nselection inside the pool, vs FastV top-k (same pool, cut, "
              "question mode):")
        names = {"m": "FastV+diversity", "b": "CLS/FastV+diversity"}
        for v in pv_:
            p, suf, c = _pkey(v)
            agg, sel, qp = _split(suf)
            if not sel:
                continue
            twin = f"pool{p}{agg}{'qp' if qp else ''}_{c}"
            if twin in piv.columns:
                d = (piv[v] - piv[twin]) * 100
                print(f"  pool{p}{agg} cut@{c}{' q->pool' if qp else ''} "
                      f"{names.get(sel, sel)}: "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in d.items())
                      + f"   (abs {piv[v].round(4).to_dict()})")

    svv = sorted(v for v in df["variant"].unique() if v.startswith("svila"))
    if svv:
        names = {"": "paper (renumbered, per-layer)",
                 "op": "original positions, per-layer",
                 "sh": "renumbered, one shared set",
                 "opfl": "signal: FastV layer, last row",
                 "opfa": "signal: FastV layer, all rows",
                 "opgl": "signal: all layers, last row",
                 "opga": "signal: all layers, all rows",
                 "oppl": "per-layer selection, last row",
                 "oppa": "per-layer selection, all rows",
                 "opgm": "all layers, last row, + MMR",
                 "u": "paper, user rows only",
                 "n": "paper, rows normalised",
                 "un": "paper, user rows, normalised"}
        piv = df[df["variant"] != "no_prune"].groupby(
            ["keep_ratio", "variant"])["anls"].mean().unstack()
        print("\nSparseVILA-style (pool removed before the LLM, question "
              "prefilled against the pool):")
        for v in svv:
            import re as _r
            m_ = _r.match(r"svila(\d+)([a-z]*)$", v)
            lab = names.get(m_.group(2), m_.group(2)) if m_ else v
            print(f"  {v:>10} {lab:32} " + "  ".join(
                f"r={r}: {piv.loc[r, v]:.4f}" for r in piv.index
                if v in piv.columns and piv.loc[r, v] == piv.loc[r, v]))
        ours_ = [c for c in piv.columns if c.startswith("pool")
                 and c.endswith("_0")]
        for o in ours_:
            print(f"  {o:>10} {'ours (original pos, shared set)':32} "
                  + "  ".join(f"r={r}: {piv.loc[r, o]:.4f}"
                              for r in piv.index
                              if piv.loc[r, o] == piv.loc[r, o]))

    pdv = [v for v in df["variant"].unique() if v.startswith("pdrop")]
    if pdv:
        print("\nPyramidDrop-style baselines (removal, progressive):")
        sub_ = df[df["variant"].isin(pdv)]
        g = sub_.groupby(["variant", "keep_ratio"])
        t = g.agg(anls=("anls", "mean"), em=("exact_match", "mean"),
                  lam=("pd_lambda", "mean"), avg=("pd_avg_frac", "mean"),
                  final=("pd_final_frac", "mean"),
                  ms=("prefill_est_ms", "mean"))
        for (v, r), row in t.iterrows():
            print(f"  {v:>9} keep={r}: ANLS {row['anls']:.4f}  EM "
                  f"{row['em']:.4f}  lambda {row['lam']:.3f}  visual share "
                  f"avg {row['avg']:.1%} / last stage {row['final']:.1%}  "
                  f"(~{row['ms']:.0f} ms prefill)")
        print("  keep= is the budget the lambda was matched to (average "
              "share); fixed-lambda rows report their own share")

    if pv_ and any(_pkey(v)[1].endswith(("za", "zb")) for v in pv_):
        sub_ = df[df["variant"].isin(pv_)]
        piv = sub_.groupby(["keep_ratio", "variant"])["anls"].mean().unstack()
        cost_ = sub_.groupby("variant")["prefill_est_ms"].mean()
        print("\nfreezing the dropped tokens as stale K/V past the cut:")
        for v in pv_:
            p, suf, c = _pkey(v)
            if not suf.endswith(("za", "zb")):
                continue
            base = f"pool{p}{suf[:-2]}_{c}"          # same config, plain cut
            full = f"pool{p}{suf[:-2]}_28"           # same config, never cut
            kind = "all layers" if suf.endswith("za") else "boundary only"
            if base not in piv.columns:
                continue
            line = (f"  pool{p}{suf[:-2]} cut@{c} {kind} (~{cost_[v]:.0f} ms"
                    f" vs {cost_[base]:.0f}): vs plain cut "
                    + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in
                                ((piv[v] - piv[base]) * 100).items()))
            if full in piv.columns:
                gap = piv[full] - piv[base]
                rec = (piv[v] - piv[base]) / gap.where(gap.abs() > 1e-9)
                line += ("   | recovers " + "  ".join(
                    f"r={r}: {x:.0%}" for r, x in rec.items()
                    if x == x) + " of the never-cut gain")
            print(line)

    if pv_ and any(_pkey(v)[1].startswith("pen") for v in pv_):
        piv = df[df["variant"].isin(pv_)].groupby(
            ["keep_ratio", "variant"])["anls"].mean().unstack()
        print("\nCLS read from the penultimate ViT block minus the last "
              "(same pool, cut, selection, question mode):")
        for v in pv_:
            p, suf, c = _pkey(v)
            if not suf.startswith("pen"):
                continue
            twin = f"pool{p}{suf[3:]}_{c}"
            if twin in piv.columns:
                d = (piv[v] - piv[twin]) * 100
                print(f"  pool{p}{suf[3:]} cut@{c}: "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in d.items())
                      + f"   (pen {piv[v].round(4).to_dict()}, "
                      f"last {piv[twin].round(4).to_dict()})")

    if pv_ and any(_pkey(v)[1].endswith("qp") for v in pv_):
        piv = df[df["variant"].isin(pv_)].groupby(
            ["keep_ratio", "variant"])["anls"].mean().unstack()
        print("\nquestion prefilled against the whole pool (SparseVILA-"
              "style) minus against the selection only:")
        for v in pv_:
            p, suf, c = _pkey(v)
            if not suf.endswith("qp"):
                continue
            twin = f"pool{p}{suf[:-2]}_{c}"
            if twin in piv.columns:
                d = (piv[v] - piv[twin]) * 100
                print(f"  pool{p}{suf[:-2]} cut@{c}: "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in d.items()))

    if pv_ and any(_pkey(v)[1] == "max" for v in pv_):
        piv = df[df["variant"].isin(pv_)].groupby(
            ["keep_ratio", "variant"])["anls"].mean().unstack()
        print("\n2x2 grouping, max minus mean (same pool, same cut):")
        for v in pv_:
            p, agg, c = _pkey(v)
            if agg != "max":
                continue
            twin = f"pool{p}_{c}"
            if twin in piv.columns:
                d = (piv[v] - piv[twin]) * 100
                print(f"  pool{p} cut@{c}: "
                      + "  ".join(f"r={r}: {x:+.1f}pt" for r, x in d.items()))

    cost = df[df["variant"] != "no_prune"].groupby("variant")[
        "prefill_est_ms"].mean()
    print("\nestimated first-turn prefill (ms):")
    print("  " + "  ".join(f"{c}={cost[c]:.0f}" for c in order
                           if c in cost.index))
    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions -- gaps under about "
          f"{100 * 1.96 * 0.5 / max(1, n_q) ** 0.5:.1f} points are noise.")
    print("""
Reading this:
  cut_2 is FastV as published; the gap from prune_seq to cut_2 is what the
  old baseline understated. The gap from cut_2 to ours is what keeping the
  visual tokens uncut is worth over real FastV.
  Read the cut_K curve against its cost column: if accuracy saturates at
  some K well below the full depth, that K gives most of the gain for a
  fraction of the first-turn prefill.""")


if __name__ == "__main__":
    main()
