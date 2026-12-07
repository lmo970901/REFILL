#!/usr/bin/env python3
"""
A training-free scorer that ranks visual tokens from the cached keys.

The visual KV cache is built before any question arrives, and its keys are
already in attention space with RoPE applied. So the question's query vector
can be scored against those keys directly:

    block score = mean_h  q_last[h] . mean(K[h, block])

No parameters, and the selection is settled before the LLM starts. Scores are
pooled over runs of --block consecutive tokens.

Variants:

  no_prune     nothing hidden -- the ceiling
  prune_seq    FastV set, removed from the sequence and renumbered. The
               published sequence-level baseline
  fastv_mask   the same FastV set as a mask -- training-free, two-pass
  qk_mask      THIS: cached-K scoring -- training-free, one-pass
  cls_mask     the vision encoder's CLS attention alone -- query-agnostic,
               so the same mask serves every turn
  clsfastv_mask
               CLS and FastV combined by score rather than by pool. An
               earlier run narrowed to the CLS top third and ranked inside
               it, which is a hard boundary: anything outside is excluded
               however strongly the question points at it. Blending the two
               normalised scores keeps the ordering soft, and --alpha sweeps
               from pure FastV to pure CLS
  union_mask   the budget is SPLIT between the two signals rather than
               merged into one ranking: CLS takes its top share, FastV takes
               its own, and the mask is their union. Blending makes the
               signals compete for every slot, so whichever is stronger on a
               given benchmark crowds the other out -- and which one that is
               varies (CLS led on InfoVQA, FastV on ChartQA). Splitting
               guarantees each a share. Sequence removal cannot express this
               at all: it keeps one set, not the union of two
  fmmr_mask    the redundancy penalty on FastV alone, with no CLS term.
               Two uses: it runs on models whose CLS scorer is unavailable
               (LLaVA-NeXT, where anyres regrouping breaks the token
               correspondence), and it separates the diversity gain from
               the CLS gain -- mmr_mask minus fmmr_mask is what CLS adds
               once diversity is already in place
  cfastv_mask  FastV with its question-independent part removed. FastV's
               selection was measured to be 85% the same across every
               question asked of an image (chance: 1.6%), and those tokens
               were neither high-norm nor mutually similar -- not attention
               sinks, but a positional preference the scorer carries
               regardless of what is asked. So each image is also scored
               with a neutral question, and the ranking uses
                   log fastv(q) - beta * log fastv(neutral)
               i.e. how much MORE this question points at a token than a
               question about nothing in particular would. beta=0 is plain
               FastV (the regression check); beta=1 is the full pointwise
               ratio. The neutral score depends only on the image, so it is
               computed once and reused across turns
  cfmmr_mask   the corrected FastV with the redundancy penalty; runs on
               models without a CLS scorer
  cmmr_mask    CLS blended with the corrected FastV, plus the penalty -- the
               full configuration with the correction added
  cdp_*        CDPruner-style selection (NeurIPS'25): a conditional DPP
               whose kernel is L = diag(q) S diag(q), with S the cosine
               similarity among visual tokens and q the instruction
               relevance, solved by the fast greedy MAP of Chen et al.
               (2018). Relevance here is the mean cosine between each
               projector output and the question's input embeddings,
               min-max scaled, then q = exp(theta * r). This is a
               re-implementation from the paper's description -- check the
               relevance definition and theta against the released code
               before reporting it as CDPruner
  vis_*        VisPruner-style selection (ICCV'25): a share of the budget
               goes to the tokens with the highest [CLS] attention; the rest
               is filled from the remaining tokens by repeatedly discarding
               the most redundant (highest max-cosine to the others) until
               the budget is met. Needs a CLS scorer, so InternVL only here.
               The important/diverse split is --vis-imp-ratio; confirm it
               against the released code
  mmr_mask     the CLS+FastV blend with a redundancy penalty, selected
               greedily: each pick maximises blend - lambda * (its largest
               cosine to anything already picked). lambda=0 reproduces
               clsfastv_mask exactly, which is the regression check.
               Measured beforehand: selections were already ~95% free of
               near-duplicates, and the oracle's own picks were just as
               redundant and more spatially clumped than the others -- so
               the prediction is no gain. A negative lambda, which favours
               similar tokens, is worth one run for that reason

Scoring layer is a knob: layer 0's keys are available before any decoder
layer runs. Later layers are cheap to reach but depend on more of the
prefill.

Usage:
    python qk_score.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 150 \\
        --ratios 0.25,0.1 --score-layer 0 --out qk_doc.csv
"""

import argparse

import numpy as np
import math

import pandas as pd
import torch

from prune_accuracy import (ClsScorer, FastVScorer, anls, apply_rope,
                            choice_accuracy, exact_match, get_vision_embeds,
                            image_token_id, load_groups, prompt_pieces,
                            repeat_kv, to_pil, topk_set, vqa_accuracy)

VARIANTS = ["no_prune", "prune_seq", "fastv_mask", "qk_mask",
            "cls_mask", "clsfastv_mask", "union_mask", "fmmr_mask",
            "mmr_mask", "cfastv_mask", "cfmmr_mask", "cmmr_mask",
            "cdp_seq", "cdp_mask", "vis_seq", "vis_mask"]
# Published selection methods, each run both ways. *_seq removes the
# unselected tokens (as the papers do); *_mask keeps them cached and hides
# them. The pair isolates the masking axis on top of someone else's
# selector, which is the orthogonality claim in its strongest form.
BASELINE_SEL = {"cdp_seq", "cdp_mask", "vis_seq", "vis_mask"}
# Every variant that ranks with FastV. The scorer used to load only for
# prune_seq/fastv_mask, so a run listing e.g. fmmr_mask alone scored nothing
# and silently dropped the variant.
NEEDS_FASTV = {"prune_seq", "fastv_mask", "clsfastv_mask", "union_mask",
               "fmmr_mask", "mmr_mask", "cfastv_mask", "cfmmr_mask",
               "cmmr_mask"}
CONTRAST = {"cfastv_mask", "cfmmr_mask", "cmmr_mask"}
DEFAULT_RATIOS = [0.25, 0.1]


# ==========================================================================
# Cached-K scorer
# ==========================================================================

class QKScorer:
    """Scores visual blocks by the question's query against the cached keys.

    Reuses FastVScorer's projection handles and head geometry -- the same
    q_proj/k_proj and the same RoPE -- so the only difference from FastV is
    WHAT is scored: the cached visual keys rather than a full attention row
    recomputed after two decoder layers.

    The keys here come from the visual span alone, which is exactly what the
    cache holds and exactly what the mask addresses.
    """

    def __init__(self, fastv, layer_index, block=16, pool="mean", grid=0,
                 mask_block=16, q_rows="last", verbose=True):
        """pool: how a group of keys becomes one score.

        mean pools the keys and scores once, which is cheap but assumes the
        group is coherent enough that its average still points somewhere.
        max scores every token and takes the group's strongest, which costs
        a full token-level dot product but survives groups whose members
        disagree. Note q.mean(K) == mean(q.K), so the two differ only
        through max -- there is no separate "mean after scoring".

        grid: 0 groups consecutive tokens (a strip along the row-major
        order); a positive value treats the tokens as a grid of that width
        and groups square patches instead. InternVL tiles are 16x16, so
        grid=16 with block=4 gives 2x2 patches and block=16 gives 4x4.

        A square patch is spatially compact but scattered in memory: a 4x4
        patch is four separate runs, so it costs four descriptors where a
        strip costs one. mask_block stays at --block
        regardless, so the scores are pooled back to it before the top-k.
        """
        self.fv = fastv
        self.block = block
        self.pool = pool
        self.grid = grid
        self.mask_block = mask_block
        self.q_rows = q_rows
        self.layer_index = layer_index
        self.ok = fastv.ok
        if verbose and self.ok:
            shape = (f"{int(block ** 0.5)}x{int(block ** 0.5)} patch"
                     if grid else f"{block}-token strip")
            print(f"  qk: enabled (layer={layer_index}, {shape}, "
                  f"pool={pool}, q_rows={q_rows}, "
                  f"mask_block={mask_block}, no parameters)")

    def _project(self, h):
        """q and k for one hidden-state tensor, with norms and heads."""
        fv = self.fv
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
        return q, k

    @torch.inference_mode()
    def block_scores(self, embeds, vis_slice, n_vis, q_slice=None):
        """Block scores for the visual span, given the full prompt embeds.

        The hidden states at the scoring layer are captured with a pre-hook,
        the same mechanism FastVScorer uses; recomputing q and k from them is
        what the cache would hand over at inference.
        """
        fv = self.fv
        got = fv._capture(embeds)
        h = got.get("h")
        if h is None:
            return None
        q, k = self._project(h)
        pe = got.get("pe")
        if pe is not None and len(pe) == 2:
            q, k = apply_rope(q, k, pe[0], pe[1])

        nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
        k = repeat_kv(k, nh // nkv).float()

        # Which query rows to score with. FastV and the default here use the
        # prompt's final row, which asks what the token after the question
        # attends to. That discards the question itself: in "what is the
        # total amount?" the rows for "total" and "amount" point at the
        # figure, and only the last row's view is kept. q_rows=all averages
        # the question's own rows instead.
        if self.q_rows == "all" and q_slice is not None:
            q_use = q[:, :, q_slice].float()       # [1, H, n_q, hd]
        else:
            q_use = q[:, :, -1:].float()           # [1, H, 1, hd]
        k_vis = k[:, :, vis_slice]                 # [1, H, n_vis, hd]

        groups = self._group_indices(n_vis, k_vis.device)   # [G, b]
        b = groups.shape[1]

        if self.pool == "mean":
            # q . mean(K) -- one dot product per group.
            k_grp = k_vis[:, :, groups.reshape(-1)].reshape(
                1, nh, groups.shape[0], b, hd).mean(dim=3)
            logits = (q_use @ k_grp.transpose(-1, -2)) / math.sqrt(hd)
            # Average over query rows as well as heads: with one row this is
            # unchanged, with all rows it is the question's mean view.
            g_scores = logits.mean(dim=(1, 2))[0]           # [G]
        else:
            # max needs every token scored first, which costs what FastV's
            # QK costs -- but still no softmax and still no full S x S map.
            tok = (q_use @ k_vis.transpose(-1, -2)) / math.sqrt(hd)
            tok = tok.mean(dim=(1, 2))[0]                   # [n_vis]
            g_scores = tok[groups].max(dim=1).values        # [G]

        return self._to_mask_blocks(g_scores, groups, n_vis,
                                    k_vis.device)

    def _group_indices(self, n_vis, device):
        """Token indices per scoring group, padded to a rectangle.

        Padding repeats the group's first token rather than pointing at a
        zero key: a zero key would score 0 and drag a mean toward it, and
        repeating a real member leaves both mean and max unchanged.
        """
        b = self.block
        if not self.grid:
            nb = (n_vis + b - 1) // b
            idx = torch.arange(nb * b, device=device) % n_vis
            return idx.reshape(nb, b)

        # Square patches inside each tile. InternVL emits whole tiles of
        # grid x grid tokens, so tiles are handled independently and any
        # ragged remainder falls back to strips.
        side = int(round(b ** 0.5))
        if side * side != b:
            raise SystemExit(f"--score-block {b} is not a square; "
                             f"a grid layout needs one")
        g = self.grid
        per_tile = g * g
        n_tiles = n_vis // per_tile
        out = []
        for t in range(n_tiles):
            base = t * per_tile
            for r0 in range(0, g, side):
                for c0 in range(0, g, side):
                    out.append([base + (r0 + dr) * g + (c0 + dc)
                                for dr in range(side) for dc in range(side)])
        rest = n_vis - n_tiles * per_tile
        if rest:
            start = n_tiles * per_tile
            for s0 in range(start, n_vis, b):
                grp = [min(s0 + j, n_vis - 1) for j in range(b)]
                out.append(grp)
        return torch.tensor(out, device=device, dtype=torch.long)

    def _to_mask_blocks(self, g_scores, groups, n_vis, device):
        """Pool group scores onto mask_block-token runs.

        The mask addresses mask_block-token runs whatever shape the scoring
        used, so a 2x2 patch score is spread over the runs it touches. When
        the scoring group already is the fetch block this is a no-op.
        """
        mb = self.mask_block
        nb = (n_vis + mb - 1) // mb
        if self.block == mb and not self.grid:
            return g_scores[:nb]
        acc = torch.zeros(nb, device=device)
        cnt = torch.zeros(nb, device=device)
        flat_blk = torch.div(groups.reshape(-1), mb, rounding_mode="floor")
        flat_val = g_scores[:, None].expand(-1, groups.shape[1]).reshape(-1)
        acc.index_add_(0, flat_blk, flat_val)
        cnt.index_add_(0, flat_blk, torch.ones_like(flat_val))
        return acc / cnt.clamp(min=1)


def rank_norm(x):
    """Map scores to [0, 1] by rank.

    CLS attention mass and FastV logits differ in scale and in distribution
    shape, so adding them raw lets whichever has the larger spread decide
    everything. Ranks discard the magnitudes and keep only the ordering,
    which is all the top-k uses anyway.
    """
    order = x.argsort()
    out = torch.empty_like(x, dtype=torch.float)
    out[order] = torch.linspace(0.0, 1.0, x.numel(), device=x.device)
    return out


def union_select(a_scores, b_scores, k, split):
    """Top share of a, top share of b, merged to exactly k indices.

    Overlap is intended rather than a problem: where both
    signals agree the union is smaller than the two shares, and the slack is
    refilled from whichever signal still ranks the remaining tokens highest.
    So agreement costs nothing and disagreement buys coverage.
    """
    n = a_scores.numel()
    k = min(k, n)
    ka = min(int(round(k * split)), n)
    kb = min(k - ka, n)

    idx = torch.topk(a_scores, ka).indices if ka > 0 else \
        a_scores.new_empty(0, dtype=torch.long)
    if kb > 0:
        idx = torch.cat([idx, torch.topk(b_scores, kb).indices])
    idx = torch.unique(idx)

    if idx.numel() < k:
        # Refill from the combined ranking, skipping what is already in.
        taken = torch.zeros(n, dtype=torch.bool, device=a_scores.device)
        taken[idx] = True
        rest = torch.maximum(rank_norm(a_scores), rank_norm(b_scores))
        rest = rest.masked_fill(taken, float("-inf"))
        extra = torch.topk(rest, k - idx.numel()).indices
        idx = torch.cat([idx, extra])
    return idx.sort().values


@torch.inference_mode()
def mmr_select(base, vis_embeds, k, lam, pool=2.0):
    """Greedy maximal-marginal-relevance selection over a candidate pool.

    base is a per-token relevance in [0, 1] (the rank-normalised blend).
    Candidates are its top pool*k tokens: anything below that would need a
    redundancy bonus larger than its relevance deficit to be picked, which
    the measured redundancy levels make implausible, and restricting the
    pool keeps the similarity matrix small.

    Each step takes the candidate maximising base - lam * max_sim, then
    folds the new pick's similarities into max_sim. With lam=0 this is
    exactly the top-k of base.
    """
    n = base.numel()
    k = min(k, n)
    c = min(n, max(k, int(round(pool * k))))
    cand = torch.topk(base, c).indices
    rel = base[cand].float()

    emb = torch.nn.functional.normalize(
        vis_embeds.index_select(0, cand).float(), dim=-1)
    sim = emb @ emb.T                                   # [c, c]

    max_sim = torch.full((c,), -1.0, device=base.device)
    taken = torch.zeros(c, dtype=torch.bool, device=base.device)
    picks = []
    for _ in range(k):
        # Before anything is picked max_sim is -1 everywhere, so the first
        # pick is the most relevant token whatever the sign of lam.
        score = rel - lam * max_sim.clamp(min=0.0) if lam >= 0 \
            else rel - lam * max_sim                     # lam<0 rewards similarity
        score = score.masked_fill(taken, float("-inf"))
        j = int(score.argmax())
        picks.append(j)
        taken[j] = True
        max_sim = torch.maximum(max_sim, sim[j])
    return cand[torch.tensor(picks, device=base.device)].sort().values


@torch.inference_mode()
def dpp_greedy(q, sim, k):
    """Fast greedy MAP for a DPP with kernel L = diag(q) S diag(q).

    Chen et al. (2018): keep an incremental Cholesky factor so each step
    only needs the new pick's kernel row. d2 holds each candidate's
    marginal gain in log-determinant, which falls as the selection grows
    to cover the directions a candidate would have added.
    """
    n = q.numel()
    k = min(k, n)
    q = q.float()
    d2 = q * q                               # diag(L), since S_ii = 1
    C = torch.zeros(k, n, device=q.device)
    picked = torch.zeros(n, dtype=torch.bool, device=q.device)
    out = []
    j = int(d2.argmax())
    eps = 1e-10
    degenerate_at = None
    for t in range(k):
        out.append(j)
        picked[j] = True
        if t == k - 1:
            break
        dj = d2[j].clamp(min=1e-12).sqrt()
        Lj = q[j] * q * sim[j]
        e = (Lj - C[:t, j] @ C[:t]) / dj if t else Lj / dj
        C[t] = e
        d2 = (d2 - e * e).clamp(min=0.0)
        d2 = d2.masked_fill(picked, float("-inf"))
        if float(d2.max()) <= eps:
            # Every remaining candidate now adds nothing to the determinant:
            # the picks span the feature space. argmax over an all-zero
            # vector returns the lowest index, which would fill the rest of
            # the budget in sequence order -- the top of the image -- rather
            # than by any criterion. Fill by relevance instead.
            degenerate_at = t + 1
            rest = q.masked_fill(picked, float("-inf"))
            need = k - len(out)
            out.extend(torch.topk(rest, need).indices.tolist())
            break
        j = int(d2.argmax())
    dpp_greedy.stats.append(degenerate_at if degenerate_at else k)
    return torch.tensor(out, device=q.device).sort().values


dpp_greedy.stats = []      # step at which the DPP gain ran out, per call


@torch.inference_mode()
def vispruner_select(cls_scores, feats, k, imp_ratio, rounds_frac=0.1,
                     sim=None):
    """Important tokens by CLS attention, then de-duplicated diverse fill.

    The diverse part starts from every token not already chosen and drops,
    each round, a fraction of the excess with the highest max-cosine to the
    others still in the pool -- the most duplicated first -- until exactly
    the remaining budget is left.
    """
    n = cls_scores.numel()
    k = min(k, n)
    k_imp = max(0, min(k, int(round(k * imp_ratio))))
    imp = torch.topk(cls_scores.float(), k_imp).indices if k_imp else \
        cls_scores.new_empty(0, dtype=torch.long)
    keep = torch.ones(n, dtype=torch.bool, device=cls_scores.device)
    keep[imp] = False
    pool = torch.nonzero(keep, as_tuple=True)[0]
    need = k - k_imp
    if sim is None:
        f = torch.nn.functional.normalize(feats.float(), dim=-1)
        sim = f @ f.T
    while pool.numel() > need:
        s = sim.index_select(0, pool).index_select(1, pool).clone()
        s.fill_diagonal_(-1.0)
        red = s.max(dim=1).values             # how duplicated each one is
        excess = pool.numel() - need
        drop = max(1, min(excess, int(round(excess * rounds_frac)) or 1))
        worst = torch.topk(red, drop).indices
        m = torch.ones(pool.numel(), dtype=torch.bool, device=pool.device)
        m[worst] = False
        pool = pool[m]
    return torch.cat([imp, pool]).sort().values


def expand_blocks(bscores, block, n_vis, k):
    """Top blocks by score, expanded to the token indices they cover."""
    want = max(1, min(int(round(k / block)), bscores.numel()))
    chosen = torch.topk(bscores, want).indices.sort().values
    idx = (chosen[:, None] * block
           + torch.arange(block, device=bscores.device)[None, :]).reshape(-1)
    return idx[idx < n_vis]


def tokens_to_blocks(idx, block, n_vis, device):
    """Pool a token-level selection to blocks, so every variant fetches at
    the same granularity and only the ranking differs."""
    nb = (n_vis + block - 1) // block
    mass = torch.zeros(nb, device=device)
    mass.index_add_(0, torch.div(idx, block, rounding_mode="floor"),
                    torch.ones(idx.numel(), device=device))
    return mass


# ==========================================================================
# Two-stage prefill (the mask is applied after the visual KV exists)
# ==========================================================================

def resolve_logits_kwarg(model):
    import inspect
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None
    for n in ("logits_to_keep", "num_logits_to_keep"):
        if n in params:
            return n
    return None


@torch.inference_mode()
def prefill_visual(model, prefix, vis_part, logits_kw):
    """Prefill prompt-prefix plus the visual span, unmasked.

    Masking here instead would give the surviving tokens K and V computed as
    if the dropped ones never existed, which measured about 7 ANLS points
    worse on DocVQA. Only the cache is wanted, so the logits are suppressed:
    without that the lm_head builds a 3328 x vocab tensor and discards it.
    """
    dev = vis_part.device
    embeds = torch.cat([prefix, vis_part], 0)[None]
    L = embeds.shape[1]
    kw = {"inputs_embeds": embeds,
          "attention_mask": torch.ones(1, L, dtype=torch.long, device=dev),
          "position_ids": torch.arange(L, device=dev)[None],
          "use_cache": True}
    if logits_kw:
        kw[logits_kw] = 1
    return model(**kw).past_key_values, L


def graded_bias(scores, keep_idx, n_vis, mask_block, lam, device):
    """An additive attention bias per visual token, instead of on/off.

    A boolean mask throws away everything below the cut. Attention accepts
    any real bias, so the tokens just under the threshold can be attenuated
    rather than removed: the strongest keep a bias of 0 and the rest fade
    toward -lam by their rank. Sequence removal cannot express this at all --
    a token is either in the sequence or not.

    Tokens outside the fetched set still get -inf: they are not read from
    memory, so no bias could apply to them.
    """
    bias = torch.full((n_vis,), float("-inf"), device=device)
    if keep_idx.numel() == 0:
        return bias
    kept = scores[torch.div(keep_idx, mask_block, rounding_mode="floor")]         if scores.numel() < n_vis else scores[keep_idx]
    # Rank within the kept set, 1.0 for the best and 0.0 for the weakest.
    order = kept.argsort(descending=True)
    rank = torch.empty_like(order, dtype=torch.float)
    rank[order] = torch.linspace(1.0, 0.0, kept.numel(), device=device)
    bias[keep_idx] = -lam * (1.0 - rank)
    return bias


@torch.inference_mode()
def _cache_layers(cache):
    if hasattr(cache, "layers"):                       # transformers >= 4.56
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


@torch.inference_mode()
def gather_cache(cache, keep_pos):
    """A dense cache holding only the sequence positions in keep_pos.

    Attending to these keys without a mask is the same softmax as attending
    to the full cache with everything else masked -- same keys, same values
    -- and the keys were rotated at their original positions when written,
    so positions survive. Only the execution changes: k keys on the fast
    kernel instead of all of them through a mask it cannot exploit.
    """
    from transformers import DynamicCache
    out = DynamicCache()
    for li, (k, v) in enumerate(_cache_layers(cache)):
        out.update(k.index_select(2, keep_pos), v.index_select(2, keep_pos),
                   li)
    return out


def answer(model, tok, variant, prefix, vis_embeds, suffix, visible_idx,
           logits_kw, max_new_tokens, vis_bias=None, exec_mode="mask"):
    dev = vis_embeds.device
    n_pre, n_vis, n_suf = prefix.shape[0], vis_embeds.shape[0], suffix.shape[0]

    if variant == "prune_seq" or variant.endswith("_seq"):
        vis_part = vis_embeds.index_select(0, visible_idx)
        embeds = torch.cat([prefix, vis_part, suffix], 0)[None]
        L = embeds.shape[1]
        mask = torch.ones(1, L, dtype=torch.long, device=dev)
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    position_ids=torch.arange(L, device=dev)[None],
                    use_cache=True)
        return decode(model, tok, out, mask, L - 1, max_new_tokens)

    cache, cache_len = prefill_visual(model, prefix, vis_embeds, logits_kw)
    pos = torch.arange(cache_len, cache_len + n_suf, device=dev)[None]

    if vis_bias is not None:
        # A graded bias needs a float mask: an integer 0/1 mask cannot carry
        # intermediate values. Build the additive form directly.
        L = cache_len + n_suf
        fmask = torch.zeros(1, 1, n_suf, L, device=dev,
                            dtype=torch.float32)
        fmask[0, 0, :, n_pre:n_pre + n_vis] = vis_bias
        mask = fmask.to(model.dtype)
        out = model(inputs_embeds=suffix[None], attention_mask=mask,
                    position_ids=pos, past_key_values=cache, use_cache=True)
        text = decode_graded(model, tok, out, mask, int(pos[0, -1]),
                             max_new_tokens)
        del cache
        return text

    if exec_mode == "gather" and visible_idx is not None:
        keep_pos = torch.cat([torch.arange(n_pre, device=dev),
                              n_pre + visible_idx.sort().values])
        compact = gather_cache(cache, keep_pos)
        del cache
        mask = torch.ones(1, keep_pos.numel() + n_suf, dtype=torch.long,
                          device=dev)
        # Positions continue from the ORIGINAL length, as in the masked path.
        out = model(inputs_embeds=suffix[None], attention_mask=mask,
                    position_ids=pos, past_key_values=compact,
                    use_cache=True)
        text = decode(model, tok, out, mask, int(pos[0, -1]), max_new_tokens)
        del compact
        return text

    mask = torch.ones(1, cache_len + n_suf, dtype=torch.long, device=dev)
    if visible_idx is not None:
        vis = torch.zeros(n_vis, dtype=torch.bool, device=dev)
        vis[visible_idx] = True
        mask[0, n_pre:n_pre + n_vis] = vis.long()
    out = model(inputs_embeds=suffix[None], attention_mask=mask,
                position_ids=pos, past_key_values=cache, use_cache=True)
    text = decode(model, tok, out, mask, int(pos[0, -1]), max_new_tokens)
    del cache
    return text


@torch.inference_mode()
def decode_graded(model, tok, out, mask, last_pos, max_new_tokens):
    """Decode carrying a 4D additive mask, which grows by one column and one
    row per generated token."""
    cache = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    ids = [nxt]
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    dev = mask.device
    row = mask[:, :, -1:, :].clone()        # the bias this step attends with
    for _ in range(max_new_tokens - 1):
        if nxt in eos:
            break
        last_pos += 1
        # One new key column, always visible.
        row = torch.cat([row, torch.zeros(1, 1, 1, 1, device=dev,
                                          dtype=row.dtype)], dim=-1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=row,
                    position_ids=torch.tensor([[last_pos]], device=dev),
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)
    del cache
    return tok.decode([i for i in ids if i not in eos],
                      skip_special_tokens=True).strip()


@torch.inference_mode()
def decode(model, tok, out, mask, last_pos, max_new_tokens):
    cache = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    ids = [nxt]
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()
    dev = mask.device
    for _ in range(max_new_tokens - 1):
        if nxt in eos:
            break
        last_pos += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last_pos]], device=dev),
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)
    del cache
    return tok.decode([i for i in ids if i not in eos],
                      skip_special_tokens=True).strip()


# ==========================================================================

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
    ap.add_argument("--score-layer", type=int, default=0,
                    help="layer whose cached keys qk_mask scores against; "
                         "0 is the strict one-pass case")
    ap.add_argument("--block", type=int, default=16,
                    help="the mask always addresses runs "
                         "of this many tokens")
    ap.add_argument("--score-block", type=int, default=None,
                    help="tokens per scoring group; defaults to --block")
    ap.add_argument("--pool", default="mean", choices=["mean", "max"],
                    help="mean pools keys then scores once; max scores every "
                         "token and takes the group maximum")
    ap.add_argument("--exec", default="mask",
                    choices=["mask", "gather", "both"],
                    help="how masked variants run: a mask over the full "
                         "cache, a dense gather of the selected K/V, or "
                         "both side by side (gather rows get an '@g' "
                         "suffix). Same computation in exact arithmetic")
    ap.add_argument("--cdp-theta", type=float, default=1.0,
                    help="CDPruner-style relevance sharpness: q = "
                         "exp(theta * relevance). Larger favours relevance "
                         "over diversity; confirm the paper's value")
    ap.add_argument("--vis-imp-ratio", type=float, default=0.5,
                    help="VisPruner-style share of the budget given to "
                         "CLS-important tokens; confirm the paper's value")
    ap.add_argument("--contrast-beta", type=float, default=1.0,
                    help="weight of the neutral-question FastV subtracted "
                         "(in log space) by the c* variants; 0 is plain "
                         "FastV")
    ap.add_argument("--neutral-question", default="Describe the image.",
                    help="the question whose FastV ranking is taken as "
                         "the question-independent baseline")
    ap.add_argument("--mmr-lambda", type=float, default=0.0,
                    help="redundancy penalty for mmr_mask; 0 is the plain "
                         "blend, negative favours similar tokens")
    ap.add_argument("--mmr-pool", type=float, default=2.0,
                    help="mmr_mask candidate pool as a multiple of k")
    ap.add_argument("--budget-split", type=float, default=0.5,
                    help="union_mask budget share given to CLS; the rest "
                         "goes to FastV. 0 is pure FastV, 1 pure CLS. "
                         "Named apart from --split, which is the dataset "
                         "split")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="clsfastv_mask blend: 0 is pure FastV, 1 is pure "
                         "CLS, both rank-normalised first")
    ap.add_argument("--q-rows", default="last", choices=["last", "all"],
                    help="query rows used for scoring: the prompt's final "
                         "row (FastV's choice) or every question row")
    ap.add_argument("--lam", type=float, default=0.0,
                    help="graded mask strength. 0 keeps the binary mask; "
                         "larger values fade the weaker kept tokens toward "
                         "-lam instead of leaving them fully visible")
    ap.add_argument("--grid", type=int, default=0,
                    help="tile width for square patches (16 for InternVL); "
                         "0 groups consecutive tokens instead")
    ap.add_argument("--limit-images", type=int, default=150)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--ratios", default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="qk_score.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    ratios = ([float(r) for r in args.ratios.split(",")]
              if args.ratios else DEFAULT_RATIOS)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    # An unknown name used to be skipped silently, so a stale copy of this
    # file produced a CSV missing the very variant the run was for. Fail at
    # startup instead.
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; this copy of "
                         f"qk_score.py knows {VARIANTS}")

    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    logits_kw = resolve_logits_kwarg(model)
    dev = model.device

    fv = FastVScorer(model, args.fastv_layer, verbose=True) \
        if NEEDS_FASTV & set(variants) else None
    qk = None
    if "qk_mask" in variants:
        # Its own FastVScorer instance: the scoring layer differs from the
        # FastV baseline's, and sharing one would silently couple them.
        qk_base = FastVScorer(model, args.score_layer, verbose=False)
        qk = QKScorer(qk_base, args.score_layer,
                      args.score_block or args.block, args.pool, args.grid,
                      args.block, args.q_rows)
        if not qk.ok:
            raise SystemExit("qk scorer unavailable on this model")

    cls = None
    if {"cls_mask", "clsfastv_mask", "mmr_mask", "union_mask",
            "cmmr_mask", "vis_seq", "vis_mask"} & set(variants):
        cls = ClsScorer(model, verbose=True)
        if not cls.ok:
            raise SystemExit(
                "the CLS scorer is unavailable on this model; LLaVA-NeXT's "
                "anyres regrouping breaks the token correspondence")

    groups = load_groups(args)
    total_q = sum(len(g) for g in groups)
    print(f"  {len(groups)} images, {total_q} questions")
    print(f"  variants={variants} ratios={ratios} "
          f"score_layer={args.score_layer} mask_block={args.block} "
          f"score_block={args.score_block or args.block} "
          f"pool={args.pool} grid={args.grid} "
          f"q_rows={args.q_rows} lam={args.lam} "
          f"alpha={args.alpha} budget_split={args.budget_split} "
          f"mmr_lambda={args.mmr_lambda}")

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
        isz = first["enc"].get("image_sizes")
        vis_embeds = get_vision_embeds(model, pv, isz)
        n_vis = vis_embeds.shape[0]
        # Query-agnostic, so it is computed once for the whole image -- the
        # property that lets a CLS mask be reused across turns.
        cls_s = cls.scores(pv, n_vis) if cls is not None else None
        if cls is not None and cls_s is None:
            continue

        sim_vv = None
        vis_cache = {}          # VisPruner is question-agnostic: once per k
        if BASELINE_SEL & set(variants):
            fn_ = torch.nn.functional.normalize(vis_embeds.float(), dim=-1)
            sim_vv = fn_ @ fn_.T
            del fn_

        fs_null = None
        if fv is not None and CONTRAST & set(variants):
            # The visual span precedes the question, so this baseline
            # depends only on the image: one neutral pass per image.
            npc = prompt_pieces(model, processor, img, args.neutral_question,
                                args.tiles, img_tok, args.answer_hint)
            if npc is not None:
                e0 = torch.cat([npc["prefix"], vis_embeds,
                                npc["suffix"]], 0)[None]
                fs_null = fv.scores(
                    e0, slice(npc["vis_start"], npc["vis_start"] + n_vis))
                del e0

        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok, args.answer_hint)
            if pieces is None:
                continue
            golds = [str(a) for a in rec["answers"]]
            if not golds:
                continue
            emb = torch.cat([pieces["prefix"], vis_embeds,
                             pieces["suffix"]], 0)[None]
            sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
            n_pre_i = pieces["prefix"].shape[0]
            q_sl = slice(n_pre_i + n_vis, emb.shape[1])   # question rows

            fs = fv.scores(emb, sl) if fv is not None else None
            cdp_rel = None
            if sim_vv is not None and {"cdp_seq", "cdp_mask"} & set(variants):
                q_ids = tok(rec["question"], return_tensors="pt",
                            add_special_tokens=False)["input_ids"].to(dev)
                with torch.inference_mode():
                    q_e = model.get_input_embeddings()(q_ids)[0].float()
                # Mean cosine to the question's tokens, scaled to [0, 1].
                r_ = (torch.nn.functional.normalize(vis_embeds.float(), dim=-1)
                      @ torch.nn.functional.normalize(q_e, dim=-1).T).mean(1)
                cdp_rel = (r_ - r_.min()) / (r_.max() - r_.min()).clamp(
                    min=1e-12)
            qb = (qk.block_scores(emb, sl, n_vis, q_sl)
                  if qk is not None else None)
            del emb
            if fv is not None and fs is None:
                continue

            def emit(name, ratio, idx, scores=None):
                bias = None
                if args.lam > 0 and idx is not None and scores is not None:
                    bias = graded_bias(scores, idx, n_vis, args.block,
                                       args.lam, dev)
                masked = (idx is not None and not name.endswith("_seq")
                          and bias is None)
                runs = [(name, "mask")]
                if masked and args.exec == "gather":
                    runs = [(name, "gather")]
                elif masked and args.exec == "both":
                    runs = [(name, "mask"), (name + "@g", "gather")]
                for vname, mode in runs:
                    emit_one(vname, mode, ratio, idx, bias)

            def emit_one(name, mode, ratio, idx, bias):
                pred = answer(model, tok, name, pieces["prefix"], vis_embeds,
                              pieces["suffix"], idx, logits_kw,
                              args.max_new_tokens, bias, mode)
                rows.append({
                    "exec": mode,
                    "doc": rec["docId"], "question": rec["question"],
                    "variant": name, "keep_ratio": ratio,
                    "visible_tokens": (n_vis if idx is None
                                       else int(idx.numel())),
                    "vision_tokens": n_vis, "block": args.block,
                    "score_layer": args.score_layer,
                    "pool": args.pool, "grid": args.grid,
                    "q_rows": args.q_rows, "lam": args.lam,
                    "alpha": args.alpha,
                    "budget_split": args.budget_split,
                    "mmr_lambda": args.mmr_lambda,
                    "contrast_beta": args.contrast_beta,
                    "cdp_theta": args.cdp_theta,
                    "vis_imp_ratio": args.vis_imp_ratio,
                    "score_block": args.score_block or args.block,
                    "training_free": True,
                    "one_pass": name == "qk_mask",
                    "answer_hint": args.answer_hint, "tag": args.tag,
                    "pred": pred[:200], "gold": golds[0],
                    "anls": round(anls(pred, golds), 4),
                    "exact_match": exact_match(pred, golds),
                    "vqa_acc": round(vqa_accuracy(pred, golds), 4),
                    "choice_acc": choice_accuracy(pred, golds),
                })

            if "no_prune" in variants:
                emit("no_prune", 1.0, None)

            for ratio in ratios:
                k = max(1, int(round(n_vis * ratio)))
                sel = {}
                if fs is not None:
                    # Pool FastV's token ranking to blocks so it fetches at
                    # the same granularity as the block-level scorers.
                    fb = tokens_to_blocks(topk_set(fs, k), args.block,
                                          n_vis, dev)
                    fidx = expand_blocks(fb, args.block, n_vis, k)
                    sel["prune_seq"] = fidx
                    sel["fastv_mask"] = fidx
                if qb is not None:
                    sel["qk_mask"] = expand_blocks(qb.float(), args.block,
                                                   n_vis, k)
                if fs is not None and fs_null is not None:
                    eps = 1e-12
                    cs = (torch.log(fs.float().clamp(min=eps))
                          - args.contrast_beta
                          * torch.log(fs_null.float().clamp(min=eps)))
                    csn = rank_norm(cs)
                    if "cfastv_mask" in variants:
                        sel["cfastv_mask"] = expand_blocks(
                            csn, args.block, n_vis, k)
                    if "cfmmr_mask" in variants:
                        sel["cfmmr_mask"] = mmr_select(
                            csn, vis_embeds, k, args.mmr_lambda,
                            args.mmr_pool)
                    if "cmmr_mask" in variants and cls_s is not None:
                        cmix = (args.alpha * rank_norm(cls_s.float())
                                + (1.0 - args.alpha) * csn)
                        sel["cmmr_mask"] = mmr_select(
                            cmix, vis_embeds, k, args.mmr_lambda,
                            args.mmr_pool)
                if fs is not None and "fmmr_mask" in variants:
                    sel["fmmr_mask"] = mmr_select(
                        rank_norm(fs.float()), vis_embeds, k,
                        args.mmr_lambda, args.mmr_pool)
                if sim_vv is not None and cdp_rel is not None:
                    q_ = torch.exp(args.cdp_theta * cdp_rel)
                    idx_ = dpp_greedy(q_, sim_vv, k)
                    for v_ in ("cdp_seq", "cdp_mask"):
                        if v_ in variants:
                            sel[v_] = idx_
                if cls_s is not None and {"vis_seq", "vis_mask"} & \
                        set(variants):
                    if k not in vis_cache:
                        vis_cache[k] = vispruner_select(
                            cls_s, vis_embeds, k, args.vis_imp_ratio,
                            sim=sim_vv)
                    idx_ = vis_cache[k]
                    for v_ in ("vis_seq", "vis_mask"):
                        if v_ in variants:
                            sel[v_] = idx_
                if cls_s is not None:
                    cn = rank_norm(cls_s.float())
                    if "cls_mask" in variants:
                        sel["cls_mask"] = expand_blocks(cn, args.block,
                                                        n_vis, k)
                    if fs is not None:
                        fn = rank_norm(fs.float())
                        if "clsfastv_mask" in variants:
                            mix = args.alpha * cn + (1.0 - args.alpha) * fn
                            sel["clsfastv_mask"] = expand_blocks(
                                mix, args.block, n_vis, k)
                        if "mmr_mask" in variants:
                            mix = args.alpha * cn + (1.0 - args.alpha) * fn
                            sel["mmr_mask"] = mmr_select(
                                mix, vis_embeds, k, args.mmr_lambda,
                                args.mmr_pool)
                        if "union_mask" in variants:
                            # Selection is at token level here; a block-level
                            # mask would need the union pooled back first.
                            sel["union_mask"] = union_select(
                                cn, fn, k, args.budget_split)
                score_of = {"qk_mask": qb}
                for v in variants:
                    if v == "no_prune" or v not in sel:
                        continue
                    # prune_seq removes tokens, so a graded bias cannot
                    # apply to it; it stays binary by construction.
                    emit(v, ratio, sel[v],
                         None if v.endswith("_seq") else score_of.get(v))

        del vis_embeds
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] doc={str(group[0]['docId'])[:44]} "
              f"vis={n_vis} rows={len(rows)}")

    if not rows:
        raise SystemExit("no rows collected")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    report(df)


def report(df):
    order = [v for v in VARIANTS if v in set(df["variant"])]
    for metric in ("anls", "exact_match"):
        print(f"\n{'=' * 70}\n{metric}\n{'=' * 70}")
        if (df["variant"] == "no_prune").any():
            print(f"reference (no pruning): "
                  f"{df[df['variant'] == 'no_prune'][metric].mean():.4f}")
        sub = df[df["variant"] != "no_prune"]
        if not len(sub):
            continue
        piv = sub.groupby(["keep_ratio", "variant"])[metric].mean().unstack()
        cols = [c for c in order if c in piv.columns]
        print(piv[cols].round(4).to_string())

        if {"fastv_mask", "qk_mask"} <= set(piv.columns):
            print("\nqk_mask - fastv_mask (one-pass vs two-pass, both "
                  "training-free):")
            d = (piv["qk_mask"] - piv["fastv_mask"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))
        pairs = [c for c in piv.columns if c.endswith("@g")
                 and c[:-2] in piv.columns]
        if pairs:
            print("\ngather execution vs masked execution (should be ~0):")
            for c in pairs:
                d = (piv[c] - piv[c[:-2]]) * 100
                print(f"  {c[:-2]:>14}: "
                      + "  ".join(f"r={r}: {v:+.2f}pt" for r, v in d.items()))
        for sq, mk, name in (("cdp_seq", "cdp_mask", "CDPruner-style"),
                             ("vis_seq", "vis_mask", "VisPruner-style")):
            if {sq, mk} <= set(piv.columns):
                print(f"\n{name}: same selection, removed vs masked:")
                d = (piv[mk] - piv[sq]) * 100
                print("  " + "  ".join(f"r={r}: {v:+.1f}pt"
                                       for r, v in d.items())
                      + "   (masking gain on someone else's selector)")
                if "mmr_mask" in piv.columns:
                    d2 = (piv["mmr_mask"] - piv[mk]) * 100
                    print("  ours (mmr_mask) vs " + name + " masked: "
                          + "  ".join(f"r={r}: {v:+.1f}pt"
                                      for r, v in d2.items()))
        if {"fastv_mask", "cfastv_mask"} <= set(piv.columns):
            print("\nremoving FastV's question-independent part:")
            d = (piv["cfastv_mask"] - piv["fastv_mask"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))
        for base, corr in (("fmmr_mask", "cfmmr_mask"),
                           ("mmr_mask", "cmmr_mask")):
            if {base, corr} <= set(piv.columns):
                print(f"\ncorrection on top of {base}:")
                d = (piv[corr] - piv[base]) * 100
                print("  " + "  ".join(f"r={r}: {v:+.1f}pt"
                                       for r, v in d.items()))
        if {"fastv_mask", "fmmr_mask"} <= set(piv.columns):
            print("\nredundancy penalty on FastV alone (no CLS):")
            d = (piv["fmmr_mask"] - piv["fastv_mask"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))
        if {"fmmr_mask", "mmr_mask"} <= set(piv.columns):
            print("\nwhat CLS adds once diversity is in place:")
            d = (piv["mmr_mask"] - piv["fmmr_mask"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))
        if {"clsfastv_mask", "mmr_mask"} <= set(piv.columns):
            print("\nredundancy penalty on top of the blend:")
            d = (piv["mmr_mask"] - piv["clsfastv_mask"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items())
                  + "   (0.0 expected at lambda=0)")
        if {"fastv_mask", "cls_mask", "union_mask"} <= set(piv.columns):
            print("\nsplitting the budget between the two signals:")
            for r in piv.index:
                f_, c_, u_ = (piv.loc[r, "fastv_mask"],
                              piv.loc[r, "cls_mask"],
                              piv.loc[r, "union_mask"])
                best = max(f_, c_)
                extra = ""
                if "clsfastv_mask" in piv.columns:
                    extra = (f"  blend={piv.loc[r, 'clsfastv_mask']:.4f} "
                             f"({100*(u_-piv.loc[r,'clsfastv_mask']):+.1f}pt "
                             f"for the union)")
                print(f"  r={r}: fastv={f_:.4f} cls={c_:.4f} "
                      f"union={u_:.4f}  ({100*(u_-best):+.1f}pt over the "
                      f"better endpoint){extra}")
        if {"fastv_mask", "cls_mask", "clsfastv_mask"} <= set(piv.columns):
            print("\nblending CLS with FastV (alpha sweeps between them):")
            for r in piv.index:
                f_, c_, m_ = (piv.loc[r, "fastv_mask"],
                              piv.loc[r, "cls_mask"],
                              piv.loc[r, "clsfastv_mask"])
                best = max(f_, c_)
                print(f"  r={r}: fastv={f_:.4f} cls={c_:.4f} "
                      f"blend={m_:.4f}  ({100*(m_-best):+.1f}pt over the "
                      f"better endpoint)")
        if {"prune_seq", "qk_mask"} <= set(piv.columns):
            print("\nqk_mask - prune_seq (the training-free headline):")
            d = (piv["qk_mask"] - piv["prune_seq"]) * 100
            print("  " + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))

    if dpp_greedy.stats:
        st = np.array(dpp_greedy.stats)
        print(f"\nDPP ran out of determinant gain after a median of "
              f"{int(np.median(st))} picks (min {st.min()}, max {st.max()}); "
              f"the rest of each budget was filled by relevance")
    vis = df[df["variant"] != "no_prune"].groupby(
        ["keep_ratio", "variant"])["visible_tokens"].mean()
    print("\nvisible tokens (must match across variants):")
    print(vis.round(1).to_string())

    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions -- gaps under about "
          f"{100 * 1.96 * 0.5 / max(1, n_q) ** 0.5:.1f} points are noise.")
    print("""
Reading this:
  qk_mask matching fastv_mask means the two-pass structure buys nothing: the
  mask can be settled from the cached keys before the LLM runs, with no
  parameters.
  qk_mask well below fastv_mask means layer-0 keys do not carry enough.
  Try --score-layer 2 as a diagnostic: if that closes the gap, the issue is
  which layer's keys are read, not the cached-K idea itself.
  The blend only earns its place by beating BOTH endpoints. Landing between
  them means the two signals carry the same information and mixing merely
  interpolates; sweep alpha before concluding either way, since a single
  value can miss an optimum that exists.""")


if __name__ == "__main__":
    main()
