#!/usr/bin/env python3
"""
Does a shared (query-agnostic) keep set actually cost accuracy?

Context. A keep set identical across turns lets the visual KV prefix be
cached (measured: 8.4x over four turns) and lets the turns be batched so one
weight pass serves all of them (measured: 3.4x at four turns). Both collapse
the moment the keep set varies per query, which every published pruning
method makes it do. So the question is what a shared set costs in accuracy.

Methods, all reducing to "keep the top-k visual tokens":

  none    no pruning -- the reference ceiling
  norm    L2 norm of the projected visual embedding.  SHARED, cacheable
  cls     last-layer ViT attention from the CLS token, pooled to match the
          pixel unshuffle (VisionZip-style).  SHARED, cacheable
  fastv   attention from the final prompt position to each visual token at an
          early LLM layer (FastV, default layer 2).  PER-QUERY, defeats both
          caching and batching. This is the STRONG BASELINE the argument
          rests on -- understate it and any claim about shared sets is void
  union   the per-question `fastv` sets for every question on the image,
          merged and trimmed to budget.  Shared and cacheable, but needs all
          questions up front -- an ORACLE ceiling on shared sets, not a
          deployable method

Datasets. DocVQA is read straight from its parquet shards. Anything with a
different layout (GQA splits images and questions into separate configs, for
instance) should be normalised first with prep_dataset.py and passed via
--local-parquet.

Metrics. ANLS is the DocVQA metric. Exact match is also reported because
single-word-answer benchmarks like GQA score that way, and ANLS with a 0.5
threshold is only an approximation of it. Compare methods within a dataset;
absolute numbers are not comparable across metrics or to published figures.

Run --probe first; it exercises every fragile step on one image.

Usage:
    python prune_accuracy.py --model OpenGVLab/InternVL3-8B-hf --probe
    python prune_accuracy.py --model OpenGVLab/InternVL3-8B-hf \
        --limit-images 150 --ratios 0.25,0.1 --out acc_docvqa.csv
    python prune_accuracy.py --model OpenGVLab/InternVL3-8B-hf \
        --local-parquet gqa_testdev.parquet --limit-images 150 \
        --ratios 0.25,0.1 --out acc_gqa.csv
"""

import argparse
import io
import os
import math
import re
import unicodedata
from collections import defaultdict

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()      # generate() runs thousands of times

# Short-answer instruction. Standard VQA harnesses append this, and without
# it an edit-distance metric collapses: InfoVQA answers are values like "2",
# "30" or "pay", while the model replies in sentences, so ANLS scores zero
# even when the correct value appears verbatim in the reply. Measured
# InfoVQA reference ANLS was 0.0734 without it against 0.5997 exact match.
# Every result compared in a paper must use the same setting.
ANSWER_HINT = "\nAnswer the question using a single word or phrase."

ALL_METHODS = ["none", "norm", "cls", "fastv", "union"]
SHARED = {"norm", "cls", "union"}     # identical every turn, so cacheable
DEFAULT_RATIOS = [0.25, 0.1]


# ==========================================================================
# Metrics
# ==========================================================================

def normalize(s):
    s = unicodedata.normalize("NFKC", str(s)).lower().strip()
    s = re.sub(r"[.,;:!?]+$", "", s)
    return re.sub(r"\s+", " ", s)


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds, threshold=0.5):
    """DocVQA metric: best normalised edit similarity over the reference
    answers, zeroed when below the threshold.

    Every harness scores through this function, so the benchmark's own
    metric is switched here by the VLM_METRIC environment variable:
        anls (default)  DocVQA / InfoVQA
        relaxed         ChartQA relaxed accuracy
        vqa             TextVQA / VQAv2 accuracy (10 annotator answers)
        exact           GQA / POPE: the (single) reference matches exactly
        contains        OCRBench: a reference appears inside the answer
    The result columns keep the name "anls" whatever the metric."""
    m = os.environ.get("VLM_METRIC", "anls")
    if m == "relaxed":
        return relaxed_accuracy(pred, golds)
    if m == "vqa":
        return vqa_accuracy(pred, golds)
    if m == "exact":
        return exact_match(pred, golds)
    if m == "contains":
        return contains_match(pred, golds)
    return _anls(pred, golds, threshold)


def _to_number(s):
    t = str(s).strip().lower().replace(",", "").replace("$", "")
    pct = t.endswith("%")
    t = t.rstrip("%").strip()
    try:
        v = float(t)
    except ValueError:
        return None
    return v / 100.0 if pct else v


def relaxed_accuracy(pred, golds, tol=0.05):
    """ChartQA: a numeric answer counts within 5% relative error of the
    reference, any other answer must match exactly (case-insensitive).
    A percentage may be written either way ('35%' or '0.35')."""
    for g in golds:
        pv, gv = _to_number(pred), _to_number(g)
        if pv is not None and gv is not None:
            for a in (pv, pv * 100.0, pv / 100.0):
                if gv == 0 and a == 0:
                    return 1.0
                if gv != 0 and abs(a - gv) / abs(gv) <= tol:
                    return 1.0
            continue
        if normalize(pred) == normalize(g):
            return 1.0
    return 0.0


def _anls(pred, golds, threshold=0.5):
    p = normalize(pred)
    best = 0.0
    for g in golds:
        g = normalize(g)
        if not p and not g:
            best = max(best, 1.0)
            continue
        denom = max(len(p), len(g))
        if denom:
            best = max(best, 1.0 - levenshtein(p, g) / denom)
    return best if best >= threshold else 0.0


def contains_match(pred, golds):
    """OCRBench: correct when a reference answer appears in the prediction
    (case-insensitive; for handwritten math, spaces are ignored too)."""
    p = str(pred).strip().lower()
    for g in golds:
        g = str(g).strip().lower()
        if g and (g in p or g.replace(" ", "") in p.replace(" ", "")):
            return 1.0
    return 0.0


def exact_match(pred, golds):
    """Single-word-answer benchmarks score this way. Generations run long,
    so also accept a reference appearing as a whole word in the output.

    Credit is all-or-nothing against the reference SET, which is right when
    the references are alternative spellings of one answer (DocVQA gives two
    or three) but wrong when they are independent annotator votes. See
    vqa_accuracy for that case.
    """
    p = normalize(pred)
    for g in golds:
        g = normalize(g)
        if not g:
            continue
        if p == g:
            return 1.0
        if re.search(rf"(?<!\w){re.escape(g)}(?!\w)", p):
            return 1.0
    return 0.0


CHOICE_LETTERS = "ABCDEFGH"


def choice_accuracy(pred, golds):
    """Multiple-choice scoring: take the first standalone option letter the
    prediction offers and compare it with the gold letter.

    A letter needs its own matcher. exact_match would accept a stray "a"
    anywhere in a sentence through its substring fallback, and anls would
    score partial credit on a single character, so both are wrong here.
    Predictions arrive as "B", "B." or occasionally "The answer is B", and
    all three should count.

    Known false positive: a prose answer opening with the article "A"
    scores against gold A, because the article is indistinguishable from the
    option letter by this rule. The baked-in instruction keeps predictions
    to a bare letter so it is rare, but it inflates option A slightly and
    should be stated rather than assumed away.
    """
    p = normalize(pred).upper()
    m = re.search(rf"(?<![A-Z])([{CHOICE_LETTERS}])(?![A-Z])", p)
    if not m:
        return 0.0
    got = m.group(1)
    for g in golds:
        g = normalize(g).upper()
        if len(g) == 1 and g in CHOICE_LETTERS and g == got:
            return 1.0
    return 0.0


def vqa_accuracy(pred, golds, consensus=3):
    """VQA accuracy: min(matching annotators / 3, 1).

    TextVQA and VQAv2 collect ten answers per question and score by how many
    annotators agree with the prediction, so a prediction matching one
    outlier scores 1/3 rather than 1. Treating the ten as a set of
    alternatives instead -- which exact_match does -- makes almost anything
    correct: measured TextVQA reference accuracy came out at exactly 1.000
    under exact_match, which is not a real score.

    Only meaningful where the references are annotator votes. On benchmarks
    whose references are spelling variants this understates everything, so
    pick the metric by how the dataset was built, not by which number looks
    better.
    """
    p = normalize(pred)
    if not p:
        return 0.0
    hits = 0
    for g in golds:
        g = normalize(g)
        if not g:
            continue
        if p == g or re.search(rf"(?<!\w){re.escape(g)}(?!\w)", p):
            hits += 1
    return min(hits / consensus, 1.0)


# ==========================================================================
# Module discovery
# ==========================================================================

def dig(root, path):
    node = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


def find_first(model, paths):
    for path in paths:
        node = dig(model, path)
        if isinstance(node, torch.nn.Module):
            return path, node
    return None, None


VISION_TOWER_PATHS = ["model.vision_tower", "vision_tower",
                      "model.visual", "visual",
                      "model.vision_model", "vision_model"]
LLM_PATHS = ["model.language_model", "language_model",
             "model.text_model", "text_model"]
# CLIP-style towers nest their encoder one level deeper
# (vision_tower.vision_model.encoder.layers), so those paths are listed too.
LAYER_PATHS = ["encoder.layer", "encoder.layers", "layers", "blocks",
               "vision_model.encoder.layers", "vision_model.encoder.layer",
               "vision_model.layers"]
ATTN_NAMES = ["self_attn", "attention", "attn", "self_attention"]


def find_layers(module):
    for path in LAYER_PATHS:
        node = dig(module, path)
        if node is not None and len(node):
            return path, node
    return None, None


def find_attn(layer):
    for name in ATTN_NAMES:
        node = getattr(layer, name, None)
        if not isinstance(node, torch.nn.Module):
            continue
        kids = dict(node.named_children())
        if any(k in kids for k in ("q_proj", "qkv", "query")):
            return node
        inner = getattr(node, "attention", None)
        if isinstance(inner, torch.nn.Module):
            return inner
        return node
    return None


def param_dtype_device(module):
    for p in module.parameters():
        return p.dtype, p.device
    return None, None


def find_projector(model):
    """(holder, attribute name) of the vision-to-LLM projector."""
    for holder in (getattr(model, "model", None), model):
        if holder is not None and hasattr(holder, "multi_modal_projector"):
            return holder, "multi_modal_projector"
    return None, None


def vision_features_preproj(model, pixel_values, image_sizes=None):
    """Pixel-shuffled vision features BEFORE the projector.

    The projector is swapped for an identity for the duration of the call,
    so get_image_features runs the tower and the pixel shuffle unchanged and
    hands back its projector input, token order preserved.
    """
    holder, name = find_projector(model)
    if holder is None:
        raise SystemExit("no multi_modal_projector found")
    real = getattr(holder, name)
    setattr(holder, name, torch.nn.Identity())
    try:
        return get_vision_embeds(model, pixel_values, image_sizes)
    finally:
        setattr(holder, name, real)


@torch.inference_mode()
def project_tokens(model, feats):
    """Apply the projector to a set of pre-projector tokens. InternVL's
    projector is per-token (LayerNorm, Linear, GELU, Linear), so projecting
    a subset gives those tokens' full-image projections."""
    holder, name = find_projector(model)
    return getattr(holder, name)(feats)


def get_vision_embeds(model, pixel_values, image_sizes=None):
    """Projector output for one image.

    LLaVA-NeXT tiles by aspect ratio and needs image_sizes to reassemble the
    tiles; InternVL's get_image_features does not take the argument at all.
    Inspecting the signature keeps one code path valid for both.
    """
    import inspect
    for holder in (model, getattr(model, "model", None)):
        fn = getattr(holder, "get_image_features", None) if holder else None
        if callable(fn):
            pv = pixel_values.to(device=model.device, dtype=model.dtype)
            kw = {"pixel_values": pv}
            params = inspect.signature(fn).parameters
            if "image_grid_thw" in params:
                # Qwen-VL: callers pass the processor's image_grid_thw here
                if image_sizes is None:
                    raise SystemExit("this model needs image_grid_thw")
                kw["image_grid_thw"] = image_sizes.to(model.device)
            elif "image_sizes" in params:
                if image_sizes is None:
                    raise SystemExit(
                        "this model needs image_sizes; pass the processor's "
                        "enc['image_sizes'] through")
                kw["image_sizes"] = image_sizes.to(model.device)
            with torch.inference_mode():
                out = fn(**kw)
            if isinstance(out, (list, tuple)):
                out = torch.cat([o.reshape(-1, o.shape[-1]) for o in out], 0)
            return out.reshape(-1, out.shape[-1])
    raise SystemExit("No get_image_features on this model.")


def image_token_id(config, processor):
    for attr in ("image_token_id", "image_token_index"):
        tok = getattr(config, attr, None)
        if isinstance(tok, int):
            return tok
    s = getattr(processor, "image_token", None)
    if isinstance(s, str):
        tok = processor.tokenizer.convert_tokens_to_ids(s)
        if isinstance(tok, int) and tok >= 0:
            return tok
    return None


# ==========================================================================
# Rotary / GQA helpers
# ==========================================================================

def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


# Qwen2-VL / Qwen2.5-VL multimodal RoPE: the text attention receives cos and
# sin as (3, B, L, d), one slice per axis (time, height, width), and mixes
# them by mrope_section before the usual rotation. Every hook here reads the
# phases to rotate its own q/k, so they are merged to the ordinary (B, L, d)
# the moment they are read. MROPE_SECTION stays None for 1-D RoPE models.
MROPE_SECTION = None


def norm_pe(pe):
    if pe is None or MROPE_SECTION is None:
        return pe
    cos, sin = pe
    if cos.dim() != 4:
        return pe
    sec = list(MROPE_SECTION) * 2

    def merge(c):
        return torch.cat([m[i % 3] for i, m in enumerate(c.split(sec, dim=-1))],
                         dim=-1)
    return merge(cos), merge(sin)


def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(1).to(q.dtype)
    sin = sin.unsqueeze(1).to(q.dtype)
    return (q * cos + rotate_half(q) * sin,
            k * cos + rotate_half(k) * sin)


def repeat_kv(k, n_rep):
    if n_rep == 1:
        return k
    B, H, S, D = k.shape
    return k[:, :, None].expand(B, H, n_rep, S, D).reshape(B, H * n_rep, S, D)


class _StopForward(Exception):
    """Raised from a hook to abort the forward once the target layer is
    reached, so the remaining layers never run."""


# ==========================================================================
# Scorers
# ==========================================================================

class FastVScorer:
    """Per-query baseline: attention from the final prompt position to each
    visual token at an early decoder layer.

    The attention map is not retrievable cheaply -- eager output_attentions
    would materialise every layer's full S x S map -- so a pre-hook captures
    layer K's input with its rotary embeddings and only the last query row of
    QK^T is recomputed.
    """

    def __init__(self, model, layer_index=2, verbose=True):
        self.ok = False
        _p, llm = find_first(model, LLM_PATHS)
        if llm is None:
            if verbose:
                print("  fastv: no language model found")
            return
        _lp, layers = find_layers(llm)
        if layers is None or layer_index >= len(layers):
            if verbose:
                print("  fastv: decoder layers missing or index too large")
            return
        self.attn = find_attn(layers[layer_index])
        if self.attn is None:
            if verbose:
                print("  fastv: attention module not found")
            return

        kids = dict(self.attn.named_children())
        if "q_proj" in kids and "k_proj" in kids:
            self.q, self.k, self.mode = kids["q_proj"], kids["k_proj"], "split"
        elif "qkv" in kids:
            self.qkv, self.mode = kids["qkv"], "fused"
        else:
            if verbose:
                print(f"  fastv: no q/k projections in {sorted(kids)}")
            return
        self.q_norm, self.k_norm = kids.get("q_norm"), kids.get("k_norm")

        cfg = getattr(llm, "config", None) or model.config
        cfg = getattr(cfg, "text_config", cfg)
        self.heads = (getattr(self.attn, "num_heads", None)
                      or getattr(cfg, "num_attention_heads", None))
        self.kv_heads = (getattr(self.attn, "num_key_value_heads", None)
                         or getattr(cfg, "num_key_value_heads", None)
                         or self.heads)
        self.head_dim = (getattr(self.attn, "head_dim", None)
                         or getattr(cfg, "head_dim", None)
                         or (getattr(cfg, "hidden_size", 0) // self.heads
                             if self.heads else None))
        if not (self.heads and self.head_dim):
            if verbose:
                print("  fastv: head geometry unknown")
            return
        self.model = model
        self.ok = True
        if verbose:
            print(f"  fastv: enabled (layer={layer_index}/{len(layers)}, "
                  f"heads={self.heads}, kv_heads={self.kv_heads}, "
                  f"head_dim={self.head_dim}, mode={self.mode})")

    def _capture(self, inputs_embeds):
        grabbed = {}

        def pre_hook(_mod, args, kwargs):
            if args:
                grabbed["h"] = args[0].detach()
            elif "hidden_states" in kwargs:
                grabbed["h"] = kwargs["hidden_states"].detach()
            pe = norm_pe(kwargs.get("position_embeddings"))
            if pe is not None:
                grabbed["pe"] = tuple(t.detach() for t in pe)
            raise _StopForward

        handle = self.attn.register_forward_pre_hook(pre_hook,
                                                     with_kwargs=True)
        try:
            mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long,
                              device=inputs_embeds.device)
            with torch.inference_mode():
                self.model(inputs_embeds=inputs_embeds, attention_mask=mask,
                           use_cache=False)
        except _StopForward:
            pass
        finally:
            handle.remove()
        return grabbed

    def scores(self, inputs_embeds, vis_slice, verbose=False):
        if not self.ok:
            return None
        got = self._capture(inputs_embeds)
        h = got.get("h")
        if h is None:
            if verbose:
                print("  fastv: hook captured no hidden states")
            return None
        B, S, D = h.shape
        nh, nkv, hd = self.heads, self.kv_heads, self.head_dim
        with torch.inference_mode():
            if self.mode == "split":
                q, k = self.q(h), self.k(h)
            else:
                q, k, _ = self.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
            q = q.reshape(B, S, nh, hd).transpose(1, 2)
            k = k.reshape(B, S, nkv, hd).transpose(1, 2)
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)
            pe = got.get("pe")
            if pe is not None and len(pe) == 2:
                q, k = apply_rope(q, k, pe[0], pe[1])
            elif verbose:
                print("  fastv: no rotary captured; scores ignore position")
            k = repeat_kv(k, nh // nkv).float()
            logits = (q[:, :, -1:].float() @ k.transpose(-1, -2)) / math.sqrt(hd)
            a = logits.softmax(-1)[:, :, 0].mean(1)[0]
        return a[vis_slice].clone()


# "cls": the CLS row's attention to each patch (default). "recv": the mean
# attention each patch RECEIVES from the other patch rows (CLS row and column
# excluded) -- the signal used for towers without a CLS token
VIS_SCORE = "cls"


class ClsScorer:
    """Shared scorer: last-layer ViT CLS attention, pooled to the projector's
    token grid."""

    def __init__(self, model, verbose=True, layer_index=-1):
        """layer_index picks the ViT block whose CLS attention is read:
        -1 is the last block (the default, unchanged), -2 the penultimate --
        the layer FasterVLM and VisPruner read for LLaVA, because that is
        the layer whose features LLaVA hands to the LLM."""
        self.ok = False
        self.layer_index = layer_index
        _p, self.tower = find_first(model, VISION_TOWER_PATHS)
        if self.tower is None:
            if verbose:
                print("  cls: no vision tower found")
            return
        _lp, layers = find_layers(self.tower)
        if layers is None:
            if verbose:
                print("  cls: ViT blocks not found")
            return
        self.attn = find_attn(layers[layer_index])
        if self.attn is None:
            if verbose:
                print("  cls: attention module not found")
            return
        kids = dict(self.attn.named_children())
        if "q_proj" in kids and "k_proj" in kids:
            self.q, self.k, self.mode = kids["q_proj"], kids["k_proj"], "split"
        elif "query" in kids and "key" in kids:
            self.q, self.k, self.mode = kids["query"], kids["key"], "split"
        elif "qkv" in kids:
            self.qkv, self.mode = kids["qkv"], "fused"
        else:
            if verbose:
                print(f"  cls: no q/k projections in {sorted(kids)}")
            return
        # This tower normalises Q and K before attention; skipping that would
        # give scores that do not match the real attention.
        self.q_norm, self.k_norm = kids.get("q_norm"), kids.get("k_norm")
        cfg = getattr(self.tower, "config", None)
        self.heads = (getattr(self.attn, "num_heads", None)
                      or getattr(cfg, "num_attention_heads", None))
        if not self.heads:
            if verbose:
                print("  cls: head count unknown")
            return
        self.dtype, self.device = param_dtype_device(self.tower)
        self.ok = True
        if verbose:
            print(f"  cls: enabled (layer={layer_index}, mode={self.mode}, "
                  f"heads={self.heads}, q_norm={self.q_norm is not None})")

    def _capture(self, pixel_values):
        grabbed = {}

        def pre_hook(_mod, args, kwargs):
            # InternViT passes the block input positionally; CLIP (LLaVA, in
            # transformers 4.57) passes it as hidden_states=...
            h = args[0] if args else kwargs.get("hidden_states")
            if h is not None:
                grabbed["h"] = h.detach()

        # get_image_features casts internally; calling the tower directly
        # skips that, so match its dtype and device here.
        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        # LLaVA-NeXT hands (B, tiles, C, H, W): anyres splits one image into
        # a base tile plus crops. The tower wants 4D, and get_image_features
        # flattens this before calling it, so do the same here.
        if pv.dim() == 5:
            pv = pv.flatten(0, 1)
        handle = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.inference_mode():
                self.tower(pixel_values=pv)
        finally:
            handle.remove()
        return grabbed.get("h")

    def scores(self, pixel_values, n_out_tokens, verbose=False, agg="mean"):
        """CLS attention per projector token.

        Each projector token covers an f x f group of ViT patches (2x2 for
        InternVL's pixel unshuffle). agg decides how the group's patch
        scores combine: "mean" (the default, unchanged behaviour) or "max",
        which keeps a group whose signal sits in a single patch -- small
        text, a thin line -- from being diluted by its three neighbours.
        """
        if not self.ok:
            return None
        h = self._capture(pixel_values)
        return self.scores_from_hidden(h, n_out_tokens, verbose, agg)

    @torch.inference_mode()
    def embeds_and_scores(self, model, pixel_values, image_sizes=None,
                          aggs=("mean",), pre_projector=False):
        """Projector output AND CLS scores from ONE vision-tower pass.

        scores() runs the tower a second time just to read one block's
        input. Here the same hook rides along with get_vision_embeds, so
        the block's input is captured during the pass that produces the
        embeddings anyway. Returns (vis_embeds, {agg: scores}).
        """
        embed = vision_features_preproj if pre_projector else \
            get_vision_embeds
        if not self.ok:
            return embed(model, pixel_values, image_sizes), None
        grabbed = {}

        def pre_hook(_mod, args, kwargs):
            # InternViT passes the block input positionally; CLIP (LLaVA, in
            # transformers 4.57) passes it as hidden_states=...
            h = args[0] if args else kwargs.get("hidden_states")
            if h is not None:
                grabbed["h"] = h.detach()

        handle = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            vis = embed(model, pixel_values, image_sizes)
        finally:
            handle.remove()
        h = grabbed.get("h")
        out = {a: self.scores_from_hidden(h, vis.shape[0], False, a)
               for a in aggs}
        return vis, out

    def scores_from_hidden(self, h, n_out_tokens, verbose=False, agg="mean"):
        """CLS attention per projector token, from a captured block input."""
        if h is None or h.dim() != 3:
            return None
        B, S, D = h.shape
        nh, hd = self.heads, D // self.heads
        recv = VIS_SCORE == "recv"
        with torch.inference_mode():
            if self.mode == "split":
                q, k = self.q(h if recv else h[:, :1]), self.k(h)
            else:
                qkv = self.qkv(h)
                if qkv.shape[-1] != 3 * D:
                    return None
                q, k, _ = qkv.chunk(3, dim=-1)
                if not recv:
                    q = q[:, :1]
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)
            nq = q.shape[1]
            q = q.reshape(B, nq, nh, hd).transpose(1, 2).float()
            k = k.reshape(B, S, nh, hd).transpose(1, 2).float()
            if not recv:
                attn = ((q @ k.transpose(-1, -2)) / math.sqrt(hd)).softmax(-1)
                a = attn.mean(1)[:, 0, 1:]      # mean over heads, drop CLS
            else:
                # one tile at a time: [heads, S, S] per tile
                rows = []
                for b in range(B):
                    at = ((q[b] @ k[b].transpose(-1, -2)) /
                          math.sqrt(hd)).softmax(-1)          # [nh,S,S]
                    rows.append(at[:, 1:, 1:].mean(0).mean(0))  # received
                a = torch.stack(rows)                         # [B, S-1]

        tiles, n_patch = a.shape
        side = int(round(n_patch ** 0.5))
        if side * side != n_patch or tiles == 0 or n_out_tokens % tiles:
            if verbose:
                print(f"  cls: {n_patch} patches / {n_out_tokens} tokens over "
                      f"{tiles} tiles does not factor")
            return None
        per_tile = n_out_tokens // tiles
        out_side = int(round(per_tile ** 0.5))
        if out_side * out_side != per_tile or out_side == 0 or side % out_side:
            if verbose:
                print(f"  cls: cannot pool {side}x{side} into "
                      f"{out_side}x{out_side}")
            return None
        f = side // out_side                    # 2 for a 2x2 unshuffle
        g = a.reshape(tiles, out_side, f, out_side, f)
        if agg == "max":
            return g.amax(dim=(2, 4)).reshape(-1)
        return g.mean(dim=(2, 4)).reshape(-1)


# ==========================================================================
# Selection
# ==========================================================================

def norm_scores(vis_embeds):
    return vis_embeds.float().norm(dim=-1)


def topk_set(scores, k):
    return torch.topk(scores, min(k, scores.numel())).indices.sort().values


def union_set(per_query_scores, k, n_vis, device):
    """Merge each question's top set, then trim to budget by pooled score.

    Needs every question up front, so this is an oracle ceiling on shared
    sets rather than something deployable.
    """
    share = max(1, k // len(per_query_scores))
    cand = torch.cat([topk_set(s, share) for s in per_query_scores]).unique()
    pooled = torch.stack(per_query_scores).sum(0)
    if cand.numel() > k:
        return cand[torch.topk(pooled[cand], k).indices].sort().values
    extra = k - cand.numel()
    if extra > 0:
        mask = torch.ones(n_vis, dtype=torch.bool, device=device)
        mask[cand] = False
        rest = torch.nonzero(mask, as_tuple=True)[0]
        if rest.numel():
            cand = torch.cat([cand, rest[torch.topk(
                pooled[rest], min(extra, rest.numel())).indices]])
    return cand.sort().values


# ==========================================================================
# Data
# ==========================================================================

def to_pil(obj):
    """Parquet shards hand back {'bytes':..., 'path':...} rather than PIL
    images, because they are read directly rather than through the datasets
    library's Image feature decoding."""
    if hasattr(obj, "convert"):
        return obj.convert("RGB")
    if isinstance(obj, dict):
        if obj.get("bytes"):
            return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
        if obj.get("path"):
            return Image.open(obj["path"]).convert("RGB")
    if isinstance(obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(obj)).convert("RGB")
    return None


def group_and_select(records, args):
    by_doc = defaultdict(list)
    for rec in records:
        by_doc[rec["docId"]].append(rec)
    groups = [v for v in by_doc.values()
              if args.min_questions <= len(v) <= args.max_questions]
    # Sample near the median question count rather than the tail, so the
    # measurement is not biased toward unusually reused images.
    groups.sort(key=lambda g: abs(len(g) - args.target_questions))
    return groups[:args.limit_images]


def load_groups(args):
    if args.local_parquet:
        # Already normalised to docId / question / answers / image by
        # prep_dataset.py or prep_train.py, so only grouping is left.
        #
        # Read one row group at a time. read_table on the whole file fails
        # with "Nested data conversions not implemented for chunked array
        # outputs" as soon as the nested columns (answers, image) span more
        # than one chunk, which happens once the file passes a few hundred
        # rows. Per-row-group conversion keeps each one within a single chunk.
        import pyarrow.parquet as pq
        print(f"  reading {args.local_parquet}")
        pf = pq.ParquetFile(args.local_parquet)
        records = []
        for i in range(pf.num_row_groups):
            records.extend(pf.read_row_group(i).to_pylist())
        return group_and_select(records, args)

    import pyarrow.dataset as pads
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    pattern = f"datasets/{args.dataset}/{args.subset}/{args.split}-*.parquet"
    files = fs.glob(pattern)
    if not files:
        raise SystemExit(
            f"no parquet shards matching {pattern}. If this dataset splits "
            f"images and questions across configs (GQA does), normalise it "
            f"with prep_dataset.py and pass --local-parquet.")
    tbl = pads.dataset(files, filesystem=fs, format="parquet").to_table(
        columns=["docId", "question", "answers", "image"])
    return group_and_select(tbl.to_pylist(), args)


# ==========================================================================
# Inference
# ==========================================================================

def build_prompt(processor, img, question, tiles, answer_hint=True):
    """answer_hint appends the short-answer instruction (see ANSWER_HINT).
    Leave it on unless deliberately measuring the free-form setting."""
    text_q = question + (ANSWER_HINT if answer_hint else "")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": text_q}]}]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    return processor(text=[text], images=[img], return_tensors="pt",
                     crop_to_patches=True, max_patches=tiles)


def prompt_pieces(model, processor, img, question, tiles, img_tok,
                  answer_hint=True):
    """Text embeddings either side of the image placeholder run."""
    enc = build_prompt(processor, img, question, tiles, answer_hint)
    ids = enc["input_ids"].to(model.device)
    pos = torch.nonzero(ids[0] == img_tok, as_tuple=True)[0]
    if pos.numel() == 0:
        return None
    with torch.inference_mode():
        emb = model.get_input_embeddings()(ids)[0]
    ad = getattr(model, "_mrope_adapter", None)
    if ad is not None:
        ad.set_prompt(enc)
    return {"prefix": emb[:pos[0]], "suffix": emb[pos[-1] + 1:], "enc": enc,
            "vis_start": int(pos[0])}


def image_extra(enc):
    """The second argument get_vision_embeds needs: LLaVA-NeXT's image_sizes,
    Qwen-VL's image_grid_thw, or None."""
    if "image_sizes" in enc:
        return enc["image_sizes"]
    return enc.get("image_grid_thw")


class MRopeAdapter:
    """Lets every code path keep passing ORIGINAL 1-D positions on a Qwen-VL
    model. A pre-hook on the text model looks each 1-D position up in the 3-D
    (time, height, width) table the model itself builds for the current
    prompt (get_rope_index); positions past the prompt -- generated tokens --
    continue as text, one step per token on all three axes, as Qwen does.
    Dropping, masking or gathering tokens by their original 1-D index then
    gives them their original 3-D position, which is the convention used
    everywhere else in this study."""

    def __init__(self, model):
        base = getattr(model, "model", model)
        self.rope_index = base.get_rope_index
        self.text = base.language_model
        self.table, self.L, self.next = None, 0, 0
        self._orig = None          # the prompt's own table while compacted
        self.svila_spec = None     # (n_pre, pool, n_vis) of the SparseVILA pool
        self.handle = self.text.register_forward_pre_hook(
            self._hook, with_kwargs=True)

    def compact_on(self, n_pre, pool_idx, n_vis):
        """SparseVILA on multimodal RoPE: 'reconstruct the minimal
        contiguous positional grid along temporal, height and width, then
        shift the following text positions'. Every axis of the kept visual
        tokens is rank-compressed (kept values -> 0, 1, 2, ... from the
        image's own start), the text after the image starts right after the
        compressed grid. Contiguous 1-D positions over prefix + pool +
        suffix then map onto that grid."""
        if self._orig is None:
            self._orig = (self.table, self.L, self.next)
        T = self._orig[0]
        ps = pool_idx.sort().values.to(T.device)
        pre = T[:, :n_pre]
        img = T[:, n_pre:n_pre + n_vis]
        kept = img[:, ps]
        new = torch.empty_like(kept)
        for a in range(3):
            u = torch.unique(kept[a])                     # sorted
            new[a] = img[a].min() + torch.searchsorted(u, kept[a])
        suf = T[:, n_pre + n_vis:]
        if suf.shape[1]:
            suf = suf - suf[:, :1] + (new.max() + 1)
        self.table = torch.cat([pre, new, suf], 1)
        self.L = self.table.shape[1]
        self.next = int(self.table.max()) + 1

    def compact_off(self):
        if self._orig is not None:
            self.table, self.L, self.next = self._orig
            self._orig = None

    @torch.inference_mode()
    def set_prompt(self, enc):
        dev = next(self.text.parameters()).device
        ids = enc["input_ids"].to(dev)
        grid = enc.get("image_grid_thw")
        grid = None if grid is None else grid.to(dev)
        pos3, _ = self.rope_index(ids, grid, None, None,
                                  torch.ones_like(ids))
        self.table = pos3[:, 0, :]                    # (3, L)
        self.L = ids.shape[1]
        self.next = int(self.table.max()) + 1
        self._orig = None

    def _hook(self, _m, args, kwargs):
        pid = kwargs.get("position_ids")
        if self.table is None or pid is None or pid.dim() != 2:
            return None
        # every row of a batch is mapped with the CURRENT prompt's table,
        # so a batch must hold copies of one session (batch_bench
        # --replicate); positions past the prompt continue as text
        out = torch.empty(3, *pid.shape, dtype=torch.long, device=pid.device)
        inside = pid < self.L
        if bool(inside.any()):
            out[:, inside] = self.table[:, pid[inside]]
        if bool((~inside).any()):
            out[:, ~inside] = (pid[~inside] - self.L + self.next)[None]
        kwargs["position_ids"] = out
        return args, kwargs


class RecvScorer:
    """Pool signal for towers without a CLS token (Qwen2.5-VL): how much
    attention each patch RECEIVES, averaged over every query patch and head,
    in one of the tower's full-attention blocks (the others are windowed).
    Patches are pooled 2x2 per merged token, then put back in the token
    order the merger outputs. Same interface as ClsScorer.scores()."""

    def __init__(self, model, verbose=True, layer_index=-1):
        base = getattr(model, "model", model)
        self.vis = getattr(base, "visual", None) or getattr(model, "visual",
                                                            None)
        self.ok, self.grid = False, None
        if self.vis is None:
            if verbose:
                print("  recv: no Qwen-VL vision tower")
            return
        full = list(getattr(self.vis, "fullatt_block_indexes", []) or [])
        if not full:
            if verbose:
                print("  recv: no full-attention block")
            return
        # -1 = last full-attention block, -2 = the one before it, ...
        self.block = full[layer_index] if layer_index < 0 else layer_index
        self.attn = self.vis.blocks[self.block].attn
        self.heads = self.attn.num_heads
        self.unit = self.vis.spatial_merge_unit
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qm
        self.rot = qm.apply_rotary_pos_emb_vision
        self.dtype, self.device = param_dtype_device(self.vis)
        self.ok = True
        if verbose:
            print(f"  recv: enabled (full-attention block {self.block} of "
                  f"{len(self.vis.blocks)}, heads={self.heads}, "
                  f"merge unit={self.unit})")

    def _hook(self, grabbed):
        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs.get("hidden_states")
            grabbed["h"] = h.detach()
            grabbed["pe"] = kwargs.get("position_embeddings")
        return self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)

    @torch.inference_mode()
    def embeds_and_scores(self, model, pixel_values, image_sizes=None,
                          aggs=("mean",), pre_projector=False):
        """Visual embeddings AND the pool signal from ONE tower pass (the
        hook rides along with get_vision_embeds), so timing pays for the
        tower once. image_sizes carries image_grid_thw for Qwen."""
        grabbed = {}
        if image_sizes is not None:
            self.grid = image_sizes
        handle = self._hook(grabbed)
        try:
            vis = get_vision_embeds(model, pixel_values, image_sizes)
        finally:
            handle.remove()
        out = {a: self._from_grab(grabbed, vis.shape[0], False, a)
               for a in aggs}
        return vis, out

    @torch.inference_mode()
    def scores(self, pixel_values, n_out_tokens, verbose=False, agg="mean"):
        if not self.ok or self.grid is None:
            return None
        grabbed = {}
        grid = self.grid.to(self.device)
        handle = self._hook(grabbed)
        try:
            self.vis(pixel_values.to(self.device, self.dtype), grid_thw=grid)
        finally:
            handle.remove()
        return self._from_grab(grabbed, n_out_tokens, verbose, agg)

    @torch.inference_mode()
    def _from_grab(self, grabbed, n_out_tokens, verbose=False, agg="mean"):
        h, pe = grabbed.get("h"), grabbed.get("pe")
        if h is None or pe is None or self.grid is None:
            return None
        grid = self.grid.to(self.device)
        S = h.shape[0]
        q, k, _ = self.attn.qkv(h).reshape(S, 3, self.heads, -1) \
            .permute(1, 0, 2, 3).unbind(0)
        q, k = self.rot(q, k, pe[0], pe[1])
        q = q.transpose(0, 1).float()                 # (H, S, d)
        k = k.transpose(0, 1).float()
        scale = q.shape[-1] ** -0.5
        recv = torch.zeros(S, device=h.device)
        for i in range(0, S, 512):                    # bounded memory
            a = (q[:, i:i + 512] @ k.transpose(-1, -2) * scale).softmax(-1)
            recv += a.sum(dim=(0, 1))
        units = recv.reshape(-1, self.unit)
        u = units.amax(1) if agg == "max" else units.mean(1)
        # blocks run in window order; the merger output is put back in
        # raster order, so permuted unit j is output token window_index[j]
        win, _ = self.vis.get_window_index(grid)
        tok = torch.empty_like(u)
        tok[win.to(u.device)] = u
        if tok.numel() != n_out_tokens:
            if verbose:
                print(f"  recv: {tok.numel()} merged units, "
                      f"{n_out_tokens} tokens")
            return None
        return tok


# Which Qwen-VL vision block the RecvScorer reads: None = last full-attention
# block; a non-negative number = that absolute block index; a negative number
# = that entry of the full-attention block list. Set by --recv-block.
RECV_BLOCK = None


def is_qwen_vl(model):
    base = getattr(model, "model", model)
    return hasattr(base, "visual") and hasattr(base, "get_rope_index")


def make_pool_scorer(model, verbose=True, layer_index=-1):
    """ClsScorer for CLS towers; RecvScorer for Qwen-VL. For Qwen, the
    penultimate-block choice (-2) maps to the last full-attention block,
    the closest analogue of the CLS read used elsewhere."""
    if type(model).__name__.startswith("LlavaNext"):
        # packed AnyRes layout (unpad, newline tokens): lnx.LnxClsScorer
        import lnx
        return lnx.LnxClsScorer(model, verbose, -2 if layer_index in (-1, -2) else layer_index)
    if is_qwen_vl(model):
        if RECV_BLOCK is not None:
            return RecvScorer(model, verbose, RECV_BLOCK)
        return RecvScorer(model, verbose, -1 if layer_index in (-1, -2)
                          else layer_index)
    return ClsScorer(model, verbose, layer_index)


def install_qwen(model, processor, max_pixels=1280 * 28 * 28):
    """Qwen-VL set-up: the M-RoPE adapter, the phase merge for the hooks,
    and a fixed pixel budget so the number of visual tokens is bounded."""
    global MROPE_SECTION
    if not is_qwen_vl(model):
        if os.environ.get("QWEN_EAGER_FP32") == "1":
            internvl_eager_fp32(model)
        return False
    tc = getattr(model.config, "text_config", model.config)
    rs = getattr(tc, "rope_scaling", None) or \
        getattr(model.config, "rope_scaling", None) or {}
    MROPE_SECTION = rs.get("mrope_section")
    model._mrope_adapter = MRopeAdapter(model)
    ip = getattr(processor, "image_processor", None)
    if ip is not None:
        ip.max_pixels = max_pixels
        if isinstance(getattr(ip, "size", None), dict):
            ip.size["longest_edge"] = max_pixels
    print(f"  qwen-vl: M-RoPE adapter on, mrope_section={MROPE_SECTION}, "
          f"max_pixels={max_pixels}")
    if os.environ.get("QWEN_EAGER_FP32") == "1":
        qwen_eager_fp32()
    return True


def qwen_eager_fp32():
    """QWEN_EAGER_FP32=1 (2026-11-05): Qwen2.5-VL's eager attention (LLM and vision tower) computed in float32 --
    QK^T, mask, softmax and PV -- and cast back to the input dtype. In bf16 the eager path breaks some answers
    off into '\\n addCriterion' (addcrit/cause_test.py: 9 of 11 such answers; 0 with float32 or sdpa). sdpa
    runs (the latency harness) never call this function."""
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as mq
    if getattr(mq.eager_attention_forward, "_fp32", False):
        return
    orig = mq.eager_attention_forward

    def fp32(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
        m = None if attention_mask is None else attention_mask.float()
        o, w = orig(module, query.float(), key.float(), value.float(), m, scaling, dropout, **kw)
        return o.to(query.dtype), (None if w is None else w.to(query.dtype))
    fp32._fp32 = True
    mq.eager_attention_forward = fp32
    print("  qwen-vl: eager attention in float32 (QWEN_EAGER_FP32=1)", flush=True)


def _fp32_wrap(mod, label):
    """replace mod.eager_attention_forward by a float32 version (QK^T, mask, softmax, PV), output cast back"""
    if getattr(mod.eager_attention_forward, "_fp32", False):
        return
    orig = mod.eager_attention_forward

    def fp32(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
        m = None if attention_mask is None else attention_mask.float()
        o, w = orig(module, query.float(), key.float(), value.float(), m, scaling, dropout, **kw)
        return o.to(query.dtype), (None if w is None else w.to(query.dtype))
    fp32._fp32 = True
    mod.eager_attention_forward = fp32
    print(f"  {label}: eager attention in float32 (QWEN_EAGER_FP32=1)", flush=True)


def internvl_eager_fp32(model):
    """QWEN_EAGER_FP32=1 widened to InternVL3 (2026-11-06): its language model is Qwen2 and its bf16 eager
    attention stutters some answers ('Acceptablele', '330' for 30; addcrit/iv3/stutter_count.py), as Qwen2.5-VL
    did. Patches the Qwen2 LLM's and the InternVL vision tower's eager attention. InternVL3.5 (Qwen3 LLM) showed
    no such answers and is left as it is. sdpa runs never call eager_attention_forward."""
    tc = getattr(model.config, "text_config", model.config)
    if getattr(tc, "model_type", "") != "qwen2" or "internvl" not in getattr(model.config, "model_type", ""):
        return
    import transformers.models.internvl.modeling_internvl as mi
    import transformers.models.qwen2.modeling_qwen2 as m2
    _fp32_wrap(m2, "internvl3 (qwen2 LLM)")
    _fp32_wrap(mi, "internvl3 (vision tower)")


@torch.inference_mode()
def answer(model, tokenizer, prefix, vis_embeds, keep_idx, suffix,
           max_new_tokens):
    kept = (vis_embeds if keep_idx is None
            else vis_embeds.index_select(0, keep_idx))
    embeds = torch.cat([prefix, kept, suffix], 0)[None]
    mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    out = model.generate(inputs_embeds=embeds, attention_mask=mask,
                         max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


# ==========================================================================

def run_probe(model, processor, args):
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)

    # Prefer a real image from the dataset -- a flat grey one cannot reveal
    # whether the scorers are picking anything meaningful.
    img = None
    try:
        groups = load_groups(argparse.Namespace(
            **{**vars(args), "limit_images": 1, "min_questions": 2,
               "max_questions": 8, "target_questions": 4}))
        if groups:
            img = to_pil(groups[0][0]["image"])
            print(f"  probe image from dataset: {img.size}")
    except SystemExit as e:
        print(f"  dataset unavailable ({e}); falling back to a grey image")
    if img is None:
        img = Image.new("RGB", (1600, 2200), (128, 128, 128))

    pieces = prompt_pieces(model, processor, img, "What is the total amount?",
                           args.tiles, img_tok)
    if pieces is None:
        raise SystemExit("no image placeholder in the prompt")
    pv = pieces["enc"]["pixel_values"]
    isz = pieces["enc"].get("image_sizes")
    vis = get_vision_embeds(model, pv, isz)
    n_vis = vis.shape[0]
    print(f"  pixel_values {tuple(pv.shape)} dtype={pv.dtype}")
    print(f"  tiles={pv.shape[0]} visual tokens={n_vis}")

    n = norm_scores(vis)
    print(f"  norm: min={n.min():.4g} max={n.max():.4g}")

    cls = ClsScorer(model, verbose=True)
    cs = cls.scores(pv, n_vis, verbose=True)
    fv = FastVScorer(model, args.fastv_layer, verbose=True)
    embeds = torch.cat([pieces["prefix"], vis, pieces["suffix"]], 0)[None]
    sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
    fs = fv.scores(embeds, sl, verbose=True)

    # A degenerate scorer is the failure mode that silently ruins the study,
    # so surface concentration rather than trusting it.
    k = max(1, n_vis // 4)
    for label, s in (("cls", cs), ("fastv", fs)):
        if s is None:
            print(f"  {label} -> unavailable")
            continue
        top = torch.topk(s, k).values.sum() / s.sum()
        print(f"  {label} -> {tuple(s.shape)} min={s.min():.4g} "
              f"max={s.max():.4g}; top-25% holds {top:.1%} of the mass "
              f"(~25% would mean it carries no information)")

    cases = [("full", None), ("norm", topk_set(n, k))]
    if cs is not None:
        cases.append(("cls", topk_set(cs, k)))
    if fs is not None:
        cases.append(("fastv", topk_set(fs, k)))
    for label, idx in cases:
        pred = answer(model, tok, pieces["prefix"], vis, idx,
                      pieces["suffix"], args.max_new_tokens)
        print(f"  {label:>7} -> {pred[:90]!r}")
    print("\n  probe complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--probe", action="store_true")
    # DocVQA-shaped shards read straight from the hub
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    # anything else, normalised by prep_dataset.py
    ap.add_argument("--local-parquet", default=None,
                    help="normalised parquet with docId/question/answers/image")
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--fastv-layer", type=int, default=2,
                    help="decoder layer whose attention ranks tokens (FastV K)")
    ap.add_argument("--limit-images", type=int, default=150)
    ap.add_argument("--min-questions", type=int, default=3)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--ratios", default=None)
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true",
                    help="omit the short-answer instruction (free-form)")
    ap.add_argument("--out", default="prune_accuracy.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint

    ratios = ([float(r) for r in args.ratios.split(",")]
              if args.ratios else DEFAULT_RATIOS)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    if img_tok is None:
        raise SystemExit("could not resolve the image placeholder token id")

    if args.probe:
        run_probe(model, processor, args)
        return

    cls = ClsScorer(model, verbose=True) if "cls" in methods else None
    if cls is not None and not cls.ok:
        print("  dropping cls")
        methods = [m for m in methods if m != "cls"]
        cls = None

    need_fastv = "fastv" in methods or "union" in methods
    fv = FastVScorer(model, args.fastv_layer, verbose=True) if need_fastv \
        else None
    if fv is not None and not fv.ok:
        # union is built from fastv scores, so it cannot survive alone.
        print("  dropping fastv and union")
        methods = [m for m in methods if m not in ("fastv", "union")]
        fv = None

    groups = load_groups(args)
    total_q = sum(len(g) for g in groups)
    if not groups:
        raise SystemExit("no image groups met the question-count filters")
    print(f"  {len(groups)} images, {total_q} questions "
          f"({total_q / len(groups):.2f} per image)")
    print(f"  methods={methods}  ratios={ratios}")
    print(f"  ~{total_q * (1 + (len(methods) - 1) * len(ratios))} generations")

    pruning_methods = [m for m in methods if m != "none"]
    rows = []
    vis_counts = []

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            print(f"  [!] image {gi}: cannot decode "
                  f"{type(group[0]['image'])}; skipping")
            continue

        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok,
                              getattr(args, "answer_hint", True))
        if first is None:
            continue
        pv = first["enc"]["pixel_values"]
        isz = first["enc"].get("image_sizes")
        vis_embeds = get_vision_embeds(model, pv, isz)
        n_vis = vis_embeds.shape[0]
        vis_counts.append(n_vis)

        # Shared scores: computed once per image, which is the property that
        # makes them cacheable across turns.
        cls_s = cls.scores(pv, n_vis) if cls else None
        nrm_s = norm_scores(vis_embeds) if "norm" in methods else None

        per_q = []
        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok,
                                   getattr(args, "answer_hint", True))
            if pieces is None:
                continue
            entry = {"rec": rec, "prefix": pieces["prefix"],
                     "suffix": pieces["suffix"], "scores": None}
            if fv is not None:
                embeds = torch.cat([pieces["prefix"], vis_embeds,
                                    pieces["suffix"]], 0)[None]
                sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
                entry["scores"] = fv.scores(embeds, sl)
                del embeds
            per_q.append(entry)
        if not per_q:
            continue
        have_fastv = all(q["scores"] is not None for q in per_q)

        def record(q, method, ratio, idx, overlap=None):
            rec = q["rec"]
            golds = [str(a) for a in rec["answers"]]
            pred = answer(model, tok, q["prefix"], vis_embeds, idx,
                          q["suffix"], args.max_new_tokens)
            rows.append({
                "doc": rec["docId"], "question": rec["question"],
                "method": method,
                "cacheable": method in SHARED or method == "none",
                "keep_ratio": ratio,
                "kept_tokens": n_vis if idx is None else int(idx.numel()),
                "vision_tokens": n_vis, "questions_on_image": len(per_q),
                "pred": pred[:200], "gold": golds[0] if golds else "",
                "anls": round(anls(pred, golds), 4),
                "exact_match": exact_match(pred, golds),
                "vqa_acc": round(vqa_accuracy(pred, golds), 4),
                "choice_acc": choice_accuracy(pred, golds),
                "answer_hint": args.answer_hint,
                "overlap_with_per_query": overlap,
            })

        if "none" in methods:
            for q in per_q:
                record(q, "none", 1.0, None)

        for ratio in ratios:
            k = max(1, int(round(n_vis * ratio)))
            shared = {}
            if nrm_s is not None:
                shared["norm"] = topk_set(nrm_s, k)
            if cls_s is not None:
                shared["cls"] = topk_set(cls_s, k)
            if "union" in methods and have_fastv:
                shared["union"] = union_set([q["scores"] for q in per_q], k,
                                            n_vis, model.device)

            for q in per_q:
                pq_idx = (topk_set(q["scores"], k)
                          if q["scores"] is not None else None)
                for m in pruning_methods:
                    idx = pq_idx if m == "fastv" else shared.get(m)
                    if idx is None:
                        continue
                    overlap = None
                    if m in SHARED and pq_idx is not None:
                        overlap = round(
                            torch.isin(pq_idx, idx).sum().item()
                            / pq_idx.numel(), 4)
                    record(q, m, ratio, idx, overlap)

        del vis_embeds, cls_s, nrm_s, per_q
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] doc={group[0]['docId']} "
              f"vis={n_vis} rows={len(rows)}")

    if not rows:
        raise SystemExit("no rows collected")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    if vis_counts:
        s = pd.Series(vis_counts)
        print(f"visual tokens per image: min={s.min()} p50={int(s.median())} "
              f"max={s.max()}")
    report(df)


def report(df):
    for metric in ("anls", "exact_match"):
        print(f"\n{'=' * 60}\n{metric}\n{'=' * 60}")
        if (df["method"] == "none").any():
            print(f"reference (no pruning): "
                  f"{df[df['method'] == 'none'][metric].mean():.4f}")
        sub = df[df["method"] != "none"]
        if not len(sub):
            continue
        piv = sub.groupby(["keep_ratio", "method"])[metric].mean().unstack()
        print(piv.round(4).to_string())

        if "fastv" in piv.columns:
            print(f"\ngap vs per-query `fastv`, in points "
                  f"(positive means the shared set did better):")
            for m in piv.columns:
                if m == "fastv":
                    continue
                d = (piv[m] - piv["fastv"]) * 100
                tag = "cacheable" if m in SHARED else ""
                print(f"  {m:>6} {tag:>10}: " +
                      "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))
            if "union" in piv.columns:
                worst = ((piv["union"] - piv["fastv"]) * 100).min()
                if worst < -5:
                    print(f"  [!] union trails fastv by {-worst:.1f}pt "
                          f"somewhere. The oracle merges the fastv sets, so "
                          f"it should not -- check the scorer.")

    ov = df[df["overlap_with_per_query"].notna()].groupby(
        ["keep_ratio", "method"])["overlap_with_per_query"].mean()
    if len(ov):
        print("\nmean overlap of the shared set with the per-query set:")
        print(ov.round(3).to_string())

    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions -- gaps under about "
          f"{100 * 1.96 * 0.5 / max(1, n_q) ** 0.5:.1f} points are inside "
          f"the noise here.")
    print("Weigh any gap against what a shared set unlocks: prefix cache "
          "reuse (~8.4x over four turns) plus turn batching (~3.4x).")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- progress
import time as _time
_PROG_START = _time.time()
_PROG = {}


def _fmt_dur(sec):
    sec = int(round(max(sec, 0)))
    h, rem = divmod(sec, 3600)
    m, s_ = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s_}s"
    return f"{s_}s"


def eta(done, total, key="main"):
    """'elapsed …, about … left' for a per-item progress line. The first item is
    treated as warm-up: the rate comes from items after it."""
    now = _time.time()
    if key not in _PROG:
        _PROG[key] = (now, done)
        return f"elapsed {_fmt_dur(now - _PROG_START)}, estimating time left"
    t0, d0 = _PROG[key]
    if done <= d0:
        return f"elapsed {_fmt_dur(now - _PROG_START)}"
    rate = (now - t0) / (done - d0)
    rem = rate * (total - done)
    return (f"elapsed {_fmt_dur(now - _PROG_START)}, about {_fmt_dur(rem)} left "
            f"({rate:.1f} s per image)")
