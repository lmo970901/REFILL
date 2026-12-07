#!/usr/bin/env python3
"""
LLaVA-NeXT (llava-hf/llava-v1.6-vicuna-7b-hf) support for the harnesses (TASK_llava_next.md).

Token layout. AnyRes gives one base image (336x336, the thumbnail's role) plus 2-4 crops of the
padded grid; CLIP ViT-L/14 makes 24x24 = 576 patches per crop, one LLM token per patch (no pixel
shuffle). pack_image_features keeps the base image's 576 tokens first, then the grid crops arranged
on the full canvas, cut back to the original aspect (unpad, whole token rows / columns) with one
image_newline token after every canvas row. layout() runs the model's own pack_image_features on
patch ids, so every LLM image token is known as (crop, patch) or newline (-1, -1).

Pixel rule (pre-encoder pool), on 14x14-pixel tokens: mean pixel variation per token x the AnyRes
magnification s = min(grid w / w, grid h / h) (never below 1 for grads:), content when >= tau,
the 3x3 neighbours of content inside the same crop kept, the base image always kept, newline
tokens always kept (they carry no pixels). Patches cut off by unpad never reach the LLM and are
not encoded either.

Pre-encoder removal (vis_pruned): every crop keeps its [CLS] and the original absolute position
embedding of each kept patch (embeddings are built for the full crop, then the kept rows taken);
crops are padded to one length and encoded as one batch with the padded keys masked
(attention never crosses crops, as in the model). The penultimate
block's output (vision_feature_layer -2) goes through the model's projector and pack_image_features
with removed rows zero, so the result has the dense layout; removed rows are meaningless and stay
out of the pool. selfcheck(): all patches kept must equal the model's own image features bitwise.
"""

import torch
import torch.nn.functional as F

TOKS, SIDE, PATCH = 576, 24, 14


def is_llava_next(model):
    return type(model).__name__.startswith("LlavaNext")


def is_llava_name(name):
    return "llava" in str(name).lower()


def load_dtype(name):
    """LLaVA-NeXT checkpoints and the official baselines run in float16; everything else bf16"""
    return torch.float16 if is_llava_name(name) else torch.bfloat16


def _base(model):
    return model.model


def n_crops(model, enc):
    from transformers.models.llava_next.modeling_llava_next import image_size_to_num_patches
    cfg = model.config
    return image_size_to_num_patches(enc["image_sizes"][0], cfg.image_grid_pinpoints,
                                     cfg.vision_config.image_size)


def crops(model, enc):
    pv = enc["pixel_values"]
    if pv.dim() == 5:
        pv = pv[0]
    return pv[:n_crops(model, enc)]


@torch.no_grad()
def layout(model, enc):
    """(crop, patch) per LLM image token in the model's order; newline tokens (-1, -1)"""
    n = n_crops(model, enc)
    ids = torch.arange(n * TOKS, dtype=torch.float64).reshape(n, TOKS, 1)
    feats, _ = _base(model).pack_image_features([ids], enc["image_sizes"], "default",
                                                torch.tensor([-1.0], dtype=torch.float64))
    g = feats[0][:, 0].round().long()
    crop = torch.where(g >= 0, g // TOKS, torch.full_like(g, -1))
    patch = torch.where(g >= 0, g % TOKS, torch.full_like(g, -1))
    return crop, patch


def magnification(model, enc, orig_wh):
    """AnyRes resize factor of the grid crops (aspect kept, then padded)"""
    from transformers.image_processing_utils import select_best_resolution
    w, h = orig_wh
    bh, bw = select_best_resolution((h, w), model.config.image_grid_pinpoints)
    return min(bw / w, bh / h)


@torch.no_grad()
def token_grad(pv, processor, device):
    """previt.token_grad_gpu on 14x14-pixel tokens: [crops x 576]"""
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    x = (pv.to(device=device, dtype=torch.float32) * std + mean).clamp(0, 1).mean(1)
    gx = (x[:, :, 1:] - x[:, :, :-1]).abs()[:, :-1, :]
    gy = (x[:, 1:, :] - x[:, :-1, :]).abs()[:, :, :-1]
    g = F.pad(gx + gy, (0, 1, 0, 1))
    return F.avg_pool2d(g[:, None], PATCH)[:, 0].reshape(-1)


def keep_patches(model, processor, enc, orig_wh, rule, device):
    """bool [crops x 576]: patches the pre-encoder pool keeps (crop 0 = base image, all kept).
        grads:<tau>  variation x max(1, s) >= tau, 3x3 neighbours inside the crop
        gradn:<tau>  variation x s (also below 1)
        all          every patch (dense / selection-only pool)"""
    pv = crops(model, enc)
    n = pv.shape[0]
    if rule == "all":
        return torch.ones(n * TOKS, dtype=torch.bool, device=device)
    kind, tau = rule.split(":")[:2]
    g = token_grad(pv, processor, device)
    s = magnification(model, enc, orig_wh)
    if kind in ("grads", "gradsb"):
        s = max(1.0, s)
    elif kind != "gradn":
        raise ValueError(f"LLaVA-NeXT blank rule {rule}: use grads:<tau>, gradsb:<tau>, gradn:<tau> or all")
    if kind == "gradsb":
        # 28x28-pixel judging unit (2x2 patches): the mean variation over the whole block (= mean of its
        # four 14x14 patch values), 3x3 neighbours in blocks, a kept block keeps all four patches
        # (2026-10-29 check on chartqa_sel; the model input is unchanged: still one token per patch)
        b = F.avg_pool2d(g.reshape(n, 1, SIDE, SIDE), 2)
        k = (b * s >= float(tau)).float()
        k = F.max_pool2d(k, 3, stride=1, padding=1)
        k = k.repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(-1) > 0
        k[:TOKS] = True
        return k
    k = (g * s >= float(tau)).float().reshape(n, 1, SIDE, SIDE)
    k = F.max_pool2d(k, 3, stride=1, padding=1).reshape(-1) > 0
    k[:TOKS] = True                                                    # base image
    return k


def llm_keep(lay, keep_p):
    """keep mask per LLM image token from the patch mask; newline tokens always kept"""
    crop, patch = lay
    crop, patch = crop.to(keep_p.device), patch.to(keep_p.device)
    nl = crop < 0
    k = torch.ones(crop.numel(), dtype=torch.bool, device=keep_p.device)
    k[~nl] = keep_p[crop[~nl] * TOKS + patch[~nl]]
    return k


def encoded_patches(lay, keep_p, n):
    """patches that enter the encoder: kept by the rule AND present in the LLM sequence
    (unpad cuts whole rows / columns of the padded grid; those patches are never used)"""
    crop, patch = lay
    used = torch.zeros(n * TOKS, dtype=torch.bool, device=keep_p.device)
    m = crop >= 0
    used[(crop[m] * TOKS + patch[m]).to(keep_p.device)] = True
    return keep_p & used


def _tower(model):
    return _base(model).vision_tower.vision_model


@torch.inference_mode()
def vis_pruned(model, enc, enc_p):
    """image features with only the patches in enc_p ([crops x 576] bool) through CLIP;
    the dense layout of the model, removed rows zero"""
    vm = _tower(model)
    dt = vm.embeddings.patch_embedding.weight.dtype
    dev = vm.embeddings.patch_embedding.weight.device
    pv = crops(model, enc).to(device=dev, dtype=dt)
    n = pv.shape[0]
    emb = vm.embeddings(pv)                                            # [n, 577, D]
    km = enc_p.to(dev).reshape(n, TOKS)
    layers = vm.encoder.layers[:-1]                                    # hidden_states[-2]
    # crops padded to the longest kept length and encoded in one batch, padded keys masked:
    # the batch shape is the model's own when every patch is kept (CLIP in fp16 is not
    # bitwise batch-invariant: batch 1 vs 5 differs by 1.7% relative L2 in the model itself)
    idx = [torch.cat([torch.zeros(1, dtype=torch.long, device=dev),
                      torch.nonzero(km[c]).squeeze(1) + 1]) for c in range(n)]
    lens = [int(i.numel()) for i in idx]
    lm = max(lens)
    x = emb.new_zeros(n, lm, emb.shape[-1])
    for c in range(n):
        x[c, :lens[c]] = emb[c, idx[c]]
    mask = None
    if min(lens) != lm:
        valid = torch.arange(lm, device=dev)[None] < torch.tensor(lens, device=dev)[:, None]
        mask = torch.zeros(n, 1, lm, lm, dtype=dt, device=dev)
        mask.masked_fill_(~valid[:, None, None, :], torch.finfo(dt).min)
    x = vm.pre_layrnorm(x)
    for layer in layers:
        y = layer(x, mask, None)
        x = y[0] if isinstance(y, tuple) else y
    out = torch.zeros_like(emb)
    for c in range(n):
        out[c, idx[c]] = x[c, :lens[c]]
    feat = out[:, 1:]                                                  # "default": drop CLS
    proj = _base(model).multi_modal_projector(feat)
    packed, _ = _base(model).pack_image_features([proj], enc["image_sizes"], "default",
                                                 _base(model).image_newline)
    return packed[0]


@torch.inference_mode()
def vis_pruned_varlen(model, enc, enc_p):
    """vis_pruned for the latency harness: the kept patches of all crops packed into one sequence,
    flash-attn varlen inside each crop (no padding, so compute follows the kept count). Same math
    as vis_pruned; differs from it by fp16 rounding only (the InternVL latency path does the same)"""
    from flash_attn import flash_attn_varlen_func
    vm = _tower(model)
    dt = vm.embeddings.patch_embedding.weight.dtype
    dev = vm.embeddings.patch_embedding.weight.device
    pv = crops(model, enc).to(device=dev, dtype=dt)
    n = pv.shape[0]
    emb = vm.embeddings(pv)
    km = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=dev),
                    enc_p.to(dev).reshape(n, TOKS)], 1)                # [CLS] + patches
    lens = km.sum(1)
    cu = torch.zeros(n + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(lens, 0)
    mx = int(lens.max())
    x = vm.pre_layrnorm(emb[km])                                       # [N, D]
    N, D = x.shape
    for layer in vm.encoder.layers[:-1]:
        at = layer.self_attn
        h, hd = at.num_heads, at.head_dim
        r = x
        y = layer.layer_norm1(x)
        q, k, v = (p(y).view(N, h, hd) for p in (at.q_proj, at.k_proj, at.v_proj))
        o = flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, softmax_scale=at.scale, causal=False)
        x = r + at.out_proj(o.reshape(N, D))
        x = x + layer.mlp(layer.layer_norm2(x))
    out = torch.zeros_like(emb)
    out[km] = x
    proj = _base(model).multi_modal_projector(out[:, 1:])
    packed, _ = _base(model).pack_image_features([proj], enc["image_sizes"], "default",
                                                 _base(model).image_newline)
    return packed[0]


@torch.inference_mode()
def dense_vis(model, enc):
    """the model's own image features (get_image_features), [n_vis, D]"""
    b = _base(model)
    pv = enc["pixel_values"].to(device=b.vision_tower.device, dtype=model.dtype)
    f = b.get_image_features(pixel_values=pv, image_sizes=enc["image_sizes"].to(pv.device))
    if isinstance(f, (list, tuple)):
        f = torch.cat([x.reshape(-1, x.shape[-1]) for x in f], 0)
    return f.reshape(-1, f.shape[-1])


def selfcheck(model, enc, vis_ref):
    """all patches kept through the pruned path == the model's own features, bitwise"""
    n = crops(model, enc).shape[0]
    allk = torch.ones(n * TOKS, dtype=torch.bool, device=vis_ref.device)
    v = vis_pruned(model, enc, allk)
    same = v.shape == vis_ref.shape and bool(torch.equal(v, vis_ref))
    diff = float((v.float() - vis_ref.float()).abs().max()) if v.shape == vis_ref.shape else float("nan")
    return same, diff


class LnxClsScorer:
    """[CLS] attention of the penultimate CLIP block (the layer LLaVA reads), per LLM image token
    in the packed layout; newline tokens get the image's highest score (pool baselines keep them).
    Same interface as prune_accuracy.ClsScorer.embeds_and_scores."""

    def __init__(self, model, verbose=True, layer_index=-2):
        self.model = model
        self.layer_index = layer_index
        self.attn = _tower(model).encoder.layers[layer_index].self_attn
        self.heads = self.attn.num_heads
        self.ok = True
        self.enc = None                      # set by the caller (needs image_sizes)
        if verbose:
            print(f"  cls: LLaVA-NeXT CLIP block {layer_index}, heads={self.heads}")

    @torch.inference_mode()
    def embeds_and_scores(self, model, pixel_values, image_sizes=None, aggs=("mean",),
                          pre_projector=False):
        grabbed = {}

        def pre_hook(_m, args, kwargs):
            h = args[0] if args else kwargs.get("hidden_states")
            grabbed["h"] = h.detach()

        hd = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        enc = {"pixel_values": pixel_values, "image_sizes": image_sizes}
        try:
            vis = dense_vis(model, enc)
        finally:
            hd.remove()
        a = self.cls_attention(grabbed["h"])                           # [crops, 576]
        lay = layout(model, enc)
        crop, patch = (t.to(a.device) for t in lay)
        s = torch.empty(crop.numel(), dtype=torch.float32, device=a.device)
        m = crop >= 0
        s[m] = a[crop[m], patch[m]]
        s[~m] = s[m].max() if m.any() else 0.0
        return vis, {g: s for g in aggs}

    image_sizes = None                       # set by fastv_inllm per image

    def scores(self, pixel_values, n_out_tokens, verbose=False, agg="mean"):
        """prune_accuracy.ClsScorer.scores: per LLM image token (needs self.image_sizes)"""
        _vis, out = self.embeds_and_scores(self.model, pixel_values, self.image_sizes, aggs=(agg,))
        s = out[agg]
        return s if s.numel() == n_out_tokens else None

    def cls_attention(self, h):
        at = self.attn
        B, S, D = h.shape
        hd = D // self.heads
        q = at.q_proj(h[:, :1]).reshape(B, 1, self.heads, hd).transpose(1, 2).float()
        k = at.k_proj(h).reshape(B, S, self.heads, hd).transpose(1, 2).float()
        w = ((q @ k.transpose(-1, -2)) * hd ** -0.5).softmax(-1)
        return w.mean(1)[:, 0, 1:]


# VisionZip official LLaVA-NeXT setting (supplement table 7): 640 tokens = per crop 108 dominant
# (the [CLS] included) + 20 contextual; other budgets keep that split
VZ_DOM_SHARE = 108 / 128


@torch.inference_mode()
def visionzip_official(model, enc, per_crop):
    """VisionZip on LLaVA-NeXT as the official code runs it (visionzip/clip_encoder.py forward and
    llava_arch.py prepare_inputs_labels_for_multimodal_visionzip): every crop separately, the
    penultimate CLIP block's [CLS] attention summed over heads picks the dominant patches, that
    block's keys (head mean) assign the rest to evenly spaced contextual targets, the block's output
    of the [CLS] + dominant + contextual tokens goes through the projector; the base image's tokens
    first ([CLS], dominant in raster order, contextual), then the grid crops' dominant tokens in canvas
    raster order (no unpad, no newline tokens), each grid crop's [CLS], their contextual tokens.
    per_crop = tokens per crop with the [CLS]. Returns (image sequence [n', D], dict)."""
    import official_select as osel
    from transformers.models.llava_next.modeling_llava_next import get_anyres_image_grid_shape
    b = _base(model)
    vt = b.vision_tower
    layer = vt.vision_model.encoder.layers[-2]
    dt = vt.vision_model.embeddings.patch_embedding.weight.dtype
    pv = crops(model, enc).to(device=vt.device, dtype=dt)
    g = {}

    def pre(_m, a, kw):
        g["h"] = (a[0] if a else kw["hidden_states"]).detach()

    hd_ = layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        out = vt(pv, output_hidden_states=True)
    finally:
        hd_.remove()
    hs = out.hidden_states[-2]                                         # penultimate block's output
    at = layer.self_attn
    h = g["h"]
    B, T, _ = h.shape
    H, hd = at.num_heads, at.head_dim
    # the official CLIPAttention_forward (visionzip/utils.py): q scaled, bmm, softmax; raw keys
    q = (at.q_proj(h) * at.scale).view(B, T, H, hd).transpose(1, 2).reshape(B * H, T, hd)
    k4 = at.k_proj(h).view(B, T, H, hd).transpose(1, 2)
    w = torch.softmax(torch.bmm(q, k4.reshape(B * H, T, hd).transpose(1, 2)), dim=-1).view(B, H, T, T)
    metric = k4.mean(1)
    dom = max(1, int(round(per_crop * VZ_DOM_SHARE)))
    ctx = max(1, per_crop - dom)
    all_i, tgt_i, saved = osel.visionzip_clip_select(w, hs, metric, dom - 1, ctx)
    feats = b.multi_modal_projector(saved.to(dt))
    nph, npw = get_anyres_image_grid_shape(enc["image_sizes"][0], model.config.image_grid_pinpoints,
                                           model.config.vision_config.image_size)
    grid = osel.visionzip_llava_restore(b.image_newline, feats[1:], all_i[1:], npw, nph)
    seq = torch.cat([feats[0], grid], 0)
    return seq, {"all_i": all_i, "tgt_i": tgt_i, "dominant": dom, "contextual": ctx}
