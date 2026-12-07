#!/usr/bin/env python3
"""
ViT-before removal for InternVL (transformers built-in InternVLForConditionalGeneration).

The keep mask is per LLM token (tiles x 256, tile order, raster inside a tile,
thumbnail last). Each LLM token is a 2x2 group of ViT patches (pixel shuffle),
so a removed token removes its 4 patches from the ViT input. Every tile keeps
its own CLS token and the original absolute position embedding of each kept
patch (embeddings are built for the full grid, then the kept rows are taken).
Tiles are packed into one sequence; attention never crosses tiles.

After the tower, kept rows are scattered back to the full grid (zeros for
removed patches), and the model's own pixel shuffle + projector run as in
get_image_features. Removed tokens' outputs are meaningless and must stay out
of the pool.

Also returns the CLS-attention pool signal of the same tower pass, read at the
same block as ClsScorer (input of the attention of block layer_index, after
layernorm_before), softmax over the tile's kept tokens only.

selfcheck() compares the packed path with an all-True mask against the
model's own tower + ClsScorer, to catch any transformers version difference.
"""

import math

import torch
import torch.nn.functional as F

from prune_accuracy import VISION_TOWER_PATHS, find_first, find_projector

TOK, SIDE, PATCH = 256, 16, 28

try:
    from flash_attn import flash_attn_varlen_func
    HAVE_FA = True
except Exception:                                    # pragma: no cover
    flash_attn_varlen_func = None
    HAVE_FA = False

_CACHE = {}
ORIG_SIZE = None    # (width, height) of the original image; set by the caller for grads:
import os
# sdpa path matches the model exactly; flash varlen differs by bf16 rounding.
# PREVIT_SDPA=1 forces sdpa (accuracy runs), selfcheck also uses it to compare.
FORCE_SDPA = os.environ.get("PREVIT_SDPA") == "1"


# --------------------------------------------------------------- blank mask
@torch.no_grad()
def token_grad_gpu(pixel_values, processor, device):
    """blank_diag.token_grad on the GPU (same math, no CPU round trip)"""
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    x = (pixel_values.to(device=device, dtype=torch.float32) * std + mean).clamp(0, 1).mean(1)
    gx = (x[:, :, 1:] - x[:, :, :-1]).abs()[:, :-1, :]
    gy = (x[:, 1:, :] - x[:, :-1, :]).abs()[:, :, :-1]
    g = F.pad(gx + gy, (0, 1, 0, 1))
    return F.avg_pool2d(g[:, None], PATCH)[:, 0].reshape(-1)


def blank_scores(pixel_values, processor, device, rule="grad:0.01"):
    """(score, eps) for blank_diag.blank_keep: a token is content when
    score >= eps (then the 3x3 neighbours of content are kept as usual).
        grad:<e>  mean pixel variation per token, content when >= e (current .01)
        bg:<t>    DocPrune-style: the most frequent gray level is the background;
                  content when less than t of the token's pixels are within
                  +-10 levels of it
    """
    parts = rule.split(":")
    kind, val = parts[0], float(parts[1])
    tol = float(parts[2]) if len(parts) > 2 else 10.0          # bg:<t>[:<tol>]
    if kind == "grad":
        return token_grad_gpu(pixel_values, processor, device), val
    if kind == "bg":
        ip = processor.image_processor
        mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        x = (pixel_values.to(device=device, dtype=torch.float32) * std + mean).clamp(0, 1).mean(1) * 255
        mode = torch.bincount(x.round().long().clamp(0, 255).reshape(-1), minlength=256).argmax().float()
        near = F.avg_pool2d(((x - mode).abs() <= tol).float()[:, None], PATCH)[:, 0].reshape(-1)
        return 1.0 - near, 1.0 - val + 1e-6
    raise ValueError(f"unknown blank rule {rule}")


def blank_mask(pixel_values, processor, device, rule="grad:0.01"):
    """keep mask per token (tiles x 256, thumbnail last).
        grad:<e> / bg:<t>  blank_keep: content (score >= threshold), its 3x3
                           neighbours inside the same tile, thumbnail
        gradtop:<e>        ablation of the neighbour rule: the SAME number of
                           tokens as grad:<e> keeps (thumbnail included), but
                           chosen as the thumbnail + the highest-variation tokens
    """
    from blank_diag import blank_keep
    kind, val = rule.split(":")[:2]
    if kind == "gradn":
        # two-way resolution correction: variation as at the ORIGINAL resolution,
        # for upscaled (s > 1) and shrunk (s < 1) images alike; one threshold
        # at the original resolution (e.g. gradn:0.03). Needs ORIG_SIZE.
        g = token_grad_gpu(pixel_values, processor, device)
        T = pixel_values.shape[0]
        n_main = T - 1 if T > 1 else 1
        s = 1.0
        if ORIG_SIZE is not None:
            w, h = ORIG_SIZE
            s = (n_main * 448.0 * 448.0 / max(1.0, w * h)) ** 0.5
        return blank_keep(g * s, float(val))
    if kind == "erase":
        return erase_mask(pixel_values, processor, device, float(val))      # erase:<tau>
    if kind == "gradsnd":
        # grads:<e> without the 3x3 neighbour guard (content tokens and the thumbnail only);
        # ablation of the guard (2026-10-29)
        g = token_grad_gpu(pixel_values, processor, device)
        T = pixel_values.shape[0]
        n_main = T - 1 if T > 1 else 1
        s = 1.0
        if ORIG_SIZE is not None:
            w, h = ORIG_SIZE
            s = max(1.0, (n_main * 448.0 * 448.0 / max(1.0, w * h)) ** 0.5)
        return blank_keep(g * s, float(val), dilate=False)
    if kind == "grads":
        # resolution-aware grad rule: pixel variation is measured on the tile
        # grid, which upscales small images and smooths them; multiply by the
        # upscale factor s = sqrt(grid area / original area), never below 1
        # (shrunk images such as most documents are left as they are).
        # grads:<e>[:<floor m>]; needs ORIG_SIZE
        parts = rule.split(":")
        g = token_grad_gpu(pixel_values, processor, device)
        T = pixel_values.shape[0]
        n_main = T - 1 if T > 1 else 1
        s = 1.0
        if ORIG_SIZE is not None:
            w, h = ORIG_SIZE
            s = max(1.0, (n_main * 448.0 * 448.0 / max(1.0, w * h)) ** 0.5)
        keep = blank_keep(g * s, float(parts[1]))
        if len(parts) > 2 and float(parts[2]) > 0:
            need = int(round(float(parts[2]) * keep.numel())) - int(keep.sum())
            if need > 0:
                gg = g.clone()
                gg[keep] = -1.0
                keep[torch.topk(gg, need).indices] = True
        return keep
    if kind == "dpx":
        # dpx:<code>[:<tau>], e.g. dpx:t3ca, see dpx_mask
        parts = rule.split(":")
        return dpx_mask(pixel_values, processor, device, parts[1],
                        float(parts[2]) if len(parts) > 2 else 0.9)
    if kind == "docprune":
        # DocPrune background token pruning as published: a token is background
        # when at least t of its pixels are within +-tol gray levels of the
        # image's most frequent level; no neighbour rule. Thumbnail kept as in
        # every other rule here. docprune:<t>[:<tol, default 10>]
        parts = rule.split(":")
        t = float(parts[1])
        tol = float(parts[2]) if len(parts) > 2 else 10.0
        near_c, _ = blank_scores(pixel_values, processor, device, f"bg:{t}:{tol}")
        keep = (1.0 - near_c) < t                          # background share below t = content
        n_tiles = keep.numel() // TOK
        if n_tiles > 1:
            keep[(n_tiles - 1) * TOK:] = True
        return keep
    if kind == "gradbg":
        # combined: blank only when flat (variation < e) AND background-coloured
        # (at least t of the pixels within +-tol levels of the most frequent
        # level); gradbg:<e>:<t>[:<floor m, 0 = none>[:<tol, default 10>]]
        parts = rule.split(":")
        e, t = float(parts[1]), float(parts[2])
        tol = float(parts[4]) if len(parts) > 4 else 10.0
        g = token_grad_gpu(pixel_values, processor, device)
        near_c, _ = blank_scores(pixel_values, processor, device, f"bg:{t}:{tol}")
        near = 1.0 - near_c                                  # share near the background colour
        score = torch.maximum(g / e, (1.0 - near) / max(1e-6, 1.0 - t))
        keep = blank_keep(score, 1.0)
        if len(parts) > 3 and float(parts[3]) > 0:
            need = int(round(float(parts[3]) * keep.numel())) - int(keep.sum())
            if need > 0:
                gg = g.clone()
                gg[keep] = -1.0
                keep[torch.topk(gg, need).indices] = True
        return keep
    if kind == "gradmin":
        # blank removal with a floor: if fewer than <m> of the tokens are kept,
        # removed tokens come back by pixel variation (CLS is not known before
        # the ViT) until the floor is reached
        m = float(rule.split(":")[2])
        g = token_grad_gpu(pixel_values, processor, device)
        keep = blank_keep(g, float(val))
        need = int(round(m * keep.numel())) - int(keep.sum())
        if need > 0:
            gg = g.clone()
            gg[keep] = -1.0
            keep[torch.topk(gg, need).indices] = True
        return keep
    if kind != "gradtop":
        return blank_keep(*blank_scores(pixel_values, processor, device, rule))
    g = token_grad_gpu(pixel_values, processor, device)
    ref = blank_keep(g, float(val))
    n_tiles = g.numel() // TOK
    keep = torch.zeros_like(ref)
    if n_tiles > 1:
        keep[(n_tiles - 1) * TOK:] = True                   # thumbnail, as in blank_keep
    body = (n_tiles - 1) * TOK if n_tiles > 1 else g.numel()
    n_body = int(ref.sum()) - int(keep.sum())
    if n_body > 0:
        keep[torch.topk(g[:body], n_body).indices] = True
    return keep


# ------------------------------------------- DocPrune-style background variants
def _unnorm255(pixel_values, processor, device):
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (pixel_values.to(device=device, dtype=torch.float32) * std + mean).clamp(0, 1) * 255


def _bg_near(X, k, rgb, adaptive, tol0=10.0):
    """X: [T, 3, H, W] in 0..255 (one scope: the whole image or one tile).
    Background colours = the k most frequent colours (each one suppresses its
    neighbourhood before the next is taken); returns [T, H, W] bool: pixel within
    tol of any background colour. Gray: mean of channels, distance |x - m|.
    RGB: 8-level bins, distance = max over channels. adaptive: tol = 3 x the
    spread of the pixels near the main background colour, clamped to 6..30."""
    if not rgb:
        x = X.mean(1)
        v = x.reshape(-1)
        h = torch.bincount(v.round().long().clamp(0, 255), minlength=256).float()
        main = int(h.argmax())
        tol = tol0
        if adaptive:
            sel = v[(v - main).abs() <= 10]
            tol = float((3 * sel.std()).clamp(6, 30)) if sel.numel() > 16 else tol0
        modes = []
        for _ in range(k):
            m = int(h.argmax())
            if h[m] <= 0:
                break
            modes.append(m)
            h[max(0, m - int(tol)):min(255, m + int(tol)) + 1] = 0
        near = torch.zeros_like(x, dtype=torch.bool)
        for m in modes:
            near |= (x - m).abs() <= tol
        return near
    q = (X / 8).long().clamp(0, 31)
    idx = (q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]).reshape(-1)
    h = torch.bincount(idx, minlength=32768).float().view(32, 32, 32)
    cols = []
    for _ in range(k):
        f = int(h.argmax())
        a, b, c = f // 1024, (f // 32) % 32, f % 32
        if h[a, b, c] <= 0:
            break
        cols.append(torch.tensor([a, b, c], dtype=torch.float32, device=X.device) * 8 + 4)
        h[max(0, a - 1):a + 2, max(0, b - 1):b + 2, max(0, c - 1):c + 2] = 0
    tol = tol0
    if adaptive and cols:
        d = (X - cols[0].view(1, 3, 1, 1)).abs().amax(1)
        sel = X.permute(1, 0, 2, 3).reshape(3, -1)[:, (d <= 10).reshape(-1)]
        if sel.shape[1] > 16:
            tol = float((3 * sel.std(1).max()).clamp(6, 30))
    near = torch.zeros(X.shape[0], X.shape[2], X.shape[3], dtype=torch.bool, device=X.device)
    for c in cols:
        near |= (X - c.view(1, 3, 1, 1)).abs().amax(1) <= tol
    return near


def dpx_mask(pixel_values, processor, device, code, tau=0.9):
    """DocPrune background test with the 3x3 neighbour rule and four switches,
    code = 4 letters: scope g (whole image) | t (each tile on its own);
    colours 1 | 3; space g (gray) | c (RGB); tolerance f (+-10) | a (adaptive).
    A token is content when fewer than tau of its pixels are background."""
    from blank_diag import blank_keep
    scope, k, space, tmode = code[0], int(code[1]), code[2], code[3]
    X = _unnorm255(pixel_values, processor, device)
    rgb, adaptive = space == "c", tmode == "a"
    if scope == "g":
        near = _bg_near(X, k, rgb, adaptive)
    else:
        near = torch.cat([_bg_near(X[i:i + 1], k, rgb, adaptive) for i in range(X.shape[0])], 0)
    R = F.avg_pool2d(near.float()[:, None], PATCH)[:, 0].reshape(-1)      # background share per token
    return blank_keep(1.0 - R, 1.0 - tau + 1e-6)


# ------------------------------------------- Qwen2.5-VL (no tiles, merged tokens)
def qwen_blank_keep(img, grid_thw, eps, device, patch=14, merge=2):
    """Resolution-aware grad rule for Qwen2.5-VL, applied after the vision
    encoder: the processor resizes the image to (grid_w x 14, grid_h x 14) and
    merges 2x2 patches into one LLM token (28x28 pixels) in raster order.
    Pixel variation on that resized image, mean per 28x28 token, times the
    upscale factor s = sqrt(resized area / original area) (at least 1),
    content if >= eps, plus its 3x3 neighbours."""
    import numpy as np
    from PIL import Image
    _, gh, gw = [int(v) for v in grid_thw]
    W, H = gw * patch, gh * patch
    im = img.convert("RGB").resize((W, H), Image.BICUBIC)
    x = torch.tensor(np.asarray(im), dtype=torch.float32, device=device).mean(2) / 255
    gx = (x[:, 1:] - x[:, :-1]).abs()[:-1, :]
    gy = (x[1:, :] - x[:-1, :]).abs()[:, :-1]
    g = F.pad(gx + gy, (0, 1, 0, 1))
    tok = patch * merge
    g = F.avg_pool2d(g[None, None], tok)[0, 0]                          # [gh/2, gw/2]
    s = max(1.0, ((W * H) / max(1.0, img.width * img.height)) ** 0.5)
    keep = (g * s >= eps).float()[None, None]
    keep = F.max_pool2d(keep, 3, stride=1, padding=1)[0, 0]
    return keep.reshape(-1) > 0


def qwen_blank_keep_pv(pixel_values, grid_thw, processor, orig_size, eps, device, merge=2):
    """qwen_blank_keep on the GPU from the processor's own pixel_values (no
    CPU resize): the flattened patches [gh*gw, C*T*14*14] (rows in 2x2 merge
    groups, raster order of the groups; each row C x T x 14 x 14, T copies of
    the frame) are put back into the resized image, un-normalised to 0..1,
    gray = mean of RGB; then the same rule: |dx|+|dy|, mean per 28x28 token,
    x s = max(1, sqrt(resized area / original area)), content if >= eps, plus
    its 3x3 neighbours. The resized image is the processor's (torch resize),
    so it can differ slightly from qwen_blank_keep's PIL resize."""
    ip = processor.image_processor
    _, gh, gw = [int(v) for v in grid_thw]
    ps, tp = ip.patch_size, ip.temporal_patch_size
    x = pixel_values.to(device=device, dtype=torch.float32)
    C = x.shape[1] // (tp * ps * ps)
    x = x.view(gh // merge, gw // merge, merge, merge, C, tp, ps, ps)[:, :, :, :, :, 0]
    x = x.permute(4, 0, 2, 5, 1, 3, 6).reshape(C, gh * ps, gw * ps)
    mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(C, 1, 1)
    std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(C, 1, 1)
    x = (x * std + mean).clamp(0, 1).mean(0)
    gx = (x[:, 1:] - x[:, :-1]).abs()[:-1, :]
    gy = (x[1:, :] - x[:-1, :]).abs()[:, :-1]
    g = F.pad(gx + gy, (0, 1, 0, 1))
    tok = ps * merge
    g = F.avg_pool2d(g[None, None], tok)[0, 0]
    W, H = gw * ps, gh * ps
    s = max(1.0, ((W * H) / max(1.0, orig_size[0] * orig_size[1])) ** 0.5)
    keep = (g * s >= eps).float()[None, None]
    keep = F.max_pool2d(keep, 3, stride=1, padding=1)[0, 0]
    return keep.reshape(-1) > 0


def qwen_visual(model):
    """the Qwen2.5-VL vision tower (model.visual or model.model.visual)"""
    for holder in (model, getattr(model, "model", None)):
        v = getattr(holder, "visual", None) if holder is not None else None
        if v is not None:
            return v
    raise SystemExit("no Qwen vision tower on this model")


@torch.inference_mode()
def qwen_vit_pruned(visual, pixel_values, grid_thw, keep):
    """Qwen2.5-VL vision tower over the KEPT merged tokens only (pruned before
    the ViT). Mirrors Qwen2_5_VisionTransformerPretrainedModel.forward of the
    installed transformers (4.57) with its own submodules; the model code is
    not touched. One image (grid_thw [1, 3], t = 1).
    pixel_values [gh*gw, C*T*14*14], already ordered by the processor in 2x2
    merge groups (4 consecutive patches = one merged token, raster order);
    keep: bool [gh/2 * gw/2] in raster order.
    Kept patches keep their own (row, col) rotary positions; windows are the
    original 112-px windows restricted to kept tokens (empty windows dropped);
    full-attention blocks see all kept patches. Returns [keep.sum(), D_llm] in
    raster order of the kept tokens; keep all True gives the tower's output."""
    mu = visual.spatial_merge_unit
    dev = visual.patch_embed.proj.weight.device
    pixel_values = pixel_values.to(dev)
    grid_thw = grid_thw.to(dev).reshape(1, 3)
    n_tok = pixel_values.shape[0] // mu
    keep = keep.to(dev).reshape(-1)
    if keep.numel() != n_tok:
        raise SystemExit(f"keep has {keep.numel()} tokens, the image has {n_tok}")
    pv = pixel_values.type(visual.dtype).reshape(n_tok, mu, -1)[keep].reshape(-1, pixel_values.shape[-1])
    h = visual.patch_embed(pv)
    rot = visual.rot_pos_emb(grid_thw)
    rot = rot.reshape(n_tok, mu, -1)[keep]                               # [n_keep, 4, d]
    # windows: the full image's window order, restricted to the kept tokens
    widx_full, cu_full = visual.get_window_index(grid_thw)
    widx_full = widx_full.to(dev)
    sizes = torch.diff(torch.tensor(cu_full, device=dev)) // mu          # merged tokens per window (0 = padding)
    win_of_pos = torch.repeat_interleave(torch.arange(sizes.numel(), device=dev), sizes)
    kept_pos = keep[widx_full]                                           # window-order positions that survive
    compact = torch.cumsum(keep.long(), 0) - 1                           # raster id -> kept id
    widx = compact[widx_full[kept_pos]]
    counts = torch.bincount(win_of_pos[kept_pos], minlength=sizes.numel())
    counts = counts[counts > 0]
    cu_win = F.pad(torch.cumsum(counts * mu, 0), (1, 0)).to(torch.int32)
    n_keep = int(keep.sum())
    seq = n_keep * mu
    h = h.reshape(n_keep, mu, -1)[widx].reshape(seq, -1)
    rot = rot[widx].reshape(seq, -1)
    emb = torch.cat((rot, rot), dim=-1)
    pos = (emb.cos(), emb.sin())
    cu_full_att = torch.tensor([0, seq], device=dev, dtype=torch.int32)
    for i, blk in enumerate(visual.blocks):
        h = blk(h, cu_seqlens=cu_full_att if i in visual.fullatt_block_indexes else cu_win,
                position_embeddings=pos)
    h = visual.merger(h)
    return h[torch.argsort(widx)]


# ----------------------------------------------- ERASE stage 1 (arXiv 2605.09982)
def erase_mask(pixel_values, processor, device, tau=0.45):
    """ERASE stage 1 as published: luminance -> 4x4 average pooling -> 3x3
    Gaussian; Sobel edges with the threshold (1 - tau) x median(intensity);
    per-token entropy of the 256-bin intensity histogram with the mean entropy
    as threshold; a token is pruned only when it has no edge pixel AND its
    entropy is at most the mean. InternVL: the thumbnail uses its own
    statistics, the local tiles share theirs. No neighbour rule, nothing forced
    to stay."""
    X = _unnorm255(pixel_values, processor, device)                       # [T,3,448,448]
    Y = (0.299 * X[:, 0] + 0.587 * X[:, 1] + 0.114 * X[:, 2])[:, None]
    Y = F.avg_pool2d(Y, 4)                                                # [T,1,112,112]
    gk = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=device) / 16
    Y = F.conv2d(F.pad(Y, (1, 1, 1, 1), mode="replicate"), gk.view(1, 1, 3, 3))
    sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
    sy = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device).view(1, 1, 3, 3)
    Yp = F.pad(Y, (1, 1, 1, 1), mode="replicate")
    M = torch.sqrt(F.conv2d(Yp, sx) ** 2 + F.conv2d(Yp, sy) ** 2)
    T = Y.shape[0]
    side = Y.shape[-1] // SIDE                                            # 7 pooled pixels per token
    q = Y.round().clamp(0, 255).long()
    vals = F.unfold(q.float(), side, stride=side).transpose(1, 2).reshape(-1, side * side).long()
    cnt = torch.zeros(vals.shape[0], 256, device=device).scatter_add_(1, vals, torch.ones_like(vals, dtype=torch.float32))
    pr = cnt / (side * side)
    H = -(pr * torch.log(pr.clamp(min=1e-12))).sum(1)                     # [T*256]
    keep = torch.zeros(T * TOK, dtype=torch.bool, device=device)
    scopes = [list(range(T - 1)), [T - 1]] if T > 1 else [[0]]
    for sc in scopes:
        tiles = torch.tensor(sc, device=device)
        thr = (1 - tau) * Y[tiles].median()
        e = (M[tiles] > thr).float()
        rho = F.avg_pool2d(e, side)[:, 0].reshape(-1)                      # edge density per token
        idx = (tiles[:, None] * TOK + torch.arange(TOK, device=device)[None]).reshape(-1)
        Hs = H[idx]
        keep[idx] = (rho > 0) | (Hs > Hs.mean())
    return keep


# --------------------------------------------------------------- model parts
def _parts(model):
    key = id(model)
    if key in _CACHE:
        return _CACHE[key]
    _p, tower = find_first(model, VISION_TOWER_PATHS)
    if tower is None or not hasattr(tower, "embeddings") or not hasattr(tower, "encoder"):
        raise SystemExit("previt: InternVL vision tower (embeddings/encoder) not found")
    layers = list(tower.encoder.layer)
    holder, pname = find_projector(model)
    shuffle_holder = next((h for h in (getattr(model, "model", None), model)
                           if h is not None and hasattr(h, "pixel_shuffle")), None)
    if holder is None or shuffle_holder is None:
        raise SystemExit("previt: projector / pixel_shuffle not found")
    cfg = model.config
    fl = getattr(cfg, "vision_feature_layer", -1)
    if fl != -1:
        raise SystemExit(f"previt: vision_feature_layer={fl} not supported (only -1)")
    strat = getattr(cfg, "vision_feature_select_strategy", "default")
    ratio = getattr(cfg, "downsample_ratio", 0.5)
    a0 = layers[0].attention
    vcfg = getattr(tower, "config", None)
    heads = getattr(a0, "num_heads", None) or vcfg.num_attention_heads
    hd = getattr(a0, "head_dim", None) or a0.q_proj.out_features // heads
    dev = next(tower.parameters()).device
    # which 4 patches (raster index in the 32x32 grid) each output token takes:
    # run the model's own pixel shuffle on the patch index itself
    n_side = int(round(math.sqrt(tower.embeddings.patch_embeddings.num_patches)))
    idx = torch.arange(n_side * n_side, dtype=torch.float32).view(1, n_side, n_side, 1)
    sh = shuffle_holder.pixel_shuffle(idx, scale_factor=ratio)       # [1, s, s, 4]
    tok2patch = sh.reshape(-1, sh.shape[-1]).round().long().to(dev)  # [256, 4]
    if tok2patch.shape[0] != TOK:
        raise SystemExit(f"previt: {tok2patch.shape[0]} tokens per tile, expected {TOK}")
    p = dict(tower=tower, layers=layers, proj=getattr(holder, pname),
             shuffle=shuffle_holder.pixel_shuffle, ratio=ratio, strat=strat,
             heads=heads, hd=hd, scale=hd ** -0.5, dev=dev, n_side=n_side,
             tok2patch=tok2patch, layernorm=getattr(tower, "layernorm", torch.nn.Identity()))
    _CACHE[key] = p
    return p


def _attn(q, k, v, cu, lens, heads, hd, scale):
    """q,k,v [N, heads*hd] packed; attention inside each segment"""
    N = q.shape[0]
    q, k, v = (t.view(N, heads, hd) for t in (q, k, v))
    if HAVE_FA and not FORCE_SDPA and q.dtype in (torch.float16, torch.bfloat16):
        mx = int(max(lens))
        o = flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, softmax_scale=scale,
                                   causal=False)
        return o.reshape(N, heads * hd)
    out, s = [], 0
    for L in lens:
        qs, ks, vs = (t[s:s + L].transpose(0, 1)[None] for t in (q, k, v))
        out.append(F.scaled_dot_product_attention(qs, ks, vs, scale=scale)[0]
                   .transpose(0, 1).reshape(L, heads * hd))
        s += L
    return torch.cat(out, 0)


@torch.inference_mode()
def previt_embeds_and_scores(model, pixel_values, keep_tok, layer_index=-2, with_scores=True):
    """
    keep_tok: bool [tiles*256] (LLM-token order). Returns (with_scores=False: scores None, the CLS
    attention below is skipped; used only to time that part, cls_hook_cost.py)
        vis    [tiles*256, D_llm]  (rows of removed tokens are meaningless)
        scores [tiles*256] float   CLS attention (mean over its 4 patches),
                                   0 for removed tokens
    """
    P = _parts(model)
    dev, layers = P["dev"], P["layers"]
    tower = P["tower"]
    dtype = next(tower.parameters()).dtype
    pv = pixel_values.to(device=dev, dtype=dtype)
    T = pv.shape[0]
    n_patch = P["n_side"] ** 2
    keep_tok = keep_tok.to(dev).view(T, TOK)
    # token mask -> patch mask
    keep_patch = torch.zeros(T, n_patch, dtype=torch.bool, device=dev)
    t_idx = torch.arange(T, device=dev)[:, None, None].expand(T, TOK, 4)
    keep_patch[t_idx.reshape(-1), P["tok2patch"][None].expand(T, -1, -1).reshape(-1)] = \
        keep_tok[:, :, None].expand(T, TOK, 4).reshape(-1)
    seq_keep = torch.cat([torch.ones(T, 1, dtype=torch.bool, device=dev), keep_patch], 1)

    emb = tower.embeddings(pv)                                   # [T, 1+n_patch, D]
    if isinstance(emb, tuple):            # transformers 4.57: (embeddings, (h, w))
        emb = emb[0]
    D = emb.shape[-1]
    lens = seq_keep.sum(1)
    h = emb[seq_keep]                                            # [N, D] tile-major
    cu = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(lens, 0)
    lens_l = lens.tolist()
    heads, hd, scale = P["heads"], P["hd"], P["scale"]
    li_cls = layer_index % len(layers)
    grab = None
    for li, layer in enumerate(layers):
        a = layer.attention
        y = layer.layernorm_before(h)
        if li == li_cls:
            grab = y
        q = a.q_norm(a.q_proj(y))
        k = a.k_norm(a.k_proj(y))
        v = a.v_proj(y)
        o = a.projection_layer(_attn(q, k, v, cu, lens_l, heads, hd, scale))
        h = h + layer.lambda_1 * o
        z = layer.mlp(layer.layernorm_after(h))
        h = h + (layer.lambda_2 * z if layer.lambda_2 is not None else z)
    h = P["layernorm"](h)

    full = torch.zeros(T, 1 + n_patch, D, dtype=h.dtype, device=dev)
    full[seq_keep] = h
    feats = full[:, 1:] if P["strat"] == "default" else full
    s = P["n_side"]
    feats = feats.reshape(T, s, s, D)
    feats = P["shuffle"](feats, scale_factor=P["ratio"])
    feats = feats.reshape(T, -1, feats.shape[-1])
    vis = P["proj"](feats)
    vis = vis.reshape(-1, vis.shape[-1])
    if not with_scores:
        return vis, None

    # CLS attention inside each tile, at the ClsScorer block
    a = layers[li_cls].attention
    kk = a.k_norm(a.k_proj(grab)).view(-1, heads, hd).float()
    starts = cu[:-1].long()
    qc = a.q_norm(a.q_proj(grab[starts])).view(T, heads, hd).float()
    sc_patch = torch.zeros(T, n_patch, dtype=torch.float32, device=dev)
    for t in range(T):
        st, L = int(starts[t]), lens_l[t]
        att = torch.einsum("hd,lhd->hl", qc[t], kk[st:st + L]) / math.sqrt(hd)
        att = att.softmax(-1).mean(0)[1:]                        # drop CLS
        sc_patch[t, keep_patch[t]] = att
    tp = P["tok2patch"]
    scores = sc_patch[:, tp].mean(-1).reshape(-1)               # [T*256]
    scores[~keep_tok.reshape(-1)] = 0
    return vis, scores


@torch.inference_mode()
def _check_one(model, pixel_values, vis_ref, score_ref, layer_index, label):
    T = pixel_values.shape[0]
    keep = torch.ones(T * TOK, dtype=torch.bool)
    vis, sc = previt_embeds_and_scores(model, pixel_values, keep, layer_index)
    v1, v0 = vis.float(), vis_ref.float().to(vis.device)
    cos = F.cosine_similarity(v1, v0, dim=-1)
    rel = ((v1 - v0).norm() / v0.norm()).item()
    s0 = score_ref.float().to(sc.device)
    s_corr = torch.corrcoef(torch.stack([sc, s0]))[0, 1].item()

    def rank(x):
        r = torch.empty_like(x)
        r[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
        return r
    r_corr = torch.corrcoef(torch.stack([rank(sc), rank(s0)]))[0, 1].item()
    top = min(len(s0), int(0.7 * len(s0)))
    ov = len(set(torch.topk(sc, top).indices.tolist()) &
             set(torch.topk(s0, top).indices.tolist())) / max(1, top)
    norms = v0.norm(dim=-1)
    w = int(cos.argmin())
    q01, q001 = torch.quantile(cos, 0.01).item(), torch.quantile(cos, 0.001).item()
    # the pool uses the ranking of the CLS scores, so the rank correlation decides;
    # Pearson is shown but a few extreme values (eager vs sdpa rounding) can move it
    ok = cos.mean().item() > 0.999 and q01 > 0.99 and rel < 0.05 and r_corr > 0.98 and ov > 0.97
    print(f"  previt self-check [{label}]: mean cosine {cos.mean().item():.5f}, 1st pct {q01:.4f}, "
          f"0.1st pct {q001:.4f}, min {cos.min().item():.4f} ({int((cos < 0.98).sum())} / {len(cos)} below 0.98, "
          f"worst token {w} norm = {(norms[w] / norms.median()).item():.2f}x median, tile {w // TOK}), "
          f"relative error {rel:.4f}, CLS score rank corr {r_corr:.4f} (Pearson {s_corr:.4f}), "
          f"top-70% overlap {ov:.3f} -> {'pass' if ok else 'FAIL'}",
          flush=True)
    return ok


@torch.inference_mode()
def selfcheck_sdpa(model, cls_scorer, pixel_values, vis_ref, score_ref, layer_index=-2):
    """with FORCE_SDPA (PREVIT_SDPA=1): the all-True mask must reproduce the
    model's own tower run with SDPA attention BIT FOR BIT (embeddings), and its
    CLS ranking (rank correlation > 0.98, top-70% overlap > 0.97). The model is
    loaded with eager attention, and eager vs sdpa rounding alone can exceed
    the old tolerance on some images (2026-10-20: an InfoVQA infographic,
    rel err 0.061 while previt == sdpa tower bitwise); the eager comparison is
    still printed for reference."""
    vcfg = getattr(model.config, "vision_config", None)
    old = getattr(vcfg, "_attn_implementation", None)
    try:
        vcfg._attn_implementation = "sdpa"
        vis_s, cd_s = cls_scorer.embeds_and_scores(model, pixel_values, None)
    finally:
        vcfg._attn_implementation = old
    T = pixel_values.shape[0]
    vis, sc = previt_embeds_and_scores(model, pixel_values, torch.ones(T * TOK, dtype=torch.bool), layer_index)
    bit = torch.equal(vis.to(vis_s.dtype), vis_s.to(vis.device))
    s0 = cd_s["mean"].float().to(sc.device)

    def rank(x):
        r = torch.empty_like(x)
        r[torch.argsort(x)] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
        return r
    r_corr = torch.corrcoef(torch.stack([rank(sc.float()), rank(s0)]))[0, 1].item()
    top = min(len(s0), int(0.7 * len(s0)))
    ov = len(set(torch.topk(sc, top).indices.tolist()) & set(torch.topk(s0, top).indices.tolist())) / max(1, top)
    ve, v1 = vis_ref.float().to(vis.device), vis.float()
    cos_e = F.cosine_similarity(v1, ve, dim=-1)
    rel_e = ((v1 - ve).norm() / ve.norm()).item()
    ok = bit and r_corr > 0.98 and ov > 0.97
    print(f"  previt self-check [bitwise vs original sdpa]: embeddings {'identical' if bit else 'DIFFERENT'}, CLS rank corr {r_corr:.4f}, "
          f"top-70% overlap {ov:.3f} -> {'pass' if ok else 'FAIL'}  (for reference, vs original eager: mean cosine "
          f"{cos_e.mean().item():.5f}, min {cos_e.min().item():.4f}, relative error {rel_e:.4f})", flush=True)
    return ok


@torch.inference_mode()
def selfcheck(model, cls_scorer, pixel_values, vis_ref, score_ref, layer_index=-2):
    """all-True mask must reproduce the model's own tower and ClsScorer; with
    flash attention available, the sdpa path is checked too so that a pure
    attention-kernel rounding difference can be told apart from a real bug"""
    global FORCE_SDPA
    ok = _check_one(model, pixel_values, vis_ref, score_ref, layer_index,
                    "flash varlen" if HAVE_FA and not FORCE_SDPA else "sdpa repeat")
    if HAVE_FA and not FORCE_SDPA:
        FORCE_SDPA = True
        try:
            ok_s = _check_one(model, pixel_values, vis_ref, score_ref, layer_index, "sdpa repeat (for comparison)")
        finally:
            FORCE_SDPA = False
        ok = ok and ok_s
    return ok
