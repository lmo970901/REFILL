#!/usr/bin/env python3
"""
Blank-region removal instead of a fixed CLS share: how blank are the
images, and what would each threshold remove?

Each InternVL visual token covers a 28x28 pixel square of a 448 tile
(16x16 tokens per tile, the thumbnail tile last). Per token:
    g = mean |horizontal| + |vertical| brightness difference inside its
        square, on 0..1 grayscale (the processor's normalisation undone)
A token is blank when g < eps; blank tokens next to a non-blank one (3x3 in
the tile's token grid) are kept again; the thumbnail is always kept.

Reported per eps: the share of tokens kept per image (mean, quantiles, how
many images keep more than 70%), and, with --ocr-json (InfoVQA), the share
of OCR words whose centre falls in a removed token (text that would be
lost). No model, no generation.

Usage:
    python blank_diag.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet infovqa_sel.parquet --ocr-json infovqa_ocr.json
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

TOK, SIDE, PATCH = 256, 16, 28


def to_unit(pixel_values, processor):
    """undo the processor's normalisation -> 0..1 RGB"""
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std, dtype=torch.float32).view(1, 3, 1, 1)
    return (pixel_values.float().cpu() * std + mean).clamp(0, 1)


@torch.no_grad()
def token_grad(pixel_values, processor):
    """g per visual token, tiles in order, raster inside a tile"""
    x = to_unit(pixel_values, processor).mean(1)            # [t, 448, 448]
    gx = (x[:, :, 1:] - x[:, :, :-1]).abs()[:, :-1, :]
    gy = (x[:, 1:, :] - x[:, :-1, :]).abs()[:, :, :-1]
    g = torch.nn.functional.pad(gx + gy, (0, 1, 0, 1))
    return torch.nn.functional.avg_pool2d(g[:, None], PATCH)[:, 0].reshape(-1)


def blank_keep(g, eps, dilate=True):
    """bool keep-mask per token: content, its 3x3 neighbours, thumbnail"""
    n_tiles = g.numel() // TOK
    keep = (g >= eps).float().reshape(n_tiles, 1, SIDE, SIDE)
    if dilate:
        keep = torch.nn.functional.max_pool2d(keep, 3, stride=1, padding=1)
    keep = keep.reshape(-1) > 0
    if n_tiles > 1:
        keep[(n_tiles - 1) * TOK:] = True                   # thumbnail
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--local-parquet", required=True)
    ap.add_argument("--limit-images", type=int, default=80)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--eps", default="0.002,0.005,0.01,0.02,0.03,0.05")
    ap.add_argument("--ocr-json", default=None)
    ap.add_argument("--out", default="blank.csv")
    args = ap.parse_args()
    eps_list = [float(x) for x in args.eps.split(",") if x.strip()]

    from transformers import AutoProcessor
    from prune_accuracy import to_pil
    from tile_diag import tile_grid
    processor = AutoProcessor.from_pretrained(args.model)
    ocr = json.load(open(args.ocr_json)) if args.ocr_json else None
    df = pd.read_parquet(args.local_parquet)
    docs = list(dict.fromkeys(df.docId))[:args.limit_images]
    rows, gs = [], []
    for i, doc in enumerate(docs):
        r = df[df.docId == doc].iloc[0]
        img = to_pil(r["image"])
        if img is None:
            continue
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": "x"}]}]
        text = processor.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        enc = processor(text=[text], images=[img], return_tensors="pt",
                        crop_to_patches=True, max_patches=args.tiles)
        g = token_grad(enc["pixel_values"], processor)
        n_tiles = g.numel() // TOK
        n_hr = n_tiles - 1 if n_tiles > 1 else 1
        gs.append(g[:n_hr * TOK].numpy())
        grid = tile_grid(img.width, img.height, n_hr, max_num=args.tiles) \
            if n_tiles > 1 else (1, 1)
        for eps in eps_list:
            keep = blank_keep(g, eps)
            rec = {"doc": doc, "eps": eps, "n_tok": g.numel(),
                   "kept": float(keep.float().mean()),
                   "kept_hr": float(keep[:n_hr * TOK].float().mean())}
            if ocr is not None and grid is not None and doc in ocr:
                rows_, cols_ = grid
                lost = tot = 0
                for _, cx, cy in ocr[doc]:
                    tr = min(rows_ - 1, max(0, int(cy * rows_)))
                    tc = min(cols_ - 1, max(0, int(cx * cols_)))
                    yy = min(SIDE - 1, max(0, int((cy * rows_ - tr) * SIDE)))
                    xx = min(SIDE - 1, max(0, int((cx * cols_ - tc) * SIDE)))
                    t = (tr * cols_ + tc) * TOK + yy * SIDE + xx
                    tot += 1
                    lost += int(not bool(keep[t]))
                rec["ocr_words"] = tot
                rec["ocr_lost"] = lost / max(1, tot)
            rows.append(rec)
        print(f"  [{i + 1}/{len(docs)}] tiles={n_tiles} tokens={g.numel()}",
              flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(args.out, index=False)
    allg = np.concatenate(gs)
    print("\n" + "=" * 78)
    print(f"blank_diag  images={d.doc.nunique()}  high-res tokens={allg.size}")
    print("=" * 78)
    q = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 0.9]
    print("\n  edge density g of high-res tokens, quantiles:")
    print("   " + "  ".join(f"p{int(x * 100)} {np.quantile(allg, x):.4f}"
                            for x in q))
    print("\n  per threshold: share of tokens kept per image (thumbnail "
          "always kept, 3x3 neighbours of content kept)")
    for eps, g_ in d.groupby("eps"):
        line = (f"   eps {eps:<6g} mean {g_.kept.mean():.1%}  p10 "
                f"{g_.kept.quantile(.1):.1%}  median {g_.kept.median():.1%}  "
                f"p90 {g_.kept.quantile(.9):.1%}  min {g_.kept.min():.1%}  "
                f"images keeping >70%: {(g_.kept > .7).mean():.0%}")
        if "ocr_lost" in g_:
            line += (f"  | OCR words in removed tokens: "
                     f"{(g_.ocr_lost * g_.ocr_words).sum() / g_.ocr_words.sum():.2%}")
        print(line)


if __name__ == "__main__":
    main()
