#!/usr/bin/env python3
"""
Do the questions about a document need only a few of its high-resolution
tiles, and can a cheap thumbnail-only pass find them?

InternVL tiles an image into rows x cols high-res tiles (448 px, 256 LLM
tokens each, raster order) plus one thumbnail tile at the end (when there
is more than one tile).

  oracle     : the question's last-row attention over the image, every LLM
               layer, on the dense cache (normalised per layer, averaged);
               summed per high-res tile
  thumbnail  : the image alone as ONE 448 tile (256 tokens) + the question,
               every LLM layer, same signal; its 16x16 token grid laid over
               the rows x cols tile grid and summed per tile
  cls        : CLS attention summed per high-res tile (question-agnostic)

Reported: how much oracle mass the top 1-4 tiles hold, how many tiles cover
80% of it, and for the thumbnail / cls / random top-k tiles the recall of
the oracle top-k and the oracle mass they cover. No generation.

Usage:
    python tile_diag.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet infovqa_sel.parquet --limit-images 80 --out td.csv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

import frozen_eval as fe
from pool_timing import LastRowGrab, build_pool_cache
from prune_accuracy import (FastVScorer, LLM_PATHS, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, install_qwen, load_groups,
                            make_pool_scorer, prompt_pieces, to_pil)
from qset_pool import norm, question_importance
from selection_timing import logits_kwarg

TOK = 256          # LLM tokens per 448 tile (16 x 16 after pixel shuffle)
SIDE = 16


def tile_grid(w, h, n_tiles, max_num=12, min_num=1):
    """rows x cols InternVL picks for this aspect ratio (closest ratio, ties
    to the larger area), checked against the number of high-res tiles"""
    ar = w / h
    cands = sorted({(i, j) for n in range(min_num, max_num + 1)
                    for i in range(1, n + 1) for j in range(1, n + 1)
                    if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    best, best_diff = (1, 1), float("inf")
    area = w * h
    for c, r in cands:                         # (cols, rows) = (i, j)
        diff = abs(ar - c / r)
        if diff < best_diff:
            best, best_diff = (c, r), diff
        elif diff == best_diff and area > 0.5 * 448 * 448 * c * r:
            best = (c, r)
    cols, rows = best
    return (rows, cols) if rows * cols == n_tiles else None


def tile_sum(v, n_hr):
    return v[:n_hr * TOK].reshape(n_hr, TOK).sum(1)


def thumb_to_tiles(t, rows, cols):
    """thumbnail 16x16 token scores -> per high-res tile sums"""
    g = t.reshape(SIDE, SIDE)
    r_idx = (torch.arange(SIDE, device=t.device) * rows) // SIDE
    c_idx = (torch.arange(SIDE, device=t.device) * cols) // SIDE
    out = torch.zeros(rows, cols, device=t.device)
    for i in range(SIDE):
        for j in range(SIDE):
            out[r_idx[i], c_idx[j]] += g[i, j]
    return out.flatten()


COLORS = {"oracle": (220, 30, 30), "ocr": (30, 90, 230),
          "cls": (20, 160, 60), "thumb": (240, 150, 0)}


def draw_tiles(img, rows, cols, picks, title_lines, path, max_h=1400):
    """image with the tile grid; each selector's tiles get a border in its
    colour, inset so that overlapping choices stay visible"""
    from PIL import Image, ImageDraw
    im = img.convert("RGB")
    sc = min(1.0, max_h / im.height)
    im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))))
    W, H = im.size
    head = 18 * (len(title_lines) + 1)
    canvas = Image.new("RGB", (W, H + head), (255, 255, 255))
    canvas.paste(im, (0, head))
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(title_lines):
        d.text((6, 4 + 18 * i), line[:160], fill=(0, 0, 0))
    tw, th = W / cols, H / rows
    for r in range(rows + 1):
        d.line([(0, head + r * th), (W, head + r * th)], fill=(120, 120, 120))
    for c in range(cols + 1):
        d.line([(c * tw, head), (c * tw, head + H)], fill=(120, 120, 120))
    for inset, (name, tiles) in enumerate(picks):
        for t in tiles:
            r, c = divmod(int(t), cols)
            x0, y0 = c * tw + 3 + 5 * inset, head + r * th + 3 + 5 * inset
            x1, y1 = (c + 1) * tw - 3 - 5 * inset, head + (r + 1) * th - 3 - 5 * inset
            d.rectangle([x0, y0, x1, y1], outline=COLORS[name], width=4)
    legend = "  ".join(f"{n}" for n, _ in picks)
    d.text((6, 4 + 18 * len(title_lines)),
           "border colours: oracle red, ocr blue, cls green, thumb orange   "
           f"({legend})", fill=(80, 80, 80))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=80)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=1000)
    ap.add_argument("--target-questions", type=int, default=8)
    ap.add_argument("--per-image", type=int, default=8)
    ap.add_argument("--ocr-json", default=None,
                    help="adds the OCR tile selector and logs its matches")
    ap.add_argument("--log-k", default="2,3,4",
                    help="k values whose chosen tiles are logged")
    ap.add_argument("--viz-dir", default=None,
                    help="write pictures of the choices at k=--viz-k")
    ap.add_argument("--viz-k", type=int, default=2)
    ap.add_argument("--viz-max", type=int, default=40,
                    help="pictures to write; questions where OCR and the "
                         "oracle disagree first")
    ap.add_argument("--out", default="td.csv")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa").eval()
    install_qwen(model, processor)
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    if lk:
        fe.LAST_ONLY[lk] = 1
    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    n_layers = len(layers)
    attns = [find_attn(l) for l in layers]
    grab = LastRowGrab(attns)
    scorers = {li: FastVScorer(model, li, verbose=False)
               for li in range(n_layers)}
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    groups = load_groups(args)
    rng = np.random.default_rng(0)
    rows_out, skipped = [], 0
    log_ks = [int(x) for x in args.log_k.split(",") if x.strip()]
    ocr = None
    if args.ocr_json:
        from tile_acc import norm_word, ocr_tile_scores
        with open(args.ocr_json) as fh:
            ocr = json.load(fh)
    viz_queue = []
    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        qs = [r_["question"] for r_ in group][:args.per_image]
        golds = [" | ".join(str(a) for a in r_["answers"])
                 for r_ in group][:args.per_image]
        p0 = prompt_pieces(model, processor, img, qs[0], args.tiles, img_tok)
        if p0 is None:
            continue
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"],
                                        image_extra(p0["enc"]))
        n_vis = vis.shape[0]
        n_all = n_vis // TOK
        n_hr = n_all - 1 if n_all > 1 else 1
        grid = tile_grid(img.width, img.height, n_hr, max_num=args.tiles)
        if n_all < 3 or grid is None:          # need >= 2 high-res tiles
            skipped += 1
            continue
        rows, cols = grid
        dev = vis.device
        prefix = p0["prefix"]
        n_pre = prefix.shape[0]
        dc, ol, kp, *_ = build_pool_cache(
            model, llm, lpath, layers, n_layers, 0, prefix, vis,
            torch.arange(n_vis, device=dev), lk)
        dclen = int(kp.numel())
        cls_tile = tile_sum(norm(cd["mean"].to(dev)), n_hr)
        # thumbnail-only image: one 448 tile
        pt0 = prompt_pieces(model, processor, img, qs[0], 1, img_tok)
        tvis, _ = cls.embeds_and_scores(model, pt0["enc"]["pixel_values"],
                                        image_extra(pt0["enc"]))
        if tvis.shape[0] != TOK:
            skipped += 1
            del dc
            continue
        tc, tol, tkp, *_ = build_pool_cache(
            model, llm, lpath, layers, n_layers, 0, pt0["prefix"], tvis,
            torch.arange(TOK, device=dev), lk)
        tclen = int(tkp.numel())
        for qi, q in enumerate(qs):
            p = prompt_pieces(model, processor, img, q, args.tiles, img_tok)
            pt = prompt_pieces(model, processor, img, q, 1, img_tok)
            if p is None or pt is None:
                continue
            o = question_importance(model, grab, scorers, dc, dclen, ol,
                                    n_pre, p["suffix"]).mean(0)
            th = question_importance(model, grab, scorers, tc, tclen, tol,
                                     pt["prefix"].shape[0],
                                     pt["suffix"]).mean(0)
            o_tile = tile_sum(norm(o), n_hr)
            thumb_share = float(norm(o)[n_hr * TOK:].sum())
            o_hr = o_tile / o_tile.sum().clamp(min=1e-12)
            t_tile = thumb_to_tiles(norm(th), rows, cols)
            srt = torch.sort(o_hr, descending=True).values.cpu().numpy()
            need80 = int(np.searchsorted(np.cumsum(srt), 0.8) + 1)
            sel_sc = {"oracle": o_hr, "thumb": t_tile, "cls": cls_tile}
            matched = []
            if ocr is not None:
                words = ocr.get(group[0]["docId"], [])
                o_sc = ocr_tile_scores(words, q, rows, cols, dev)
                sel_sc["ocr"] = o_sc + 1e-3 * t_tile / \
                    t_tile.sum().clamp(min=1e-12)
                qset = {norm_word(t) for t in q.split()}
                for w, cx, cy in words:
                    nw = norm_word(w)
                    if nw and nw in qset and nw in {norm_word(x) for x in
                                                   q.split()}:
                        rr = min(rows - 1, max(0, int(cy * rows)))
                        cc = min(cols - 1, max(0, int(cx * cols)))
                        if float(o_sc[rr * cols + cc]) > 0:
                            matched.append(f"{w}@{rr},{cc}")
            rec = {"doc": group[0]["docId"], "qidx": qi, "n_hr": n_hr,
                   "question": q, "gold": golds[qi],
                   "ocr_matches": " ".join(matched[:30]),
                   "oracle_rank": " ".join(
                       f"{int(t) // cols},{int(t) % cols}" for t in
                       torch.argsort(o_hr, descending=True).tolist()),
                   "rows": rows, "cols": cols, "need80": need80,
                   "need80_frac": need80 / n_hr,
                   "thumb_share_in_dense": thumb_share}
            for k in log_ks:
                if k >= n_hr:
                    continue
                for name, sc_ in sel_sc.items():
                    tt = sorted(torch.topk(sc_, k).indices.tolist())
                    rec[f"{name}_tiles_k{k}"] = " ".join(
                        f"{t // cols},{t % cols}" for t in tt)
                    rec[f"{name}_mass_k{k}"] = float(o_hr[tt].sum())
            if args.viz_dir and args.viz_k < n_hr:
                k = args.viz_k
                picks = [(n, torch.topk(sel_sc[n], k).indices.tolist())
                         for n in ("oracle", "ocr", "cls", "thumb")
                         if n in sel_sc]
                differ = "ocr" in sel_sc and set(picks[0][1]) != set(picks[1][1])
                viz_queue.append((0 if differ else 1, img, rows, cols, picks,
                                  [f"Q: {q}", f"gold: {golds[qi]}",
                                   f"ocr matches: {' '.join(matched[:12])}"],
                                  f"{gi:03d}_{qi}.png"))
            for k in (1, 2, 3, 4):
                if k > n_hr:
                    continue
                top_o = set(torch.topk(o_hr, k).indices.tolist())
                rec[f"oracle_top{k}_mass"] = float(srt[:k].sum())
                for name, sc in (("thumb", t_tile), ("cls", cls_tile)):
                    top_s = torch.topk(sc, k).indices
                    rec[f"{name}_top{k}_recall"] = \
                        len(top_o & set(top_s.tolist())) / k
                    rec[f"{name}_top{k}_mass"] = float(o_hr[top_s].sum())
                rnd = torch.tensor(rng.choice(n_hr, k, replace=False),
                                   device=dev)
                rec[f"random_top{k}_mass"] = float(o_hr[rnd].sum())
            rows_out.append(rec)
        del dc, tc
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] tiles={rows}x{cols}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out, index=False)
    if args.viz_dir and viz_queue:
        viz_queue.sort(key=lambda x: x[0])
        for _, im, r_, c_, picks, lines, name in viz_queue[:args.viz_max]:
            draw_tiles(im, r_, c_, picks, lines,
                       os.path.join(args.viz_dir, name))
        print(f"  wrote {min(len(viz_queue), args.viz_max)} pictures to "
              f"{args.viz_dir}")
    report(df, skipped)


def report(df, skipped):
    print("\n" + "=" * 78)
    print(f"tile_diag  questions={len(df)}  images={df.doc.nunique()}  "
          f"(skipped images: {skipped})")
    print("=" * 78)
    print(f"\n  high-res tiles per image: median {df.n_hr.median():.0f}, "
          f"mean {df.n_hr.mean():.1f}")
    print(f"  question attention on the thumbnail tile in the dense run: "
          f"{df.thumb_share_in_dense.mean():.1%}")
    print("\n  oracle mass (high-res tiles only) in the top-k tiles, mean")
    print("   " + "  ".join(f"top{k} {df[f'oracle_top{k}_mass'].mean():.3f}"
                            for k in (1, 2, 3, 4)
                            if f"oracle_top{k}_mass" in df))
    print(f"  tiles needed for 80% of the oracle mass: median "
          f"{df.need80.median():.0f}, mean {df.need80.mean():.2f}, "
          f"as a share of the tiles {df.need80_frac.mean():.1%}; questions "
          f"needing at least half the tiles {(df.need80_frac >= 0.5).mean():.1%}")
    print("\n  top-k tiles chosen by each signal: oracle mass covered "
          "(recall of the oracle top-k)")
    for k in (1, 2, 3, 4):
        if f"thumb_top{k}_mass" not in df:
            continue
        print(f"   k={k}  oracle {df[f'oracle_top{k}_mass'].mean():.3f}   "
              f"thumb {df[f'thumb_top{k}_mass'].mean():.3f} "
              f"({df[f'thumb_top{k}_recall'].mean():.2f})   "
              f"cls {df[f'cls_top{k}_mass'].mean():.3f} "
              f"({df[f'cls_top{k}_recall'].mean():.2f})   "
              f"random {df[f'random_top{k}_mass'].mean():.3f}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()