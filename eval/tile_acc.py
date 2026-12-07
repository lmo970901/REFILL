#!/usr/bin/env python3
"""
Answer from the thumbnail plus k high-res tiles only. Is a thumbnail-chosen
set of tiles accurate enough, and better than a question-agnostic pool of
the same size?

InternViT encodes every 448 tile on its own, so prefilling only the chosen
tiles' tokens (from layer 0, original positions) is the same computation as
never encoding the other tiles.

Per question and k (2, 3, 4; images with <= k high-res tiles skipped at k):
    dense      : every tile + the thumbnail
    thumb      : thumbnail + top-k tiles by the thumbnail-only signal
    oracle     : thumbnail + top-k tiles by the dense all-layer signal
    cls_tile   : thumbnail + top-k tiles by summed CLS attention
    cls_token  : the CLS top (k+1)*256 tokens of the whole image
Every pool is read whole during decoding.

Usage:
    python tile_acc.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet infovqa_sel.parquet --limit-images 80 --out ta.csv
"""

import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

import frozen_eval as fe
from pool_timing import LastRowGrab, build_pool_cache
from prune_accuracy import (FastVScorer, LLM_PATHS, anls, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, install_qwen, load_groups,
                            make_pool_scorer, prompt_pieces, to_pil, topk_set)
from qset_pool import norm, question_importance
from selection_timing import logits_kwarg
from tile_diag import SIDE, TOK, thumb_to_tiles, tile_grid, tile_sum


STOP = set("""a an the of in on at to for from by with and or is are was were
be been what which who whom whose when where why how many much does do did
this that these those it its as per than into about over under between
most least more less mentioned given shown according image infographic
document number name""".split())


def norm_word(w):
    w = w.lower().strip()
    if re.fullmatch(r"[\d,.$%]+", w):                  # numbers
        w = re.sub(r"[,$%]", "", w).rstrip(".")
    else:
        w = re.sub(r"[^\w]", "", w)
    return w


def ocr_tile_scores(words, question, rows, cols, dev):
    """question words found in the image text, per high-res tile; a word
    counts 1 / (its occurrences in the image), so rare words weigh more"""
    q = {norm_word(t) for t in question.split()}
    q = {t for t in q if t and t not in STOP}
    nw = [(norm_word(t), cx, cy) for t, cx, cy in words]
    cnt = Counter(w for w, _, _ in nw if w)
    sc = torch.zeros(rows * cols, device=dev)
    for w, cx, cy in nw:
        if w and w in q:
            r = min(rows - 1, max(0, int(cy * rows)))
            c = min(cols - 1, max(0, int(cx * cols)))
            sc[r * cols + c] += 1.0 / cnt[w]
    return sc


def from_above(sc, rows, cols):
    """each tile also receives the score of the tile directly above it, so
    a question matching a heading also points at the content under it"""
    g = sc.reshape(rows, cols)
    up = torch.zeros_like(g)
    up[1:] = g[:-1]
    return (g + up).flatten()


def question_vectors(model, tok, question):
    """LLM input embeddings of the question's content-word tokens"""
    ids = tok(question, add_special_tokens=False)["input_ids"]
    keep = [i for i in ids
            if norm_word(tok.decode([i])) not in STOP
            and norm_word(tok.decode([i]))]
    if not keep:
        keep = ids
    e = model.get_input_embeddings()(torch.tensor(keep,
                                                  device=model.device))
    return torch.nn.functional.normalize(e.float(), dim=-1)


def emb_tile_scores(qv, vis, n_hr):
    """late interaction in the LLM input space: for each question token the
    best-matching visual token of the tile, averaged over question tokens"""
    vn = torch.nn.functional.normalize(vis[:n_hr * TOK].float(), dim=-1)
    cos = qv @ vn.T                                         # [m, n_hr*256]
    return cos.reshape(qv.shape[0], n_hr, TOK).max(-1).values.mean(0)


def emb_thumb_scores(qv, thumb_vis, rows, cols):
    """the same on the thumbnail's 16x16 tokens, each tile taking the
    thumbnail tokens that lie over it"""
    vn = torch.nn.functional.normalize(thumb_vis.float(), dim=-1)
    cos = (qv @ vn.T).reshape(qv.shape[0], SIDE, SIDE)       # [m, 16, 16]
    r_idx = (torch.arange(SIDE, device=qv.device) * rows) // SIDE
    c_idx = (torch.arange(SIDE, device=qv.device) * cols) // SIDE
    out = torch.full((qv.shape[0], rows, cols), -1.0, device=qv.device)
    for i in range(SIDE):
        for j in range(SIDE):
            r, c = int(r_idx[i]), int(c_idx[j])
            out[:, r, c] = torch.maximum(out[:, r, c], cos[:, i, j])
    return out.reshape(qv.shape[0], -1).mean(0)


def tile_tokens(tiles, n_hr, dev):
    """token indices of the thumbnail and the given high-res tiles"""
    idx = [torch.arange(n_hr * TOK, (n_hr + 1) * TOK, device=dev)]
    idx += [torch.arange(t * TOK, (t + 1) * TOK, device=dev)
            for t in sorted(int(x) for x in tiles)]
    return torch.cat(idx).sort().values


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
    ap.add_argument("--ks", default="2,3,4")
    ap.add_argument("--emb", action="store_true",
                    help="adds the pre-LLM selectors 'emb' (every tile's "
                         "projector output vs the question's token "
                         "embeddings) and 'emb_thumb' (the thumbnail's)")
    ap.add_argument("--ocr-json", default=None,
                    help="per-image OCR words (make_ocr_map.py); adds the "
                         "'ocr' tile selector")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out", default="ta.csv")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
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
    rows_out = []
    ocr = None
    if args.ocr_json:
        with open(args.ocr_json) as fh:
            ocr = json.load(fh)

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        qrs = [(r_["question"], [str(a) for a in r_["answers"]])
               for r_ in group if r_["answers"]][:args.per_image]
        if not qrs:
            continue
        p0 = prompt_pieces(model, processor, img, qrs[0][0], args.tiles,
                           img_tok)
        if p0 is None:
            continue
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"],
                                        image_extra(p0["enc"]))
        n_vis = vis.shape[0]
        n_all = n_vis // TOK
        n_hr = n_all - 1
        grid = tile_grid(img.width, img.height, n_hr, max_num=args.tiles)
        if n_all < 3 or grid is None:
            continue
        rows, cols = grid
        dev = vis.device
        prefix = p0["prefix"]
        n_pre = prefix.shape[0]
        cls_n = norm(cd["mean"].to(dev))
        cls_tile = tile_sum(cls_n, n_hr)

        def cache_for(idx):
            pc, ol, kp, *_ = build_pool_cache(model, llm, lpath, layers,
                                              n_layers, 0, prefix, vis, idx,
                                              lk)
            return pc, ol, int(kp.numel())

        dc, ol, dclen = cache_for(torch.arange(n_vis, device=dev))
        # question-agnostic pools, once per image and k
        agn = {}
        for k in ks:
            if k >= n_hr:
                continue
            agn[("cls_tile", k)] = cache_for(tile_tokens(
                torch.topk(cls_tile, k).indices, n_hr, dev))
            agn[("cls_token", k)] = cache_for(
                topk_set(cls_n, (k + 1) * TOK).sort().values)
        # thumbnail-only cache
        pt0 = prompt_pieces(model, processor, img, qrs[0][0], 1, img_tok)
        tvis, _ = cls.embeds_and_scores(model, pt0["enc"]["pixel_values"],
                                        image_extra(pt0["enc"]))
        if tvis.shape[0] != TOK:
            continue
        tc, tol, tkp, *_ = build_pool_cache(
            model, llm, lpath, layers, n_layers, 0, pt0["prefix"], tvis,
            torch.arange(TOK, device=dev), lk)
        tclen = int(tkp.numel())

        def answer(cache_triple, sfx, n_read):
            pc, ol_, clen_ = cache_triple
            a, _, _ = fe.answer_turn(model, tok, grab, scorers, pc, clen_,
                                     ol_, n_pre, sfx, n_read,
                                     args.max_new_tokens)
            return a

        for qi, (q, gold) in enumerate(qrs):
            p = prompt_pieces(model, processor, img, q, args.tiles, img_tok)
            pt = prompt_pieces(model, processor, img, q, 1, img_tok)
            if p is None or pt is None:
                continue
            sfx = p["suffix"]
            a_d = answer((dc, ol, dclen), sfx, n_vis)
            o = question_importance(model, grab, scorers, dc, dclen, ol,
                                    n_pre, sfx).mean(0)
            th = question_importance(model, grab, scorers, tc, tclen, tol,
                                     pt["prefix"].shape[0],
                                     pt["suffix"]).mean(0)
            o_tile = tile_sum(norm(o), n_hr)
            t_tile = thumb_to_tiles(norm(th), rows, cols)
            rec = {"doc": group[0]["docId"], "qidx": qi, "n_hr": n_hr,
                   "dense": anls(a_d, gold)}
            sels = [("thumb", t_tile), ("oracle", o_tile)]
            if args.emb:
                qv = question_vectors(model, tok, q)
                sels.append(("emb", emb_tile_scores(qv, vis, n_hr)))
                sels.append(("emb_thumb", emb_thumb_scores(
                    qv, vis[n_hr * TOK:], rows, cols)))
            if ocr is not None:
                words = ocr.get(group[0]["docId"], [])
                o_sc = ocr_tile_scores(words, q, rows, cols, dev)
                rec["ocr_match"] = int(float(o_sc.sum()) > 0)
                rec["ocr_words"] = len(words)
                # OCR first; the thumbnail signal only orders the rest
                tie = 1e-3 * t_tile / t_tile.sum().clamp(min=1e-12)
                sels.append(("ocr", o_sc + tie))
                sels.append(("ocr_down", from_above(o_sc, rows, cols) + tie))
            for k in ks:
                if k >= n_hr:
                    continue
                n_read = (k + 1) * TOK
                rec[f"share_k{k}"] = n_read / n_vis
                for name, sc in sels:
                    c3 = cache_for(tile_tokens(torch.topk(sc, k).indices,
                                               n_hr, dev))
                    rec[f"{name}_k{k}"] = anls(answer(c3, sfx, n_read), gold)
                    del c3
                for name in ("cls_tile", "cls_token"):
                    rec[f"{name}_k{k}"] = anls(
                        answer(agn[(name, k)], sfx, n_read), gold)
            rows_out.append(rec)
        del dc, tc, agn
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] tiles={rows}x{cols}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out, index=False)
    report(df, ks)


def boot(diff, docs_of, reps=4000):
    g = diff.groupby(docs_of)
    docs = list(g.groups)
    s, c = g.sum().reindex(docs).values, g.size().reindex(docs).values
    rng = np.random.default_rng(0)
    bs = [s[ix].sum() / c[ix].sum() for ix in
          (rng.integers(0, len(docs), len(docs)) for _ in range(reps))]
    return np.percentile(bs, [2.5, 97.5])


def report(df, ks):
    print("\n" + "=" * 78)
    print(f"tile_acc  questions={len(df)}  images={df.doc.nunique()}")
    print("=" * 78)
    for k in ks:
        col = f"thumb_k{k}"
        if col not in df:
            continue
        x = df[df[col].notna()]
        print(f"\n  k={k}  ({len(x)} questions, tokens read "
              f"{x[f'share_k{k}'].mean():.1%} of the image)")
        names = ["dense", "oracle", "thumb", "cls_tile", "cls_token"]
        pairs = [(f"thumb_k{k}", "dense"), (f"thumb_k{k}", f"cls_token_k{k}"),
                 (f"thumb_k{k}", f"cls_tile_k{k}"), (f"oracle_k{k}", "dense")]
        if f"ocr_k{k}" in x:
            names.insert(2, "ocr")
            pairs = [(f"ocr_k{k}", "dense"), (f"ocr_k{k}", f"cls_token_k{k}"),
                     (f"ocr_k{k}", f"thumb_k{k}")] + pairs
        for e_ in ("emb", "emb_thumb"):
            if f"{e_}_k{k}" in x:
                names.insert(2, e_)
                pairs = [(f"{e_}_k{k}", "dense"),
                         (f"{e_}_k{k}", f"cls_token_k{k}")] + pairs
        if f"ocr_down_k{k}" in x:
            names.insert(3, "ocr_down")
            pairs = [(f"ocr_down_k{k}", "dense"),
                     (f"ocr_down_k{k}", f"cls_token_k{k}"),
                     (f"ocr_down_k{k}", f"ocr_k{k}")] + pairs
        for name in names:
            c = "dense" if name == "dense" else f"{name}_k{k}"
            print(f"     {name:10s} {x[c].mean():.4f}")
        for a, b in pairs:
            d = (x[a] - x[b]) * 100
            lo, hi = boot(d, x.doc)
            print(f"     {a:14s} - {b:14s} {d.mean():+6.2f} "
                  f"[{lo:+6.2f}, {hi:+6.2f}]")
        if f"ocr_k{k}" in x:
            m = x[x.ocr_match == 1]
            print(f"     questions with an OCR match: {len(m)}/{len(x)} "
                  f"({len(m) / max(1, len(x)):.0%}); on them ocr "
                  f"{m[f'ocr_k{k}'].mean():.4f}, oracle "
                  f"{m[f'oracle_k{k}'].mean():.4f}, dense "
                  f"{m['dense'].mean():.4f}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()