#!/usr/bin/env python3
"""
Accuracy of later turns when the reused image KV cache is quantized.

The completed pool cache (CLS 70%) is fake-quantized in place on the image
rows only, then later turns are answered with masked selection
(k 40% of the image tokens):
    bf16        the cache as computed (reference)
    int8_blk    symmetric INT8, one scale per 16 consecutive cache rows per
                KV head (K and V separately)
    int8_tok    symmetric INT8, one scale per row per KV head (finer)
    int4_blk    symmetric INT4, one scale per 16-row block (how far it goes)
    int8_kc     K: one scale per channel within each 16-row block (K's
                outliers sit in channels); V: one scale per row
    int4_kc     the same at 4 bits
    dense       the whole image, BF16
K is quantized after RoPE, as stored. Text rows stay BF16.

    python int8_kv.py --model OpenGVLab/InternVL3-8B-hf \\
        --match-csv mt70_doc_K0.csv --local-parquet docvqa_sel.parquet --out i8_doc.csv
"""

import argparse
import copy

import numpy as np
import pandas as pd
import torch

import frozen_eval as fe
from pool_timing import LastRowGrab, build_pool_cache
from prune_accuracy import (FastVScorer, LLM_PATHS, anls, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, install_qwen, load_groups,
                            make_pool_scorer, prompt_pieces, to_pil, topk_set)
from qset_pool import norm
from selection_timing import logits_kwarg


def kv_pairs(cache):
    """(keys, values) per layer, [B, Hkv, T, D], for old and new caches"""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def fake_quant(x, bits, block):
    """symmetric quantize-dequantize of x [B, H, T, D] along T in blocks"""
    qmax = 2 ** (bits - 1) - 1
    B, H, T, D = x.shape
    pad = (-T) % block
    xf = x.float()
    if pad:
        xf = torch.cat([xf, xf.new_zeros(B, H, pad, D)], 2)
    xb = xf.view(B, H, -1, block, D)
    scale = xb.abs().amax(dim=(3, 4), keepdim=True).clamp(min=1e-8) / qmax
    q = (xb / scale).round().clamp(-qmax, qmax) * scale
    return q.view(B, H, -1, D)[:, :, :T].to(x.dtype)


def fake_quant_channel(x, bits, block):
    """symmetric quantize-dequantize with one scale per channel per block of rows"""
    qmax = 2 ** (bits - 1) - 1
    B, H, T, D = x.shape
    pad = (-T) % block
    xf = x.float()
    if pad:
        xf = torch.cat([xf, xf.new_zeros(B, H, pad, D)], 2)
    xb = xf.view(B, H, -1, block, D)
    scale = xb.abs().amax(dim=3, keepdim=True).clamp(min=1e-8) / qmax
    q = (xb / scale).round().clamp(-qmax, qmax) * scale
    return q.view(B, H, -1, D)[:, :, :T].to(x.dtype)


def quantize_rows(cache, lo, hi, bits, block, k_channel=False):
    for k, v in kv_pairs(cache):
        if k_channel:
            k[:, :, lo:hi] = fake_quant_channel(k[:, :, lo:hi], bits, block)
            v[:, :, lo:hi] = fake_quant(v[:, :, lo:hi], bits, 1)
        else:
            k[:, :, lo:hi] = fake_quant(k[:, :, lo:hi], bits, block)
            v[:, :, lo:hi] = fake_quant(v[:, :, lo:hi], bits, block)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--match-csv", default="")
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=80)
    ap.add_argument("--min-questions", type=int, default=2)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--per-image", type=int, default=8)
    ap.add_argument("--pool", type=float, default=0.7)
    ap.add_argument("--k-later", type=float, default=0.40)
    ap.add_argument("--recv-block", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out", default="i8.csv")
    args = ap.parse_args()
    if args.recv_block is not None:
        import prune_accuracy as _pa
        _pa.RECV_BLOCK = args.recv_block

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    install_qwen(model, processor)
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    if lk:
        fe.LAST_ONLY[lk] = 1
    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    NL = len(layers)
    grab = LastRowGrab([find_attn(l) for l in layers])
    scorers = {li: FastVScorer(model, li, verbose=False) for li in range(NL)}
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    if args.match_csv:
        ref = pd.read_csv(args.match_csv)
        ref = ref[ref.variant == "no_prune"].drop_duplicates(["doc", "question"])
        order = list(dict.fromkeys(ref.doc.astype(str)))
        want = {d: list(g.question) for d, g in ref.groupby(ref.doc.astype(str), sort=False)}
        lim, args.limit_images = args.limit_images, 10 ** 9
        mq, args.max_questions = args.max_questions, 10 ** 9
        allg = {str(g[0]["docId"]): g for g in load_groups(args)}
        args.limit_images, args.max_questions = lim, mq
        groups = []
        for d in order:
            if d in allg:
                byq = {r_["question"]: r_ for r_ in allg[d]}
                g = [byq[q] for q in want[d] if q in byq]
                if len(g) >= 2:
                    groups.append(g)
        print(f"  matched {len(groups)} images from {args.match_csv}", flush=True)
    else:
        groups = load_groups(args)
    variants = [("int8_blk", 8, 16, False), ("int8_tok", 8, 1, False), ("int4_blk", 4, 16, False),
                ("int8_kc", 8, 16, True), ("int4_kc", 4, 16, True)]
    rows = []
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        qrs = [(r_["question"], [str(a) for a in r_["answers"]])
               for r_ in group if r_["answers"]][:args.per_image]
        if img is None or len(qrs) < 2:
            continue
        p0 = prompt_pieces(model, processor, img, qrs[0][0], args.tiles, img_tok)
        if p0 is None:
            continue
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"], image_extra(p0["enc"]))
        if not cd or cd.get("mean") is None:
            continue
        dev = vis.device
        n_vis = vis.shape[0]
        pool = topk_set(norm(cd["mean"].to(dev)), int(round(n_vis * args.pool))).sort().values
        prefix = p0["prefix"]
        n_pre = prefix.shape[0]

        def cache_for(idx):
            pc, ol, kp, *_ = build_pool_cache(model, llm, lpath, layers, NL, 0, prefix, vis, idx, lk)
            return pc, ol, int(kp.numel())
        dc, dol, dclen = cache_for(torch.arange(n_vis, device=dev))
        pc, pol, pclen = cache_for(pool)
        qcaches = {}
        for name, bits, block, kch in variants:
            c = copy.deepcopy(pc)
            quantize_rows(c, n_pre, pclen, bits, block, kch)
            qcaches[name] = c
        k = int(round(args.k_later * n_vis))
        fe.KRULE = None
        for qi, (q, gold) in enumerate(qrs):
            if qi == 0:
                continue
            p = prompt_pieces(model, processor, img, q, args.tiles, img_tok)
            if p is None:
                continue
            sfx = p["suffix"]
            base = {"doc": str(group[0]["docId"]), "question": q, "turn": qi}
            a, _, _ = fe.answer_turn(model, tok, grab, scorers, dc, dclen, dol, n_pre, sfx,
                                     n_vis, args.max_new_tokens)
            rows.append({**base, "variant": "dense", "anls": anls(a, gold)})
            a, _, _ = fe.answer_turn(model, tok, grab, scorers, pc, pclen, pol, n_pre, sfx,
                                     k, args.max_new_tokens)
            rows.append({**base, "variant": "bf16", "anls": anls(a, gold)})
            for name, c in qcaches.items():
                a, _, _ = fe.answer_turn(model, tok, grab, scorers, c, pclen, pol, n_pre, sfx,
                                         k, args.max_new_tokens)
                rows.append({**base, "variant": name, "anls": anls(a, gold)})
        del dc, pc, qcaches
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} questions={len(qrs)}  "
              f"{eta(gi + 1, len(groups))}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    report(df)


def boot(d, reps=3000):
    d = d.dropna()
    g = d.groupby(level=0)
    docs = list(g.groups)
    s, c = g.sum().reindex(docs).values, g.size().reindex(docs).values
    rng = np.random.default_rng(0)
    bs = [s[ix].sum() / c[ix].sum() for ix in
          (rng.integers(0, len(docs), len(docs)) for _ in range(reps))]
    return np.percentile(bs, [2.5, 97.5])


def report(df):
    a = df.pivot_table(index=["doc", "question"], columns="variant", values="anls") * 100
    print("\n" + "=" * 80)
    print(f"int8_kv  images={a.index.get_level_values(0).nunique()}  later-turn questions={len(a)}")
    print("=" * 80)
    print(f"   bf16 vs dense      {(a['bf16'] - a['dense']).mean():+6.2f}")
    for v in [c for c in ("int8_blk", "int8_tok", "int4_blk", "int8_kc", "int4_kc") if c in a]:
        x = a[v] - a["bf16"]
        lo, hi = boot(x)
        print(f"   {v:9s} - bf16    {x.mean():+6.2f} [{lo:+5.2f},{hi:+5.2f}]   "
              f"changed answers {(x != 0).mean():5.1%}")


if __name__ == "__main__":
    main()
