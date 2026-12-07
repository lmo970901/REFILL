#!/usr/bin/env python3
"""
Image data for two paper figures (drawn by make_paper_assets.py), CPU only.

  scale    fig_scale_examples: GQA / POPE images NOT used in any evaluation
           (gqa_unused, pope_unused; pool shares of the s re-check runs
           sck_<d>3_s / _nos), sorted by pool with s minus pool without s, the
           top 3 (same scene skipped). Saved per image: the tiled image and the
           keep masks of grads:0.04 (with s) and grad:0.04 (without s).
  adaptive fig_adaptive_pool: DocVQA / InfoVQA holdout, per set one image
           from the bottom 10% and one from the top 10% of our pool share
           (mt25_<d>3_ours.csv; seed 0), our grads:0.04 keep mask and the
           tokens VisionZip keeps on the same image at InternVL3's
           time-matched budget (analyze_vz_all; DocVQA 0.43, InfoVQA 0.68),
           dominant and contextual targets marked apart.

Masks are checked against the pool share recorded in the result files.

    CUDA_VISIBLE_DEVICES="" python pool_examples.py scale
    CUDA_VISIBLE_DEVICES="" python pool_examples.py adaptive [high doc id]
    (paper figure: pool_examples.py adaptive 5626 -- the text-dense "Things to do Today" form)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

import previt as pvt
from prune_accuracy import build_prompt, to_pil
from tile_diag import tile_grid

OUT = "paper_assets/data"
MODEL = "OpenGVLab/InternVL3-8B-hf"
VZ_BUDGET = {"doc": 0.43, "info": 0.68}       # InternVL3, time-matched with the earlier merge (analyze_vz_all)
if os.path.exists("qab_match.json"):          # re-matched with the official merge (pick_qab_match.py)
    _m = json.load(open("qab_match.json"))
    VZ_BUDGET = {d: _m[f"{d}3"]["vz"] for d in ("doc", "info") if f"{d}3" in _m} or VZ_BUDGET


def records(pq_path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(pq_path)
    out = {}
    for i in range(pf.num_row_groups):
        for r in pf.read_row_group(i).to_pylist():
            out.setdefault(str(r["docId"]), r)
    return out


def tiled(pv, processor, img_size):
    """the high-res tiles reassembled as an RGB uint8 image, and (rows, cols)"""
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(ip.image_std).view(1, 3, 1, 1)
    x = (pv.float() * std + mean).clamp(0, 1)
    T = x.shape[0]
    n_main = T - 1 if T > 1 else 1
    rc = tile_grid(img_size[0], img_size[1], n_main) if n_main > 1 else (1, 1)
    rows, cols = rc
    big = torch.zeros(3, rows * 448, cols * 448)
    for t in range(n_main):
        r, c = divmod(t, cols)
        big[:, r * 448:(r + 1) * 448, c * 448:(c + 1) * 448] = x[t]
    return (big.permute(1, 2, 0).numpy() * 255).astype(np.uint8), rows, cols, n_main


def grid_mask(keep, rows, cols, n_main):
    """per-token keep (tiles x 256, thumbnail last) -> (rows*16, cols*16) bool"""
    k = np.asarray(keep, dtype=bool)
    g = np.zeros((rows * 16, cols * 16), dtype=bool)
    for t in range(n_main):
        r, c = divmod(t, cols)
        g[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16] = k[t * 256:(t + 1) * 256].reshape(16, 16)
    return g


def masks(processor, img, rule):
    enc = build_prompt(processor, img, "x", 12, True)
    pv = enc["pixel_values"]
    pvt.ORIG_SIZE = img.size
    keep = pvt.blank_mask(pv, processor, "cpu", rule).cpu()
    return pv, keep


def _ahash(img, n=16):
    """average hash of a small greyscale copy (same-scene check)"""
    g = np.asarray(img.convert("L").resize((n, n)), dtype=float)
    return (g > g.mean()).reshape(-1)


def scale():
    """all GQA / POPE images not used in any evaluation, sorted by pool share with s minus without s
    (grads:0.04 vs grad:0.04; the shares recorded in sck_<set>3_s / _nos, identical for both InternVL
    models); the top 3, skipping an image of the same scene as one already taken (average hash of a
    16x16 greyscale copy within 20 of 256 bits)"""
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL)
    rows = []
    for d in ("gqa", "pope"):
        pools = {}
        for tag in ("s", "nos"):
            x = pd.read_csv(f"sck_{d}3_{tag}.csv").assign(doc=lambda y: y.doc.astype(str))
            pools[tag] = x.groupby("doc").pool_frac.first()
        j = pools["s"].index.intersection(pools["nos"].index)
        for doc in j:
            rows.append({"set": d, "doc": doc, "pool_s": float(pools["s"][doc]), "pool_nos": float(pools["nos"][doc])})
    allp = pd.DataFrame(rows)
    allp["diff"] = allp.pool_s - allp.pool_nos
    allp = allp.sort_values(["diff", "set", "doc"], ascending=[False, True, True]).reset_index(drop=True)
    recs = {d: records(f"{d}_unused.parquet") for d in ("gqa", "pope")}
    picked, hashes, skipped = [], [], []
    for _, r in allp.iterrows():
        img = to_pil(recs[r.set][r.doc]["image"])
        h = _ahash(img)
        if any(int((h != h2).sum()) <= 20 for h2 in hashes):
            skipped.append(f"{r.set}:{r.doc}")
            continue
        hashes.append(h)
        picked.append((r, img))
        if len(picked) == 3:
            break
    meta = {"rule": "all GQA / POPE images not used in any evaluation (gqa_unused, pope_unused), sorted by "
                    "pool share with s minus without s; the top 3, an image of the same scene as one already "
                    "taken skipped (average hash of a 16x16 greyscale copy within 20 of 256 bits)",
            "n_images": len(allp), "n_by_set": allp.groupby("set").size().to_dict(),
            "mean_pool_nos": float(allp.pool_nos.mean()), "mean_pool_s": float(allp.pool_s.mean()),
            "mean_pool_by_set": {d: {"nos": float(u.pool_nos.mean()), "s": float(u.pool_s.mean())}
                                 for d, u in allp.groupby("set")},
            "skipped_same_scene": skipped, "picked": []}
    allp.to_csv(f"{OUT}/scale_pool_all.csv", index=False)
    for r, img in picked:
        pv, ks = masks(processor, img, "grads:0.04")
        _, kn = masks(processor, img, "grad:0.04")
        rgb, rows_, cols, n_main = tiled(pv, processor, img.size)
        c = {"set": r.set, "doc": r.doc, "pool_s": r.pool_s, "pool_nos": r.pool_nos, "diff": r["diff"],
             "pool_s_mask": float(ks.float().mean()), "pool_nos_mask": float(kn.float().mean()),
             "orig_size": list(img.size), "tiles": [rows_, cols]}
        assert abs(c["pool_s"] - c["pool_s_mask"]) < 1e-6 and abs(c["pool_nos"] - c["pool_nos_mask"]) < 1e-6, c
        np.savez_compressed(f"{OUT}/scale_{r.set}_{r.doc}.npz", rgb=rgb, orig=np.asarray(img.convert("RGB")),
                            keep_s=grid_mask(ks, rows_, cols, n_main), keep_nos=grid_mask(kn, rows_, cols, n_main))
        meta["picked"].append(c)
        print(r.set, r.doc, f"pool s {c['pool_s']:.3f} no-s {c['pool_nos']:.3f} diff {c['diff']:+.3f}")
    print(f"mean pool over {len(allp)} images: without s {meta['mean_pool_nos']:.3f}, with s {meta['mean_pool_s']:.3f}; "
          f"skipped as same scene: {skipped}")
    json.dump(meta, open(f"{OUT}/scale_examples.json", "w"), indent=1)


def adaptive(high_doc=None):
    """DocVQA holdout: one image from the bottom 10% and one from the top 10% of our pool share
    (mt25_doc3_ours.csv), among images whose original aspect ratio w/h is within 0.67-1.5;
    numpy default_rng(0), low first; ours vs VisionZip (official merge, InternVL3's time-matched
    budget) on the same image"""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import fastv_inllm as fi
    from prune_accuracy import image_extra, make_pool_scorer
    torch.set_num_threads(16)
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager").eval()
    cls = make_pool_scorer(model, verbose=False, layer_index=-2)
    d, pq_ = "doc", "docvqa_holdout"
    pf = pd.read_csv(f"mt25_{d}3_ours.csv").assign(doc=lambda y: y.doc.astype(str)) \
        .groupby("doc").pool_frac.first().sort_values()
    n10 = max(1, int(round(len(pf) * 0.10)))
    recs = records(f"{pq_}.parquet")
    ar = {k: (lambda im: im.size[0] / im.size[1])(to_pil(recs[k]["image"])) for k in pf.index}
    ok = lambda k: 0.67 <= ar[k] <= 1.5
    low = [k for k in pf.index[:n10] if ok(k)]
    high = [k for k in pf.index[-n10:] if ok(k)]
    meta = {"rule": "DocVQA holdout (150 images): bottom and top 10% of our pool share (mt25_doc3_ours.csv, "
                    f"{n10} images each), restricted to original aspect ratio w/h in [0.67, 1.5] "
                    f"({len(low)} and {len(high)} images); one each with numpy default_rng(0) (low first); "
                    f"VisionZip at InternVL3's time-matched DocVQA budget {VZ_BUDGET['doc']}, dominant share 0.85, "
                    "official contextual merge",
            "n_low": len(low), "n_high": len(high), "vz_budget": VZ_BUDGET["doc"], "picked": []}
    if high_doc is not None:
        assert high_doc in high, f"{high_doc} is not a top-10% candidate within the aspect range"
        meta["rule"] = ("DocVQA holdout (150 images), our pool share (mt25_doc3_ours.csv), candidates restricted to "
                        f"original aspect ratio w/h in [0.67, 1.5]: low pool = one image from the bottom 10% "
                        f"({len(low)} candidates) drawn with numpy default_rng(0); high pool = chosen by hand from the "
                        f"top 10% ({len(high)} candidates) as a text-dense document, for illustration; VisionZip at "
                        f"InternVL3's time-matched DocVQA budget {VZ_BUDGET['doc']}, dominant share 0.85, official "
                        "contextual merge")
    rng = np.random.default_rng(0)
    for tag, grp in (("low", low), ("high", high)):
        doc = grp[int(rng.integers(len(grp)))]
        if tag == "high" and high_doc is not None:
            doc = high_doc
        img = to_pil(recs[doc]["image"])
        pv, ko = masks(processor, img, "grads:0.04")
        assert abs(float(ko.float().mean()) - pf[doc]) < 1e-6, (doc, float(ko.float().mean()), pf[doc])
        enc = build_prompt(processor, img, "x", 12, True)
        with torch.inference_mode():
            vis, cd = cls.embeds_and_scores(model, enc["pixel_values"], image_extra(enc))
        n_vis = vis.shape[0]
        kz = max(1, int(round(n_vis * VZ_BUDGET[d])))
        kept, (tgt, _) = fi.qa_visionzip(cd["mean"], vis, kz)
        kv = torch.zeros(n_vis, dtype=torch.bool)
        kv[kept] = True
        kt = torch.zeros(n_vis, dtype=torch.bool)
        kt[tgt] = True
        rgb, rows, cols, n_main = tiled(pv, processor, img.size)
        np.savez_compressed(f"{OUT}/adaptive_{d}_{tag}.npz", rgb=rgb,
                            keep_ours=grid_mask(ko, rows, cols, n_main),
                            keep_vz=grid_mask(kv, rows, cols, n_main),
                            vz_ctx=grid_mask(kt, rows, cols, n_main))
        c = {"set": d, "tag": tag, "doc": doc, "pool_ours": float(pf[doc]), "pool_vz": float(kv.float().mean()),
             "vz_budget": VZ_BUDGET[d], "orig_size": list(img.size), "aspect": round(ar[doc], 3),
             "tiles": [rows, cols], "group_range": [float(pf[grp].min()), float(pf[grp].max())]}
        meta["picked"].append(c)
        print(c)
    json.dump(meta, open(f"{OUT}/adaptive_examples.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "adaptive":
        adaptive(sys.argv[2] if len(sys.argv) > 2 else None)     # optional: the high-pool doc id
    else:
        scale()
