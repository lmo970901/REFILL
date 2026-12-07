#!/usr/bin/env python3
"""
VisionZip against ours at matched first-turn time, all 12 model x set
combinations in one table. Every VisionZip budget measured in a latency run
(pub_* 25-55%, pub2_* 70-85%, vzm_*/vzm2_* time-matched r*; re-measured
*_g01 files supersede the originals) is compared with ours timed in the SAME
run on the same images: d = median over images of (VisionZip - ours) ms.
A combination is matched when some budget with accuracy has |d| <= 5 ms
(the closest such budget is used). Otherwise the budget with the smallest |d|
is reported with its d, flagged, and with r* interpolated in d between two
measured budgets whose d brackets 0 (None when every budget is faster or
slower than ours - no extrapolation).
Accuracy: first turn vs dense on the same questions; ours from mt25_*_ours
(fixed:0.25), VisionZip from the acc file that holds that budget;
ours - VisionZip with an image-bootstrap 95% CI.

    python analyze_vz_all.py            # the table
    python analyze_vz_all.py --detail   # plus every measured budget
"""
import os
import sys

import numpy as np
import pandas as pd

from latfile import lat_path
from tradeoff_all import ci

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5")]
PREFIX = ("pub", "pub2", "vzm", "vzm2")
TOL = 5.0


def lat_points(d, m):
    pts = []
    for p in PREFIX:
        f = lat_path(f"{p}_{d}{m}_lat.csv")
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f)
        pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")]
        if not pvb:
            continue
        o = x[(x.variant == pvb[0]) & (x.stage == "first")].set_index("doc").ms
        y = x[(x.variant == "qa_visionzip") & (x.stage == "first")]
        for r, g in y.groupby("ratio"):
            v = g.set_index("doc").ms
            dd = (v - o.reindex(v.index)).dropna()
            pts.append({"r": round(float(r), 2), "d": dd.median(), "vz_ms": v.median(), "ours_ms": o.median(),
                        "lat_file": f})
    return pts


def acc_at(d, m, r):
    for p in PREFIX:
        f = f"{p}_{d}{m}_acc.csv"
        if not os.path.exists(f):
            continue
        A = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
        z = A[(A.variant == "qa_visionzip") & np.isclose(A.keep_ratio, r)]
        if len(z):
            dn = A[A.variant == "no_prune"].drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).anls
            return z.drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).anls, dn, f
    return None


rows, detail = [], []
for m, mn in MODELS:
    for d, dn in DATA:
        fo = f"mt25_{d}{m}_ours.csv"
        pts = lat_points(d, m)
        if not pts or not os.path.exists(fo):
            rows.append({"model": mn, "set": dn, "status": "no data"})
            continue
        O = pd.read_csv(fo).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(["doc", "question", "stage", "rule"])
        of = O[(O.stage == "first") & (O.rule == "fixed:0.25")].set_index(["doc", "question"])
        for p in pts:
            a = acc_at(d, m, p["r"])
            p["has_acc"] = a is not None
            if a is not None:
                z, dense, fa = a
                j = of.index.intersection(z.index).intersection(dense.index)
                p.update({"vz_acc": (z.loc[j] - dense.loc[j]).mean() * 100,
                          "ours_acc": (of.anls.loc[j] - of.dense.loc[j]).mean() * 100,
                          "diff": ci(of.anls.loc[j] - z.loc[j]), "n_q": len(j), "acc_file": fa})
            detail.append({"model": mn, "set": dn, **p})
        # r* where d crosses 0 between two measured budgets (one point per budget: the latest prefix wins)
        byr = {p["r"]: p["d"] for p in pts}
        rs = sorted(byr)
        br = [(a, b) for a, b in zip(rs, rs[1:]) if byr[a] <= 0 <= byr[b] or byr[a] >= 0 >= byr[b]]
        rstar = None
        if br:
            a, b = br[0]
            rstar = round(a + (0 - byr[a]) / (byr[b] - byr[a]) * (b - a), 2) if byr[b] != byr[a] else a
        cand = [p for p in pts if p["has_acc"]]
        inside = [p for p in cand if abs(p["d"]) <= TOL]
        if inside:
            best, status = min(inside, key=lambda p: abs(p["d"])), "matched"
        elif cand:
            best = min(cand, key=lambda p: abs(p["d"]))
            status = ("not matched: r* measurable" if rstar is not None else
                      ("not matched: VisionZip faster at every budget" if max(byr.values()) < 0 else
                       "not matched: VisionZip slower at every budget"))
        else:
            rows.append({"model": mn, "set": dn, "status": "no accuracy yet"})
            continue
        rows.append({"model": mn, "set": dn, "status": status, "keep": best["r"], "d_ms": round(best["d"], 1),
                     "vz_ms": round(best["vz_ms"], 1), "ours_ms": round(best["ours_ms"], 1),
                     "vz_acc": round(best["vz_acc"], 2), "ours_acc": round(best["ours_acc"], 2),
                     "ours-vz [95% CI]": best["diff"], "n_q": best["n_q"],
                     "r*": "" if status == "matched" or rstar is None else rstar,
                     "lat": best["lat_file"], "acc": best["acc_file"]})

pd.set_option("display.width", 300, "display.max_colwidth", 40)
print("VisionZip vs ours at matched first-turn time (|median paired diff| <= 5 ms; d = VisionZip - ours)")
print(pd.DataFrame(rows).to_string(index=False))
if "--detail" in sys.argv:
    D = pd.DataFrame(detail)
    cols = [c for c in ("model", "set", "r", "d", "vz_ms", "ours_ms", "vz_acc", "ours_acc", "diff", "n_q", "lat_file")
            if c in D]
    print("\nevery measured budget")
    print(D[cols].sort_values(["model", "set", "r"]).round(2).to_string(index=False))
