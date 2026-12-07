#!/usr/bin/env python3
"""
Published question-agnostic baselines (FasterVLM, DivPrune, VisPruner,
VisionZip) at keep 25 / 40 / 55% against our design, per set and model.
Accuracy vs dense (official metric): baselines from pub_<d><m>_acc (the same
kept set for every question, so first and later turns are the same); ours
from mt25_<d><m>_ours (first turn fixed:0.25, later turns fixed:0.25), paired
on (image, question). Latency (pub_<d><m>_lat, 40 images, medians): first
turn and later turn; ours = pv_bg in the same run. Then, per model, every
method at the keep ratio whose first-turn time is closest to ours, and
ours minus it on the same questions.

    python analyze_public.py
"""
import os

import numpy as np
import pandas as pd

from tradeoff_all import ci
from latfile import lat_path

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5")]
QA = ["fastervlm", "divprune", "vispruner", "visionzip"]
RS = [0.25, 0.4, 0.55]

rows = []
for m, mn in MODELS:
    for d, dn in DATA:
        fa, fl, fo = f"pub_{d}{m}_acc.csv", lat_path(f"pub_{d}{m}_lat.csv"), f"mt25_{d}{m}_ours.csv"
        if not (os.path.exists(fa) and os.path.exists(fo)):
            print(f"\n== {mn}, {dn}: not finished")
            continue
        A = pd.read_csv(fa).assign(doc=lambda x: x.doc.astype(str))
        dn_ = A[A.variant == "no_prune"].drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).anls
        O = pd.read_csv(fo).assign(doc=lambda x: x.doc.astype(str)).drop_duplicates(["doc", "question", "stage", "rule"])
        of = O[(O.stage == "first") & (O.rule == "fixed:0.25")].set_index(["doc", "question"])
        ol = O[(O.stage == "later") & (O.rule == "fixed:0.25")].set_index(["doc", "question"])
        L = pd.read_csv(fl) if os.path.exists(fl) else None

        def lat(v, st):
            if L is None:
                return np.nan
            y = L[(L.variant == v) & (L.stage == st)]
            return y.ms.median() if len(y) else np.nan
        pvb = [v for v in L.variant.unique() if v.startswith("pv_bg")][0] if L is not None else None
        ours_first_ms, ours_later_ms = lat(pvb, "first"), lat(pvb, "later")
        print(f"\n##### {mn}, {dn}")
        print(f"   {'method':16s} {'keep':>5s} {'acc vs dense':>13s} {'first ms':>9s} {'later ms':>9s}")
        j = of.index.intersection(dn_.index)
        a_of = (of.anls.loc[j] - of.dense.loc[j]).mean() * 100
        a_ol = (ol.anls - ol.dense).mean() * 100
        print(f"   {'ours':16s} {'':>5s} {a_of:+7.2f}/{a_ol:+5.2f} {ours_first_ms:9.1f} {ours_later_ms:9.1f}"
              f"   (first / later turns)")
        for q in QA:
            for r in RS:
                y = A[(A.variant == f"qa_{q}") & np.isclose(A.keep_ratio, r)].drop_duplicates(["doc", "question"])
                if not len(y):
                    continue
                y = y.set_index(["doc", "question"]).anls
                jj = y.index.intersection(dn_.index)
                acc = (y.loc[jj] - dn_.loc[jj]).mean() * 100
                fms = lat(f"qa_{q}", "first") if L is None else \
                    L[(L.variant == f"qa_{q}") & np.isclose(L.ratio, r) & (L.stage == "first")].ms.median()
                lms = np.nan if L is None else \
                    L[(L.variant == f"qa_{q}") & np.isclose(L.ratio, r) & (L.stage == "later")].ms.median()
                jo = of.index.intersection(y.index)
                rows.append({"model": mn, "set": dn, "method": q, "keep": r, "acc": acc, "first_ms": fms,
                             "later_ms": lms, "ours_first_ms": ours_first_ms, "ours_acc": a_of,
                             "diff": ci(of.anls.loc[jo] - y.loc[jo]), "diff_mean": (of.anls.loc[jo] - y.loc[jo]).mean() * 100})
                print(f"   {q:16s} {r:5.2f} {acc:+13.2f} {fms:9.1f} {lms:9.1f}   ours - it (first turn) "
                      f"{rows[-1]['diff']}")
if rows:
    s = pd.DataFrame(rows)
    s["gap"] = (s.first_ms - s.ours_first_ms).abs()
    near = s.loc[s.groupby(["model", "set", "method"]).gap.idxmin()]
    print("\n================ each method at the keep ratio closest to our first-turn time ================")
    print(near[["model", "set", "method", "keep", "first_ms", "ours_first_ms", "acc", "ours_acc", "diff"]]
          .to_string(index=False))
    print("\nmeans over sets (at the closest keep ratio): accuracy vs dense and ours - method")
    print(near.groupby(["model", "method"])[["first_ms", "ours_first_ms", "acc", "ours_acc", "diff_mean"]]
          .mean().round(2).to_string())
