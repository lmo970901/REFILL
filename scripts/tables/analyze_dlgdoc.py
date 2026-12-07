#!/usr/bin/env python3
"""
Document dialogues (TASK_doc_dialogue.md 5): DocVQA / InfoVQA holdout sessions with the
model's own answers as history (dialog_eval.py --local-parquet --answer-hint), files
dlgdoc_<d><m>.csv, official ANLS per question.
  1. each method vs Dense: first turn (turn 0), later turns (>= 1), per turn index;
     image-bootstrap 95%
  2. paired, per image: Ours - Frozen, Ours - Compute-all-first, Ours - Ours+recompute,
     Ours - VisionZip; all later turns and per turn index
  3. Ours - Frozen with history (this run) next to the same questions without history
     (independent questions: core_<d><m>_124 later fixed:0.25 vs core_<d><m>_3 reuse)
  4. share of Ours' later-turn selection that the first question also chose (overlap_first;
     Frozen reads the first selection by definition, overlap 1)

    python analyze_dlgdoc.py
"""
import os

import numpy as np
import pandas as pd

from tradeoff_all import ci

DATA = (("doc", "DocVQA"), ("info", "InfoVQA"))
MODELS = (("3", "InternVL3"), ("35", "InternVL3.5"))
PAIRS = (("frozen", "Frozen"), ("caf", "Compute-all-first"), ("ours_rt", "Ours+recompute"), ("vz", "VisionZip"))
pd.set_option("display.width", 240)


def piv(x, mask=None):
    y = x if mask is None else x[mask]
    return y.pivot_table(index=["doc", "turn"], columns="method", values="anls", aggfunc="first")


def no_history(d, m, later_q):
    """Ours - Frozen on the same questions without history (core_*_124 later vs core_*_3 reuse)"""
    fa, fb = f"core_{d}{m}_124.csv", f"core_{d}{m}_3.csv"
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return "--", 0
    K = ["doc", "question"]
    A = pd.read_csv(fa).assign(doc=lambda y: y.doc.astype(str))
    B = pd.read_csv(fb).assign(doc=lambda y: y.doc.astype(str))
    a = A[(A.stage == "later") & (A.rule == "fixed:0.25")].drop_duplicates(K).set_index(K).anls
    b = B[(B.stage == "reuse") & (B.rule == "fixed:0.25")].drop_duplicates(K).set_index(K).anls
    j = a.index.intersection(b.index).intersection(later_q)
    return ci(a.loc[j] - b.loc[j]), len(j)


rows1, rows2, rows3, rows4 = [], [], [], []
for d, dn in DATA:
    for m, mn in MODELS:
        f = f"dlgdoc_{d}{m}.csv"
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
        P = piv(x)
        first, later = P.xs(0, level="turn"), P[P.index.get_level_values("turn") >= 1]
        for meth in [c for c in P.columns if c != "dense"]:
            r = {"model": mn, "set": dn, "method": meth, "first q": len(first),
                 "first vs dense": ci(first[meth] - first["dense"]), "later q": len(later),
                 "later vs dense": ci(later[meth] - later["dense"])}
            rows1.append(r)
        r2 = {"model": mn, "set": dn, "images": P.index.get_level_values(0).nunique(), "later q": len(later)}
        for o, on in PAIRS:
            if o in P:
                r2[f"Ours - {on}"] = ci(later["ours"] - later[o])
        rows2.append(r2)
        for t in sorted(set(P.index.get_level_values("turn")) - {0}):
            Pt = P.xs(t, level="turn")
            r3 = {"model": mn, "set": dn, "turn": t, "q": len(Pt)}
            for o, on in PAIRS:
                if o in Pt:
                    r3[f"Ours - {on}"] = ci(Pt["ours"] - Pt[o])
            rows3.append(r3)
        lq = pd.MultiIndex.from_frame(x[(x.method == "dense") & (x.turn >= 1)][["doc", "question"]])
        nh, nq = no_history(d, m, lq)
        rows4.append({"model": mn, "set": dn, "Ours - Frozen, history (this run)": r2.get("Ours - Frozen"),
                      "Ours - Frozen, no history (core_124 vs core_3)": nh, "no-history q": nq,
                      "Ours - CAF": r2.get("Ours - Compute-all-first"),
                      "Ours - Ours+recompute": r2.get("Ours - Ours+recompute"), "Ours - VZ": r2.get("Ours - VisionZip"),
                      "overlap Ours later/first sel %": x[(x.method == "ours") & (x.turn >= 1)].overlap_first.mean() * 100})

print("===== 6. report table: later turns, points x 100 of ANLS, image bootstrap 95% =====")
print(pd.DataFrame(rows4).round(1).to_string(index=False))
print("\n===== 1. each method vs Dense (first turn = turn 0, later = turns >= 1) =====")
print(pd.DataFrame(rows1).to_string(index=False))
print("\n===== 2. paired Ours - other, all later turns =====")
print(pd.DataFrame(rows2).to_string(index=False))
print("\n===== 2b. paired Ours - other per turn index =====")
print(pd.DataFrame(rows3).to_string(index=False))
ov = []
for d, dn in DATA:
    for m, mn in MODELS:
        f = f"dlgdoc_{d}{m}.csv"
        if os.path.exists(f):
            x = pd.read_csv(f)
            o = x[(x.method == "ours") & (x.turn >= 1)].groupby("turn").overlap_first.mean() * 100
            ov.append(pd.Series(o, name=f"{mn} {dn}"))
if ov:
    print("\n===== 4. share (%) of Ours' later-turn selection also chosen by the first question, per turn =====")
    print(pd.concat(ov, axis=1).round(1).to_string())
