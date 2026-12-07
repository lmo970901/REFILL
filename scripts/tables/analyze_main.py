#!/usr/bin/env python3
"""
Main comparison table. Accuracy (official metric per set) vs dense on the
same questions, first turn (each image's first question) and later turns:
K=0 50/70%, SparseVILA 50/70% (fastv_inllm), the CLS 70% design and ours
(vark); ours minus each method with an image-bootstrap 95% interval.
Measured latency (lat7_*, 40 images, medians): first turn and later turn.
Summary over sets per model.

    python analyze_main.py            # InternVL3, InternVL3.5, Qwen2.5-VL
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from latfile import lat_path

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE"), ("ocr", "OCRBench")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5"), ("q", "Qwen2.5-VL")]
# --k-later 0.25: later turns read 25% (files mt25_*, lat9_*); default 0.40
KL = float(sys.argv[sys.argv.index("--k-later") + 1]) if "--k-later" in sys.argv else 0.40
PRE, LATP = ("mt25", "lat9") if abs(KL - 0.25) < 1e-6 else ("mt", "lat7")
LRULE = f"fixed:{KL:.2f}"
# --qwen-ours ours03: which "ours" file to use for Qwen2.5-VL (e.g. threshold 0.03);
# --qwen-ours qpv: the ViT-before Qwen pool, qpv_<d>q_ours.csv (final design from 10-20)
QOURS = sys.argv[sys.argv.index("--qwen-ours") + 1] if "--qwen-ours" in sys.argv else "ours"


def boot(d):
    g = d.groupby(level=0)
    s, c = g.sum().values, g.size().values
    rng = np.random.default_rng(0)
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(2000))]
    return np.percentile(b, [2.5, 97.5])


def vark_file(d, m, kind):
    if kind == "ours" and m == "q":
        kind = QOURS
        if kind == "qpv":                     # Qwen ViT-before pool (TASK_qwen_previt.md, 10-19)
            f = f"qpv_{d}q_ours.csv"
            return f if os.path.exists(f) else None
    f = f"{PRE}_{d}{m}_{kind}.csv"
    if os.path.exists(f):
        return f
    if PRE != "mt":
        return None
    old = {"ours": "gs04", "cls70": "cls70"}[kind]
    f = f"v4{d}{m}_{old}.csv"
    return f if d in ("doc", "info") and os.path.exists(f) else None


def vark_load(f):
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
    x = x.drop_duplicates(["doc", "question", "stage", "rule"])
    out = {}
    for st, rule in (("first", "fixed:0.25"), ("later", LRULE)):
        y = x[(x.stage == st) & (x.rule == rule)].set_index(["doc", "question"])
        out[st] = (y.anls, y.dense)
    return out


def base_load(f):
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
    dn = x[x.variant == "no_prune"].drop_duplicates(["doc", "question"]).copy()
    dn["turn"] = dn.groupby("doc").cumcount()
    x = x.join(dn.set_index(["doc", "question"]).turn, on=["doc", "question"])
    return x


def base_get(x, pick, k, first):
    vs = [v for v in x.variant.unique() if pick(v)]
    if not vs:
        return None
    y = x[x.variant == vs[0]]
    if vs[0] != "no_prune":
        y = y[np.isclose(y.keep_ratio, k)]
    y = y.drop_duplicates(["doc", "question"])
    y = y[(y.turn == 0) if first else (y.turn > 0)]
    return y.set_index(["doc", "question"]).anls


def caf_vark(d, m, lab):
    """Compute-all-first rows from the vark path (2026-10-29, cafvs_<d><m>_p50/_p70: the [CLS]/received-attention
    pool of that size, first turn fixed:1.0 = the whole pool, later fixed:0.25 on the completed cache = the same
    schedule as ours); {stage: (anls, dense)} or None (then the fastv_inllm pool rows of mt_<d><m>_base)"""
    if PRE != "mt25" or lab not in ("K=0 50%", "K=0 70%"):
        return None
    f = f"cafvs_{d}{m}_p{lab[4:6]}.csv"
    if not os.path.exists(f):
        return None
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(["doc", "question", "stage", "rule"])
    out = {}
    for st, rule in (("first", "fixed:1.0"), ("later", LRULE)):
        y = x[(x.stage == st) & (x.rule == rule)].set_index(["doc", "question"])
        out[st] = (y.anls, y.dense)
    return out


PICK = {"K=0 50%": lambda v: re.match(r"^pool50\D.*_0$", v) is not None,
        "K=0 70%": lambda v: re.match(r"^pool70\D.*_0$", v) is not None,
        "SparseVILA 50%": lambda v: v.startswith("svila50"),
        "SparseVILA 70%": lambda v: v.startswith("svila70")}


def lat(d, m):
    out = {}
    for p in (70, 50):
        f = lat_path(f"{LATP}_{d}{m}_p{p}.csv")
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f)
        for v in x.variant.unique():
            lab = {"dense": "dense", "ours_k0": f"K=0 {p}%", "svila": f"SparseVILA {p}%"}.get(v)
            if v.startswith("early_bg"):
                lab = f"CLS {p}% design"
            if v.startswith("pv_bg"):
                lab = "ours"
            if lab is None or (lab == "dense" and p == 50):
                continue
            y = x[x.variant == v]
            out[lab] = (y[y.stage == "first"].ms.median(), y[y.stage == "later"].ms.median())
    return out


summary = []
for m, mn in MODELS:
    for d, dn in DATA:
        fo, fc, fb = vark_file(d, m, "ours"), vark_file(d, m, "cls70"), f"mt_{d}{m}_base.csv"
        if fo is None or not os.path.exists(fb):
            print(f"\n== {mn}, {dn}: not finished (ours {fo is not None}, baselines {os.path.exists(fb)})")
            continue
        O, B = vark_load(fo), base_load(fb)
        C = vark_load(fc) if fc else None
        L = lat(d, m)
        print(f"\n##### {mn}, {dn}")
        print(f"   {'method':18s} {'first vs dense':>15s} {'later vs dense':>15s}   "
              f"{'ours - method (first)':>24s} {'ours - method (later)':>24s}   first / later ms")
        sets = {}
        for st in ("first", "later"):
            sets[st] = set(base_get(B, lambda v: v == "no_prune", 1.0, st == "first").index)
        ours = {st: O[st][0][O[st][0].index.isin(sets[st])] for st in ("first", "later")}
        oursd = {st: O[st][1][O[st][1].index.isin(sets[st])] for st in ("first", "later")}
        rows = [("dense", None)] + [(k, None) for k in PICK] + [("CLS 70% design", None), ("ours", None)]
        for lab, _ in rows:
            acc, diff = [], []
            for st in ("first", "later"):
                if lab == "dense":
                    a, dd = 0.0, None
                elif lab == "ours":
                    a, dd = (ours[st] - oursd[st]).mean() * 100, None
                elif lab == "CLS 70% design":
                    if C is None:
                        a, dd = np.nan, None
                    else:
                        cs, cd = C[st][0], C[st][1]
                        cs, cd = cs[cs.index.isin(sets[st])], cd[cd.index.isin(sets[st])]
                        a = (cs - cd).mean() * 100
                        j = ours[st].index.intersection(cs.index)
                        dd = (ours[st].loc[j] - cs.loc[j]) * 100
                elif caf_vark(d, m, lab) is not None:
                    cs, cd = caf_vark(d, m, lab)[st]
                    cs, cd = cs[cs.index.isin(sets[st])], cd[cd.index.isin(sets[st])]
                    a = (cs - cd).mean() * 100
                    j = ours[st].index.intersection(cs.index)
                    dd = (ours[st].loc[j] - cs.loc[j]) * 100
                else:
                    k = 0.25 if st == "first" else KL
                    s = base_get(B, PICK[lab], k, st == "first")
                    if s is None:
                        a, dd = np.nan, None
                    else:
                        dn_ = base_get(B, lambda v: v == "no_prune", 1.0, st == "first")
                        j0 = s.index.intersection(dn_.index)
                        a = (s.loc[j0] - dn_.loc[j0]).mean() * 100
                        j = ours[st].index.intersection(s.index)
                        dd = (ours[st].loc[j] - s.loc[j]) * 100
                acc.append(a)
                if dd is not None and len(dd):
                    lo, hi = boot(dd)
                    diff.append(f"{dd.mean():+6.2f} [{lo:+5.1f},{hi:+5.1f}]")
                else:
                    diff.append("")
            lt = L.get(lab, (np.nan, np.nan))
            print(f"   {lab:18s} {acc[0]:+15.2f} {acc[1]:+15.2f}   {diff[0]:>24s} {diff[1]:>24s}   "
                  f"{lt[0]:6.1f} / {lt[1]:5.1f}")
            summary.append({"model": mn, "set": dn, "method": lab, "first": acc[0], "later": acc[1],
                            "first_ms": lt[0], "later_ms": lt[1]})
if summary:
    s = pd.DataFrame(summary)
    for mn in s.model.unique():
        t = s[s.model == mn].groupby("method", sort=False)[["first", "later", "first_ms", "later_ms"]].mean()
        print(f"\n{mn}: mean over sets (accuracy vs dense, points; latency ms)")
        print(t.round(2).to_string())
