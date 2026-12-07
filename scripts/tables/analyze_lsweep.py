#!/usr/bin/env python3
"""
L sweep on the current front (InternVL grads:0.04 / Qwen grads:0.03, both
before the ViT), first turn k = 25%.
Latency (lsw_<d><m>_lat.csv, holdout 40 images, GPU alone): per L, medians
of the first turn, the completion and the later turns, Dense first turn, and
Dense / first turn; then the mean over sets per model.
Accuracy (lsw_<d><m>_L<L>.csv, selection sets *_sel, first turn only): per L,
first turn vs dense, and L - current L on the same questions (image-bootstrap
95% CI); then the mean over sets.

Selection rule (user, 2026-10-20; L is chosen on the selection sets only,
never on the holdout): among the L whose first-turn accuracy difference
L - current L, pooled over the four selection sets (image-bootstrap 95% CI),
has a lower bound >= -1 point, take the SMALLEST L (fastest first response);
report its completion time and whole-dialogue GPU time next to the current
L, and step one L up if the completion gets too long (user decides).

    python analyze_lsweep.py            # latency and whatever accuracy exists
    python analyze_lsweep.py --lat      # latency only
"""
import os
import sys

import numpy as np
import pandas as pd

from tradeoff_all import ci

MODELS = [("3", "InternVL3", 20), ("35", "InternVL3.5", 26), ("q", "Qwen2.5-VL", 20)]
LAT_SETS = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
            ("gqa", "GQA"), ("pope", "POPE")]
ACC_SETS = LAT_SETS[:4]
pd.set_option("display.width", 250)


def latency():
    for m, mn, Lc in MODELS:
        rows = []
        for d, dn in LAT_SETS:
            f = f"lsw_{d}{m}_lat.csv"
            if not os.path.exists(f):
                continue
            x = pd.read_csv(f)
            dense = x[(x.variant == "dense") & (x.stage == "first")].ms.median()
            for v in sorted({v for v in x.variant.unique() if v.startswith("pv_bg_L")},
                            key=lambda s: int(s.split("_L")[1])):
                y = x[x.variant == v]
                first = y[y.stage == "first"].ms.median()
                rows.append({"set": dn, "L": int(v.split("_L")[1]), "dense": dense, "first": first,
                             "x dense": dense / first, "compl": y[y.stage == "bg"].ms.median(),
                             "later": y[y.stage == "later"].ms.median()})
        if not rows:
            continue
        t = pd.DataFrame(rows)
        print(f"\n===== {mn} latency (current L = {Lc}): first-turn ms per L and set =====")
        print(t.pivot(index="L", columns="set", values="first").round(1).to_string())
        m_ = t.groupby("L")[["dense", "first", "compl", "later"]].mean()
        m_["x dense (mean ms)"] = m_.dense / m_.first
        m_["first vs L=%d" % Lc] = m_.first - m_.first.loc[Lc] if Lc in m_.index else float("nan")
        print(f"\n{mn}: mean over {t.set.nunique()} sets (ms)")
        print(m_.round(2).to_string())


def load(f):
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
    x = x[(x.stage == "first") & (x.rule == "fixed:0.25")].drop_duplicates(["doc", "question"])
    return x.set_index(["doc", "question"])


def lat_means(m):
    out = []
    for d, _ in LAT_SETS:
        f = f"lsw_{d}{m}_lat.csv"
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f)
        for v in {v for v in x.variant.unique() if v.startswith("pv_bg_L")}:
            y = x[x.variant == v]
            per_img = y.groupby("doc").ms.sum()                          # first + completion + later turns
            out.append({"L": int(v.split("_L")[1]), "first": y[y.stage == "first"].ms.median(),
                        "compl": y[y.stage == "bg"].ms.median(), "dialog": per_img.mean()})
    return pd.DataFrame(out).groupby("L").mean() if out else None


def lower_bound(d):
    """image-bootstrap 95% CI of the mean of d (a Series indexed by (set, doc, question))"""
    rng = np.random.default_rng(0)
    g = d.groupby(level=[0, 1])
    s_, c_ = g.sum().values, g.size().values
    b = [s_[i].sum() / c_[i].sum() for i in (rng.integers(0, len(s_), len(s_)) for _ in range(2000))]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return d.mean() * 100, lo * 100, hi * 100


def accuracy():
    for m, mn, Lc in MODELS:
        rows = []
        for d, dn in ACC_SETS:
            files = {int(f.split("_L")[1][:-4]): f for f in os.listdir(".")
                     if f.startswith(f"lsw_{d}{m}_L") and f.endswith(".csv")}
            if Lc not in files:
                continue
            ref = load(files[Lc])
            for L, f in sorted(files.items()):
                y = load(f)
                j = y.index.intersection(ref.index)
                rows.append({"set": dn, "L": L, "q": len(j), "vs dense": (y.anls - y.dense).loc[j].mean() * 100,
                             f"L - L{Lc}": ci(y.anls.loc[j] - ref.anls.loc[j]),
                             "_d": (y.anls.loc[j] - ref.anls.loc[j]).mean() * 100})
        if not rows:
            continue
        t = pd.DataFrame(rows)
        print(f"\n===== {mn} first-turn accuracy on the selection sets (current L = {Lc}) =====")
        print(t.drop(columns="_d").round(2).to_string(index=False))
        g = t.groupby("L")[["vs dense", "_d"]].mean().rename(columns={"_d": f"L - L{Lc} (mean of sets)"})
        g["sets"] = t.groupby("L").set.nunique()
        print(f"\n{mn}: mean over sets")
        print(g.round(2).to_string())
        # selection rule: pooled over the four selection sets
        pooled = {}
        for d, dn in ACC_SETS:
            files = {int(f.split("_L")[1][:-4]): f for f in os.listdir(".")
                     if f.startswith(f"lsw_{d}{m}_L") and f.endswith(".csv")}
            if Lc not in files:
                continue
            ref = load(files[Lc])
            for L, f in files.items():
                y = load(f)
                j = y.index.intersection(ref.index)
                dd = (y.anls.loc[j] - ref.anls.loc[j])
                dd.index = pd.MultiIndex.from_tuples([(dn,) + k for k in dd.index])
                pooled.setdefault(L, []).append(dd)
        lm = lat_means(m)
        sel = []
        for L in sorted(pooled):
            d_all = pd.concat(pooled[L])
            mu, lo, hi = lower_bound(d_all)
            r = {"L": L, "sets": len(pooled[L]), "questions": len(d_all), "L - current": f"{mu:+.2f} [{lo:+.1f}, {hi:+.1f}]",
                 "ok (lo >= -1)": lo >= -1.0}
            if lm is not None and L in lm.index:
                r.update({"first ms": round(lm.first[L], 1), "compl ms": round(lm.compl[L], 1),
                          "dialog ms": round(lm.dialog[L], 1)})
            sel.append(r)
        S = pd.DataFrame(sel)
        print(f"\n{mn}: selection rule (pooled over selection sets; latency = holdout 40-image means)")
        print(S.to_string(index=False))
        full = S[S.sets == len(ACC_SETS)]
        ok = full[full["ok (lo >= -1)"]]
        print(f"  -> smallest L with lower bound >= -1 on all {len(ACC_SETS)} sets: "
              f"{int(ok.L.min()) if len(ok) else 'none'} (current {Lc})"
              + ("" if len(full) == len(S) else "  [some L not finished on every set]"))


latency()
if "--lat" not in sys.argv:
    accuracy()
