#!/usr/bin/env python3
"""
Table 13 (tab:sens), tau rows re-measured at the final settings (2026-11-03): later turns at 25%, InternVL3 /
InternVL3.5, six held-out sets.
  accuracy  sens25_<d><m>_t03 / _t05 (vark, grads:0.03 / 0.05), tau 0.04 = mt25_<d><m>_ours
  latency   sens25lat_<d><m>_t03 / _t04 / _t05 (onepass_timing, 40 images, the three back to back on GPU 0 alone)
Per set: accuracy vs Dense (the vark file's own dense column, same questions) on the main-results split
(mt_<d><m>_base Dense rows: turn 0 = first, turns > 0 = later, as tables 9-10), and for reference on every
question as a first and as a later turn; pool = mean per-image pool_frac (all images of the file); first-turn
time = median of pv_bg_L* first turns. Model value: mean over the six sets (ms: mean of the per-set medians).
Writes sens25_result.txt.

    python analyze_sens25.py
"""
import os

import numpy as np
import pandas as pd

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5")]
K = ["doc", "question"]
OUT = []


def p(s=""):
    print(s)
    OUT.append(s)


def done(name):
    return os.path.exists("sens25_tasks_status.log") and \
        f"done  {name} (exit 0)" in open("sens25_tasks_status.log").read()


def acc_file(d, m, t):
    return f"mt25_{d}{m}_ours.csv" if t == "04" else f"sens25_{d}{m}_t{t}.csv"


def main_split(d, m):
    b = pd.read_csv(f"mt_{d}{m}_base.csv").assign(doc=lambda y: y.doc.astype(str))
    b = b[b.variant == "no_prune"].drop_duplicates(K).copy()
    t = b.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, b[K].values))
    return {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}


def one(d, m, t):
    f = acc_file(d, m, t)
    if t != "04" and not done(f[:-4]):
        return None
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(["doc", "question", "stage", "rule"])
    r = {"pool": x.groupby("doc").pool_frac.first().mean() * 100}
    qs = main_split(d, m)
    for st in ("first", "later"):
        y = x[(x.stage == st) & (x.rule == "fixed:0.25")].set_index(K)
        dd = (y.anls - y.dense) * 100
        r[f"all {st}"] = dd.mean()
        r[f"main {st}"] = dd[dd.index.isin(qs[st])].mean()
    ln = f"sens25lat_{d}{m}_t{t}"
    if done(ln):
        z = pd.read_csv(ln + ".csv")
        pv = [v for v in z.variant.unique() if v.startswith("pv_bg_L")][0]
        r["ms"] = z[(z.variant == pv) & (z.stage == "first")].ms.median()
        r["dense_ms"] = z[(z.variant == "dense") & (z.stage == "first")].ms.median()
    return r


def main():
    p("Table 13, tau rows at the final settings (later 25%); accuracy vs Dense (points), six-set means")
    rows = []
    for m, mn in MODELS:
        for t in ("03", "04", "05"):
            R = {dn: one(d, m, t) for d, dn in DATA}
            ok = [v for v in R.values() if v is not None]
            if len(ok) < 6:
                p(f"  {mn:11s} tau 0.{t}: {len(ok)} / 6 sets done")
                continue
            g = pd.DataFrame(R).T
            e = {"model": mn, "tau": f"0.{t}", **{c: g[c].mean() for c in g}, "lat_sets": int(g.get("ms", pd.Series()).notna().sum())}
            rows.append(e)
            ms = f"{e['ms']:.1f} ms (Dense {e['dense_ms']:.1f}, {e['dense_ms'] / e['ms']:.2f}x)" if e["lat_sets"] == 6 else \
                f"latency {e['lat_sets']}/6"
            p(f"  {mn:11s} tau 0.{t} pool {e['pool']:.1f}% | main split {e['main first']:+.2f} / {e['main later']:+.2f} | "
              f"all questions {e['all first']:+.2f} / {e['all later']:+.2f} | first turn {ms}")
            p("      per set (main first / later): " + ", ".join(
                f"{dn} {R[dn]['main first']:+.2f}/{R[dn]['main later']:+.2f}" for _, dn in DATA))
    if rows:
        pd.DataFrame(rows).to_csv("sens25_rows.csv", index=False)
    open("sens25_result.txt", "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
