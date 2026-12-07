#!/usr/bin/env python3
"""
Night results: fixed CLS pools (40-80%) vs content-adaptive pools (blank
removed, then the top f of the content by CLS; f = 100/90/80/70%) on the same
first-turn latency axis, per model and data set, pool only and full design.

Latency per image is read off the measured curves at that image's pool size:
pool only -> the K=0 first turn (whole pool prefilled; dense = 100%),
full design -> our first turn (L selection, k 25%).
For each adaptive point: accuracy minus the CLS curve interpolated at the
same latency (point estimate), and paired differences with the two CLS pools
around it. A figure per set and mode: night_<tag>.png.

    python tradeoff_all.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

SETS = [("n3c", "InternVL3, DocVQA confirmation", "v3", "doc"), ("n3l", "InternVL3, DocVQA lockbox", "v3", "doc"),
        ("n35c", "InternVL3.5, DocVQA confirmation", "v35", "doc"), ("n35l", "InternVL3.5, DocVQA lockbox", "v35", "doc"),
        ("n3i", "InternVL3, InfoVQA reserve", "v3", "info"), ("n35i", "InternVL3.5, InfoVQA reserve", "v35", "info")]
CLS = ["cls40", "cls50", "cls60", "cls70", "cls80"]
ADA = ["bc70", "bc80", "bc90", "bc100"]


def curve(model, dom, full):
    pts, dense = [], []
    for f in glob.glob(f"tcurve_{model}_{dom}_*.csv"):
        m = re.search(r"_(\d+)\.csv$", f)
        if not m:
            continue
        t = pd.read_csv(f)
        t = t[t.stage == "first"]
        if full:
            x = t[t.variant.str.startswith("early_bg") & np.isclose(t.ratio, 0.25)]
        else:
            x = t[t.variant == "ours_k0"]
            x = x[np.isclose(x.ratio, 0.25)] if np.isclose(x.ratio, 0.25).any() else x[np.isclose(x.ratio, 0.4)]
        if len(x):
            pts.append((int(m.group(1)) / 100, float(x.ms.median())))
        d = t[t.variant == "dense"].ms
        if len(d):
            dense.append(float(d.median()))
    if dense and not full:
        pts.append((1.0, float(np.median(dense))))
    pts = sorted(set(pts))
    return np.array([p for p, _ in pts]), np.array([m for _, m in pts])


def load(f, rules):
    x = pd.read_csv(f).drop_duplicates(["doc", "qidx", "stage", "rule"])
    x = x[((x.stage == "first") & (x.rule == rules[0])) | ((x.stage == "later") & (x.rule == rules[1]))]
    return {s: g.assign(doc=g.doc.astype(str)).set_index(["doc", "qidx"]) for s, g in x.groupby("stage")}


CI_DIGITS = 1    # decimals of the CI bounds in ci() strings (make_paper_assets.py sets 2)


def ci(d):
    rng = np.random.default_rng(0)
    g = d.groupby(level=0)
    s, c = g.sum().values, g.size().values
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(2000))]
    lo, hi = np.percentile(b, [2.5, 97.5])
    n = CI_DIGITS
    return f"{d.mean() * 100:+6.2f} [{lo * 100:+5.{n}f},{hi * 100:+5.{n}f}]"


def main():
    summary = []
    for full in (False, True):
        mode, suf = ("full design", "m") if full else ("pool only", "")
        rules = ("fixed:0.25", "fixed:0.40") if full else ("fixed:1.0", "fixed:1.0")
        for tag, title, model, dom in SETS:
            t = tag + suf
            runs = {p: load(f"{t}_{p}.csv", rules) for p in CLS + ADA if os.path.exists(f"{t}_{p}.csv")}
            if len([p for p in runs if p in CLS]) < 2 or not any(p in runs for p in ADA):
                if full and tag in ("n3i", "n35i"):
                    continue
                print(f"\n== {title} [{mode}]: not finished ({len(runs)} runs)")
                continue
            ps, ms = curve(model, dom, full)
            common = {}
            for st in ("first", "later"):
                idx = None
                for r in runs.values():
                    idx = r[st].index if idx is None else idx.intersection(r[st].index)
                common[st] = idx
            rows = {}
            for p, r in runs.items():
                f = r["first"].loc[common["first"]]
                pf = f.groupby(level=0).pool_frac.first()
                lat = float(np.interp(pf.clip(ps.min(), ps.max()), ps, ms).mean())
                rows[p] = (lat, float(pf.mean()), float(pf.quantile(.1)), float(pf.quantile(.9)),
                           f.anls - f.dense, r["later"].loc[common["later"]].anls - r["later"].loc[common["later"]].dense)
            print(f"\n##### {title} [{mode}]  ({len(common['first'])} first-turn q, latency curve "
                  + ", ".join(f"{p:.0%} {m:.0f}" for p, m in zip(ps, ms)) + " ms)")
            print(f"   {'pool':7s} {'mean':>6s} {'p10-p90':>9s} {'first ms':>9s}   {'first vs dense':>22s}   {'later vs dense':>22s}")
            for p, v in sorted(rows.items(), key=lambda kv: kv[1][0]):
                print(f"   {p:7s} {v[1]:6.1%} {v[2]:4.0%}-{v[3]:3.0%} {v[0]:9.1f}   {ci(v[4]):>22s}   {ci(v[5]):>22s}")
            cl = sorted((rows[p][0], p) for p in CLS if p in rows)
            for a in [p for p in ADA if p in rows]:
                lat = rows[a][0]
                for k, st in ((4, "first"), (5, "later")):
                    xs = [rows[p][0] for _, p in cl]
                    ys = [rows[p][k].mean() * 100 for _, p in cl]
                    if xs[0] <= lat <= xs[-1]:
                        gap = rows[a][k].mean() * 100 - float(np.interp(lat, xs, ys))
                        summary.append((title, mode, a, st, lat, gap))
                below = [p for l_, p in cl if l_ <= lat][-1:]
                above = [p for l_, p in cl if l_ > lat][:1]
                for b in below + above:
                    d1 = runs[a]["first"].anls.loc[common["first"]] - runs[b]["first"].anls.loc[common["first"]]
                    d2 = runs[a]["later"].anls.loc[common["later"]] - runs[b]["later"].anls.loc[common["later"]]
                    print(f"   {a} - {b}: {lat - rows[b][0]:+6.1f} ms   first {ci(d1)}   later {ci(d2)}")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
                for j, (k, st) in enumerate(((4, "first"), (5, "later"))):
                    c = sorted((rows[p][0], rows[p][k].mean() * 100, p) for p in CLS if p in rows)
                    a_ = sorted((rows[p][0], rows[p][k].mean() * 100, p) for p in ADA if p in rows)
                    ax[j].plot([x[0] for x in c], [x[1] for x in c], "o-", color="#2f5d8a", label="fixed CLS")
                    ax[j].plot([x[0] for x in a_], [x[1] for x in a_], "s-", color="#c0504d", label="blank removed + CLS")
                    for x in c + a_:
                        ax[j].annotate(x[2], (x[0], x[1]), fontsize=6, xytext=(2, 3), textcoords="offset points")
                    ax[j].axhline(0, color="#999", lw=.6)
                    ax[j].set_xlabel("first-turn time (ms)")
                    ax[j].set_ylabel(f"{st} turn vs dense (pt)")
                ax[0].legend(frameon=False, fontsize=7)
                fig.suptitle(f"{title} [{mode}]", fontsize=9)
                fig.tight_layout()
                fig.savefig(f"night_{t}.png", dpi=120)
                plt.close(fig)
            except ImportError:
                pass
    if summary:
        print("\n" + "=" * 90)
        print("adaptive point minus the fixed-CLS curve at the same first-turn time (pt; + = above the curve)")
        print("=" * 90)
        s = pd.DataFrame(summary, columns=["set", "mode", "pool", "turn", "ms", "gap"])
        print(s.pivot_table(index=["set", "mode", "turn"], columns="pool", values="gap").round(2).to_string())


if __name__ == "__main__":
    main()
