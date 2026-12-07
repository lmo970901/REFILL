#!/usr/bin/env python3
"""
Execution-scheme comparison on the final front, per set and model.
Accuracy vs dense (official metric; first turn over all questions, later
turns over every question but the image's first, the same set for all four):
  (1) blank only  first fixed:1.0, later fixed:1.0     (core_*_124)
  (2) K=0         first fixed:1.0, later fixed:0.25    (core_*_124)
  (3) reuse       first = (4),     later 'reuse'       (core_*_3)
  (4) ours        first fixed:0.25, later fixed:0.25   (core_*_124)
Paired differences: (4)-(2) first turn, (4)-(3) later turns, (4)-(1) both.
Latency (core_*_lat, 40 images): medians of first turn, completion, later
turn; MEAN whole-dialogue GPU time per image (first + completion + later
turns; the median flipped sign in some sets), with the paired (4)-(2)
difference and ratio as image-bootstrap 95% CIs,
wait for an immediate next question (= completion for (4), 0 otherwise),
peak memory. (3): first turn = (4), no completion; its later turns are not
timed (KV kept: whole pool below L, the first turn's 25% from L).

    python analyze_core.py            # InternVL3 / 3.5
    python analyze_core.py --qwen     # Qwen2.5-VL (ViT-before pool)
"""
import os
import sys

import numpy as np
import pandas as pd

from tradeoff_all import ci
from latfile import lat_path

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5")]
if "--qwen" in sys.argv:
    # Qwen2.5-VL, pixel mask before the ViT (TASK_qwen_previt.md section 7):
    # accuracy core_<d>q_124 / _3, latency qpv_<d>q_lat_gpumask (GPU mask)
    MODELS = [("q", "Qwen2.5-VL")]


def lat_file(d, m):
    return f"qpv_{d}q_lat_gpumask.csv" if m == "q" else lat_path(f"core_{d}{m}_lat.csv")


def msci(a, b):
    """Paired per-image (a - b): mean ms diff and mean(a)/mean(b) - 1, each with an
    image-bootstrap 95% CI."""
    j = a.index.intersection(b.index)
    a, b = a.loc[j].values, b.loc[j].values
    rng = np.random.default_rng(0)
    ix = [rng.integers(0, len(j), len(j)) for _ in range(2000)]
    dm = np.percentile([(a[i] - b[i]).mean() for i in ix], [2.5, 97.5])
    rr = np.percentile([a[i].mean() / b[i].mean() - 1 for i in ix], [2.5, 97.5])
    import tradeoff_all
    n = tradeoff_all.CI_DIGITS
    return (f"{(a - b).mean():+.1f} [{dm[0]:+.{n}f},{dm[1]:+.{n}f}]",
            f"{a.mean() / b.mean() - 1:+.1%} [{rr[0]:+.{n}%},{rr[1]:+.{n}%}]")


def sel(x, stage, rule):
    y = x[(x.stage == stage) & (x.rule == rule)].assign(doc=lambda z: z.doc.astype(str))
    return y.drop_duplicates(["doc", "question"]).set_index(["doc", "question"])


summ = []
for m, mn in MODELS:
    for d, dn in DATA:
        fa, fb, fl = f"core_{d}{m}_124.csv", f"core_{d}{m}_3.csv", lat_file(d, m)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            print(f"\n== {mn}, {dn}: accuracy not finished")
            continue
        A, B = pd.read_csv(fa), pd.read_csv(fb)
        f1, f4 = sel(A, "first", "fixed:1.0"), sel(A, "first", "fixed:0.25")
        l1, l2 = sel(A, "later", "fixed:1.0"), sel(A, "later", "fixed:0.25")
        l3 = sel(B, "reuse", "fixed:0.25")
        later_q = l3.index.intersection(l2.index).intersection(l1.index)
        dense = f4.dense
        acc = {"(1) blank only": (f1.anls, l1.anls), "(2) K=0": (f1.anls, l2.anls),
               "(3) reuse w/o completion": (f4.anls, l3.anls), "(4) ours": (f4.anls, l2.anls)}
        print(f"\n##### {mn}, {dn}  (first {len(f4)} q, later {len(later_q)} q; KV kept by (3): "
              f"{B[B.stage == 'reuse'].kv_below_L.mean() / B.n_vis.mean():.0%} of the image below L, "
              f"{B[B.stage == 'reuse'].kv_from_L.mean() / B.n_vis.mean():.0%} from L)")
        L = {}
        if os.path.exists(fl):
            x = pd.read_csv(fl)
            pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")][0]

            def med(v, st):
                y = x[(x.variant == v) & (x.stage == st)]
                return y.ms.median() if len(y) else np.nan

            def peak(v):
                return x[x.variant == v].peak_mb.max() if "peak_mb" in x else np.nan

            def dialog(v_first, v_bg, v_later):
                f_ = x[(x.variant == v_first) & (x.stage == "first")].groupby("doc").ms.sum()
                b_ = x[(x.variant == v_bg) & (x.stage == "bg")].groupby("doc").ms.sum() if v_bg else 0
                l_ = x[(x.variant == v_later) & (x.stage == "later")].groupby("doc").ms.sum()
                return (f_ + b_ + l_).mean() if v_bg else (f_ + l_).mean()
            L = {"(1) blank only": (med("pv_pool", "first"), 0.0, med("pv_pool", "later"),
                                    dialog("pv_pool", None, "pv_pool"), peak("pv_pool")),
                 "(2) K=0": (med("pv_pool", "first"), 0.0, med("pv_k0", "later"),
                             dialog("pv_pool", None, "pv_k0"), np.nanmax([peak("pv_pool"), peak("pv_k0")])),
                 "(3) reuse w/o completion": (med(pvb, "first"), 0.0, np.nan, np.nan, peak(pvb)),
                 "(4) ours": (med(pvb, "first"), med(pvb, "bg"), med(pvb, "later"),
                              dialog(pvb, pvb, pvb), peak(pvb))}
        print(f"   {'config':26s} {'first':>7s} {'later':>7s}   {'first ms':>8s} {'compl.':>7s} {'wait':>6s} "
              f"{'later ms':>8s} {'dialog ms':>9s} {'peak GB':>7s}")
        for k, (fa_, la_) in acc.items():
            a1 = (fa_ - dense.reindex(fa_.index)).mean() * 100
            a2 = (la_.loc[later_q] - dense.reindex(later_q)).mean() * 100
            ft, bg, lt, dg, pk = L.get(k, (np.nan,) * 5)
            wait = bg if k == "(4) ours" else 0.0
            print(f"   {k:26s} {a1:+7.2f} {a2:+7.2f}   {ft:8.1f} {bg:7.1f} {wait:6.1f} {lt:8.1f} {dg:9.1f} "
                  f"{pk / 1024:7.2f}")
            summ.append({"model": mn, "set": dn, "config": k, "first": a1, "later": a2,
                         "first_ms": ft, "compl_ms": bg, "later_ms": lt, "dialog_ms": dg})
        j = f4.index.intersection(f1.index)
        print(f"   (4)-(2) first turn: {ci(f4.anls.loc[j] - f1.anls.loc[j])}")
        print(f"   (4)-(3) later turns: {ci(l2.anls.loc[later_q] - l3.anls.loc[later_q])}")
        print(f"   (4)-(1) first: {ci(f4.anls.loc[j] - f1.anls.loc[j])}   later: "
              f"{ci(l2.anls.loc[later_q] - l1.anls.loc[later_q])}")
if summ:
    s = pd.DataFrame(summ)
    print("\nmeans over sets (accuracy vs dense in points, latency ms; dialog_ms = per-set mean)")
    print(s.groupby(["model", "config"])[["first", "later", "first_ms", "compl_ms", "later_ms", "dialog_ms"]]
          .mean().round(2).to_string())


# ---------------------------------------------------------------- paper tables
def paper_tables():
    """Two compact tables per model x set:
      T1 (4)-(2): first-turn accuracy difference with 95% CI (all questions as first
         turns), number of images / questions, first-turn ms of (2) and (4) and the
         saving (medians), completion ms (median), whole-dialogue GPU ms of (2) and (4)
         (means) and the paired increase in ms and % with 95% CIs,
         mean turns per image in the latency run.
      T2 (4)-(3): later-turn accuracy difference with 95% CI, number of images /
         later questions, KV kept by (3) below / from L."""
    t1, t2 = [], []
    for m, mn in MODELS:
        for d, dn in DATA:
            fa, fb, fl = f"core_{d}{m}_124.csv", f"core_{d}{m}_3.csv", lat_file(d, m)
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            A, B = pd.read_csv(fa), pd.read_csv(fb)
            f1, f4 = sel(A, "first", "fixed:1.0"), sel(A, "first", "fixed:0.25")
            l2 = sel(A, "later", "fixed:0.25")
            l3 = sel(B, "reuse", "fixed:0.25")
            j1 = f4.index.intersection(f1.index)
            jl = l3.index.intersection(l2.index)
            d1 = (f4.anls.loc[j1] - f1.anls.loc[j1])
            d2 = (l2.anls.loc[jl] - l3.anls.loc[jl])
            r1 = {"model": mn, "set": dn, "images": j1.get_level_values(0).nunique(), "questions": len(j1),
                  "(4)-(2) first": ci(d1)}
            if os.path.exists(fl):
                x = pd.read_csv(fl)
                pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")][0]
                g = lambda v, st: x[(x.variant == v) & (x.stage == st)]
                f2 = g("pv_pool", "first").set_index("doc").ms
                f4_ = g(pvb, "first").set_index("doc").ms
                bg = g(pvb, "bg").set_index("doc").ms
                lt2 = g("pv_k0", "later").groupby("doc").ms.sum()
                lt4 = g(pvb, "later").groupby("doc").ms.sum()
                turns = g(pvb, "later").groupby("doc").size() + 1
                dia2 = (f2 + lt2.reindex(f2.index).fillna(0))
                dia4 = (f4_ + bg.reindex(f4_.index).fillna(0) + lt4.reindex(f4_.index).fillna(0))
                dms, dpct = msci(dia4, dia2)
                r1.update({"first ms (2)": f2.median(), "first ms (4)": f4_.median(),
                           "saving": f"{(1 - f4_.median() / f2.median()):.1%}",
                           "compl. ms": bg.median(), "dialog ms (2)": round(dia2.mean(), 1),
                           "dialog ms (4)": round(dia4.mean(), 1), "dialog + ms": dms, "dialog +": dpct,
                           "turns/image": round(turns.mean(), 1), "lat images": int(f4_.size)})
            t1.append(r1)
            rb = B[B.stage == "reuse"]
            t2.append({"model": mn, "set": dn, "images": jl.get_level_values(0).nunique(),
                       "later questions": len(jl), "(4)-(3) later": ci(d2),
                       "(3) KV below L": f"{rb.kv_below_L.mean() / rb.n_vis.mean():.0%}",
                       "(3) KV from L": f"{rb.kv_from_L.mean() / rb.n_vis.mean():.0%}"})
    pd.set_option("display.width", 250)
    print("\n================ T1: (4) ours - (2) K=0 on the same pool (first response) ================")
    print(pd.DataFrame(t1).to_string(index=False))
    print("\n================ T2: (4) ours - (3) reuse without completion (later turns) ================")
    print(pd.DataFrame(t2).to_string(index=False))
    return pd.DataFrame(t1), pd.DataFrame(t2)


T1, T2 = paper_tables()
