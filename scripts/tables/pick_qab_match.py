#!/usr/bin/env python3
"""
Time-matched settings for the question-aware baselines (TASK_question_aware_
baselines.md 3), by the VisionZip rule: latency only, d = median over images of
the paired first-turn time difference (method - ours); among the measured
settings the one with the smallest |d|; matched when |d| <= 5 ms, else the
closest is used and its d recorded. Sweep runs qab_tm_<d><m>.csv (40 images).
  FastV       keep share of the image tokens (variants fastv_k2, ratio column)
  PyramidDrop lambda of the ratio list [l, l^2, l^3] (variants pdropo<s0>_...)
  VisionZip   official contextual merge, budgets 0.30..0.95 in steps of 0.01 (variants qa_visionzip,
              first turns only), every model; the earlier InternVL budget recorded as vz_earlier
Writes qab_match.json and prints the table.

    python pick_qab_match.py
"""
import contextlib
import io
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5"), ("q", "Qwen2.5-VL")]
TOL = 5.0


def first(x, v, r=None):
    y = x[(x.variant == v) & (x.stage == "first")]
    if r is not None:
        y = y[np.isclose(y.ratio, r)]
    return y.set_index("doc").ms


def pick(cands):
    """cands: {value: (per-image method ms, per-image ours ms of the same run)};
    returns (value, d, matched, all d)"""
    ds = {}
    for v, (s, o) in cands.items():
        j = s.index.intersection(o.index)
        ds[v] = float((s.loc[j] - o.loc[j]).median())
    best = min(ds, key=lambda v: abs(ds[v]))
    return best, ds[best], abs(ds[best]) <= TOL, ds


def rstar(ds, nd=2):
    """where d crosses 0 between two measured values (linear, no extrapolation), else None"""
    vs = sorted(ds)
    for a, b in zip(vs, vs[1:]):
        if ds[a] <= 0 <= ds[b] or ds[a] >= 0 >= ds[b]:
            if ds[b] == ds[a]:
                return a
            return round(a + (0 - ds[a]) / (ds[b] - ds[a]) * (b - a), nd)
    return None


def candidates(x):
    pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")][0]
    ours = first(x, pvb)
    fv = {round(r, 3): (first(x, "fastv_k2", r), ours) for r in sorted(x[x.variant == "fastv_k2"].ratio.unique())}
    # lambda = the first ratio of the list, from the tag pdropo<s0>_<l x1000>_...
    pd_ = {int(v.split("_")[1]) / 1000: (first(x, v), ours) for v in x.variant.unique() if v.startswith("pdropo")}
    vz = {round(r, 3): (first(x, "qa_visionzip", r), ours)
          for r in sorted(x[x.variant == "qa_visionzip"].ratio.unique())}
    return {"fastv": fv, "pdrop": pd_, "vz": vz}, ours


def main():
    old = sys.argv
    sys.argv = ["analyze_vz_all.py"]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_vz_all.py"), run_name="__main__")
    sys.argv = old
    vz_iv = {(r["model"], r["set"]): (r["keep"], r["d_ms"], r.get("status") == "matched")
             for r in g["rows"] if "keep" in r}
    out, rows = {}, []
    for d, dn in DATA:
        for m, mn in MODELS:
            f = f"qab_tm_{d}{m}.csv"
            if not os.path.exists(f):
                continue
            C, ours = candidates(pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)))
            f2 = f"qab_tm2_{d}{m}.csv"          # the one re-measurement at r* (each paired with its own run)
            if os.path.exists(f2):
                C2, _ = candidates(pd.read_csv(f2).assign(doc=lambda y: y.doc.astype(str)))
                for k in C:
                    C[k].update(C2[k])
            e = {"remeasure": {}}
            for k in ("fastv", "pdrop", "vz"):
                e[k], e[f"{k}_d"], e[f"{k}_matched"], ds = pick(C[k])
                if not e[f"{k}_matched"]:
                    r = rstar(ds, 3 if k == "pdrop" else 2)
                    if r is not None and r not in ds:
                        e["remeasure"][k] = r
            if (mn, dn) in vz_iv:
                e["vz_earlier"] = vz_iv[(mn, dn)][0]
            # the paper settings' d, for the record
            e["fastv_paper_d"] = pick({0.5: C["fastv"][0.5]})[1] if 0.5 in C["fastv"] else None
            e["pdrop_paper_d"] = pick({0.5: C["pdrop"][0.5]})[1] if 0.5 in C["pdrop"] else None
            e["ours_first_ms"] = float(ours.median())
            out[f"{d}{m}"] = e
            rows.append({"model": mn, "set": dn, "ours ms": round(e["ours_first_ms"], 1),
                         "FastV keep": e["fastv"], "d": round(e["fastv_d"], 1), "ok": e["fastv_matched"],
                         "PDrop l": e["pdrop"], "d ": round(e["pdrop_d"], 1), "ok ": e["pdrop_matched"],
                         "VZ": e["vz"], "d  ": round(e["vz_d"], 1), "ok  ": e["vz_matched"],
                         "VZ earlier": e.get("vz_earlier"), "FastV 0.5 d": round(e["fastv_paper_d"], 1),
                         "PDrop 0.5 d": round(e["pdrop_paper_d"], 1), "re-measure": e["remeasure"] or ""})
    json.dump(out, open("qab_match.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nwrote qab_match.json ({len(out)} model x set)")


if __name__ == "__main__":
    main()
