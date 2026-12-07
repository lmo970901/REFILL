#!/usr/bin/env python3
"""
Dialogue VisionZip budgets after the switch to the official contextual merge
(user decision 2026-10-27: keep the budgets, check the time match): on the
dialogue selection splits, the budgets used by dialog_eval (SciGraphQA
InternVL3 0.50 / InternVL3.5 0.60, VisDial 0.63 / 0.66) re-timed with the
official merge (vzro_<set><m>_lat.csv, 40 dialogues, same run as ours), d =
median over images of the paired first-turn difference (VisionZip - ours) as
analyze_vzr.py; within 5 ms = still matched. Printed next to the earlier d
(vzr_<set><m>_lat.csv, earlier merge).

    python analyze_vzro.py
"""
import os

import numpy as np
import pandas as pd

BUDGET = {("scisel", "3"): 0.50, ("scisel", "35"): 0.60, ("vdsel", "3"): 0.63, ("vdsel", "35"): 0.66}
NAME = {"scisel": "SciGraphQA sel", "vdsel": "VisDial sel", "3": "InternVL3", "35": "InternVL3.5"}


def d_at(f, r):
    x = pd.read_csv(f)
    pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")][0]
    o = x[(x.variant == pvb) & (x.stage == "first")].set_index("doc").ms
    v = x[(x.variant == "qa_visionzip") & (x.stage == "first") & np.isclose(x.ratio, r)].set_index("doc").ms
    j = v.index.intersection(o.index)
    return float((v.loc[j] - o.loc[j]).median()), float(o.median()), len(j)


rows = []
for (s, m), r in BUDGET.items():
    e = {"set": NAME[s], "model": NAME[m], "budget": r}
    f = f"vzro_{s}{m}_lat.csv"
    if os.path.exists(f):
        d, om, n = d_at(f, r)
        e.update({"images": n, "ours ms": round(om, 1), "d official merge": round(d, 1),
                  "within 5 ms": abs(d) <= 5})
    for pre in ("vzr", "vzr2"):                  # the earlier match (vzr2: its one re-measurement)
        fe = f"{pre}_{s}{m}_lat.csv"
        if os.path.exists(fe):
            x = pd.read_csv(fe)
            if ((x.variant == "qa_visionzip") & np.isclose(x.ratio, r)).any():
                e["d earlier merge"] = round(d_at(fe, r)[0], 1)
                e["earlier file"] = fe
    rows.append(e)
pd.set_option("display.width", 200)
print("dialogue VisionZip budgets, first-turn time match after the official merge (d = VZ - ours, ms)")
t = pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv("vzro_result.csv", index=False)
