#!/usr/bin/env python3
"""
LLaVA-NeXT time-matched baseline settings (TASK_llava_next.md 4), the same rule as pick_qab_match.py:
d = median over images of the paired first-turn time difference (method - ours) in one sweep run
(lnx_tm_<d>.csv, 40 images); the measured setting with the smallest |d|, matched when |d| <= 5 ms,
else the closest used and its d recorded (a lnx_tm2_<d>.csv re-measurement at r* joins when present).
  FastV keep share (fastv_k2), PyramidDrop lambda (pdropo8_...), VisionZip official per-crop budget
  (qa_visionzip, share of 576 tokens per crop).
Writes lnx_match.json and prints the table.

    python pick_lnx_match.py
"""
import json
import os

import pandas as pd

from pick_qab_match import DATA, candidates, pick, rstar


def main():
    out, rows = {}, []
    for d, dn in DATA:
        # lnx_tmr_<d>: re-measured on GPU 2 alone (10-28 16:18); lnx_tm_chart / lnx_tm_text were taken on GPU 0
        # while another user was on it (~14:24 on) and are not used
        f = f"lnx_tmr_{d}.csv" if os.path.exists(f"lnx_tmr_{d}.csv") else f"lnx_tm_{d}.csv"
        if d in ("chart", "text") and f == f"lnx_tm_{d}.csv":
            continue
        if not os.path.exists(f):
            continue
        C, ours = candidates(pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)))
        f2 = f"lnx_tm2_{d}.csv"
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
        e["fastv_paper_d"] = pick({0.5: C["fastv"][0.5]})[1] if 0.5 in C["fastv"] else None
        e["pdrop_paper_d"] = pick({0.5: C["pdrop"][0.5]})[1] if 0.5 in C["pdrop"] else None
        e["ours_first_ms"] = float(ours.median())
        out[d] = e
        rows.append({"set": dn, "ours ms": round(e["ours_first_ms"], 1),
                     "FastV keep": e["fastv"], "d": round(e["fastv_d"], 1), "ok": e["fastv_matched"],
                     "PDrop l": e["pdrop"], "d ": round(e["pdrop_d"], 1), "ok ": e["pdrop_matched"],
                     "VZ": e["vz"], "d  ": round(e["vz_d"], 1), "ok  ": e["vz_matched"],
                     "FastV 0.5 d": e["fastv_paper_d"] and round(e["fastv_paper_d"], 1),
                     "PDrop 0.5 d": e["pdrop_paper_d"] and round(e["pdrop_paper_d"], 1),
                     "re-measure": e["remeasure"] or ""})
    json.dump(out, open("lnx_match.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nwrote lnx_match.json ({len(out)} sets)")


if __name__ == "__main__":
    main()
