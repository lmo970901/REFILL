"""Item 3: GPU (+%) of tab_schedule as analyze_core computes it, and the same with the first question's
re-answer (the first 'later' row of each image, qi 0) left out. Read only."""
import sys, numpy as np, pandas as pd
import os
OUT = os.path.abspath(os.environ.get("REFILL_OUT", "paper_assets"))
os.chdir(os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd())))   # folder with the result files
from latfile import lat_path
rows = []
for m, mn in [("3", "InternVL3"), ("35", "InternVL3.5"), ("q", "Qwen2.5-VL")]:
    for d, dn in [("doc","DocVQA"),("info","InfoVQA"),("chart","ChartQA"),("text","TextVQA"),("gqa","GQA"),("pope","POPE")]:
        x = pd.read_csv(f"qpv_{d}q_lat_gpumask.csv" if m == "q" else lat_path(f"core_{d}{m}_lat.csv"))
        pvb = [v for v in x.variant.unique() if v.startswith("pv_bg")][0]
        g = lambda v, st: x[(x.variant == v) & (x.stage == st)]
        f2 = g("pv_pool", "first").set_index("doc").ms; f4 = g(pvb, "first").set_index("doc").ms
        bg = g(pvb, "bg").set_index("doc").ms
        L2, L4 = g("pv_k0", "later"), g(pvb, "later")
        # qi 0 = first later row of each image in file order (checked against svpo files with a turn column)
        L2x = L2[L2.groupby("doc").cumcount() > 0]; L4x = L4[L4.groupby("doc").cumcount() > 0]
        def pct(a2, a4):
            G2 = f2 + a2.groupby("doc").ms.sum().reindex(f2.index).fillna(0)
            G4 = f4 + bg.reindex(f4.index).fillna(0) + a4.groupby("doc").ms.sum().reindex(f4.index).fillna(0)
            return 100 * (G4.mean() / G2.mean() - 1), G2.mean(), G4.mean()
        p, g2, g4 = pct(L2, L4); px, g2x, g4x = pct(L2x, L4x)
        rows.append({"model": mn, "set": dn, "images": f4.size, "later rows/img (file)": round(len(L4) / f4.size, 2),
                     "questions/img": round(len(L4) / f4.size, 2), "GPU+% (paper calc)": round(p, 1),
                     "G2 ms": round(g2, 1), "G4 ms": round(g4, 1), "GPU+% (no qi0 re-answer)": round(px, 1),
                     "G2x ms": round(g2x, 1), "G4x ms": round(g4x, 1)})
T = pd.DataFrame(rows); print(T.to_string(index=False))
T.to_csv(os.path.join(OUT, "gpu_pct.csv"), index=False)
