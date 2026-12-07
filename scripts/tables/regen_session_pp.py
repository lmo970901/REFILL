"""B.5 same-run correction: compute-all-first first turn = pv_pool measured in dlgpp_<d><m>_lat (the dlg_* command
rebuilt + --previt-pool-only, same 40 images, 2026-11-19). tab_session values otherwise from analyze_dialogue_turns
(dlg_*), unchanged. Also: the dlgpp run against dlg_* for the variants both contain (drift check), and the table with
every latency cell from the dlgpp run (reference). Read only; nothing in the working folder is written.
    usage: python regen_session_pp.py <out_dir>"""
import builtins, contextlib, io, os, runpy, sys
import numpy as np, pandas as pd
WD = os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd())); SH = WD; OUT = os.path.abspath(sys.argv[1])
_open = builtins.open
def guarded(file, mode="r", *a, **kw):
    if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
        p = os.path.abspath(os.fsdecode(file))
        if p.startswith(WD + "/") and not p.startswith(OUT + "/"):   # the output folder may sit inside the results folder
            raise RuntimeError(f"write into the working folder blocked: {p}")
    return _open(file, mode, *a, **kw)
builtins.open = guarded
os.chdir(SH); sys.path.insert(0, SH)
with contextlib.redirect_stdout(io.StringIO()):
    t = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_dialogue_turns.py"),
                       run_name="__main__")["t"]
t0 = t.copy()
DM = {"InternVL3": ("3", 20), "InternVL3.5": ("35", 26), "Qwen2.5-VL": ("q", 20)}
DS = {"DocVQA": "doc", "InfoVQA": "info", "ChartQA": "chart", "TextVQA": "text", "GQA": "gqa", "POPE": "pope"}
os.makedirs(OUT, exist_ok=True)
chk, alt = [], []
for (mn, dn), g in t.groupby(["model", "set"], sort=False):
    m, L = DM[mn]; d = DS[dn]
    old = pd.read_csv(f"dlg_{d}{m}_lat.csv"); new = pd.read_csv(os.path.join(WD, f"dlgpp_{d}{m}_lat.csv"))
    def med(x, v, st):
        y = x[(x.variant == v) & (x.stage == st)]
        if st == "later":
            y = y[y.turn >= 1]
        return y.ms.median()
    i = g[g.method == "Compute-all-first"].index[0]
    t.loc[i, "first"] = med(new, "pv_pool", "first")
    r = {"model": mn, "set": dn, "pv_pool first (new)": med(new, "pv_pool", "first")}
    for v, st in [("dense", "first"), ("dense", "later"), ("pv_k0", "first"), ("pv_k0", "later"),
                  (f"pv_bg_L{L}", "first"), (f"pv_bg_L{L}", "later"), (f"pv_bg_L{L}", "bg"),
                  (f"frozen_L{L}", "later"), (f"reprefill_L{L}", "later")]:
        a, b = med(old, v, st), med(new, v, st)
        key = v.replace(f"_L{L}", "") + " " + st
        r[f"{key} old"], r[f"{key} new"], r[f"{key} new/old-1 %"] = a, b, 100 * (b / a - 1)
    # answers of the shared variants: same text in both runs?
    for v in ("dense", "pv_k0", f"pv_bg_L{L}"):
        k = ["doc", "stage", "turn"]
        o = old[(old.variant == v) & (old.stage != "bg")].assign(doc=lambda y: y.doc.astype(str), turn=lambda y: y.turn.fillna(-1))
        n = new[(new.variant == v) & (new.stage != "bg")].assign(doc=lambda y: y.doc.astype(str), turn=lambda y: y.turn.fillna(-1))
        j = o.merge(n, on=k, suffixes=("_o", "_n"))
        r[f"{v.replace(f'_L{L}', '')} same answer %"] = 100 * (j.pred_o.astype(str) == j.pred_n.astype(str)).mean()
    chk.append(r)
    # reference: every latency cell of the six schedules from the new run
    o_f, o_l = med(new, f"pv_bg_L{L}", "first"), med(new, f"pv_bg_L{L}", "later")
    for meth, (f_, l_) in {"Dense": ("dense", "dense"), "Compute-all-first": ("pv_pool", "pv_k0"),
                           "Re-prefill": (f"pv_bg_L{L}", f"reprefill_L{L}"), "Frozen reuse": (f"pv_bg_L{L}", f"frozen_L{L}"),
                           "Ours": (f"pv_bg_L{L}", f"pv_bg_L{L}")}.items():
        fi, la = med(new, f_, "first"), med(new, l_, "later")
        alt.append({"model": mn, "set": dn, "method": meth, "first": fi, "later": la,
                    "compl": med(new, f"pv_bg_L{L}", "bg") if meth == "Ours" else 0.0, "wait n=8": fi + 7 * la})
k = t.method == "Compute-all-first"
for c in [c for c in t.columns if c.startswith("wait n=") and c != "wait n=real"]:
    n = int(c.split("=")[1]); t.loc[k, c] = t.loc[k, "first"] + (n - 1) * t.loc[k, "later"]
num = ["first", "later", "compl", "wait n=8", "acc first", "acc later"]
def means(tt, cols):
    mm = tt.groupby(["model", "method"], sort=False)[cols].mean()
    mm["x REFILL"] = [mm.loc[i, "wait n=8"] / mm.loc[(i[0], "Ours"), "wait n=8"] for i in mm.index]
    return mm
for name, tt in (("before", t0), ("after", t)):
    mm = means(tt, num); mm.round(3).to_csv(os.path.join(OUT, f"session_means_{name}.csv"))
    print(f"== {name}"); print(mm.round(2).to_string())
A = means(pd.DataFrame(alt), ["first", "later", "compl", "wait n=8"])
A.round(3).to_csv(os.path.join(OUT, "session_means_allnewrun_reference.csv"))
print("== reference: every latency cell from the dlgpp run"); print(A.round(2).to_string())
C = pd.DataFrame(chk); C.round(2).to_csv(os.path.join(OUT, "dlgpp_vs_dlg_check.csv"), index=False)
t.to_csv(os.path.join(OUT, "session_perset_after.csv"), index=False)
pd.set_option("display.width", 250)
cols = [c for c in C.columns if c.endswith("%")]
print(C[["model", "set"] + cols].round(1).to_string(index=False))
print(C.groupby("model")[cols].mean().round(2).T.to_string())
