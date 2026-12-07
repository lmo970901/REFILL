#!/usr/bin/env python3
"""
B04 (2026-11-18): SparseVILA with the kept tokens at their original positions (no renumbering; fastv_inllm
--svila-variants origpos, onepass_timing --svila-origpos), settings A (55/5) and B (40/25), next to the paper
reimplementation (renumbered positions), 3 models x 6 main-split tasks.

Accuracy (as analyze_qaware, with every method restricted to REFILL's questions -- see report A03):
  REFILL       mt25_<d><m>_ours / qpv_<d>q_ours (addcrit/shadow_iv3f32: InternVL3 fp32, Qwen fp32), questions of
               mt_<d><m>_base (first = the image's first question, later = the rest)
  renumbered   svp_<d><m>_<A|B>.csv in the shadow folder (variant svila55pf / svila40pf), the manuscript's rows
  orig. pos.   svpo_<d><m>_<A|B>[_f32].csv in the working folder (variant svila55oppf / svila40oppf)
  Dense        each file's own no_prune on the same questions
  model level: mean over the six tasks; REFILL - method paired per question, 95% CI resampling images within
  each task (analyze_qaware.strat_ci, 2000 resamples, seed 0)
Latency: svpo_<d><m>_lat.csv (40 images, one run per model x task: Dense, REFILL pv_bg_L*, SparseVILA renumbered
  svila_pf_* and orig. pos. svila_op_pf_*); medians per task of the first and later turns, 8-turn wait = first
  + 7 x later (decoding included, completion excluded); model means of the per-task values, speed-up = Dense
  mean / method mean (same runs); 8-turn wait method - REFILL per image (first + 7 x its median later turn),
  image bootstrap 95% per task.

    CUDA_VISIBLE_DEVICES="" python analyze_svpo.py <out_dir> [--renumbered-only]
writes <out_dir>/svpo_rows.csv, svpo_pertask.csv, svpo_overview_rows.tex, svpo_multiturn_rows.tex
"""
import contextlib
import io
import os
import runpy
import sys

import numpy as np
import pandas as pd

WD = os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd()))   # folder with the result files
SHADOW = WD
DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"), ("gqa", "GQA"),
        ("pope", "POPE")]
MODELS = [("3", "InternVL3", "_f32"), ("35", "InternVL3.5", ""), ("q", "Qwen2.5-VL", "_f32")]
CFG = {"A": ("A 55/5", 55, 5), "B": ("B 40/25", 40, 25)}
K = ["doc", "question"]
B = 2000


def quiet_run(script, *argv):
    old = sys.argv
    sys.argv = [script, *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            # scripts live next to this file; the working directory holds the result files
            path = script if os.path.exists(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
            return runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv = old


def strat(diffs):
    """mean over tasks of the per-task mean paired difference; CI resampling images within each task"""
    rng = np.random.default_rng(0)
    per = []
    for s in diffs:
        g = s.groupby(level=0)
        per.append((g.sum().values, g.size().values))
    est = np.mean([a.sum() / n.sum() for a, n in per]) * 100
    bs = []
    for _ in range(B):
        v = []
        for a, n in per:
            i = rng.integers(0, len(a), len(a))
            v.append(a[i].sum() / n[i].sum())
        bs.append(np.mean(v) * 100)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def boot_mean(v):
    rng = np.random.default_rng(0)
    v = np.asarray(v)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), lo, hi


def turns_of(fb):
    x = pd.read_csv(fb).assign(doc=lambda y: y.doc.astype(str))
    x = x[x.variant == "no_prune"].drop_duplicates(K)
    t = x.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, x[K].values))
    return {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}


def method_acc(f, variant):
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
    s = x[x.variant == variant].drop_duplicates(K).set_index(K).anls
    dn = x[x.variant == "no_prune"].drop_duplicates(K).set_index(K).anls
    j = s.index.intersection(dn.index)
    return s.loc[j], dn.loc[j]


def drop_turn0(L):
    L = L.copy()
    k = ["variant", "ratio", "doc", "stage"]
    pos = L.groupby(k, sort=False, dropna=False).cumcount()
    L["turn"] = L["turn"].fillna(pos) if "turn" in L else pos
    return L[(L.stage != "later") | ~((L.turn == 0) & L.variant.str.match(r"pv_bg_L\d+$"))]


def main():
    out = sys.argv[1]
    renum_only = "--renumbered-only" in sys.argv
    os.makedirs(out, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(SHADOW)
    sys.path.insert(0, SHADOW)
    g = quiet_run("analyze_main.py", "--k-later", "0.25", "--qwen-ours", "qpv")
    vark_file, vark_load = g["vark_file"], g["vark_load"]
    per, pairs = [], {}
    for m, mn, suf in MODELS:
        for d, dn in DATA:
            O = vark_load(vark_file(d, m, "ours"))
            qs = turns_of(f"mt_{d}{m}_base.csv")
            R = {st: O[st][0][O[st][0].index.isin(qs[st])] for st in ("first", "later")}
            Lf = os.path.join(WD, f"svpo_{d}{m}_lat.csv")
            L = drop_turn0(pd.read_csv(Lf).assign(doc=lambda y: y.doc.astype(str))) if os.path.exists(Lf) else None

            def lat(v):
                if L is None:
                    return None
                f_, l_ = L[(L.variant == v) & (L.stage == "first")], L[(L.variant == v) & (L.stage == "later")]
                if not len(f_) or not len(l_):
                    return None
                w = (f_.set_index("doc").ms + 7 * l_.groupby("doc").ms.median()).dropna()
                return f_.ms.median(), l_.ms.median(), f_.ms.median() + 7 * l_.ms.median(), w
            ours_v = None if L is None else [u for u in L.variant.unique() if u.startswith("pv_bg_L")][0]
            base_rows = [("Dense", "", None, "dense"), ("REFILL", "", None, ours_v)]
            for s, (lab, p, r) in CFG.items():
                base_rows.append(("SparseVILA", lab, (os.path.join(SHADOW, f"svp_{d}{m}_{s}.csv"), f"svila{p}pf"),
                                  f"svila_pf_p{p}_r{r}"))
                if not renum_only:
                    base_rows.append(("SparseVILA orig. pos.", lab,
                                      (os.path.join(WD, f"svpo_{d}{m}_{s}{suf}.csv"), f"svila{p}oppf"),
                                      f"svila_op_pf_p{p}_r{r}"))
            lt_ours = lat(ours_v) if ours_v else None
            for meth, lab, src, lv in base_rows:
                row = {"model": mn, "task": dn, "method": meth, "setting": lab}
                if meth == "REFILL":
                    for st in ("first", "later"):
                        row[f"acc {st}"] = R[st].mean() * 100
                        row[f"vs dense {st}"] = (R[st] - O[st][1].loc[R[st].index]).mean() * 100
                        row[f"n {st}"] = len(R[st])
                elif meth == "Dense":
                    for st in ("first", "later"):
                        row[f"acc {st}"] = O[st][1].loc[R[st].index].mean() * 100
                        row[f"vs dense {st}"] = 0.0
                        row[f"n {st}"] = len(R[st])
                else:
                    f, v = src
                    if not os.path.exists(f):
                        row["missing"] = os.path.basename(f)
                    else:
                        s, dd = method_acc(f, v)
                        for st in ("first", "later"):
                            j = s.index[s.index.isin(R[st].index)]
                            row[f"acc {st}"] = s.loc[j].mean() * 100
                            row[f"vs dense {st}"] = (s.loc[j] - dd.loc[j]).mean() * 100
                            row[f"n {st}"] = len(j)
                            row[f"dense same q {st}"] = dd.loc[j].mean() * 100
                            pairs.setdefault((mn, meth, lab, st), []).append(R[st].loc[j] - s.loc[j])
                lt = lat(lv) if lv else None
                if lt:
                    row["first ms"], row["later ms"], row["wait8"] = lt[:3]
                    if meth not in ("REFILL", "Dense") and lt_ours:
                        dw = (lt[3] - lt_ours[3].reindex(lt[3].index)).dropna()
                        row["wait8 m - REFILL ms"], row["wait8 lo"], row["wait8 hi"] = boot_mean(dw.values)
                per.append(row)
    os.chdir(cwd)
    P = pd.DataFrame(per)
    num = [c for c in ("acc first", "acc later", "vs dense first", "vs dense later", "first ms", "later ms", "wait8")
           if c in P]
    M = P.groupby(["model", "method", "setting"], sort=False)[num].mean().reset_index()
    M["tasks with accuracy"] = P.groupby(["model", "method", "setting"], sort=False)["acc later"].count().values
    for c in ("first ms", "wait8"):
        if c in M:
            dref = M[M.method == "Dense"].set_index("model")[c]
            M[f"x {c}"] = M.model.map(dref) / M[c]
    for st in ("first", "later"):
        M[f"REFILL - m {st}"], M[f"{st} lo"], M[f"{st} hi"] = np.nan, np.nan, np.nan
        for i, r in M.iterrows():
            ds = pairs.get((r.model, r.method, r.setting, st))
            if ds and len(ds) == len(DATA):
                M.loc[i, [f"REFILL - m {st}", f"{st} lo", f"{st} hi"]] = strat(ds)
    P.to_csv(os.path.join(out, "svpo_pertask.csv"), index=False)
    M.to_csv(os.path.join(out, "svpo_rows.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(M.round(2).to_string(index=False))
    write_rows(P, M, out)


def ci_cell(v, lo, hi):
    nd = 2 if (round(lo, 1) == 0 or round(hi, 1) == 0) else 1
    bold = lo > 0 or hi < 0
    m = f"{v:+.2f}"
    return (r"$\mathbf{" + m + "}$" if bold else f"${m}$") + f" [${lo:+.{nd}f}$, ${hi:+.{nd}f}$]"


def write_rows(P, M, out):
    """rows in the layouts of tab_overview (model, method, kept %, speed-ups, later per task, means) and
    tab_multiturn_methods_abs (later vs dense with REFILL - method under it, 8-turn wait)"""
    kept = {"A 55/5": ("100.0", "55.0", "0"), "B 40/25": ("100.0", "40.0", "0")}
    tasks = [dn for _, dn in DATA]
    ov, mt = [], []
    for _, mn, _ in MODELS:
        for meth in ("SparseVILA", "SparseVILA orig. pos."):
            for lab in ("A 55/5", "B 40/25"):
                u = M[(M.model == mn) & (M.method == meth) & (M.setting == lab)]
                p = P[(P.model == mn) & (P.method == meth) & (P.setting == lab)].set_index("task")
                if not len(u) or p["acc later"].isna().any():
                    continue
                u = u.iloc[0]
                name = f"SparseVILA {lab.replace(' ', ' (', 1)})" + (", orig. pos." if "orig" in meth else "")
                later = [p.loc[t, "acc later"] for t in tasks]
                dec = "--"
                ov.append(" & ".join([mn, name, *kept[lab], dec, f"{u['x first ms']:.2f}", f"{u['x wait8']:.2f}"]
                                     + [f"{v:.1f}" for v in later]
                                     + [f"{np.mean(later):.1f}", f"{p['acc first'].mean():.1f}"]) + r" \\")
                mt.append(" & ".join([mn, name, r"\cistack{$" + f"{u['vs dense later']:+.2f}" + "$}{"
                                      + ci_cell(u["REFILL - m later"], u["later lo"], u["later hi"]) + "}",
                                      f"{u['wait8']:.0f}"]) + r" \\")
    open(os.path.join(out, "svpo_overview_rows.tex"), "w").write(
        "% rows in the layout of tab_overview (Decode column left as -- : copy from the SparseVILA rows)\n"
        + "\n".join(ov) + "\n")
    open(os.path.join(out, "svpo_multiturn_rows.tex"), "w").write(
        "% rows in the layout of tab_multiturn_methods_abs (one model per row: Later \\cistack and 8-turn ms)\n"
        + "\n".join(mt) + "\n")


if __name__ == "__main__":
    main()
