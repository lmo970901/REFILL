#!/usr/bin/env python3
"""
Absolute accuracies (official metric x 100, first and later turns) behind the paper
tables, as CSV only (TASK_sparsevila_paper.md 5). The same questions and pairings as
the analysis scripts; every row also carries the Dense accuracy on exactly the same
questions ("dense_same_q"), so method - dense_same_q is the relative value of the
current tables. A self-check compares those differences with the analysis outputs.

  abs_acc_main.csv        analyze_main.py --k-later 0.25 --qwen-ours qpv: Dense, K=0 50/70%,
                          SparseVILA 50/70%, CLS 70% design, ours (3 models x 6 sets)
  abs_acc_completion.csv  analyze_core.py (InternVL) / --qwen: Dense, Frozen reuse (core_*_3),
                          ours (core_*_124); first turn = all questions as first turns, later =
                          the questions present in both files (as T2)
  abs_acc_visionzip.csv   analyze_vz_all.py: Dense, VisionZip at the time-matched budget, ours
                          (first turn, the matched questions)
  abs_acc_doc_dialogue.csv  dlgdoc_*: Dense, CAF, Frozen, ours, ours+recompute, VisionZip

    python export_abs_acc.py
"""
import contextlib
import io
import os
import runpy
import sys

import numpy as np
import pandas as pd

K = ["doc", "question"]


def run(script, *argv):
    old = sys.argv
    sys.argv = [script, *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            # scripts live next to this file; the working directory holds the result files
            path = script if os.path.exists(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
            return runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv = old


def row(table, model, dset, method, turn, s, dense, metric):
    j = s.index.intersection(dense.index)
    return {"table": table, "model": model, "set": dset, "method": method, "turn": turn, "metric": metric,
            "n_questions": len(j), "acc": s.loc[j].mean() * 100, "dense_same_q": dense.loc[j].mean() * 100}


METRIC = {"DocVQA": "ANLS", "InfoVQA": "ANLS", "ChartQA": "relaxed accuracy", "TextVQA": "VQA accuracy",
          "GQA": "exact match", "POPE": "exact match", "OCRBench": "contains"}


def main_table():
    g = run("analyze_main.py", "--k-later", "0.25", "--qwen-ours", "qpv")
    vark_file, vark_load, base_load, base_get = g["vark_file"], g["vark_load"], g["base_load"], g["base_get"]
    PICK, KL, caf_vark = g["PICK"], g["KL"], g["caf_vark"]
    rows = []
    for m, mn in g["MODELS"]:
        for d, dn in g["DATA"]:
            fo, fc, fb = vark_file(d, m, "ours"), vark_file(d, m, "cls70"), f"mt_{d}{m}_base.csv"
            if fo is None or not os.path.exists(fb):
                continue
            O, B = vark_load(fo), base_load(fb)
            C = vark_load(fc) if fc else None
            for st in ("first", "later"):
                first = st == "first"
                dn_b = base_get(B, lambda v: v == "no_prune", 1.0, first)
                # 2026-11-18 (A02): only the questions REFILL (Ours) also answered, for every row
                qs = set(dn_b.index) & set(O[st][0].index)
                dn_b = dn_b[dn_b.index.isin(qs)]
                rows.append(row("main", mn, dn, "Dense", st, dn_b, dn_b, METRIC[dn]))
                for lab in PICK:
                    cv = caf_vark(d, m, lab)            # Compute-all-first on the vark path (cafvs_*), 10-29
                    s = cv[st][0][cv[st][0].index.isin(qs)] if cv is not None else \
                        base_get(B, PICK[lab], 0.25 if first else KL, first)
                    if s is not None:
                        rows.append(row("main", mn, dn, lab, st, s, dn_b, METRIC[dn]))
                if C is not None:
                    cs, cd = C[st]
                    cs, cd = cs[cs.index.isin(qs)], cd[cd.index.isin(qs)]
                    rows.append(row("main", mn, dn, "CLS 70% design", st, cs, cd, METRIC[dn]))
                os_, od = O[st]
                os_, od = os_[os_.index.isin(qs)], od[od.index.isin(qs)]
                rows.append(row("main", mn, dn, "Ours", st, os_, od, METRIC[dn]))
    t = pd.DataFrame(rows)
    # self-check against analyze_main's summary (relative values, points)
    sm = pd.DataFrame(g["summary"])
    name = {"dense": "Dense", "ours": "Ours"}
    worst = 0.0
    for _, r in sm.iterrows():
        for st in ("first", "later"):
            u = t[(t.model == r.model) & (t.set == r.set) & (t.method == name.get(r.method, r.method)) & (t.turn == st)]
            if len(u) and not np.isnan(r[st]):
                worst = max(worst, abs((u.acc - u.dense_same_q).iloc[0] - r[st]))
    return t, worst


def completion_table():
    rows, worst = [], 0.0
    for qwen in (False, True):
        g = run("analyze_core.py", *(["--qwen"] if qwen else []))
        sel = g["sel"]
        for m, mn in g["MODELS"]:
            for d, dn in g["DATA"]:
                fa, fb = f"core_{d}{m}_124.csv", f"core_{d}{m}_3.csv"
                if not (os.path.exists(fa) and os.path.exists(fb)):
                    continue
                A, B = pd.read_csv(fa), pd.read_csv(fb)
                f4 = sel(A, "first", "fixed:0.25")
                l2, l3 = sel(A, "later", "fixed:0.25"), sel(B, "reuse", "fixed:0.25")
                jl = l3.index.intersection(l2.index)
                dense = f4.dense
                for meth, s in (("Dense", dense), ("Frozen reuse", f4.anls), ("Ours", f4.anls)):
                    rows.append(row("completion", mn, dn, meth, "first", s, dense, METRIC[dn]))
                for meth, s in (("Dense", dense.reindex(jl)), ("Frozen reuse", l3.anls.loc[jl]), ("Ours", l2.anls.loc[jl])):
                    rows.append(row("completion", mn, dn, meth, "later", s, dense.reindex(jl), METRIC[dn]))
        # self-check: ours - frozen (later) against T2 of analyze_core
        T2 = g["T2"]
        t = pd.DataFrame(rows)
        for _, r in T2.iterrows():
            u = t[(t.model == r.model) & (t.set == r.set) & (t.turn == "later")].set_index("method").acc
            ref = float(str(r["(4)-(3) later"]).split("[")[0])
            worst = max(worst, abs((u["Ours"] - u["Frozen reuse"]) - ref))
    return pd.DataFrame(rows), worst


def visionzip_table():
    g = run("analyze_vz_all.py")
    acc_at = g["acc_at"]
    rows, worst = [], 0.0
    for r in g["rows"]:
        if "keep" not in r:
            continue
        mn, dn = r["model"], r["set"]
        m = {"InternVL3": "3", "InternVL3.5": "35"}[mn]
        d = {v: k for k, v in g["DATA"]}[dn]
        O = pd.read_csv(f"mt25_{d}{m}_ours.csv").assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(
            ["doc", "question", "stage", "rule"])
        of = O[(O.stage == "first") & (O.rule == "fixed:0.25")].set_index(K)
        z, dense, _ = acc_at(d, m, r["keep"])
        j = of.index.intersection(z.index).intersection(dense.index)
        lab = f"VisionZip {r['keep']:.2f}" + ("" if r["status"] == "matched" else " (not time-matched)")
        rows.append(row("visionzip", mn, dn, "Dense", "first", dense.loc[j], dense.loc[j], METRIC[dn]))
        rows.append(row("visionzip", mn, dn, lab, "first", z.loc[j], dense.loc[j], METRIC[dn]))
        # ours: the table reports ours vs its own dense column on the same questions
        rows.append(row("visionzip", mn, dn, "Ours", "first", of.anls.loc[j], of.dense.loc[j], METRIC[dn]))
        worst = max(worst, abs(rows[-2]["acc"] - rows[-2]["dense_same_q"] - r["vz_acc"]),
                    abs(rows[-1]["acc"] - rows[-1]["dense_same_q"] - r["ours_acc"]))
    return pd.DataFrame(rows), worst


def doc_dialogue_table():
    rows = []
    name = {"dense": "Dense", "caf": "Compute-all-first", "frozen": "Frozen reuse", "ours": "Ours",
            "ours_rt": "Ours+recompute", "vz": "VisionZip"}
    for d, dn in (("doc", "DocVQA"), ("info", "InfoVQA")):
        for m, mn in (("3", "InternVL3"), ("35", "InternVL3.5")):
            f = f"dlgdoc_{d}{m}.csv"
            if not os.path.exists(f):
                continue
            x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
            P = x.pivot_table(index=["doc", "turn"], columns="method", values="anls", aggfunc="first")
            for st, Q in (("first", P[P.index.get_level_values("turn") == 0]),
                          ("later", P[P.index.get_level_values("turn") >= 1])):
                for meth in P.columns:
                    rows.append(row("doc_dialogue", mn, dn, name[meth], st, Q[meth].dropna(), Q["dense"], METRIC[dn]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    checks = []
    t, w = main_table()
    t.to_csv("abs_acc_main.csv", index=False); checks.append(("main", len(t), w))
    t, w = completion_table()
    t.to_csv("abs_acc_completion.csv", index=False); checks.append(("completion", len(t), w))
    t, w = visionzip_table()
    t.to_csv("abs_acc_visionzip.csv", index=False); checks.append(("visionzip", len(t), w))
    t = doc_dialogue_table()
    t.to_csv("abs_acc_doc_dialogue.csv", index=False); checks.append(("doc_dialogue", len(t), float("nan")))
    for n, k, w in checks:
        print(f"abs_acc_{n}.csv: {k} rows; largest |(acc - dense_same_q) - table value| = {w:.4f} points")
