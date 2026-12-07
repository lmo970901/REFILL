#!/usr/bin/env python3
"""
LLaVA-NeXT (llava-v1.6-vicuna-7b, fp16, 32 layers; tau 0.02, L 22) tables for the manuscript
(TASK_llava_next.md; 2026-10-29). Existing results only, CPU.

Question rules, as for the other models:
  main split   the question set and order of the baseline accuracy runs (lnx_<d>_qp.csv, fastv_inllm with
               --max-questions 8: the same image selection as mt_<d><m>_base), turn 0 = first, turns > 0 =
               later; ours / Dense / Frozen from lnx_<d>_acc.csv (vark) on those questions
               (analyze_main / analyze_qaware)
  all          every question of lnx_<d>_acc in both stages; later = all but the image's first (analyze_core)
Dense for the baseline files (run with --no-dense) = the vark Dense on the same question (same prompt
builder prune_accuracy.build_prompt, as for the other models).

Sources
  accuracy   lnx_<d>_acc (ours first fixed:0.25, Compute-all-first first fixed:1.0, later fixed:0.25, Frozen
             reuse), lnx_<d>_qp (FastV keep 0.5 / PyramidDrop lambda 0.5, re-prefill and reuse),
             lnx_<d>_qm (time-matched), lnx_<d>_vz (VisionZip official per-crop, matched budget),
             lnx_<d>_svA / svB (SparseVILA 55/5, 40/25), lnx_<d>_pos (renumbered positions)
  latency    lnx_<d>_lat (GPU 0 alone, 10-28 13:53-14:10: Dense / ours / Compute-all-first / pool only /
             Frozen / Re-prefill, completion), lnx_<d>_qlat (GPU 2 alone, 10-28 16:41-17:12: every published
             method in one run); 40 images, medians per set
  matching   lnx_match.json (lnx_tm_doc / info on GPU 0, lnx_tm_gqa / pope and lnx_tmr_chart / text on GPU 2)

Writes paper_assets/tab_lnx_*.tex (separate tables), paper_assets/*_withlnx.tex (the manuscript _abs tables
with LLaVA-NeXT added; the originals are not touched), lnx_tables_result.txt.

    CUDA_VISIBLE_DEVICES="" python make_lnx_tables.py
"""
import json
import os
import re

import numpy as np
import pandas as pd

from analyze_qaware import strat_ci
from make_paper_assets import CLOCK, OUT, _abs, _ci_under, brand, ci_tex, cistack, write_tab
from tradeoff_all import ci

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MN = "LLaVA-NeXT"
L = 22
STAGES = [8, 16, 24]
K = ["doc", "question"]
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rd(f):
    return pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))


def pd_tag(lam):
    # the harness gets the ratios from make_lnx_queue.pd_spec ("%.6g"), so 0.55^2 = 0.3025 -> 302
    return f"pdropo{STAGES[0]}_" + "_".join(f"{int(round(float(f'{lam ** j:.6g}') * 1000))}" for j in (1, 2, 3))


def vk(x, stage, rule):
    return x[(x.stage == stage) & (x.rule == rule)].drop_duplicates(K).set_index(K)


def base_split(d):
    b = rd(f"lnx_{d}_qp.csv")
    b = b[b.variant == "fastv_k2"].drop_duplicates(K)
    t = b.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, b[K].values))
    return {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}


def onq(s, qs):
    return s[s.index.isin(qs)]


def method_acc(f, variant, ratio=None):
    x = rd(f)
    y = x[x.variant == variant]
    if ratio is not None:
        y = y[np.isclose(y.keep_ratio, ratio)]
    return y.drop_duplicates(K).set_index(K).anls if len(y) else None


# ----------------------------------------------------------------------------------- accuracy by set
def load_all():
    match = json.load(open("lnx_match.json"))
    S = {}
    for d, dn in DATA:
        x = rd(f"lnx_{d}_acc.csv")
        qs = base_split(d)
        of, ol, cf, fr = vk(x, "first", "fixed:0.25"), vk(x, "later", "fixed:0.25"), vk(x, "first", "fixed:1.0"), \
            vk(x, "reuse", "fixed:0.25")
        dense = of.dense
        e = match[d]
        acc = {("Ours", "", "hidden completion"): {"first": onq(of.anls, qs["first"]), "later": onq(ol.anls, qs["later"])}}
        acc[("VisionZip", "matched", "question-agnostic")] = _split(method_acc(f"lnx_{d}_vz.csv", "qa_visionzip", e["vz"]), qs)
        acc[("SparseVILA", "A 55/5", "independent")] = _split(method_acc(f"lnx_{d}_svA.csv", "svila55pf"), qs)
        acc[("SparseVILA", "B 40/25", "independent")] = _split(method_acc(f"lnx_{d}_svB.csv", "svila40pf"), qs)
        for me, paper, mval, tagf in (("FastV", 0.5, e["fastv"], None), ("PyramidDrop", 0.5, e["pdrop"], pd_tag)):
            for setting, v in (("paper", paper), ("matched", mval)):
                f = f"lnx_{d}_qp.csv" if abs(v - paper) < 1e-9 else f"lnx_{d}_qm.csv"
                if tagf is None:
                    a, b = method_acc(f, "fastv_k2", v), method_acc(f, "fastv_k2_reuse", v)
                    lab = f"{setting} {v:.2f}" if setting == "matched" else "paper 0.50"
                else:
                    a, b = method_acc(f, tagf(v)), method_acc(f, tagf(v) + "_reuse")
                    lab = f"{setting} l={v:.2f}" if setting == "matched" else "paper l=0.50"
                sa = _split(a, qs)
                acc[(me, lab, "re-prefill")] = sa
                acc[(me, lab, "first-cache reuse")] = {"first": sa["first"], "later": onq(b, qs["later"])}
        S[d] = {"x": x, "qs": qs, "of": of, "ol": ol, "cf": cf, "fr": fr, "dense": dense, "acc": acc, "match": e}
    return S


def _split(s, qs):
    return {"first": onq(s, qs["first"]), "later": onq(s, qs["later"])}


# ----------------------------------------------------------------------------------- latency
def qlat(d, e):
    x = rd(f"lnx_{d}_qlat.csv")

    def lt(v, ratio=None, stage="first"):
        y = x[(x.variant == v) & (x.stage == stage)]
        if ratio is not None:
            y = y[np.isclose(y.ratio, ratio)]
        return y

    def pair(me, setting, sched):
        if me == "Dense":
            return lt("dense"), lt("dense", stage="later")
        if me == "Ours":
            return lt(f"pv_bg_L{L}"), lt(f"pv_bg_L{L}", stage="later")
        if me == "VisionZip":
            return lt("qa_visionzip", e["vz"]), lt("qa_visionzip", e["vz"], "later")
        if me == "SparseVILA":
            v = "svila_pf_p55_r5" if setting.startswith("A") else "svila_pf_p40_r25"
            return lt(v), lt(v, stage="later")
        if me == "FastV":
            r_ = float(setting.split()[1])
            return lt("fastv_k2", r_), (lt("fastv_k2", r_, "later") if sched == "first-cache reuse"
                                        else lt("fastv_k2_reprefill", r_, "later"))
        tg = pd_tag(float(setting.split("=")[1]))
        return lt(tg), (lt(tg, stage="later") if sched == "first-cache reuse" else lt(tg + "_reprefill", stage="later"))
    return pair


def multiturn(S):
    rows, pairs = [], {}
    for d, dn in DATA:
        s = S[d]
        pair = qlat(d, s["match"])
        dense = s["dense"]
        ours = s["acc"][("Ours", "", "hidden completion")]
        items = [(("Dense", "", "full cache"), None)] + list(s["acc"].items())
        for (me, se, sc), A in items:
            r = {"set": dn, "method": me, "setting": se, "schedule": sc,
                 "cfg": "matched" if (me == "VisionZip" or se.startswith("matched")) else se}
            for st in ("first", "later"):
                if A is None:
                    r[f"acc {st}"], r[f"n {st}"] = 0.0, np.nan
                    continue
                a = A[st]
                j = a.index.intersection(dense.index)
                r[f"acc {st}"] = (a.loc[j] - dense.loc[j]).mean() * 100
                r[f"abs {st}"] = a.loc[j].mean() * 100
                r[f"n {st}"] = len(j)
                if me not in ("Dense", "Ours"):
                    jj = ours[st].index.intersection(a.index)
                    pairs.setdefault((me, r["cfg"], sc, st), []).append(ours[st].loc[jj] - a.loc[jj])
            f_, l_ = pair(me, se, sc)
            r["first ms"], r["later ms"] = f_.ms.median(), l_.ms.median()
            r["wait8"] = r["first ms"] + 7 * r["later ms"]
            r["n lat"] = f_.doc.nunique()
            rows.append(r)
    t = pd.DataFrame(rows)
    num = ["acc first", "acc later", "abs first", "abs later", "first ms", "later ms", "wait8"]
    mm = t.groupby(["method", "cfg", "schedule"], sort=False)[num].mean().reset_index()
    mm["sets"] = t.groupby(["method", "cfg", "schedule"], sort=False).size().values
    dref = mm[mm.method == "Dense"].iloc[0]
    for c in ("first ms", "wait8"):
        mm[f"x {c}"] = dref[c] / mm[c]
    mm["ours - m first"] = [strat_ci(pairs[(r.method, r.cfg, r.schedule, "first")]) if (r.method, r.cfg, r.schedule, "first") in pairs else ""
                            for r in mm.itertuples()]
    mm["ours - m later"] = [strat_ci(pairs[(r.method, r.cfg, r.schedule, "later")]) if (r.method, r.cfg, r.schedule, "later") in pairs else ""
                            for r in mm.itertuples()]
    return t, mm


# ----------------------------------------------------------------------------------- schedule latency (lnx_lat)
def schedules():
    out = []
    for d, dn in DATA:
        x = rd(f"lnx_{d}_lat.csv")

        def med(v, st, later=False):
            y = x[(x.variant == v) & (x.stage == st)]
            if later and "turn" in y:
                y = y[y.turn >= 1]
            return y.ms.median()
        r = {"set": dn, "Dense first": med("dense", "first"), "Ours first": med(f"pv_bg_L{L}", "first"),
             "CAF first": med("pv_k0", "first"), "Pool-only first": med("pv_pool", "first"),
             "completion": med(f"pv_bg_L{L}", "bg"), "Dense later": med("dense", "later", True),
             "Ours later": med(f"pv_bg_L{L}", "later", True), "CAF later": med("pv_k0", "later", True),
             "Frozen later": med(f"frozen_L{L}", "later", True),
             "Re-prefill later": med(f"reprefill_L{L}", "later", True)}
        for m_ in ("Dense", "Ours", "CAF", "Frozen", "Re-prefill"):
            fst = r["Ours first"] if m_ in ("Frozen", "Re-prefill") else r[f"{m_} first"]
            r[f"{m_} wait8"] = fst + 7 * r[f"{m_} later"]
        lg = f"lnx_{d}_lat.log"
        t = [l.strip() for l in open(lg, errors="replace") if "completion check:" in l] if os.path.exists(lg) else []
        r["check"] = re.sub(r"\s+", " ", t[0]) if t else ""
        out.append(r)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------- tables
def main_table(S, T):
    """abs scores, main split, Dense / Ours, + first-turn ms (lnx_lat, as lat9 for the other models)"""
    res = {}
    for turn in ("first", "later"):
        for lab in ("Dense", "Ours"):
            v = {}
            for d, dn in DATA:
                s = S[d]
                a = s["acc"][("Ours", "", "hidden completion")][turn]
                j = a.index.intersection(s["dense"].index)
                v[dn] = (s["dense"].loc[j] if lab == "Dense" else a.loc[j]).mean() * 100
            res[(turn, lab)] = v
    ms = {"Dense": T["Dense first"].mean(), "Ours": T["Ours first"].mean()}
    return res, ms


def lnx_main_rows(res, ms, turn, with_ms):
    rows = []
    for i, lab in enumerate(("Dense", "Ours")):
        name = r"\textbf{Ours}" if lab == "Ours" else lab
        rows.append([MN if i == 0 else "", name] + [_abs(res[(turn, lab)][dn]) for _, dn in DATA]
                    + ([f"{ms[lab]:.1f}"] if with_ms else []))
    return rows


def insert_before_bottom(src, dst, new_rows, ncols_extra=None):
    """copy src .tex to dst with new rows (lists of cells) after a \\midrule before \\bottomrule"""
    t = open(os.path.join(OUT, src)).read()
    body = "\\midrule\n" + "".join(" & ".join(cistack(c) for c in r) + r" \\" + "\n" for r in new_rows)
    assert t.count("\\bottomrule") == 1
    t = t.replace("\\bottomrule", body + "\\bottomrule")
    t = re.sub(r"\\label\{([^}]*)\}", lambda m: "\\label{" + m.group(1) + "_withlnx}", t)
    open(os.path.join(OUT, dst), "w").write(brand(t))
    print(f"  {OUT}/{dst}")


MT_ROWS = [("Dense", "", "full cache", "Dense"), ("Ours", "", "hidden completion", r"\textbf{Ours}"), None,
           ("VisionZip", "matched", "question-agnostic", "VisionZip (time-matched)"),
           ("SparseVILA", "A 55/5", "independent", "SparseVILA A (55/5)"),
           ("SparseVILA", "B 40/25", "independent", "SparseVILA B (40/25)"), None] + [
    (me, se, sc, f"{me} {se.split()[0]}, {'reuse' if sc == 'first-cache reuse' else 're-prefill'}")
    for me, paper in (("FastV", "paper 0.50"), ("PyramidDrop", "paper l=0.50"))
    for se in (paper, "matched") for sc in ("re-prefill", "first-cache reuse")]
MT_ROWS.insert(MT_ROWS.index(("PyramidDrop", "paper l=0.50", "re-prefill", "PyramidDrop paper, re-prefill")), None)


def mt_cells(mm, me, se, sc):
    u = mm[(mm.method == me) & (mm.cfg == se) & (mm.schedule == sc)]
    if not len(u):
        return ["--", "--"]
    u = u.iloc[0]
    vs = "0.00" if me == "Dense" else f"{u['acc later']:+.2f}"
    under = _ci_under(u["ours - m later"]) if me not in ("Dense", "Ours") else ""
    return [r"\cistack{$" + vs + "$}{" + under + "}", f"{u['wait8']:.0f}"]


def main():
    S = load_all()
    T = schedules()
    t, mm = multiturn(S)
    res, ms = main_table(S, T)
    nmatch = sum(S[d]["match"][f"{k}_matched"] for d, _ in DATA for k in ("fastv", "pdrop", "vz"))

    # ---------------- (1) main table
    p("== (1) main table, LLaVA-NeXT, main split (question set and order of lnx_<d>_qp), absolute x100")
    for turn in ("first", "later"):
        for lab in ("Dense", "Ours"):
            p(f"  {turn:5s} {lab:5s} " + " ".join(f"{dn} {res[(turn, lab)][dn]:5.1f}" for _, dn in DATA)
              + f" | mean {np.mean(list(res[(turn, lab)].values())):.2f}")
        p(f"  {turn} Ours - Dense mean over sets {np.mean([res[(turn, 'Ours')][dn] - res[(turn, 'Dense')][dn] for _, dn in DATA]):+.2f}")
    p(f"  first-turn ms (lnx_lat, median per set, mean over sets): Dense {ms['Dense']:.1f}, Ours {ms['Ours']:.1f} "
      f"({ms['Dense'] / ms['Ours']:.2f}x)")
    for turn in ("first", "later"):
        rows = lnx_main_rows(res, ms, turn, turn == "first")
        cols = ["Model", "Method"] + [dn for _, dn in DATA] + (["First-turn ms"] if turn == "first" else [])
        write_tab(f"tab_lnx_main_{turn}_abs.tex", cols, rows,
                  f"LLaVA-NeXT (llava-v1.6-vicuna-7b), absolute scores (official metric $\\times$100), "
                  f"{'first turn (each image' + chr(39) + 's first question)' if turn == 'first' else 'later turns (the rest of each image' + chr(39) + 's questions; 25' + chr(92) + '% of the image tokens)'}. "
                  + (r"Last column: first-turn time, median over 40 images per set, mean over the six sets. " + CLOCK
                     if turn == "first" else "") +
                  r"Pixel rule $\tau=0.02$, $L=22$ of 32. Source: make\_lnx\_tables.py (lnx\_*\_acc, lnx\_*\_lat).",
                  f"tab:lnx_main_{turn}_abs")
        insert_before_bottom(f"tab_main_full_{turn}_abs.tex", f"tab_main_full_{turn}_abs_withlnx.tex",
                             lnx_main_rows(res, ms, turn, turn == "first"))

    # ---------------- (2) multi-turn methods
    p("\n== (2) multi-turn methods, LLaVA-NeXT, per set (accuracy points vs Dense, main split; ms medians, lnx_qlat)")
    pd.set_option("display.width", 250)
    p(t[["set", "method", "setting", "schedule", "acc first", "acc later", "first ms", "later ms", "wait8"]]
      .round(2).to_string(index=False))
    p("\n   model means (speed-up = Dense mean / method mean); ours - method: images resampled within each set")
    p(mm[["method", "cfg", "schedule", "acc first", "acc later", "first ms", "wait8", "x first ms", "x wait8",
          "ours - m first", "ours - m later"]].round(2).to_string(index=False))
    p(f"   time-matched combinations: {nmatch} of 18 (lnx_match.json)")
    rows, grp = [], []
    for e in MT_ROWS:
        if e is None:
            grp.append(len(rows))
            continue
        me, se, sc, lab = e
        rows.append([lab] + mt_cells(mm, me, se, sc))
    write_tab("tab_lnx_multiturn_abs.tex", [], rows,
              r"LLaVA-NeXT: multi-turn comparison with published methods, mean over the six held-out tasks. Later-turn "
              r"accuracy relative to dense (points; later = every question but the image's first), with Ours $-$ "
              r"method below it (95\% CI resampling images within each task, bold when it excludes 0), and the "
              r"estimated eight-turn wait (ms; first turn plus seven median later turns, medians over 40 images per "
              r"task, decoding included). VisionZip: official LLaVA-NeXT per-crop selection (no unpad, no newline "
              r"tokens). Time-matched settings: median paired first-turn difference to ours within 5\,ms "
              rf"({nmatch} of 18 combinations matched). Source: make\_lnx\_tables.py.",
              "tab:lnx_multiturn_abs", groups=grp, colspec="lrr",
              header=[r"Method & Later & 8-turn \\"])
    # with-LLaVA version: two more columns on every row of the manuscript table
    src = open(os.path.join(OUT, "tab_multiturn_methods_abs.tex")).read()
    lab2cells = {brand(lab): mt_cells(mm, me, se, sc) for e in MT_ROWS if e for me, se, sc, lab in [e]}
    out = []
    for line in src.split("\n"):
        first = line.split(" & ")[0]
        if line.endswith(r"\\") and brand(first) in lab2cells:
            line = line[:-2].rstrip() + " & " + " & ".join(lab2cells[brand(first)]) + r" \\"
        elif line.startswith(r" & \multicolumn{2}{c}{InternVL3}"):
            line = line[:-2].rstrip() + r" & \multicolumn{2}{c}{LLaVA-NeXT} \\"
        elif line.startswith(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"):
            line = line + r"\cmidrule(lr){8-9}"
        elif line.startswith("Method & Later & 8-turn"):
            line = line[:-2].rstrip() + r" & Later & 8-turn \\"
        elif line.startswith(r"\begin{tabular}{lrrrrrr}"):
            line = r"\begin{tabular}{lrrrrrrrr}"
        out.append(line)
    out = re.sub(r"\\label\{([^}]*)\}", lambda m: "\\label{" + m.group(1) + "_withlnx}", "\n".join(out))
    out = out.replace(r"\caption{Multi-turn comparison", r"\caption{Multi-turn comparison (LLaVA-NeXT added: VisionZip "
                      r"with the official per-crop selection; LLaVA-NeXT time-matched settings from its own sweep)", 1)
    assert out.count("LLaVA-NeXT} \\\\") == 1 and out.count("& Later & 8-turn") == 4
    assert all(l.count(" & ") == 8 for l in out.split("\n") if l.endswith(r"\\") and "cistack" in l), "row without LLaVA cells"
    open(os.path.join(OUT, "tab_multiturn_methods_abs_withlnx.tex"), "w").write(brand(out))
    print(f"  {OUT}/tab_multiturn_methods_abs_withlnx.tex")

    # ---------------- (3) completion (all-questions rule, as analyze_core T2)
    p("\n== (3) completion: later turns, every question but the image's first (vark), absolute x100")
    crow = []
    for d, dn in DATA:
        s = S[d]
        ol, fr = s["ol"], s["fr"]
        Lq = ol.index[ol.qidx > 0]
        j = fr.index.intersection(Lq)
        dif = ci(ol.anls.loc[j] - fr.anls.loc[j])
        crow.append([dn, str(len(j)), _abs(ol.dense.loc[j].mean() * 100), _abs(fr.anls.loc[j].mean() * 100),
                     _abs(ol.anls.loc[j].mean() * 100), ci_tex(dif)])
        p(f"  {dn:8s} later q {len(j):4d} Dense {ol.dense.loc[j].mean() * 100:5.1f} Frozen {fr.anls.loc[j].mean() * 100:5.1f} "
          f"Ours {ol.anls.loc[j].mean() * 100:5.1f} | Ours - Frozen {dif}")
    write_tab("tab_lnx_completion_abs.tex",
              ["Model", "Set", "Later q.", "Dense", "Frozen reuse", "Ours", r"Ours $-$ Frozen [95\%]"],
              [[MN if i == 0 else ""] + r for i, r in enumerate(crow)],
              r"LLaVA-NeXT: effect of the completion, later-turn absolute scores (official metric $\times$100) on the "
              r"same questions (every question but the image's first; same pool for all). Difference with an "
              r"image-bootstrap 95\% CI, bold when it excludes 0. Source: make\_lnx\_tables.py (lnx\_*\_acc).",
              "tab:lnx_completion_abs")
    insert_before_bottom("tab_completion_abs.tex", "tab_completion_abs_withlnx.tex",
                         [[MN if i == 0 else ""] + r for i, r in enumerate(crow)])

    # ---------------- (4) positions
    p("\n== (4) positions: original (lnx_<d>_acc, first fixed:1.0 / later fixed:0.25) vs renumbered (lnx_<d>_pos)")
    prow = []
    for i, (d, dn) in enumerate(DATA[:4]):
        A, B = rd(f"lnx_{d}_acc.csv"), rd(f"lnx_{d}_pos.csv")
        row = [MN if i == 0 else "", dn]
        txt = f"  {dn:8s}"
        for st, rule in (("first", "fixed:1.0"), ("later", "fixed:0.25")):
            a, b = vk(A, st, rule), vk(B, st, rule)
            j = a.index.intersection(b.index)
            dif = ci(a.anls.loc[j] - b.anls.loc[j])
            row += [_abs(a.dense.loc[j].mean() * 100), _abs(a.anls.loc[j].mean() * 100), _abs(b.anls.loc[j].mean() * 100),
                    ci_tex(dif)]
            txt += f" | {st} n {len(j)} Dense {a.dense.loc[j].mean() * 100:5.1f} Orig {a.anls.loc[j].mean() * 100:5.1f} " \
                   f"Ren {b.anls.loc[j].mean() * 100:5.1f} O-R {dif}"
        prow.append(row)
        p(txt)
    hdr = [r" & & \multicolumn{4}{c}{First turn (whole pool)} & \multicolumn{4}{c}{Later turns (25\%)} \\ "
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"Model & Set & Dense & Orig. & Ren. & O$-$R & Dense & Orig. & Ren. & O$-$R \\"]
    write_tab("tab_lnx_position_abs.tex", [], prow,
              r"LLaVA-NeXT: positions of the kept tokens, original (ours) vs.\ renumbered contiguously, on the same "
              r"pixel pool; first turn over the whole pool, later turns reading 25\%. Absolute scores (official metric "
              r"$\times$100) on the same questions; O$-$R with an image-bootstrap 95\% CI, bold when it excludes 0. "
              r"Source: make\_lnx\_tables.py (lnx\_*\_acc, lnx\_*\_pos).", "tab:lnx_position_abs",
              colspec="llrrrrrrrr", header=hdr)
    insert_before_bottom("tab_position_abs.tex", "tab_position_abs_withlnx.tex", prow)

    # ---------------- (5) schedules (lnx_lat)
    p("\n== (5) execution schedules, LLaVA-NeXT (lnx_lat, GPU 0 alone; ms medians over 40 images)")
    p(T.drop(columns="check").round(1).to_string(index=False))
    mean = T.mean(numeric_only=True)
    p(f"  first turn vs Dense (ratio of mean ms): Ours {mean['Dense first'] / mean['Ours first']:.2f}x, "
      f"Compute-all-first {mean['Dense first'] / mean['CAF first']:.2f}x, pool only {mean['Dense first'] / mean['Pool-only first']:.2f}x")
    p("  8-turn wait vs Ours: " + ", ".join(f"{m_} {mean[f'{m_} wait8'] / mean['Ours wait8']:.2f}x"
                                          for m_ in ("Dense", "CAF", "Frozen", "Re-prefill")))
    for c in T.check:
        p("  " + c)
    srow = []
    for _, r in T.iterrows():
        srow.append([r.set] + [f"{r[c]:.1f}" for c in ("Dense first", "CAF first", "Pool-only first", "Ours first",
                                                         "completion")]
                    + [f"{r[f'{m_} wait8']:.0f}" for m_ in ("Dense", "CAF", "Frozen", "Re-prefill", "Ours")])
    srow.append([r"\textit{mean}"] + [f"{mean[c]:.1f}" for c in ("Dense first", "CAF first", "Pool-only first",
                                                               "Ours first", "completion")]
                + [f"{mean[f'{m_} wait8']:.0f}" for m_ in ("Dense", "CAF", "Frozen", "Re-prefill", "Ours")])
    srow.append([r"\textit{vs.}"] + [f"{mean['Dense first'] / mean[c]:.2f}$\\times$" for c in
                                     ("Dense first", "CAF first", "Pool-only first", "Ours first")] + [""]
                + [f"{mean[f'{m_} wait8'] / mean['Ours wait8']:.2f}$\\times$" for m_ in ("Dense", "CAF", "Frozen", "Re-prefill", "Ours")])
    write_tab("tab_lnx_schedules.tex", [], srow,
              r"LLaVA-NeXT execution schedules (ms, medians over 40 images per set, GPU used alone). First turn: "
              r"Dense, Compute-all-first (pool, every token every layer), pool only, ours; completion runs between "
              r"turns. Estimated eight-turn wait = first turn + 7 median later turns (completion excluded); Frozen and "
              r"Re-prefill share our first turn. \textit{vs.}: first turn, Dense mean / method mean; wait, method "
              r"mean / ours mean. " + CLOCK + r"Source: make\_lnx\_tables.py (lnx\_*\_lat).",
              "tab:lnx_schedules", groups=[len(srow) - 2], colspec="lrrrrrrrrrr",
              header=[r" & \multicolumn{5}{c}{First turn and completion} & \multicolumn{5}{c}{Eight-turn wait} \\",
                      r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
                      r"Set & Dense & CAF & Pool only & Ours & Compl. & Dense & CAF & Frozen & Re-prefill & Ours \\"])

    # ---------------- (6) time matching
    p("\n== (6) time-matched settings (lnx_match.json; d = median paired first-turn difference, method - ours)")
    mrow = []
    for d, dn in DATA:
        e = S[d]["match"]
        mrow.append([dn, f"{e['ours_first_ms']:.1f}", f"{e['fastv']:.2f}", f"${e['fastv_d']:+.1f}$",
                     f"{e['pdrop']:.2f}", f"${e['pdrop_d']:+.1f}$", f"{e['vz']:.2f}", f"${e['vz_d']:+.1f}$",
                     f"${e['fastv_paper_d']:+.1f}$", f"${e['pdrop_paper_d']:+.1f}$"])
        p(f"  {dn:8s} ours {e['ours_first_ms']:.1f} ms | FastV {e['fastv']:.2f} ({e['fastv_d']:+.1f}) PDrop "
          f"{e['pdrop']:.2f} ({e['pdrop_d']:+.1f}) VZ {e['vz']:.2f} ({e['vz_d']:+.1f}) | paper d FastV "
          f"{e['fastv_paper_d']:+.1f} PDrop {e['pdrop_paper_d']:+.1f}")
    write_tab("tab_lnx_time_match.tex", [], mrow,
              r"LLaVA-NeXT time-matched settings: FastV keep share ($K=2$), PyramidDrop $\lambda$ (stages 8 / 16 / 24), "
              r"VisionZip per-crop budget (share of 576). $d$: median over 40 images of the paired first-turn time "
              r"difference (method $-$ ours, ms); matched when $|d|\le 5$\,ms. Last two columns: $d$ at the paper "
              r"settings (FastV keep 50\%, PyramidDrop $\lambda=0.5$). Source: pick\_lnx\_match.py (lnx\_match.json).",
              "tab:lnx_time_match", colspec="lrrrrrrrrr",
              header=[r" & Ours & \multicolumn{2}{c}{FastV} & \multicolumn{2}{c}{PyramidDrop} & "
                      r"\multicolumn{2}{c}{VisionZip} & \multicolumn{2}{c}{$d$ at paper setting} \\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
                      r"Set & ms & keep & $d$ & $\lambda$ & $d$ & budget & $d$ & FastV & PDrop \\"])
    # ---------------- (7) selection protocol rows (analyze_lnx_sel.py -> lnx_sel_result.txt, lnx_notes.md)
    insert_before_bottom("tab_selection_protocol.tex", "tab_selection_protocol_withlnx.tex", [
        [r"Pixel rule, $\tau=0.02$ (LLaVA-NeXT)",
         r"selection splits, 0.02 / 0.03 / 0.04 / 0.05 vs.\ no pool (28th); no $\tau$ met the $-1$-point rule "
         r"(0.02: $-0.87$ [$-1.97$, $+0.24$]), so the smallest loss was used"],
        [r"Selection layer $L$ = 22 (LLaVA-NeXT)",
         r"selection splits, $L$ 18 / 20 / 24 / 26 vs.\ 22 (28th), all within $\pm0.3$ points; the rule's smallest "
         r"$L$ is 18, kept at 22 (about 70\% of the depth, as for the other models)"]])
    t.to_csv("lnx_multiturn_rows.csv", index=False)
    mm.to_csv("lnx_multiturn_means.csv", index=False)
    open("lnx_tables_result.txt", "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
