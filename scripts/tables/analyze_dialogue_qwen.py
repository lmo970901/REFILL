#!/usr/bin/env python3
"""
Table 3 (dialogue evaluation, manuscript tables/tab_dialogue.tex and tab_dialogue_ci.tex) with Qwen2.5-VL rows
(2026-11-18). Reads dialog_eval.py outputs only:
  InternVL3 (fp32 eager)  dlgdoc_{doc,info}3_f32.csv, dlg_{vdgt,vdself,sci}3_f32.csv
  InternVL3.5             dlgdoc_{doc,info}35.csv,    dlg_{vdgt,vdself,sci}35.csv
  Qwen2.5-VL (fp32 eager) dlgdoc_{doc,info}q_f32.csv, dlg_{vdgt,vdself,sci}q_f32.csv
Scores x100, as make_paper_assets.tab_doc_dialogue_abs / tab_dialog_benchmarks:
  DocVQA / InfoVQA  ANLS of the later turns (turn >= 1), paired per (image, turn)
  VisDial           MRR over all rounds, history gt and self (the table shows self)
  SciGraphQA        per-answer CIDEr (sigma 6, idf from the file's references), BLEU-4, ROUGE-L, all turns
REFILL (= ours) - method: paired, bootstrap over images / dialogues / graphs, 2000 resamples, seed 0.
VisionZip rows are not used (the table has no VisionZip column).

    CUDA_VISIBLE_DEVICES="" python analyze_dialogue_qwen.py <out_dir>
writes <out_dir>/dialogue_qwen.csv, <out_dir>/tables/tab_dialogue.tex, tab_dialogue_ci.tex, and prints the
VisDial GT-history REFILL - frozen line.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
MODELS = [("InternVL3", "3", "_f32"), ("InternVL3.5", "35", ""), ("Qwen2.5-VL", "q", "_f32")]
METHODS = ["dense", "caf", "frozen", "ours_rt", "ours"]
NAME = {"dense": "Dense", "caf": "Compute-all-first", "frozen": "Frozen reuse", "ours_rt": "REFILL+recompute",
        "ours": "REFILL"}
B = 2000


def boot(d):
    """d: per-question differences indexed by (unit, turn); mean and image-bootstrap 95% CI"""
    g = d.groupby(level=0)
    s, c = g.sum().values, g.size().values
    rng = np.random.default_rng(0)
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(B))]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return d.mean(), lo, hi


def per_answer_scores(x):
    """analyze_dialog_pairs.per_answer_scores (CIDEr, ROUGE-L) + per-answer BLEU-4, as make_paper_assets"""
    import analyze_dialog_pairs as adp
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    x = adp.per_answer_scores(x)
    tk = PTBTokenizer()
    keys = list(range(len(x)))
    pred = tk.tokenize({i: [{"caption": p if isinstance(p, str) else ""}] for i, p in zip(keys, x.pred)})
    gold = tk.tokenize({i: [{"caption": str(g)}] for i, g in zip(keys, x.gold)})
    _, per = Bleu(4).compute_score(gold, pred, verbose=0)
    return x.assign(bleu4=np.asarray(per[3]) * 100)


def rows_for(x, model, bench, history, metric, val, mask=None):
    y = x if mask is None else x[mask]
    P = y[y.method.isin(METHODS)].pivot_table(index=["doc", "turn"], columns="method", values=val, aggfunc="first")
    out = []
    for k in METHODS:
        j = P[["ours", k]].dropna().index
        r = {"model": model, "benchmark": bench, "history": history, "metric": metric, "method": NAME[k],
             "score": P.loc[j, k].mean(), "n": len(j), "units": j.get_level_values(0).nunique()}
        if k == "ours":
            r.update(diff_vs_refill=np.nan, ci_lo=np.nan, ci_hi=np.nan)
        else:
            mu, lo, hi = boot(P.loc[j, "ours"] - P.loc[j, k])
            r.update(diff_vs_refill=mu, ci_lo=lo, ci_hi=hi)
        out.append(r)
    return out


def exists(f):
    return os.path.exists(f) or bool(parts(f))


def parts(f):
    """<name>_p0.csv, _p1.csv, ... : one run split over GPUs with dialog_eval.py --offset / --limit"""
    import glob
    return sorted(glob.glob(f[:-4] + "_p[0-9].csv"))


def load(f):
    x = pd.read_csv(f) if os.path.exists(f) else pd.concat([pd.read_csv(p) for p in parts(f)], ignore_index=True)
    return x.assign(doc=lambda y: y.doc.astype(str))


def collect():
    R, missing = [], []
    for mn, m, suf in MODELS:
        for d, dn in (("doc", "DocVQA"), ("info", "InfoVQA")):
            f = f"dlgdoc_{d}{m}{suf}.csv"
            if not exists(f):
                missing.append(f)
                continue
            x = load(f).assign(anls=lambda y: y.anls * 100)
            R += rows_for(x, mn, dn, "own", "ANLS", "anls", x.turn >= 1)
        for h, tag in (("own", "vdself"), ("gt", "vdgt")):
            f = f"dlg_{tag}{m}{suf}.csv"
            if not exists(f):
                missing.append(f)
                continue
            x = load(f).assign(rr=lambda y: y.rr * 100)
            R += rows_for(x, mn, "VisDial", h, "MRR", "rr")
        f = f"dlg_sci{m}{suf}.csv"
        if not exists(f):
            missing.append(f)
            continue
        x = load(f)
        fz = f"dlgvzo_sci{m}{suf}.csv"
        if os.path.exists(fz):
            # as make_paper_assets.tab_dialog_benchmarks: VisionZip rows from the official-merge rerun stay in the
            # frame while scoring (CIDEr idf over the whole file), then only the five methods are used
            z = load(fz)
            x = pd.concat([x[x.method != "vz"], z[z.method == "vz"]], ignore_index=True)
        x = per_answer_scores(x)
        for met, col in (("CIDEr", "cider"), ("BLEU-4", "bleu4"), ("ROUGE-L", "rouge")):
            R += rows_for(x, mn, "SciGraphQA", "own", met, col)
    return pd.DataFrame(R), missing


def f1(v):
    return f"{v:.1f}"


def signed(v, nd):
    return f"${v:+.{nd}f}$".replace("-", "-")


def ci_text(lo, hi):
    """one decimal as in the manuscript table; two when one decimal would hide the sign of a bound"""
    nd = 2 if (round(lo, 1) == 0 or round(hi, 1) == 0) else 1
    return f"[${lo:+.{nd}f}$, ${hi:+.{nd}f}$]"


def tex(T, with_ci):
    blocks = [("DocVQA", "(ANLS)", "own", "ANLS"), ("InfoVQA", "(ANLS)", "own", "ANLS"),
              ("VisDial", "(MRR)", "own", "MRR"), ("SciGraphQA", "(CIDEr)", "own", "CIDEr")]
    last = (r"\shortstack{REFILL $-$ frozen\\{[95\%]}}" if with_ci else r"REFILL $-$ frozen")
    lines = [r"\begin{table}[!tbp]", r"\centering",
             r"\caption{Dialogue evaluation with 95\% intervals.}" if with_ci else r"\caption{Dialogue evaluation.}",
             r"\label{tab:dialogue_ci}" if with_ci else r"\label{tab:dialogue}",
             r"\scriptsize\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Benchmark & Model & Dense & \shortstack{Compute-\\all-first} & \shortstack{Frozen\\reuse} & "
             r"\shortstack{REFILL+\\recompute} & REFILL & " + last + r" \\", r"\midrule"]
    for bi, (bn, unit, h, met) in enumerate(blocks):
        if bi == 2:
            lines.append(r"\midrule")
        elif bi:
            lines.append(r"\addlinespace")
        for i, (mn, _, _) in enumerate(MODELS):
            y = T[(T.benchmark == bn) & (T.history == h) & (T.metric == met) & (T.model == mn)].set_index("method")
            first = bn if i == 0 else (unit if i == 1 else "")
            if y.empty:
                lines.append(f"{first} & {mn} & " + " & ".join(["--"] * 6) + r" \\")
                continue
            cells = [f1(y.loc[NAME[k], "score"]) for k in METHODS]
            fz = y.loc["Frozen reuse"]
            d = signed(fz.diff_vs_refill, 2)
            if with_ci:
                d += " " + ci_text(fz.ci_lo, fz.ci_hi)
            lines.append(f"{first} & {mn} & " + " & ".join(cells) + f" & {d}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else None
    T, missing = collect()
    if missing:
        print("missing (rows left as --):", ", ".join(missing))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    show = T.copy()
    for c in ("score", "diff_vs_refill", "ci_lo", "ci_hi"):
        show[c] = show[c].round(2)
    print(show.to_string(index=False))
    gt = T[(T.benchmark == "VisDial") & (T.history == "gt") & (T.method == "Frozen reuse")]
    print("\nVisDial, ground-truth history, REFILL - frozen reuse (MRR x100, dialogue bootstrap 95%):")
    for _, r in gt.iterrows():
        print(f"  {r.model}: {r.diff_vs_refill:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]")
    if out:
        os.makedirs(os.path.join(out, "tables"), exist_ok=True)
        for f in ("dialogue_qwen.csv", "tables/tab_dialogue.tex", "tables/tab_dialogue_ci.tex"):
            if os.path.exists(os.path.join(out, f)):
                raise SystemExit(f"{out}/{f} exists: not overwritten")
        T[["model", "benchmark", "history", "metric", "method", "score", "diff_vs_refill", "ci_lo", "ci_hi",
           "n", "units"]].to_csv(os.path.join(out, "dialogue_qwen.csv"), index=False)
        open(os.path.join(out, "tables/tab_dialogue.tex"), "w").write(tex(T, False))
        open(os.path.join(out, "tables/tab_dialogue_ci.tex"), "w").write(tex(T, True))
        print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
