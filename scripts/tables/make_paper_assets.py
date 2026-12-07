#!/usr/bin/env python3
"""
LaTeX tables (booktabs) and vector figures for main.tex, in paper_assets/
(TASK_remaining.md 5). Every number is read from the result files by running
the analysis scripts themselves (their DataFrames, not their printed text).
Speed-ups are ratios of means (mean Dense ms / mean method ms; per set: the
set's Dense ms / method ms), as defined in CLAUDE.md.

    CUDA_VISIBLE_DEVICES="" python make_paper_assets.py
"""
import contextlib
import json
import io
import os
import re
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tradeoff_all  # noqa: E402

tradeoff_all.CI_DIGITS = 10   # CI bounds effectively unrounded; ci_tex rounds once
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "paper_assets"
SETS = ["DocVQA", "InfoVQA", "ChartQA", "TextVQA", "GQA", "POPE"]
MODELS = ["InternVL3", "InternVL3.5", "Qwen2.5-VL"]
DEPTH = {"InternVL3": 28, "InternVL3.5": 36, "Qwen2.5-VL": 28}
CUR_L = {"InternVL3": 20, "InternVL3.5": 26, "Qwen2.5-VL": 20}
# every latency caption says which clock the times are
CLOCK = (r"Times run until the answer is complete (decoding included), not to the first answer token "
         r"(TTFT). ")
# the method's name in every table, figure and caption (2026-10-29, manuscript: "REFILL" instead of "Ours").
# Applied to the finished text only (write_tab, save_fig, note); data keys such as "ours" in the analysis
# outputs are untouched. Possessive "Ours'" -> "REFILL's".
METHOD_NAME = "REFILL"


def brand(text):
    text = re.sub(r"\b[Oo]urs'(?=\s)", METHOD_NAME + "'s", text)
    return re.sub(r"\b[Oo]urs\b", METHOD_NAME, text)


plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})


def run(script, *argv):
    """run an analysis script as is (stdout swallowed) and return its globals"""
    old = sys.argv
    sys.argv = [script, *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            # scripts live next to this file; the working directory holds the result files
            path = script if os.path.exists(script) else os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
            return runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv = old


CI = re.compile(r"([+-]?\d+\.\d+)%?\s*\[\s*([+-]?\d+\.\d+)%?,\s*([+-]?\d+\.\d+)%?\]")


def ci_tex(s, bold_sig=True, pct=False, nd=2):
    """'+0.13 [ -0.52, +0.71]' -> '$+0.13$ {\\scriptsize[$-0.5$, $+0.7$]}', bold when the CI excludes 0.
    Bounds are shown to 1 decimal; when a bound would round to +-0.0 the whole cell is shown to 2
    decimals. The analysis scripts give the bounds unrounded (tradeoff_all.CI_DIGITS = 10), so the
    rounding happens here only once."""
    m = CI.search(str(s))
    if not m:
        return "--"
    v, lo, hi = (float(x) for x in m.groups())
    u = r"\%" if pct else ""
    near0 = any(abs(b) < 0.05 for b in (lo, hi))            # a bound that prints as +-0.0
    bd = 2 if near0 else 1
    vd = 2 if near0 else (1 if pct else nd)
    vs = f"{v:+.{vd}f}"
    sig = lo > 0 or hi < 0 or (m.group(3).strip().startswith("-") and hi == 0)
    core = (r"$\mathbf{" + vs + "}$" if bold_sig and sig else f"${vs}$") + u
    return core + r" {\scriptsize[$" + f"{lo:+.{bd}f}" + "$, $" + f"{hi:+.{bd}f}" + "$]}"


def num(v, f="{:.1f}"):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def sgn(v, f="{:+.2f}"):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else "$" + f.format(v) + "$"


CISTACK = r"\providecommand{\cistack}[2]{\begin{tabular}[t]{@{}r@{}}#1\\[-2pt]{\scriptsize #2}\end{tabular}}"
# the manuscript's own \cistack and \centering line (refill.zip 11-05), used with write_tab(ms=True)
CISTACK_MS = (r"\providecommand{\cistack}[2]{\renewcommand{\arraystretch}{1.3}\begin{tabular}[c]{@{}c@{}}#1"
              r"\\[-2pt]{\scriptsize #2}\end{tabular}}")
_CI_CELL = re.compile(r"^(.*?) \{\\scriptsize(\[.*\])\}$")


def cistack(cell):
    """ci_tex's '$v$ {\scriptsize[...]}' -> '\cistack{$v$}{[...]}' (the interval under the value)"""
    m = _CI_CELL.match(str(cell))
    return r"\cistack{" + m.group(1) + "}{" + m.group(2) + "}" if m else cell


def write_tab(name, cols, rows, caption, label, note=None, groups=None, colspec=None, resize=False,
              env="table", header=None, setup="", comment=None, ms=False, sep="3pt"):
    """booktabs table in the journal format (elsarticle, 390pt text width; manuscript_tables/): \small
    caption, then \scriptsize with \tabcolsep 3pt and the tabular inside adjustbox (max width=\linewidth),
    never \resizebox; every 95% CI cell as \cistack{value}{[interval]} (\providecommand at the top).
    rows: lists of cells; groups: row indices before which a \midrule goes; colspec: the column spec
    (default l l c c ...); header: the header lines to use instead of the single cols line; setup: extra
    commands after the size line (e.g. \renewcommand{\arraystretch}{0.82}). resize is ignored (kept for
    old calls). ms: the manuscript's layout (refill.zip 11-05): its \cistack, \centering\linespread{1}\selectfont,
    and a row whose first cell is None starts with '& ' (the first row of a group; see ms_groups)."""
    groups = set(groups or [])
    spec = colspec or ("l" * 2 + "c" * (len(cols) - 2))
    rows = [[cistack(c) for c in r] for r in rows]
    uses = any(r"\cistack{" in str(c) for r in rows for c in r)
    head = [r"% generated by make_paper_assets.py -- do not edit by hand"]
    cs = CISTACK_MS if ms else CISTACK
    if comment:                                    # the manuscript's own first line (tab_doc_dialogue_abs)
        lines, head = [comment] + ([cs] if uses else []), []
    else:
        lines = [cs] if uses else []
    lines += head + [r"\begin{" + env + "}[!tbp]", r"\centering\linespread{1}\selectfont" if ms else r"\centering",
                     r"\small", r"\caption{" + caption + "}", r"\label{" + label + "}",
                     r"\scriptsize\setlength{\tabcolsep}{" + sep + "}" + setup,
                                          r"\begin{adjustbox}{max width=\linewidth}",
                                          r"\begin{tabular}{" + spec + "}", r"\toprule"]
    lines += header if header else [" & ".join(cols) + r" \\"]
    lines.append(r"\midrule")
    for i, r in enumerate(rows):
        if i in groups:
            lines.append(r"\midrule")
        lines.append(("& " + " & ".join(str(c) for c in r[1:]) if r[0] is None else " & ".join(str(c) for c in r))
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        lines.append(r"\par\vspace{2pt}{\footnotesize " + note + "}")
    lines.append(r"\end{" + env + "}")
    with open(os.path.join(OUT, name), "w") as f:
        f.write(brand("\n".join(lines) + "\n"))
    print(f"  {OUT}/{name}")


def ms_groups(rows, starts, label=lambda mn: r"\grplabelC{" + mn + "}"):
    """manuscript layout of a model column: the group's first row starts with '& ' (None), the model name
    sits on the group's third row (label(mn)), every other row leaves the cell empty. starts: row index of
    each group's first row; the model name is read from that row's first cell."""
    for i0 in starts:
        mn = rows[i0][0]
        rows[i0][0] = None
        rows[i0 + 2][0] = label(mn)
    return rows


def downsample_images(fig, dpi=300):
    """after the layout is fixed: every photograph (AxesImage) resampled to the size it is drawn at,
    at `dpi` (Lanczos), its extent kept so overlays stay where they were. Returns
    [(axes title, original WxH, new WxH)]"""
    from PIL import Image
    fig.canvas.draw()
    out = []
    for ax in fig.axes:
        bb = ax.get_window_extent()
        aw, ah = bb.width / fig.dpi, bb.height / fig.dpi           # axes size in inches
        for im in ax.get_images():
            a = np.asarray(im.get_array())
            H, W = a.shape[:2]
            sc = min(aw / W, ah / H)                               # inches per pixel as drawn
            tw, th = max(1, int(round(W * sc * dpi))), max(1, int(round(H * sc * dpi)))
            if tw >= W:
                out.append((ax.get_title().replace("\n", " "), f"{W}x{H}", f"{W}x{H}"))
                continue
            u8 = (np.clip(a, 0, 1) * 255).round().astype(np.uint8) if a.dtype.kind == "f" else a.astype(np.uint8)
            small = np.asarray(Image.fromarray(u8).resize((tw, th), Image.LANCZOS))
            ext = im.get_extent()
            im.set_data(small)
            im.set_extent(ext)
            out.append((ax.get_title().replace("\n", " "), f"{W}x{H}", f"{tw}x{th}"))
    return out


def save_fig(fig, name, pdf_dpi=None):
    """pdf_dpi: for figures with photographs (drawn with interpolation='none', so the PDF embeds the
    image array at its own resolution; pdf_dpi sets the resolution of anything else rasterized)"""
    import matplotlib.text as mtext
    for t in fig.findobj(mtext.Text):              # titles, axis labels, legends, annotations, ticks
        if t.get_text():
            t.set_text(brand(t.get_text()))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight",
                    dpi=200 if ext == "png" else pdf_dpi)
    plt.close(fig)
    print(f"  {OUT}/{name}.pdf (+ .png)")


# ------------------------------------------------------------ schedule pairs
def tab_schedule_pairs():
    t = pd.concat([run("analyze_core.py")["T1"], run("analyze_core.py", "--qwen")["T1"]])
    rows, grp, last = [], [], None
    for _, r in t.iterrows():
        new = r.model != last
        if new and last is not None:
            grp.append(len(rows))
        last = r.model
        sav = float(str(r.saving).rstrip("%"))
        rows.append([r.model if new else "", r.set,
                     f"{sav:.1f}\\%", ci_tex(r["(4)-(2) first"]), num(r["compl. ms"]),
                     ci_tex(r["dialog +"], bold_sig=False, pct=True).split(" {")[0]])   # GPU %, value only
    # as edited in the manuscript (refill.zip 11-05): GPU (+ms) column and the GPU-% intervals dropped
    write_tab("tab_schedule_pairs.tex",
              ["Model", "Set", r"First resp.\ $\downarrow$", r"$\Delta$acc.", r"Compl.\ (ms)", r"GPU (+\%)"],
              ms_groups(rows, [0] + grp),
              r"Ours against compute-all-first on the same retained pool. Accuracy differences are Ours minus "
              r"compute-all-first (points); brackets give 95\% confidence intervals. First-response reduction and "
              r"GPU-time increases use compute-all-first as the reference. Evaluated on 150 images per task, every "
              r"question as a first turn.",
              "tab:schedule_pairs", groups=grp, setup=r"\renewcommand{\arraystretch}{0.82}", ms=True)


# ------------------------------------------------------------ main table
METHODS = [("dense", "Dense"), ("K=0 50%", "Compute-all-first 50\\%"), ("K=0 70%", "Compute-all-first 70\\%"),
           ("SparseVILA 50%", "SparseVILA 50\\%"), ("SparseVILA 70%", "SparseVILA 70\\%"),
           ("CLS 70% design", "CLS 70\\% design"), ("ours", r"\textbf{Ours}")]
# row names of the _abs main tables as edited in the manuscript (10-29): the vision-score (VS) pool named
METHODS_ABS = [("dense", "Dense"), ("K=0 50%", "Compute-all-first, VS 50\\%"),
               ("K=0 70%", "Compute-all-first, VS 70\\%"), ("SparseVILA 50%", "SparseVILA 50\\%"),
               ("SparseVILA 70%", "SparseVILA 70\\%"), ("CLS 70% design", "Ours, VS 70\\% pool"),
               ("ours", r"\textbf{Ours}")]


def tab_main_full():
    s = pd.DataFrame(run("analyze_main.py", "--k-later", "0.25", "--qwen-ours", "qpv")["summary"])
    rows, grp = [], []
    for mn in MODELS:
        g = s[s.model == mn].groupby("method", sort=False)[["first", "later", "first_ms"]].mean()
        dense_ms = g.loc["dense", "first_ms"]
        if rows:
            grp.append(len(rows))
        for i, (k, lab) in enumerate(METHODS):
            if k not in g.index:
                continue
            r = g.loc[k]
            per = s[(s.model == mn) & (s.method == k)].set_index("set").first_ms
            dn = s[(s.model == mn) & (s.method == "dense")].set_index("set").first_ms
            sp = dn / per
            rows.append([mn if i == 0 else "", lab,
                         "--" if k == "dense" else sgn(r["first"]), "--" if k == "dense" else sgn(r["later"]),
                         num(r.first_ms), "1.00$\\times$" if k == "dense" else f"{dense_ms / r.first_ms:.2f}$\\times$",
                         "--" if k == "dense" else f"{sp.min():.2f}--{sp.max():.2f}$\\times$"])
    write_tab("tab_main_full.tex",
              ["Model", "Method", "First turn", "Later turns", "First-turn ms", r"$\times$ Dense", "per set"],
              rows,
              r"Main comparison, mean over six holdout sets. Accuracy in points vs.\ Dense on the same "
              r"questions (first turn: each image's first question; later turns: the rest; later "
              r"turns read 25\% of the image tokens). First-turn time: median over 40 images per set, "
              r"then the mean over sets; $\times$ Dense is the ratio of the mean times, the last "
              r"column the range of the per-set ratios. Compute-all-first and SparseVILA use a [CLS] pool of "
              r"the stated size; SparseVILA is our reimplementation.",
              "tab:main_full", groups=grp)


# ------------------------------------------------------------ VisionZip
def tab_visionzip():
    g = run("analyze_vz_all.py")
    rows, grp = [], []
    for i, r in enumerate(g["rows"]):
        if i and r["model"] != g["rows"][i - 1]["model"]:
            grp.append(len(rows))
        st = "matched" if r.get("status") == "matched" else "not matched"
        rows.append([r["model"] if i == 0 or r["model"] != g["rows"][i - 1]["model"] else "", r["set"],
                     f"{r['keep']:.2f}", f"${r['d_ms']:+.1f}$", sgn(r["vz_acc"]), sgn(r["ours_acc"]),
                     ci_tex(r["ours-vz [95% CI]"]), st])
    write_tab("tab_visionzip.tex",
              ["Model", "Set", "VZ keep", "$d$ (ms)", "VisionZip", "Ours", r"Ours $-$ VZ [95\%]", "Time match"],
              rows,
              r"VisionZip at the budget whose first-turn time matches ours. $d$: median over images "
              r"of the paired first-turn time difference (VisionZip $-$ ours); matched when "
              r"$|d|\le 5$\,ms. Accuracy: first turn, points vs.\ Dense; difference with an "
              r"image-bootstrap 95\% CI, bold when it excludes 0. POPE: no budget matched (closest shown).",
              "tab:visionzip", groups=grp)
    return g


# ------------------------------------------------------------ selection protocol
def tab_selection_protocol():
    """which data each setting was chosen on (run records; archive/logs, archive/sh, CLAUDE.md,
    remaining_result.md), the journal version of manuscript_tables/: two columns (setting / chosen on), the
    long explanations in the caption, the settings fixed after looking at held-out results marked $\dagger$"""
    with open(os.path.join(OUT, "tab_selection_protocol.tex"), "w") as f:
        f.write(SELECTION_PROTOCOL_TEX)
    print(f"  {OUT}/tab_selection_protocol.tex")


SELECTION_PROTOCOL_TEX = r"""% condensed for the journal text width; content from make_paper_assets.py (tab_selection_protocol)
\begin{table}[!tbp]
\centering
\footnotesize
\caption{Which data each setting was chosen on, from the run records (dates in October). Every setting was fixed on selection data except the two marked $\dagger$, which were set after looking at held-out results and are reported as such: the later-turn budget, simplified after a held-out sensitivity in which 25--55\% were indistinguishable, and the resolution correction, introduced after small-image failures on the GQA / POPE evaluation images and re-checked on 248 GQA and 350 POPE images not used in any evaluation (significantly better in 3 of 8 comparisons, never worse; Section~\ref{sec:rule}).}
\label{tab:selection_protocol}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.34\linewidth}>{\raggedright\arraybackslash}p{0.58\linewidth}}
\toprule
Setting & Chosen on \\
\midrule
Pixel rule, $\tau=0.04$ (InternVL) & DocVQA confirmation / lockbox splits, variation .03/.04/.05 vs.\ background colour (14th); checked on held-out documents afterwards \\
$3\times3$ neighbours, thumbnail kept & in the rule from the start; $+0.4$ to $+1.3$ points vs.\ the same number of top-variation tokens on DocVQA confirmation / lockbox (14th) \\
Resolution correction $s$$^\dagger$ & GQA / POPE evaluation images (15th); re-checked on unused images \\
First-turn budget 25\% & DocVQA / InfoVQA selection splits, 10--35\% (flat over 15--35\%) (12th) \\
Later-turn budget 40\% $\to$ 25\%$^\dagger$ & held-out sensitivity \\
Selection layer $L$ = 20 / 26 / 20 & selection splits, $L$ sweep (20th); about 70\% of the depth in every model \\
Pixel rule, $\tau=0.03$ (Qwen2.5-VL) & selection splits, 0.01--0.04 (16th) \\
Qwen scoring block 7 & OCR development split, blocks 7 / 15 / 23 / 31 (4th); used only by the [CLS]-pool baseline \\
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""


# ------------------------------------------------------------ public baselines
def tab_appendix_public():
    g = run("analyze_public.py")
    s = pd.DataFrame(g["rows"])
    rows, grp = [], []
    names = {"fastervlm": "FasterVLM", "vispruner": "VisPruner", "divprune": "DivPrune", "visionzip": "VisionZip"}
    for mn in [m for m in MODELS if m in set(s.model)]:
        t = s[s.model == mn]
        if rows:
            grp.append(len(rows))
        rows.append([mn, r"\textbf{Ours}", "--", sgn(t.ours_acc.groupby(t.set).first().mean()),
                     num(t.ours_first_ms.groupby(t.set).first().mean())])
        for q in ("fastervlm", "vispruner", "divprune"):
            for k, u in t[t.method == q].groupby("keep"):
                rows.append(["", names[q], f"{k:.2f}", sgn(u.acc.mean()), num(u.first_ms.mean())])
    write_tab("tab_appendix_public.tex", ["Model", "Method", "Keep", "First-turn acc.", "First-turn ms"], rows,
              r"Other question-agnostic pruning methods at fixed keep ratios (mean over six holdout "
              r"sets; accuracy in points vs.\ Dense, first turn; time: per-set medians over 40 images, "
              r"then the mean; all times, ours included, from the same runs of this comparison).", "tab:appendix_public", groups=grp)


# ------------------------------------------------------------ sessions per set
SCHED = ["Dense", "Compute-all-first", "Re-prefill", "Re-prefill +enc", "Frozen reuse", "Ours"]


def dialogue():
    return run("analyze_dialogue_turns.py")["t"]


def tab_session_perdata(t):
    rows, grp = [], []
    for mn in MODELS:
        if rows:
            grp.append(len(rows))
        for i, dn in enumerate(SETS):
            u = t[(t.model == mn) & (t.set == dn)].set_index("method")
            rows.append([mn if i == 0 else "", dn] +
                        [f"{u.loc[m, 'wait n=4']:.0f} / {u.loc[m, 'wait n=8']:.0f}" for m in SCHED])
    write_tab("tab_session_perdata.tex", ["Model", "Set"] + SCHED, rows,
              r"Waiting time of a standard 4-turn / 8-turn session per set (ms; first turn + $(n-1)\times$ "
              r"later turn, per-turn medians over 40 images, completion not included). " + CLOCK,
              "tab:session_perdata", groups=grp)


def tab_session(t):
    """8-turn standard session per schedule, model means over the six sets (analyze_dialogue_turns.py,
    accuracy on analyze_main's questions = the main table's split since 2026-10-27)"""
    num = ["first", "later", "compl", "wait n=8", "acc first", "acc later"]
    m = t.groupby(["model", "method"], sort=False)[num].mean()
    rows, grp = [], []
    for mn in MODELS:
        if rows:
            grp.append(len(rows))
        ow = m.loc[(mn, "Ours"), "wait n=8"]
        for i, me in enumerate(s_ for s_ in SCHED if s_ != "Re-prefill +enc"):   # +enc row dropped (11-05)
            r = m.loc[(mn, me)]
            rows.append([mn if i == 0 else "", r"\textbf{Ours}" if me == "Ours" else me,
                         f"{r['first']:.0f}", f"{r['later']:.0f}", f"{r['compl']:.0f}" if me == "Ours" else "--",
                         f"{r['wait n=8']:.0f} ({r['wait n=8'] / ow:.2f}$\\times$)",
                         "$0.00$" if me == "Dense" else f"${r['acc first']:+.2f}$",
                         "$0.00$" if me == "Dense" else f"${r['acc later']:+.2f}$"])
    write_tab("tab_session.tex",
              ["Model", "Schedule", "First (ms)", "Later (ms)", "Compl. (ms)", "8-turn wait (ms, $\\times$Ours)",
               r"First $\Delta$acc.", r"Later $\Delta$acc."], ms_groups(rows, [0] + grp, label=lambda mn: mn),
              r"Estimated eight-turn session per schedule on the main independent-question split: first-turn time "
              r"plus seven median later-turn times, with completion hidden between turns. Accuracy columns are "
              r"differences from dense in points (six-task means).",
              "tab:session", groups=grp, colspec="llcccccc", ms=True)


# ------------------------------------------------------------ figures
def _vz_official_detail():
    """figure 7 with VisionZip's official contextual merge (2026-11-03): accuracy vzoc_<d><m>_acc (budgets
    0.3-0.9) and vzo_<d><m>_acc (the time-matched budget), first-turn time from qab_tm_<d><m> (official merge,
    REFILL pv_bg_L* in the same run). Accuracy vs Dense on every question as a first turn: VisionZip against
    the fastv_inllm Dense of mt_<d><m>_base on the same questions, REFILL = mt25_<d><m>_ours first turn minus its
    dense column on those questions. None while any vzoc file is missing."""
    rows = []
    for m, mn in (("3", "InternVL3"), ("35", "InternVL3.5")):
        for d, dn in zip(("doc", "info", "chart", "text", "gqa", "pope"), SETS):
            fs = [f for f in (f"vzoc_{d}{m}_acc.csv", f"vzo_{d}{m}_acc.csv") if os.path.exists(f)]
            if not os.path.exists(f"vzoc_{d}{m}_acc.csv"):
                return None
            Z = pd.concat([pd.read_csv(f) for f in fs]).assign(doc=lambda y: y.doc.astype(str))
            b = pd.read_csv(f"mt_{d}{m}_base.csv").assign(doc=lambda y: y.doc.astype(str))
            dense = b[b.variant == "no_prune"].drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).anls
            O = pd.read_csv(f"mt25_{d}{m}_ours.csv").assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(
                ["doc", "question", "stage", "rule"])
            of = O[(O.stage == "first") & (O.rule == "fixed:0.25")].set_index(["doc", "question"])
            T = pd.read_csv(f"qab_tm_{d}{m}.csv")
            T = T[T.stage == "first"]
            pv = [v for v in T.variant.unique() if v.startswith("pv_bg_L")][0]
            ours_ms = T[T.variant == pv].ms.median()
            for r, z in Z[Z.variant == "qa_visionzip"].groupby("keep_ratio"):
                t = T[(T.variant == "qa_visionzip") & np.isclose(T.ratio, r)]
                if not len(t):
                    continue
                z = z.drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).anls
                j = z.index.intersection(dense.index).intersection(of.index)
                rows.append({"model": mn, "set": dn, "r": round(float(r), 2), "vz_ms": t.ms.median(),
                             "vz_acc": (z.loc[j] - dense.loc[j]).mean() * 100, "ours_ms": ours_ms,
                             "ours_acc": (of.anls.loc[j] - of.dense.loc[j]).mean() * 100, "n": len(j),
                             "has_acc": True})
    return pd.DataFrame(rows)


def fig_vz_tradeoff(g):
    D = _vz_official_detail()
    if D is None:                          # earlier merge (pub / pub2 / vzm / vzm2), until vzoc_* exist
        D = pd.DataFrame(g["detail"])
        D = D[D.has_acc]
    else:
        D.to_csv(os.path.join(OUT, "fig_vz_tradeoff_points.csv"), index=False)
    fig, axs = plt.subplots(2, 6, figsize=(10, 3.6))
    for i, mn in enumerate(["InternVL3", "InternVL3.5"]):
        for j, dn in enumerate(SETS):
            ax = axs[i, j]
            u = D[(D.model == mn) & (D.set == dn)].sort_values("r").drop_duplicates("r", keep="last")
            ax.plot(u.vz_ms, u.vz_acc, "o-", ms=2.5, lw=1, color="tab:gray", label="VisionZip")
            ax.plot(u.ours_ms.median(), u.ours_acc.mean(), "*", ms=9, color="tab:red", label="Ours")
            ax.set_title(f"{mn} {dn}", fontsize=7)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("first-turn acc. vs Dense", fontsize=6)
            if i == 1:
                ax.set_xlabel("first-turn ms", fontsize=6)
    axs[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig_vz_tradeoff")


def fig_session(t):
    m = t.groupby(["model", "method"], sort=False)[["wait n=8", "acc later"]].mean().reset_index()
    style = {"Dense": ("s", "tab:gray"), "Compute-all-first": ("^", "tab:blue"),
             "Re-prefill": ("v", "tab:orange"), "Re-prefill +enc": ("v", "tab:brown"),
             "Frozen reuse": ("x", "tab:purple"), "Ours": ("*", "tab:red")}
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, mn in zip(axs, MODELS):
        u = m[m.model == mn]
        for _, r in u.iterrows():
            mk, c = style[r.method]
            ax.plot(r["wait n=8"], r["acc later"], mk, color=c, ms=8 if r.method == "Ours" else 6,
                    label=r.method)
        ax.axhline(0, lw=0.5, color="k", ls=":")
        ax.set_title(mn)
        ax.set_xlabel("8-turn waiting time (ms)")
        # Ours and Compute-all-first sit almost on top of each other: zoomed inset with labels
        near = u[u.method.isin(["Ours", "Compute-all-first", "Dense"])]
        x0, x1 = near["wait n=8"].min(), near["wait n=8"].max()
        y0, y1 = near["acc later"].min(), near["acc later"].max()
        px, py = (x1 - x0) * 0.25 + 5, (y1 - y0) * 0.35 + 0.05
        ins = ax.inset_axes([0.42, 0.18, 0.5, 0.45])
        for _, r in near.iterrows():
            mk, c = style[r.method]
            ins.plot(r["wait n=8"], r["acc later"], mk, color=c, ms=7 if r.method == "Ours" else 5)
            ins.annotate({"Compute-all-first": "CAF"}.get(r.method, r.method), (r["wait n=8"], r["acc later"]),
                         textcoords="offset points", xytext=(4, -9 if r.method == "Ours" else 4), fontsize=5.5,
                         color=c)
        ins.set_xlim(x0 - px, x1 + px)
        ins.set_ylim(y0 - py, y1 + py)
        ins.tick_params(labelsize=5)
        ins.axhline(0, lw=0.4, color="k", ls=":")
        ax.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.6)
    axs[0].set_ylabel("later-turn acc. vs Dense (points)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6.5, frameon=False, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, "fig_session")


def fig_lsweep():
    g = run("analyze_lsweep.py", "--lat")
    load, lower_bound, lat_means = g["load"], g["lower_bound"], g["lat_means"]
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
    for (m, mn, Lc), c in zip(g["MODELS"], ["tab:blue", "tab:green", "tab:red"]):
        pooled = {}
        for d, dn in g["ACC_SETS"]:
            files = {int(f.split("_L")[1][:-4]): f for f in os.listdir(".")
                     if f.startswith(f"lsw_{d}{m}_L") and f.endswith(".csv")}
            if Lc not in files:
                continue
            ref = load(files[Lc])
            for L, f in files.items():
                y = load(f)
                j = y.index.intersection(ref.index)
                dd = y.anls.loc[j] - ref.anls.loc[j]
                dd.index = pd.MultiIndex.from_tuples([(dn,) + k for k in dd.index])
                pooled.setdefault(L, []).append(dd)
        Ls = sorted(L for L in pooled if len(pooled[L]) == len(g["ACC_SETS"]))
        st = [lower_bound(pd.concat(pooled[L])) for L in Ls]
        x = np.array(Ls) / DEPTH[mn]
        mu = np.array([s_[0] for s_ in st])
        axs[0].errorbar(x, mu, yerr=[mu - [s_[1] for s_ in st], [s_[2] for s_ in st] - mu],
                        fmt="o-", ms=3, lw=1, capsize=2, color=c, label=f"{mn} (L={Lc})")
        lm = lat_means(m)
        xl = np.array(lm.index) / DEPTH[mn]
        axs[1].plot(xl, lm["first"], "o-", ms=3, lw=1, color=c, label=mn)
        axs[2].plot(xl, lm["compl"], "o-", ms=3, lw=1, color=c, label=mn)
        for ax in axs:
            ax.axvline(Lc / DEPTH[mn], color=c, lw=0.6, ls=":")
    axs[0].axhline(-1, color="k", lw=0.5, ls="--")
    axs[0].annotate("$-1$ pt", xy=(0.02, -1), xycoords=("axes fraction", "data"), xytext=(0, -8),
                    textcoords="offset points", fontsize=6.5)
    axs[0].set_ylabel("first-turn acc., L $-$ current L")
    axs[0].set_title("selection sets (95% CI)")
    axs[1].set_ylabel("first-turn ms (holdout)")
    axs[2].set_ylabel("completion ms (holdout)")
    for ax in axs:
        ax.set_xlabel("L / depth")
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig_lsweep")


def tab_doc_dialogue():
    """dlgdoc_*: later-turn paired differences (analyze_dlgdoc.py) and, per turn, Ours - Frozen with
    the overlap of Ours' selection with the first question's"""
    g = run("analyze_dlgdoc.py")
    order = {"InternVL3": 0, "InternVL3.5": 1}
    t4 = pd.DataFrame(g["rows4"]).sort_values("model", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)
    t3 = pd.DataFrame(g["rows3"]).sort_values("model", key=lambda c: c.map(order), kind="stable")
    rows, grp = [], []
    for i, r in t4.iterrows():
        if i and r.model != t4.model[i - 1]:
            grp.append(len(rows))
        rows.append([r.model if i == 0 or r.model != t4.model[i - 1] else "", r.set,
                     ci_tex(r["Ours - Frozen, history (this run)"]), ci_tex(r["Ours - Frozen, no history (core_124 vs core_3)"]),
                     ci_tex(r["Ours - CAF"]), ci_tex(r["Ours - Ours+recompute"]), ci_tex(r["Ours - VZ"]),
                     f"{r['overlap Ours later/first sel %']:.0f}\\%"])
    write_tab("tab_doc_dialogue.tex",
              ["Model", "Set", r"Ours $-$ Frozen", r"Ours $-$ Frozen (no hist.)", r"Ours $-$ CAF", r"Ours $-$ Ours+recomp.",
               r"Ours $-$ VisionZip", "Overlap"], rows,
              r"Document dialogues: DocVQA / InfoVQA holdout sessions (150 images, up to 8 turns) with each "
              r"method's own answers as history. Later-turn ANLS differences in points, paired per image, "
              r"image-bootstrap 95\% CI, bold when it excludes 0. \emph{No history}: the same questions as "
              r"independent turns (Section~\ref{sec:sched}). Overlap: share of Ours' later-turn selection also chosen by "
              r"the first question (Frozen: 100\% by construction).", "tab:doc_dialogue", groups=grp)
    # tab_doc_dialogue_turns: dropped from the manuscript (same content as fig_doc_dialogue), no longer written


def fig_doc_dialogue(min_q=30, reps=2000):
    """dlgdoc_*: per turn index 1..7, (left) Ours - Frozen on later-turn ANLS with a bootstrap 95% CI
    (one question per image per turn), (right) share of Ours' later-turn selection that the first
    question also chose; points with fewer than min_q questions drawn faint"""
    style = {("3", "doc"): ("tab:blue", "-", "o"), ("3", "info"): ("tab:blue", "--", "s"),
             ("35", "doc"): ("tab:green", "-", "o"), ("35", "info"): ("tab:green", "--", "s")}
    names = {"3": "InternVL3", "35": "InternVL3.5", "doc": "DocVQA", "info": "InfoVQA"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0))
    rng = np.random.default_rng(0)
    for (m, d), (c, ls, mk) in style.items():
        f = f"dlgdoc_{d}{m}.csv"
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
        P = x.pivot_table(index=["doc", "turn"], columns="method", values="anls", aggfunc="first")
        ts, mu, lo, hi, ns, ov = [], [], [], [], [], []
        for t in range(1, 8):
            if t not in P.index.get_level_values("turn"):
                continue
            dd = ((P.xs(t, level="turn")["ours"] - P.xs(t, level="turn")["frozen"]) * 100).dropna().values
            b = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(reps)]
            ts.append(t); mu.append(dd.mean()); ns.append(len(dd))
            lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
            ov.append(x[(x.method == "ours") & (x.turn == t)].overlap_first.mean() * 100)
        ts, mu, lo, hi, ns, ov = map(np.array, (ts, mu, lo, hi, ns, ov))
        lab = f"{names[m]} {names[d]}"
        off = {"3": -0.09, "35": 0.09}[m] + {"doc": -0.03, "info": 0.03}[d]     # avoid overlapping bars
        for ax, y in ((axs[0], mu), (axs[1], ov)):
            ax.plot(ts + (off if ax is axs[0] else 0), y, ls=ls, color=c, lw=1.2, label=lab)
        for t, y, l_, h_, n in zip(ts, mu, lo, hi, ns):
            a_ = 1.0 if n >= min_q else 0.3
            axs[0].errorbar(t + off, y, yerr=[[y - l_], [h_ - y]], fmt=mk, ms=4, color=c, alpha=a_, capsize=2, lw=1)
        for t, y, n in zip(ts, ov, ns):
            axs[1].plot(t, y, mk, ms=4, color=c, alpha=1.0 if n >= min_q else 0.3)
    axs[0].axhline(0, color="k", lw=0.5, ls=":")
    axs[0].set_ylabel("Ours $-$ Frozen, ANLS (points)")
    axs[0].set_title("later-turn accuracy gain of completion (95% CI)")
    axs[1].set_ylabel("Ours' selection also chosen\nby the first question (%)")
    axs[1].set_title("overlap with the first turn's selection")
    axs[1].axhline(100, color="0.5", lw=1, ls="--")
    axs[1].text(7.2, 100, "Frozen (100%)", color="0.4", fontsize=6.5, va="center", ha="right",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    for ax in axs:
        ax.set_xlabel("turn index (1 = second question)")
        ax.set_xticks(range(1, 8))
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.07, f"faint points: fewer than {min_q} questions at that turn", ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_fig(fig, "fig_doc_dialogue")


# ------------------------------------------------------------ pool figures
def _overlay(ax, rgb, keep, ctx=None, title=None):
    """the tiled image with removed token cells (28 x 28 px) greyed out;
    ctx: cells outlined as VisionZip contextual (merged) targets"""
    H, W = rgb.shape[:2]
    cell = H // keep.shape[0]
    up = np.kron(keep, np.ones((cell, cell), dtype=bool))[:H, :W]
    img = rgb.astype(float) / 255
    img[~up] = 0.55 + 0.1 * img[~up]                     # grey, faint trace of the image
    ax.imshow(img, interpolation="none")              # embed the tile image at its own resolution
    if ctx is not None:
        ys, xs = np.nonzero(ctx)
        ax.scatter((xs + 0.5) * cell, (ys + 0.5) * cell, s=0.08, c="tab:orange", marker="s", lw=0, alpha=0.45)
    ax.set_xticks([])
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    if title:
        ax.set_title(title, fontsize=6.5)


def fig_scale_examples():
    """illustration: the tokens kept without and with the resolution correction s
    on GQA / POPE images outside every evaluation (data: pool_examples.py scale)"""
    meta_f = os.path.join(OUT, "data", "scale_examples.json")
    if not os.path.exists(meta_f):
        print("  fig_scale_examples: run pool_examples.py scale first")
        return
    meta = json.load(open(meta_f))
    P = meta["picked"]
    fig, axs = plt.subplots(len(P), 3, figsize=(7.0, 2.05 * len(P)))
    for row, c in zip(np.atleast_2d(axs), P):
        z = np.load(os.path.join(OUT, "data", f"scale_{c['set']}_{c['doc']}.npz"))
        row[0].imshow(z["orig"], interpolation="none")
        row[0].set_xticks([])
        row[0].set_yticks([])
        for s_ in row[0].spines.values():
            s_.set_visible(False)
        w, h = c["orig_size"]
        row[0].set_title(f"original ({w}x{h})", fontsize=7)
        _overlay(row[1], z["rgb"], z["keep_nos"], title=f"without s: {c['pool_nos_mask']:.0%} of tokens kept")
        _overlay(row[2], z["rgb"], z["keep_s"], title=f"with s: {c['pool_s_mask']:.0%} of tokens kept")
    fig.tight_layout()
    print("  photos (original -> 300 dpi at panel size):", downsample_images(fig, 300))
    save_fig(fig, "fig_scale_examples", pdf_dpi=300)
    ex = "; ".join(f"{c['set'].upper()} {c['doc']}: {c['pool_nos']:.1%} -> {c['pool_s']:.1%} ({c['diff'] * 100:+.1f} points)"
                   for c in P)
    by = "; ".join(f"{d.upper()} {v['nos']:.1%} / {v['s']:.1%}" for d, v in meta["mean_pool_by_set"].items())
    note("fig_scale_examples",
         f"Illustration only (no accuracy shown). Selection: all {meta['n_images']} GQA / POPE images not used in any "
         f"evaluation (gqa_unused {meta['n_by_set'].get('gqa')}, pope_unused {meta['n_by_set'].get('pope')}), sorted "
         f"by the share of tokens kept with s minus without s (rule grads:0.04 vs grad:0.04, the shares of the s "
         f"re-check runs sck_<set>3_s / _nos, the same for both InternVL models); the top 3, an image of the same "
         f"scene as one already taken skipped (average hash of a 16x16 greyscale copy within 20 of 256 bits; "
         f"{len(meta['skipped_same_scene'])} skipped). The three: {ex}. Mean share kept over all "
         f"{meta['n_images']} images: without s {meta['mean_pool_nos']:.1%}, with s {meta['mean_pool_s']:.1%} "
         f"(per set, without / with: {by}). These are the largest differences, not typical ones. Grey cells: tokens "
         f"(28x28 px on the tile grid) removed before the ViT; middle and right panels show the 448-px tiles the "
         f"model sees (the thumbnail, always kept, is not drawn); the percentage is the share of all image tokens "
         f"kept, thumbnail included.")


def fig_adaptive_pool_left():
    """fig_adaptive_pool with the left panel only (per-task pool share), as fig_adaptive_pool_left (2026-11-05)"""
    fig_adaptive_pool(left_only=True)


def fig_adaptive_pool(left_only=False):
    """left: per-image pool share per holdout set (InternVL pixel rule) with the
    time-matched VisionZip budgets; right: low / high pool examples of DocVQA and
    InfoVQA, ours vs VisionZip on the same image (data: pool_examples.py adaptive).
    left_only: the left panel alone, saved as fig_adaptive_pool_left"""
    names = dict(zip(["doc", "info", "chart", "text", "gqa", "pope"], SETS))
    pf, rows_csv = {}, []
    for d, dn in names.items():
        for m, mn, f in (("3", "InternVL3 / InternVL3.5", f"mt25_{d}3_ours.csv"),
                         ("q", "Qwen2.5-VL", f"qpv_{d}q_ours.csv")):
            x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)).groupby("doc").pool_frac.first() * 100
            if m == "3":
                pf[dn] = x.values
            rows_csv.append({"model": mn, "set": dn, "rule": "grads:0.04" if m == "3" else "grads:0.03",
                             "images": len(x), "min %": round(x.min(), 1), "median %": round(x.median(), 1),
                             "max %": round(x.max(), 1), "mean %": round(x.mean(), 1), "source": f})
    pd.DataFrame(rows_csv).to_csv(os.path.join(OUT, "pool_share_by_set.csv"), index=False)
    print(f"  {OUT}/pool_share_by_set.csv")
    if os.path.exists("qab_match.json"):      # budgets re-matched with the official merge
        mj = json.load(open("qab_match.json"))
        vz = {(mn, sn): (mj[f"{d}{MKEY[mn]}"]["vz"] * 100, mj[f"{d}{MKEY[mn]}"]["vz_matched"])
              for mn in ("InternVL3", "InternVL3.5") for sn, d in SET_KEY.items() if f"{d}{MKEY[mn]}" in mj}
        vz_src = "re-matched with the official contextual merge (qab_match.json)"
    else:
        g = run("analyze_vz_all.py")
        vz = {(r["model"], r["set"]): (r["keep"] * 100, r.get("status") == "matched") for r in g["rows"] if "keep" in r}
        vz_src = "earlier merge (analyze_vz_all)"
    meta_f = os.path.join(OUT, "data", "adaptive_examples.json")
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {"picked": []}
    ex = [c for c in meta["picked"] if c["set"] == "doc"]
    if left_only:
        fig = plt.figure(figsize=(3.3, 3.0))
        ax = fig.add_subplot(111)
    else:
        fig = plt.figure(figsize=(6.6, 5.6))
        gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 1, 1], wspace=0.06, hspace=0.16)
        ax = fig.add_subplot(gs[:, 0])
    ax.boxplot([pf[s] for s in SETS], tick_labels=[s.replace("VQA", "").replace("ChartQA", "Chart") for s in SETS],
               widths=0.55,
               flierprops={"ms": 2}, medianprops={"color": "tab:red"})
    for i, s in enumerate(SETS, start=1):
        for mn, ls, dx in (("InternVL3", "--", -0.3), ("InternVL3.5", ":", 0.0)):
            if (mn, s) in vz:
                v, matched = vz[(mn, s)]
                ax.hlines(v, i + dx, i + dx + 0.3, colors="tab:blue", linestyles=ls, lw=1.2,
                          alpha=1.0 if matched else 0.45)
    ax.plot([], [], "--", color="tab:blue", label="VisionZip time-matched budget (InternVL3)")
    ax.plot([], [], ":", color="tab:blue", label="VisionZip time-matched budget (InternVL3.5)")
    ax.set_ylabel("tokens kept per image (%)")
    ax.set_ylim(0, 103)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), handlelength=1.8)
    ax.set_title("our pool (pixel rule), per image", fontsize=7)
    if left_only:
        save_fig(fig, "fig_adaptive_pool_left")
        note("fig_adaptive_pool_left",
             "Left panel of fig_adaptive_pool alone: per-image share of image tokens our pixel rule keeps "
             "(grads:0.04, InternVL3 and InternVL3.5 share it; 150 holdout images per set; whiskers 1.5 IQR). Blue "
             f"marks: VisionZip's time-matched budget per set ({vz_src}; faint = no budget matched within 5 ms).")
        return
    for r, c in enumerate(sorted(ex, key=lambda c: c["tag"] != "low")):
        z = np.load(os.path.join(OUT, "data", f"adaptive_{c['set']}_{c['tag']}.npz"))
        _overlay(fig.add_subplot(gs[r, 1]), z["rgb"], z["keep_ours"],
                 title=f"DocVQA, {c['tag']} pool: ours {c['pool_ours']:.0%}")
        _overlay(fig.add_subplot(gs[r, 2]), z["rgb"], z["keep_vz"], title=f"VisionZip {c['pool_vz']:.0%}")
    # the example panels: 600 dpi at their drawn size so the token cells stay legible
    print("  photos (original -> 600 dpi at panel size):", downsample_images(fig, 600))
    save_fig(fig, "fig_adaptive_pool", pdf_dpi=300)
    picks = "; ".join(f"{c['tag']} {c['doc']} ({c['orig_size'][0]}x{c['orig_size'][1]}, w/h {c['aspect']}: ours "
                      f"{c['pool_ours']:.1%}, VisionZip {c['pool_vz']:.1%})" for c in ex)
    note("fig_adaptive_pool",
         "Left: per-image share of image tokens our pixel rule keeps (grads:0.04, InternVL3 and InternVL3.5 share "
         "it; 150 holdout images per set; whiskers 1.5 IQR). Blue marks: VisionZip's time-matched budget per set "
         f"({vz_src}; faint = no budget matched within 5 ms). Right: DocVQA only, ours vs VisionZip on the same "
         f"image. Selection: {meta.get('rule', '')}. Picked: {picks}. Grey = removed tokens. "
         "For the caption: VisionZip merges the tokens it removes into a few contextual tokens (not shown in the "
         "figure). Per-set min / median / max: pool_share_by_set.csv (Qwen2.5-VL rule grads:0.03 included).")


MT_COLOR = {"Dense": "k", "Ours": "tab:red", "VisionZip": "tab:blue", "SparseVILA": "tab:purple",
            "FastV": "tab:green", "PyramidDrop": "tab:orange"}


def _mt_label(r):
    s = r.method
    if r.setting:
        lam = "$\\lambda$="
        s += f" ({r.setting.replace('l=', lam).replace('matched', 'time-matched')})"
    if r.schedule in ("first-cache reuse", "re-prefill"):
        s += f", {'reuse' if r.schedule == 'first-cache reuse' else 're-prefill'}"
    return s


def multiturn():
    import analyze_qaware
    with contextlib.redirect_stdout(io.StringIO()):
        return analyze_qaware.main()


def tab_multiturn_methods(mt=None):
    t, mm, pt, pm = mt if mt is not None else multiturn()
    if not len(mm) or "wait8" not in mm:
        print("  tab_multiturn_methods: latency not finished")
        return
    rows, grp = [], []
    for mn in MODELS:
        u = mm[mm.model == mn]
        if not len(u):
            continue
        if rows:
            grp.append(len(rows))
        for i, r in enumerate(u.itertuples()):
            rows.append([mn if i == 0 else "", _mt_label(r), sgn(mm.loc[r.Index, "acc first"]),
                         sgn(mm.loc[r.Index, "acc later"]),
                         f"{mm.loc[r.Index, 'first ms']:.0f} ({mm.loc[r.Index, 'x first ms']:.2f}$\\times$)",
                         f"{mm.loc[r.Index, 'wait8']:.0f} ({mm.loc[r.Index, 'x wait8']:.2f}$\\times$)"])
    write_tab("tab_multiturn_methods.tex",
              ["Model", "Method (setting, later turns)", "First", "Later", "First (ms)", "8-turn (ms)"],
              rows,
              r"Multi-turn comparison with published methods, each in its own pipeline over the whole image. "
              r"Accuracy: points vs.\ Dense on the same questions, mean over the six holdout sets (first turn = "
              r"the image's first question, later = the rest). Latency: medians over the same 40 images per set, "
              r"every method in one run on an otherwise idle GPU, averaged over the sets; estimated 8-turn wait = "
              r"first turn + 7 median later turns. " + CLOCK + r"Speed-up = Dense mean / method mean. FastV and PyramidDrop are "
              r"single-question methods, run two ways in a dialogue: reuse = later questions read the first "
              r"question's pruned cache; re-prefill = every question is a new first turn. Time-matched settings "
              r"follow the VisionZip rule (median paired first-turn difference to ours within 5\,ms).",
              "tab:multiturn_methods", groups=grp)


def fig_multiturn_methods(mt=None):
    t, mm, pt, pm = mt if mt is not None else multiturn()
    if not len(mm) or "wait8" not in mm:
        print("  fig_multiturn_methods: latency not finished")
        return
    fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.1))
    seen = {}
    for ax, mn in zip(axs, MODELS):
        u = mm[mm.model == mn]
        for r in u.itertuples():
            c = MT_COLOR[r.method]
            mk = {"first-cache reuse": "o", "re-prefill": "^"}.get(r.schedule, "s")
            if r.method == "Ours":
                mk = "*"
            # open = time-matched setting: FastV / PyramidDrop matched, and VisionZip (always at its matched budget)
            filled = r.method != "VisionZip" and (r.setting.startswith("paper") or r.method not in ("FastV", "PyramidDrop"))
            h = ax.plot(mm.loc[r.Index, "wait8"], mm.loc[r.Index, "acc later"], mk, ms=9 if mk == "*" else 5.5,
                        color=c, mfc=c if filled else "white", mew=1.0)[0]
            lab = r.method + ("" if r.method not in ("FastV", "PyramidDrop") else
                              f", {'reuse' if r.schedule == 'first-cache reuse' else 're-prefill'}, "
                              f"{'paper' if r.setting.startswith('paper') else 'time-matched'}")
            if r.method == "SparseVILA":
                ax.annotate(r.setting.split()[0], (mm.loc[r.Index, "wait8"], mm.loc[r.Index, "acc later"]),
                            textcoords="offset points", xytext=(3, 3), fontsize=5.5, color=c)
                lab = "SparseVILA (A 55/5, B 40/25)"
            seen.setdefault(lab, h)
        ax.axhline(0, lw=0.5, color="k", ls=":")
        ax.set_title(mn)
        ax.set_xlabel("8-turn waiting time (ms)")
    axs[0].set_ylabel("later-turn acc. vs Dense (points)")
    fig.legend(list(seen.values()), list(seen.keys()), fontsize=6, frameon=False, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    save_fig(fig, "fig_multiturn_methods")
    note("fig_multiturn_methods",
         "x: 8-turn waiting time = first turn + 7 later turns (medians over the same 40 images per set, decoding "
         "included, completion excluded), mean over the six holdout sets; y: later-turn accuracy vs Dense, mean "
         "over the sets. Filled = paper setting, open = time-matched setting (FastV keep share, PyramidDrop "
         "lambda; median paired first-turn difference to ours within 5 ms, else the closest, see qab_match.json). "
         "Circles = first-cache reuse, triangles = re-prefill. VisionZip at its time-matched budget (open square). "
         "tab_session / fig_session (our own schedule variants) are kept for the ablation.")


# ------------------------------------------------------------ absolute-score tables (_abs, 2026-10-27)
# Same sources as the relative tables; absolute official-metric scores x100. Tables where significance
# matters keep one "Ours - X [95%]" column (image bootstrap; bold when the interval excludes 0).
SET_KEY = dict(zip(SETS, ["doc", "info", "chart", "text", "gqa", "pope"]))
MKEY = {"InternVL3": "3", "InternVL3.5": "35", "Qwen2.5-VL": "q"}
KQ = ["doc", "question"]


def _abs(v):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}"


def _quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


def tab_main_full_abs():
    import export_abs_acc as ea
    t, _ = _quiet(ea.main_table)
    s = pd.DataFrame(run("analyze_main.py", "--k-later", "0.25", "--qwen-ours", "qpv")["summary"])
    key = {"Dense": "dense", "Ours": "ours"}
    labs = dict(METHODS)
    for turn, cap in (("first", "first turn (each image's first question)"),
                      ("later", "later turns (the rest of each image's questions; 25\\% of the image tokens)")):
        rows, grp = [], []
        for mn in MODELS:
            if rows:
                grp.append(len(rows))
            u = t[(t.model == mn) & (t.turn == turn)]
            for i, (k, lab) in enumerate(METHODS_ABS):
                name = {"dense": "Dense", "ours": "Ours"}.get(k, k)
                v = u[u.method == name].set_index("set").acc
                if not len(v):
                    continue
                # later turns: compute-all-first VS 70% and Ours with the VS 70% pool are the same run and rows
                # (same pool, same completed cache) -> one merged row (manuscript H.15, 2026-11-06)
                if turn == "later" and k == "CLS 70% design":
                    w = u[u.method == "K=0 70%"].set_index("set").acc
                    assert (w.reindex(v.index) - v).abs().max() < 1e-9, (mn, "VS 70% rows differ")
                    continue
                if turn == "later" and k == "K=0 70%":
                    lab = "Compute-all-first / Ours, VS 70\\% pool"
                ms = s[(s.model == mn) & (s.method == key.get(name, name))].first_ms.mean()
                rows.append([mn if i == 0 else "", lab]
                            + [_abs(v.get(c)) for c in SETS] + ([num(ms)] if turn == "first" else []))
        ms_col = ["First-turn ms"] if turn == "first" else []
        ms_cap = (r"Last column: first-turn time, median over 40 images per set, mean over the six sets. " + CLOCK
                  if turn == "first" else "")
        write_tab(f"tab_main_full_{turn}_abs.tex", ["Model", "Method"] + SETS + ms_col, rows,
                  f"Main comparison, absolute scores (official metric $\\times$100: ANLS for DocVQA / InfoVQA, "
                  f"relaxed accuracy for ChartQA, VQA accuracy for TextVQA, exact match for GQA / POPE), {cap}. "
                  + ms_cap +
                  r"Compute-all-first, SparseVILA and Ours with a VS pool use a vision-score (VS) pool of the "
                  r"stated size instead of the pixel pool: the [CLS] attention for InternVL and the mean received "
                  r"attention in vision block 7 for Qwen2.5-VL, which has no [CLS] token. "
                  + (r"With the same pool, the later turns of compute-all-first equal Ours' by construction. "
                     if turn == "first" else
                     r"With the same VS 70\% pool, the later turns of compute-all-first and Ours are identical by "
                     r"construction and are shown in one row. ") +
                  r"SparseVILA is our "
                  r"reimplementation. Source: export\_abs\_acc.py (abs\_acc\_main.csv).",
                  f"tab:main_full_{turn}_abs", groups=grp)


def _vz_rows():
    """per InternVL model x set: (keep, d, matched, dense, vz, ours, ours - vz ci, source) at the
    time-matched VisionZip budget; the official merge (vzo_*, qab_match.json) once all its runs exist,
    else the earlier merge (analyze_vz_all)"""
    from tradeoff_all import ci
    match = json.load(open("qab_match.json")) if os.path.exists("qab_match.json") else {}
    official = all(os.path.exists(f"vzo_{d}{m}_acc.csv") for d in SET_KEY.values() for m in ("3", "35")) \
        and len(match) > 0
    g = None if official else run("analyze_vz_all.py")
    out = []
    for mn in ("InternVL3", "InternVL3.5"):
        m = MKEY[mn]
        for sn, d in SET_KEY.items():
            if official:
                e = match[f"{d}{m}"]
                keep, dd, ok, f = e["vz"], e["vz_d"], e["vz_matched"], f"vzo_{d}{m}_acc.csv"
            else:
                r = [x for x in g["rows"] if x["model"] == mn and x["set"] == sn and "keep" in x][0]
                keep, dd, ok = r["keep"], r["d_ms"], r.get("status") == "matched"
                f = g["acc_at"](d, m, keep)[2]
            A = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
            z = A[(A.variant == "qa_visionzip") & np.isclose(A.keep_ratio, keep)].drop_duplicates(KQ).set_index(KQ).anls
            O = pd.read_csv(f"mt25_{d}{m}_ours.csv").assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(
                ["doc", "question", "stage", "rule"])
            of = O[(O.stage == "first") & (O.rule == "fixed:0.25")].set_index(KQ)
            j = of.index.intersection(z.index)
            out.append((mn, sn, keep, dd, ok, of.dense.loc[j].mean() * 100, z.loc[j].mean() * 100,
                        of.anls.loc[j].mean() * 100, ci(of.anls.loc[j] - z.loc[j]), "official" if official else "earlier"))
    return out


def tab_visionzip_abs():
    R = _vz_rows()
    rows, grp = [], []
    for i, (mn, sn, keep, dd, ok, dn, vz, ours, dif, src) in enumerate(R):
        if i and mn != R[i - 1][0]:
            grp.append(len(rows))
        rows.append([mn if i == 0 or mn != R[i - 1][0] else "", sn, f"{keep:.2f}", f"${dd:+.1f}$",
                     "matched" if ok else "closest", _abs(dn), _abs(vz), _abs(ours), ci_tex(dif)])
    merge = ("VisionZip with the official contextual merge (target + mean of the tokens assigned to it), budgets "
             "re-matched in one run with ours" if R and R[0][-1] == "official" else
             "VisionZip (earlier contextual merge)")
    write_tab("tab_visionzip_abs.tex",
              ["Model", "Set", "VZ keep", "$d$ (ms)", "Time match", "Dense", "VisionZip", "Ours", r"Ours $-$ VZ [95\%]"],
              rows,
              f"{merge}. $d$: median over images of the paired first-turn time difference (VisionZip $-$ ours); "
              r"matched when $|d|\le 5$\,ms, else the closest budget. Absolute first-turn scores (official metric "
              r"$\times$100, every question as a first turn) on the same questions; difference with an image-bootstrap "
              r"95\% CI, bold when it excludes 0. " + CLOCK, "tab:visionzip_abs", groups=grp)


def tab_completion_abs(t_dlg=None):
    """caption as edited in the manuscript (10-29): the question set vs the main-results questions, with the
    InternVL3 six-task mean of Ours - Frozen here and in tab_session (t_dlg = dialogue(), computed if None)"""
    import export_abs_acc as ea
    t, _ = _quiet(ea.completion_table)
    T2 = pd.concat([run("analyze_core.py")["T2"], run("analyze_core.py", "--qwen")["T2"]])
    if t_dlg is None:
        t_dlg = dialogue()
    nq = T2["later questions"].astype(int)
    here = np.mean([float(str(v).split()[0]) for v in T2[T2.model == "InternVL3"]["(4)-(3) later"]])
    ms = t_dlg.groupby(["model", "method"], sort=False)["acc later"].mean()
    there = ms[("InternVL3", "Ours")] - ms[("InternVL3", "Frozen reuse")]
    rows, grp, last = [], [], None
    for _, r in T2.iterrows():
        if r.model != last and last is not None:
            grp.append(len(rows))
        u = t[(t.model == r.model) & (t.set == r.set) & (t.turn == "later")].set_index("method").acc
        rows.append([r.model if r.model != last else "", r.set, str(r["later questions"]), _abs(u.get("Dense")),
                     _abs(u.get("Frozen reuse")), _abs(u.get("Ours")), ci_tex(r["(4)-(3) later"])])
        last = r.model
    # caption as edited in the manuscript (refill.zip 11-05); the earlier long caption is kept in the note
    note("tab_completion_abs",
         r"Effect of the completion: later-turn absolute scores (official metric $\times$100) on the same "
         r"questions (every question but the image's first in the result files, "
         f"{nq.min():,}--{nq.max():,} per task, "
         r"a superset of the main-results questions used in Tables~\ref{tab:session} and~\ref{tab:multiturn_methods_abs}, "
         r"so six-task means differ slightly from Table~\ref{tab:session}, e.g.\ InternVL3 "
         f"${here:+.2f}$ here and ${there:+.2f}$ there; same pool for all). Source: analyze_core.py (T2), "
         "export_abs_acc.py.")
    write_tab("tab_completion_abs.tex",
              ["Model", "Set", "Later q.", "Dense", "Frozen reuse", "Ours", r"Ours $-$ Frozen [95\%]"],
              ms_groups(rows, [0] + grp),
              r"Effect of the completion on later turns (150 images per task, all but the first question as later "
              r"turns, no history).",
              "tab:completion_abs", groups=grp, ms=True)


def tab_position_abs():
    from tradeoff_all import ci
    RULE = {"first": "fixed:1.0", "later": "fixed:0.25"}

    def sel(f, st):
        x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
        x = x[(x.stage == st) & (x.rule == RULE[st])]
        return x.drop_duplicates(KQ).set_index(KQ)
    rows, grp = [], []
    for mn in ("InternVL3", "InternVL3.5"):
        if rows:
            grp.append(len(rows))
        for i, sn in enumerate(SETS[:4]):
            d, m = SET_KEY[sn], MKEY[mn]
            fa, fb = f"core_{d}{m}_124.csv", f"pos_{d}{m}_compact.csv"
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            row = [mn if i == 0 else "", sn]
            for st in ("first", "later"):
                A, B = sel(fa, st), sel(fb, st)
                j = A.index.intersection(B.index)
                row += [_abs(A.dense.loc[j].mean() * 100), _abs(A.anls.loc[j].mean() * 100),
                        _abs(B.anls.loc[j].mean() * 100), ci_tex(ci(A.anls.loc[j] - B.anls.loc[j]))]
            rows.append(row)
    write_tab("tab_position_abs.tex", [], rows,
              r"Positions of the kept tokens: original positions (ours) vs.\ renumbered contiguously, on the same "
              r"pixel pool; first turn over the whole pool, later turns reading 25\%. Orig.: original positions; "
              r"Ren.: renumbered; O$-$R with 95\% CI. Absolute scores (official metric $\times$100) on the same "
              r"questions; difference with an image-bootstrap 95\% CI, bold when it excludes 0. Source: "
              r"analyze\_position.py inputs (core\_*\_124, pos\_*\_compact).", "tab:position_abs", groups=grp,
              colspec="llcccccccc",
              header=[r" & & \multicolumn{4}{c}{First turn (whole pool)} & \multicolumn{4}{c}{Later turns (25\%)} \\ "
                      r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
                      r"Model & Set & Dense & Orig. & Ren. & O$-$R & Dense & Orig. & Ren. & O$-$R \\"])


def tab_doc_dialogue_abs():
    """later turns of the document dialogues, layout as simplified in the manuscript (refill.zip 11-05):
    methods as rows, one column per model x set; each cell the absolute ANLS with * when Ours - method
    (paired per question, image bootstrap 95% CI) excludes 0; last row Ours - frozen reuse with its CI.
    VisionZip from the official-merge rerun (dlgdocvzo_*) once it exists"""
    from tradeoff_all import ci
    name = {"dense": "Dense", "vz": "VisionZip", "caf": "Compute-all-first", "frozen": "Frozen reuse",
            "ours_rt": "Ours+recompute", "ours": r"\textbf{Ours}"}
    order = ["dense", "vz", "caf", "frozen", "ours_rt", "ours"]
    cells, last, srcs = {k: [] for k in order}, [], set()
    for mn in ("InternVL3", "InternVL3.5"):
        for sn in ("DocVQA", "InfoVQA"):
            d, m = SET_KEY[sn], MKEY[mn]
            x = pd.read_csv(f"dlgdoc_{d}{m}.csv").assign(doc=lambda y: y.doc.astype(str))
            fz = f"dlgdocvzo_{d}{m}.csv"
            if os.path.exists(fz):
                z = pd.read_csv(fz).assign(doc=lambda y: y.doc.astype(str))
                x = pd.concat([x[x.method != "vz"], z[z.method == "vz"]])
                srcs.add("official")
            else:
                srcs.add("earlier")
            P = x[x.turn >= 1].pivot_table(index=["doc", "turn"], columns="method", values="anls", aggfunc="first")
            ns = set()
            for k in order:
                j = P[["ours", k]].dropna().index
                ns.add(len(j))
                v = _abs(P.loc[j, k].mean() * 100)
                if k == "ours":
                    cells[k].append(r"\textbf{" + v + "}")
                    continue
                c = ci(P.loc[j, "ours"] - P.loc[j, k])
                lo, hi = (float(u) for u in CI.search(str(c)).groups()[1:])
                cells[k].append(v + ("$^{*}$" if lo > 0 or hi < 0 else ""))
                if k == "frozen":
                    last.append(_ci_under(c))
            assert len(ns) == 1, (mn, sn, ns)            # one question count per column
    if srcs != {"official"}:
        print(f"  tab_doc_dialogue_abs: VisionZip merge {sorted(srcs)} (the caption assumes the official rerun)")
    b_ = lambda t: r"\textbf{" + t + "}"
    rows = [[name[k]] + cells[k] for k in order] + [["Ours $-$ frozen reuse"] + last]
    write_tab("tab_doc_dialogue_abs.tex", [], rows,
              r"Document dialogues with history, later turns (average normalized Levenshtein similarity, ANLS; 150 "
              r"images per task, all but the first question as later turns). $^{*}$: Ours differs significantly "
              r"from the method (95\% confidence interval excludes zero). Last row: Ours minus frozen reuse with "
              r"its 95\% confidence interval.", "tab:doc_dialogue_abs",
              colspec="lcccc", ms=True, sep="4pt", groups=[len(order)],
              header=[r" & \multicolumn{2}{c}{" + b_("InternVL3") + r"} & \multicolumn{2}{c}{" + b_("InternVL3.5")
                      + r"} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                      " & ".join(b_(t) for t in ("Method", "DocVQA", "InfoVQA", "DocVQA", "InfoVQA")) + r" \\"],
              comment="% simplified in the manuscript: scores per method, * = Ours differs significantly; last row "
                      "Ours - frozen reuse with 95% CI")


# rows of tab_multiturn_methods_abs: (method, model-level setting, schedule, label); None = \midrule
MT_ABS_ROWS = [("Dense", "", "full cache", "Dense"), ("Ours", "", "hidden completion", r"\textbf{Ours}"), None,
               ("VisionZip", "matched", "question-agnostic", "VisionZip (time-matched)"),
               ("SparseVILA", "A 55/5", "independent", "SparseVILA A (55/5)"),
               ("SparseVILA", "B 40/25", "independent", "SparseVILA B (40/25)"), None] + [
    (me, se, sc, f"{me} {se.split()[0]}, {'reuse' if sc == 'first-cache reuse' else 're-prefill'}")
    for me, paper in (("FastV", "paper 0.50"), ("PyramidDrop", "paper l=0.50"))
    for se in (paper, "matched") for sc in ("re-prefill", "first-cache reuse")] 
MT_ABS_ROWS.insert(MT_ABS_ROWS.index(("PyramidDrop", "paper l=0.50", "re-prefill", "PyramidDrop paper, re-prefill")),
                   None)


def _ci_under(s):
    """ci_tex cell -> the text under the value in \cistack: '$+1.41$ [$+0.1$, $+2.8$]'"""
    c = ci_tex(s)
    m = _CI_CELL.match(c)
    return f"{m.group(1)} {m.group(2)}" if m else c


def tab_multiturn_methods_abs(mt=None):
    """journal layout (user's manuscript version, 2026-10-27): methods as rows, per model the later-turn
    accuracy vs Dense with Ours - method [95%] under it, and the 8-turn wait (ms); from the model means
    (qaware_means) and the model-level paired differences (qaware_pairs_model) of analyze_qaware"""
    t, mm, pt, pm = mt if mt is not None else multiturn()
    if not len(mm) or "wait8" not in mm:
        print("  tab_multiturn_methods_abs: latency not finished")
        return
    mm = mm.assign(setting=mm.setting.fillna(""))
    pm = pm.assign(setting=pm.setting.fillna("")) if len(pm) else pm
    rows, grp = [], []
    for e in MT_ABS_ROWS:
        if e is None:
            grp.append(len(rows))
            continue
        me, se, sc, lab = e
        cells = [lab]
        for mn in MODELS:
            u = mm[(mm.model == mn) & (mm.method == me) & (mm.setting == se) & (mm.schedule == sc)]
            if not len(u):
                cells += ["--", "--"]
                continue
            v = u["acc later"].iloc[0]
            vs = "0.00" if me == "Dense" else f"{v:+.2f}"
            under = ""
            if me not in ("Dense", "Ours") and len(pm):
                p = pm[(pm.model == mn) & (pm.method == me) & (pm.setting == se) & (pm.schedule == sc)]
                under = _ci_under(p["ours - m later"].iloc[0]) if len(p) else "--"
            cells += [r"\cistack{$" + vs + "$}{" + under + "}", f"{u['wait8'].iloc[0]:.0f}"]
        rows.append(cells)
    match = json.load(open("qab_match.json")) if os.path.exists("qab_match.json") else {}
    flags = [v[k] for v in match.values() for k in ("fastv_matched", "pdrop_matched", "vz_matched") if k in v]
    nmatch = f"; {sum(flags)} of {len(flags)} combinations matched" if flags else ""
    header = [r" & \multicolumn{2}{c}{InternVL3} & \multicolumn{2}{c}{InternVL3.5} & \multicolumn{2}{c}{Qwen2.5-VL} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Method & Later & 8-turn & Later & 8-turn & Later & 8-turn \\"]
    write_tab("tab_multiturn_methods_abs.tex", [], rows,
              r"Multi-turn comparison with published methods, each in its own pipeline over the whole image, mean "
              r"over the six held-out tasks. For each model: later-turn accuracy relative to dense (points; later = "
              r"every question but the image's first), with Ours $-$ method below it (95\% CI resampling images "
              r"within each task, bold when it excludes 0), and the estimated eight-turn wait (ms; first turn plus "
              r"seven median later turns, medians over 40 images per task, decoding included). Re-prefill: every question is a "
              r"new first turn; reuse: later questions read the first question's reduced cache. Time-matched "
              r"settings follow the VisionZip rule (median paired first-turn difference to ours within 5\,ms"
              + nmatch + ").",
              "tab:multiturn_methods_abs", groups=grp, colspec="lcccccc", header=header)


def tab_multiturn_methods_n(mt=None):
    """companion of tab_multiturn_methods_abs (H.16, 2026-11-06): later-turn questions per task behind each
    row. Top: the method's own questions (method vs Dense on them, the value shown in H.16); below: the
    questions shared with Ours (the paired Ours - method difference and its CI). Dense / Ours: Ours' questions."""
    t, mm, pt, pm = mt if mt is not None else multiturn()
    A = pd.read_csv("qaware_abs_acc.csv")
    A = A[A.turn == "later"].assign(cfg=lambda y: y.cfg.fillna(""))
    pt = pt.assign(cfg=pt.cfg.fillna(""))
    sets = [s for _, s in OV_SETS]
    rows, grp = [], []
    for mn in MODELS:
        if rows:
            grp.append(len(rows))
        first = True
        for e in MT_ABS_ROWS:
            if e is None:
                continue
            me, se, sc, lab = e
            cells = [mn if first else "", lab]
            first = False
            for sn in sets:
                own = A[(A.model == mn) & (A.set == sn) & (A.method == ("Ours" if me == "Dense" else me))
                        & (A.cfg == se) & (A.schedule == ("hidden completion" if me == "Dense" else sc))]
                n_own = int(own.n_questions.iloc[0]) if len(own) else None
                if me in ("Dense", "Ours"):
                    cells.append(f"{n_own}" if n_own is not None else "--")
                    continue
                p = pt[(pt.model == mn) & (pt.set == sn) & (pt.method == me) & (pt.cfg == se) & (pt.schedule == sc)]
                n_p = int(p["n later"].iloc[0]) if len(p) and "n later" in p and p["n later"].notna().iloc[0] else None
                cells.append(r"\cistack{" + (f"{n_own}" if n_own is not None else "--") + "}{"
                             + (f"({n_p})" if n_p is not None else "--") + "}")
            rows.append(cells)
    write_tab("tab_multiturn_methods_n.tex", ["Model", "Method"] + sets, rows,
              r"Later-turn questions per task behind Table~\ref{tab:multiturn_methods_abs}. Top: the method's own "
              r"questions, on which its accuracy relative to dense is computed; in parentheses: the questions "
              r"shared with Ours, on which Ours $-$ method and its interval are computed. Dense and Ours: Ours' "
              r"questions (dense is scored on the same questions).",
              "tab:multiturn_methods_n", groups=grp)


def tab_main_full_later_abs_n():
    """tab_main_full_later_abs (H.15) with the number of later-turn questions under every score (2026-11-06);
    each cell averages the method's own questions that dense also has (export_abs_acc.row)"""
    import export_abs_acc as ea
    t, _ = _quiet(ea.main_table)
    rows, grp = [], []
    for mn in MODELS:
        if rows:
            grp.append(len(rows))
        u = t[(t.model == mn) & (t.turn == "later")]
        for i, (k, lab) in enumerate(METHODS_ABS):
            name = {"dense": "Dense", "ours": "Ours"}.get(k, k)
            if k == "CLS 70% design":
                continue                                # merged with compute-all-first VS 70% (as H.15)
            if k == "K=0 70%":
                lab = "Compute-all-first / Ours, VS 70\\% pool"
            v = u[u.method == name].set_index("set")
            if not len(v):
                continue
            rows.append([mn if i == 0 else "", lab]
                        + [r"\cistack{" + _abs(v.acc.get(c)) + "}{" + f"{int(v.n_questions.get(c))}" + "}"
                           if c in v.index else "--" for c in SETS])
    write_tab("tab_main_full_later_abs_n.tex", ["Model", "Method"] + SETS, rows,
              r"Table~\ref{tab:main_full_later_abs} with the number of later-turn questions under each score. "
              r"Each score averages the method's own questions that dense also has; Dense uses all of its "
              r"questions. On GQA the accuracy harness of Ours, compute-all-first and the VS-pool variant selected "
              r"6 of the 150 images differently (1,007 of the 1,031 dense later questions are shared).",
              "tab:main_full_later_abs_n", groups=grp)


OV_ROWS = [("Dense", None, "full cache", "Dense"),
           ("FastV", "paper 0.50", "re-prefill", "FastV, re-prefill"),
           ("FastV", "paper 0.50", "first-cache reuse", "FastV, first-cache reuse"),
           ("PyramidDrop", "paper l=0.50", "re-prefill", "PyramidDrop, re-prefill"),
           ("PyramidDrop", "paper l=0.50", "first-cache reuse", "PyramidDrop, first-cache reuse"),
           ("VisionZip", "matched", "question-agnostic", r"VisionZip (time-matched)$^{\dagger}$"),
           ("VisionZip", "paper", "question-agnostic", r"VisionZip (paper, 33\%)"),
           ("SparseVILA", "A 55/5", "independent", "SparseVILA A (55/5)"),
           ("SparseVILA", "B 40/25", "independent", "SparseVILA B (40/25)"),
           ("Ours", None, "hidden completion", "Ours")]
OV_LAYERS = {"InternVL3": (28, 20, "3"), "InternVL3.5": (36, 26, "35"), "Qwen2.5-VL": (28, 20, "q")}
OV_SETS = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
           ("gqa", "GQA"), ("pope", "POPE")]


VZ_PAPER = 0.3333                          # VisionZip's own setting, 192 of 576 tokens (vzp_* runs, 2026-11-04)
OV_PDROP_STAGES = {"InternVL3": "7/14/21", "InternVL3.5": "9/18/27", "Qwen2.5-VL": "7/14/21"}


def _ov_kept(mn, d, vz_keep):
    """share (%) of the N dense visual tokens kept, from each method's settings in the code, per image then
    averaged over the images: encoder input (REFILL: the pixel pool |P|, every other method encodes the whole
    image), the LLM's last layer in the prefill, the first LLM layer that drops tokens ('--' = reduced before the
    LLM or not at all), and the visual KV entries the last layer reads in one decoding step. Images = the
    main-split images (mt_<d><m>_base) of the REFILL accuracy file."""
    D, L, m = OV_LAYERS[mn]
    fo = f"qpv_{d}q_ours.csv" if m == "q" else f"mt25_{d}{m}_ours.csv"
    o = pd.read_csv(fo).assign(doc=lambda y: y.doc.astype(str)).groupby("doc")[["n_vis", "pool_frac"]].first()
    docs = set(pd.read_csv(f"mt_{d}{m}_base.csv", usecols=["doc"]).doc.astype(str))
    o = o[o.index.isin(docs)]
    N = o.n_vis.values.astype(float)
    r = lambda x: np.maximum(1, np.round(x))
    P = np.round(o.pool_frac.values * N)
    k = np.minimum(r(0.25 * N), P)
    p = pd.read_csv(f"qab_{d}{m}_p.csv").assign(doc=lambda y: y.doc.astype(str))
    p = p[p.variant.str.startswith("pdrop") & p.variant.str.contains("_500_250_125") & ~p.variant.str.endswith("_reuse")]
    pd_last = p[p.doc.isin(docs)].groupby("doc").pd_final_frac.first().mean()
    sv_pool = r(0.55 * N)                  # SparseVILA: prefill pool, decode share of the pool (paper settings)
    pc = lambda v: 100 * float(np.mean(v))
    fv, vz = pc(r(0.5 * N) / N), pc(r(vz_keep * N) / N)
    return {"Dense": (100.0, 100.0, "--", 100.0), "FastV": (100.0, fv, "2", fv),
            "PyramidDrop": (100.0, 100 * pd_last, OV_PDROP_STAGES[mn], 100 * pd_last),
            "VisionZip": (100.0, vz, "0", vz), "VisionZip paper": (100.0, pc(r(VZ_PAPER * N) / N), "0",
                                                              pc(r(VZ_PAPER * N) / N)),
            "SparseVILA A 55/5": (100.0, pc(sv_pool / N), "0", pc(r(0.05 * sv_pool) / N)),
            "SparseVILA B 40/25": (100.0, pc(r(0.40 * N) / N), "0", pc(r(0.25 * r(0.40 * N)) / N)),
            "Ours": (pc(P / N), pc(k / N), str(L), pc(k / N))}


def _ov_vz_paper(mn, d):
    """VisionZip at 192/576 (official merge), same pipeline and images as the multi-turn comparison:
    accuracy vzp_<d><m>_acc on the main split (mt_<d><m>_base turn 0 / turns > 0), latency vzp_<d><m>_lat
    (Dense and VisionZip in one run, 40 images; wait8 = first + 7 x later medians, as analyze_qaware)"""
    m = OV_LAYERS[mn][2]
    K = ["doc", "question"]
    b = pd.read_csv(f"mt_{d}{m}_base.csv").assign(doc=lambda y: y.doc.astype(str))
    b = b[b.variant == "no_prune"].drop_duplicates(K).copy()
    t = b.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, b[K].values))
    qs = {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}
    z = pd.read_csv(f"vzp_{d}{m}_acc.csv").assign(doc=lambda y: y.doc.astype(str))
    z = z[z.variant == "qa_visionzip"].drop_duplicates(K).set_index(K).anls
    acc = {st: z[z.index.isin(qs[st])].mean() * 100 for st in qs}
    from analyze_qaware import drop_turn0          # later turns without the re-answered first question
    L = drop_turn0(pd.read_csv(f"vzp_{d}{m}_lat.csv").assign(doc=lambda y: y.doc.astype(str)))
    md = lambda v, st: L[(L.variant == v) & (L.stage == st)].ms.median()
    ms = {k: (md(v, "first"), md(v, "first") + 7 * md(v, "later")) for k, v in (("dense", "dense"), ("vz", "qa_visionzip"))}
    return acc, ms


def tab_overview():
    """main-text overview (user request 2026-11-03): per model, Dense, FastV and PyramidDrop (paper settings,
    re-prefill / first-cache reuse), VisionZip (time-matched), SparseVILA A and Ours (final design). Visual tokens
    kept from each method's settings (_ov_kept), speed-ups = ratio of the six-set mean ms (qab runs, analyze_qaware),
    absolute accuracy on the main-split questions (qaware_abs_acc.csv; Dense = dense_same_q of the Ours rows).
    Needs qaware_rows.csv / qaware_abs_acc.csv from multiturn()."""
    T, A = pd.read_csv("qaware_rows.csv"), pd.read_csv("qaware_abs_acc.csv")
    for x in (T, A):
        x["cfg"] = x.cfg.fillna("")
    out, grp, check = [], [], []
    for mn in MODELS:
        if out:
            grp.append(len(out))
        sp = {}
        for d, dn in OV_SETS:
            vz = T[(T.model == mn) & (T.set == dn) & (T.method == "VisionZip")].setting.astype(float).iloc[0]
            sp[dn] = _ov_kept(mn, d, vz)
        tm = T[T.model == mn]
        dref = tm[tm.method == "Dense"]
        for i, (me, cfg, sc, lab) in enumerate(OV_ROWS):
            if cfg == "paper" and me == "VisionZip":
                if not all(os.path.exists(f"vzp_{d}{OV_LAYERS[mn][2]}_{x}.csv") for d, _ in OV_SETS for x in ("acc", "lat")):
                    print(f"  tab_overview: {mn} VisionZip paper runs not finished, row left out")
                    continue
                vp = {dn: _ov_vz_paper(mn, d) for d, dn in OV_SETS}
                later = pd.Series({s: vp[s][0]["later"] for s in SETS})
                first = pd.Series({s: vp[s][0]["first"] for s in SETS})
                xf = np.mean([vp[s][1]["dense"][0] for s in SETS]) / np.mean([vp[s][1]["vz"][0] for s in SETS])
                xw = np.mean([vp[s][1]["dense"][1] for s in SETS]) / np.mean([vp[s][1]["vz"][1] for s in SETS])
                kp = [np.mean([sp[s]["VisionZip paper"][j] for s in SETS]) for j in (0, 1, 3)]
                cells = [f"{kp[0]:.1f}", f"{kp[1]:.1f}", "0", f"{kp[2]:.1f}", f"{xf:.2f}", f"{xw:.2f}"] + \
                        [f"{v:.1f}" for v in later] + [f"{later.mean():.1f}", f"{first.mean():.1f}"]
                out.append(["", lab] + cells)
                continue
            u = tm[(tm.method == me) & (tm.schedule == sc) & ((tm.cfg == cfg) if cfg else True)]
            a = A[(A.model == mn) & (A.method == ("Ours" if me == "Dense" else me)) & (A.schedule == (
                "hidden completion" if me == "Dense" else sc)) & ((A.cfg == cfg) if cfg else True)]
            col = "dense_same_q" if me == "Dense" else "acc"
            later = a[a.turn == "later"].set_index("set")[col].reindex(SETS)
            first = a[a.turn == "first"].set_index("set")[col].reindex(SETS)
            key = f"{me} {cfg}" if me == "SparseVILA" else me
            enc, llm, dec = (np.mean([sp[s][key][j] for s in SETS]) for j in (0, 1, 3))
            frm = sp[SETS[0]][key][2]
            xf = dref["first ms"].mean() / u["first ms"].mean()
            xw = dref["wait8"].mean() / u["wait8"].mean()
            cells = [f"{enc:.1f}", f"{llm:.1f}", frm, f"{dec:.1f}", f"{xf:.2f}", f"{xw:.2f}"] + [f"{v:.1f}" for v in later] + \
                    [f"{later.mean():.1f}", f"{first.mean():.1f}"]
            if me == "Ours":
                cells = [r"\textbf{" + c + "}" for c in cells]
                lab = r"\textbf{" + lab + "}"
            head = r"\multirow{%d}{*}{%s}" % (len(OV_ROWS), mn) if i == 0 else ""
            out.append([head, lab] + cells)
            check.append((mn, me, sc, len(u), int(later.notna().sum()), int(first.notna().sum())))
    bad = [c for c in check if c[3] != 6 or c[4] != 6 or c[5] != 6]
    if bad:
        print("  tab_overview: missing cells", bad)
    b = lambda s: r"\textbf{" + s + "}"
    header = [r" & & \multicolumn{4}{c}{" + b(r"Visual tokens kept (\%)") + r"} & \multicolumn{2}{c}{" + b(r"Speed-up ($\times$)")
              + r"} & \multicolumn{7}{c}{" + b("Later-turn accuracy") + r"} & " + b("First") + r" \\",
              r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-15}\cmidrule(lr){16-16}",
              " & ".join(b(c) for c in ["Model", "Method", "ViT", "Prefill", "From layer", "Decode", "First", "8-turn"]
                         + SETS
                         + ["Mean", "Mean"]) + r" \\"]
    write_tab("tab_overview.tex", [], out, "Overview of the multi-turn comparison.",
              "tab:overview", groups=grp, colspec="ll" + "c" * 14, header=header, env="table*")


def tab_sens(rule="main"):
    """table 13 (tab:sens), tau rows only (2026-11-04; the L rows are replaced by figure 8): accuracy vs Dense,
    first / later (later 25%), on the main-results split (rule 'main') or every question (rule 'all'), and the
    first-turn ms; six-set means from analyze_sens25.py (sens25_rows.csv). Layout as the manuscript's table."""
    g = run("analyze_sens25.py")
    t = pd.read_csv("sens25_rows.csv")
    lines = [r"% generated by make_paper_assets.py (tab_sens) -- do not edit by hand", r"\begin{table}[!tbp]",
             r"\centering\linespread{1}\selectfont", r"\caption{Sensitivity to $\tau$.}", r"\label{tab:sens}",
             r"\begin{tabular}{lcc}", r"\toprule", r"Setting & InternVL3 & InternVL3.5 \\", r"\midrule"]
    for tau in ("0.03", "0.04", "0.05"):
        u = t[t.tau.astype(float).round(2) == float(tau)].set_index("model")
        pool = u.pool.mean()
        cells = [f"${u.loc[mn, rule + ' first']:+.2f}$ / ${u.loc[mn, rule + ' later']:+.2f}$ / {u.loc[mn, 'ms']:.0f}"
                 .replace("$+0.00$", "$0.00$").replace("$-0.00$", "$0.00$") for mn in ("InternVL3", "InternVL3.5")]
        lines.append(f"$\\tau = {tau}$ (pool {pool:.0f}\\%) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT, "tab_sens.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  {OUT}/tab_sens.tex")
    return g


COMP_ROWS = [("pool", "Pixel pool only", "core_{d}{m}_124.csv", "fixed:1.0", "pv_pool"),
             ("sel", "Layer-$L$ selection only", "abl25_{d}{m}_sel.csv", "fixed:0.25", "early_bg_p100_L"),
             ("ours", "Ours", "mt25_{d}{m}_ours.csv", "fixed:0.25", "pv_bg_L")]


def tab_components(rule="main"):
    """5.4 component ablation (2026-11-04), InternVL3 / 3.5, six held-out sets:
      pixel pool only     core_<d><m>_124, first and later turns over the whole pool at every depth (fixed:1.0)
      selection only      abl25_<d><m>_sel, whole image as the pool, layer-L 25% (first and later)
      Ours                mt25_<d><m>_ours
    accuracy vs Dense (the file's dense column, same questions), main-results split (rule 'main': mt_<d><m>_base
    turn 0 / turns > 0) or every question in both stages (rule 'all', as abl25_result.txt), six-set mean; first
    answer: Dense / config, ratio of the six-set mean ms, lat6_<d><m>_abl(_g01) (one run per set); completion:
    median per set of the 'bg' stage, rv_abl_<d><m>_lat (selection only and Ours in one run, 10-28), mean."""
    from latfile import lat_path
    K = ["doc", "question"]
    out, grp = [], []
    for m, mn in (("3", "InternVL3"), ("35", "InternVL3.5")):
        if out:
            grp.append(len(out))
        acc = {k: {"first": [], "later": []} for k, *_ in COMP_ROWS}
        ms = {k: [] for k, *_ in COMP_ROWS}
        dense_ms, comp = [], {k: [] for k, *_ in COMP_ROWS}
        for d in ("doc", "info", "chart", "text", "gqa", "pope"):
            b = pd.read_csv(f"mt_{d}{m}_base.csv").assign(doc=lambda y: y.doc.astype(str))
            b = b[b.variant == "no_prune"].drop_duplicates(K).copy()
            t = b.groupby("doc", sort=False).cumcount().values
            q = list(map(tuple, b[K].values))
            qs = {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}
            L = pd.read_csv(lat_path(f"lat6_{d}{m}_abl.csv"))
            L = L[L.stage == "first"]
            dense_ms.append(L[L.variant == "dense"].ms.median())
            R = pd.read_csv(f"rv_abl_{d}{m}_lat.csv")
            for k, _, f, rl, var in COMP_ROWS:
                x = pd.read_csv(f.format(d=d, m=m)).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(
                    ["doc", "question", "stage", "rule"])
                for st in ("first", "later"):
                    y = x[(x.stage == st) & (x.rule == rl)].set_index(K)
                    dd = (y.anls - y.dense) * 100
                    acc[k][st].append(dd[dd.index.isin(qs[st])].mean() if rule == "main" else dd.mean())
                ms[k].append(L[L.variant.str.startswith(var)].ms.median())
                bg = R[(R.stage == "bg") & R.variant.str.startswith(var)].ms
                comp[k].append(bg.median() if len(bg) else np.nan)
        for i, (k, lab, *_) in enumerate(COMP_ROWS):
            c = np.mean(comp[k]) if not np.isnan(comp[k]).all() else None
            cells = [f"{np.mean(dense_ms) / np.mean(ms[k]):.2f}", f"${np.mean(acc[k]['first']):+.2f}$",
                     f"${np.mean(acc[k]['later']):+.2f}$", f"{c:.1f}" if c is not None else "--"]
            if k == "ours":                        # math cells need \mathbf, \textbf does not reach them
                cells = [r"$\mathbf{" + v[1:-1] + "}$" if v.startswith("$") else r"\textbf{" + v + "}" for v in cells]
                lab = r"\textbf{" + lab + "}"
            out.append([r"\multirow{3}{*}{%s}" % mn if i == 0 else "", lab] + cells)
    b_ = lambda s: r"\textbf{" + s + "}"
    header = [" & ".join(b_(c) for c in ["Model", "Configuration", r"First answer ($\times$)", r"First $\Delta$acc.",
                                          r"Later $\Delta$acc.", "Completion (ms)"]) + r" \\"]
    write_tab("tab_components.tex", [], out,
              "Contribution of the two components (main split, six-task means). First-answer speed-up is relative "
              "to dense; accuracy columns report differences from dense in points. Completion times are means "
              "from these ablation runs.", "tab:components",
              groups=grp, colspec="llcccc", header=header)


def tab_dialog_vz_budget():
    """the dialogue VisionZip budgets (kept as matched with the earlier merge, user decision 2026-10-27) and
    their first-turn time difference after the switch to the official merge (analyze_vzro.py)"""
    run("analyze_vzro.py")
    t = pd.read_csv("vzro_result.csv")
    rows = []
    for _, r in t.iterrows():
        rows.append([r["set"].replace(" sel", ""), r.model, f"{r.budget:.2f}", f"{r['ours ms']:.0f}",
                     f"${r['d official merge']:+.1f}$"])
    # the earlier-merge d column dropped and the caption as in the manuscript (D.11, 2026-11-06)
    write_tab("tab_dialog_vz_budget.tex",
              ["Dialogue set", "Model", "VZ keep", "Ours first-turn ms", r"$d$ (official merge)"],
              rows,
              r"VisionZip budgets for the dialogue evaluation. $d$: VisionZip minus Ours median first-turn time (ms).",
              "tab:dialog_vz_budget", ms=True)


def tab_dialog_benchmarks():
    """real dialogues (dialog_eval.py), two tables at the normal font size: VisDial MRR (ground-truth /
    own-answer history; tab_dialog_visdial.tex) and SciGraphQA CIDEr / BLEU-4 / ROUGE-L
    (tab_dialog_scigraph.tex); absolute per method and Ours - method paired per dialogue / graph with a
    bootstrap 95% CI (analyze_dialog_pairs.py's units). VisionZip from the official-merge reruns (dlgvzo_*)
    where they exist; the other methods from dlg_*."""
    import analyze_dialog_pairs as adp
    name = {"dense": "Dense", "vz": "VisionZip", "caf": "Compute-all-first", "frozen": "Frozen reuse",
            "ours_rt": "Ours+recompute", "ours": r"\textbf{Ours}"}
    order = ["dense", "vz", "caf", "frozen", "ours_rt", "ours"]
    vz_src = {}

    def load(tag, m):
        x = pd.read_csv(f"dlg_{tag}{m}.csv").assign(doc=lambda y: y.doc.astype(str))
        fz = f"dlgvzo_{tag}{m}.csv"
        if os.path.exists(fz):
            z = pd.read_csv(fz).assign(doc=lambda y: y.doc.astype(str))
            x = pd.concat([x[x.method != "vz"], z[z.method == "vz"]], ignore_index=True)
            vz_src[(tag, m)] = "official"
        else:
            vz_src[(tag, m)] = "earlier"
        return x

    def vz_text(tags):
        s = {v for (tg, _), v in vz_src.items() if tg in tags}
        if s == {"official"}:
            return "VisionZip with the official contextual merge"
        if s == {"earlier"}:
            return "VisionZip with the earlier merge"
        return ("VisionZip: official merge where rerun (" + ", ".join(f"{tg}{m}" for (tg, m), v in vz_src.items()
                                                               if tg in tags and v == "official")
                + "), earlier merge elsewhere")

    def block(x, mets):
        out = []
        for k in order:
            if k not in set(x.method):
                continue
            cells = []
            for met in mets:
                v = x[x.method == k][met].mean()
                dif = "--" if k == "ours" else _ci_from_boot(adp.boot(adp.paired(x, "doc", "turn", met, "ours", k)))
                cells += [_abs(v), dif]
            out.append((name[k], cells))
        return out

    ABS = r"\providecommand{\absdiff}[2]{\begin{tabular}[t]{@{}r@{}}#1\\[-2pt]{\scriptsize #2}\end{tabular}}"

    def cell(v, dif):
        """the score and, below it, Ours - method [95% CI] (journal format of manuscript_tables/)"""
        d = "" if dif == "--" else dif.replace(r"{\scriptsize[", "{[")
        return r"\absdiff{" + _abs(v) + "}{" + d + "}"

    def scores(x, mets):
        out = {}
        for k in order:
            if k not in set(x.method):
                continue
            out[k] = [cell(x[x.method == k][met].mean(),
                           "--" if k == "ours" else _ci_from_boot(adp.boot(adp.paired(x, "doc", "turn", met, "ours", k))))
                      for met in mets]
        return out

    def save(fname, text):
        with open(os.path.join(OUT, fname), "w") as f:
            f.write(brand(text))
        print(f"  {OUT}/{fname}")

    # VisDial: methods as rows, columns = model x history
    cols = []
    for mn in ("InternVL3", "InternVL3.5"):
        for tag in ("vdgt", "vdself"):
            x = load(tag, MKEY[mn])
            cols.append(scores(x.assign(rr=x.rr * 100), ["rr"]))
    body = [" & ".join([name[k]] + [c[k][0] for c in cols]) + r" \\" for k in order if all(k in c for c in cols)]
    save("tab_dialog_visdial.tex", "\n".join([
        r"% restructured for the journal text width (methods as rows); data from make_paper_assets.py", ABS,
        r"\begin{table}[!tbp]", r"\centering", r"\footnotesize",
        r"\caption{VisDial dialogues ($n=300$ dialogues of 10 rounds, validation split), each method with its own "
        r"cache; history = the ground-truth answers or the method's own top-ranked option. 100-option ranking by "
        r"mean token log-likelihood; MRR $\times$100 over all rounds. Ours $-$ method: paired differences, bootstrap "
        r"95\% CI resampling whole dialogues (2000 resamples), bold when the interval excludes 0. "
        + vz_text({"vdgt", "vdself"}) + r" at the dialogue budgets of Table~\ref{tab:dialog_vz_budget}. Each cell: "
        r"MRR, and below it Ours $-$ method [95\% CI].}",
        r"\label{tab:dialog_visdial}", r"\setlength{\tabcolsep}{4pt}", r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{InternVL3} & \multicolumn{2}{c}{InternVL3.5} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & GT history & own history & GT history & own history \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]) + "\n")
    # SciGraphQA: one block per model, columns = CIDEr / BLEU-4 / ROUGE-L
    body = []
    for i, mn in enumerate(("InternVL3", "InternVL3.5")):
        x = _quiet(_per_answer_scores_bleu, load("sci", MKEY[mn]))
        s = scores(x, ["cider", "bleu4", "rouge"])
        if i:
            body.append(r"\midrule")
        body.append(r"\multicolumn{4}{l}{\textit{" + mn + r"}} \\")
        body += [" & ".join([name[k]] + s[k]) + r" \\" for k in order if k in s]
    vzs = vz_text({"sci"})
    vzs = ("VisionZip: official contextual merge" if vzs == "VisionZip with the official contextual merge" else vzs)
    save("tab_dialog_scigraph.tex", "\n".join([
        r"% restructured for the journal text width (one column per metric); data from make_paper_assets.py", ABS,
        r"\begin{table}[!tbp]", r"\centering", r"\footnotesize",
        r"\caption{SciGraphQA dialogues ($n=200$ graphs, up to 4 turns, each method's own history; answers in one "
        r"paragraph, at most 192 tokens). Per-answer CIDEr (with its length penalty, $\sigma=6$), BLEU-4 and ROUGE-L "
        r"$\times$100. Each cell: the score, and below it Ours $-$ method with a bootstrap 95\% CI over graphs (2000 "
        r"resamples), bold when it excludes 0. " + vzs + r", budgets of Table~\ref{tab:dialog_vz_budget}.}",
        r"\label{tab:dialog_scigraph}", r"\renewcommand{\arraystretch}{0.92}", r"\begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{lccc}", r"\toprule", r"Method & CIDEr & BLEU-4 & ROUGE-L \\", r"\midrule"] + body + [
        r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]) + "\n")


def _per_answer_scores_bleu(x):
    """analyze_dialog_pairs.per_answer_scores (CIDEr, ROUGE-L per answer) plus per-answer BLEU-4"""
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


def _ci_from_boot(s):
    """analyze_dialog_pairs.boot's '+m [lo, hi] *' -> ci_tex cell"""
    return ci_tex(s.replace(" *", ""))


def note(name, text):
    """replace this figure's line in figure_notes.md"""
    f = os.path.join(OUT, "figure_notes.md")
    lines = open(f).read().rstrip("\n").split("\n") if os.path.exists(f) else ["# Figure notes (for captions)", ""]
    lines = [l for l in lines if not l.startswith(f"- `{name}`")]
    lines.append(f"- `{name}`: {brand(text)}")
    open(f, "w").write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    tab_schedule_pairs()
    tab_main_full()
    g = tab_visionzip()
    tab_selection_protocol()
    tab_appendix_public()
    t = dialogue()
    tab_session_perdata(t)
    tab_session(t)
    fig_vz_tradeoff(g)
    fig_session(t)
    fig_lsweep()
    tab_doc_dialogue()
    fig_doc_dialogue()
    fig_scale_examples()
    fig_adaptive_pool()
    mt = multiturn()
    tab_multiturn_methods(mt)
    fig_multiturn_methods(mt)
    tab_main_full_abs()
    tab_visionzip_abs()
    tab_completion_abs(t)
    tab_position_abs()
    tab_doc_dialogue_abs()
    tab_multiturn_methods_abs(mt)
    tab_overview()
    tab_sens()
    tab_components()
    tab_dialog_vz_budget()
    tab_dialog_benchmarks()


if __name__ == "__main__":
    if len(sys.argv) > 1:              # e.g. make_paper_assets.py fig_scale_examples fig_adaptive_pool
        os.makedirs(OUT, exist_ok=True)
        for f_ in sys.argv[1:]:
            globals()[f_]()
    else:
        main()
