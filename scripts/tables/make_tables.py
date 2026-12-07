#!/usr/bin/env python3
"""
Regenerate the paper's tables and figures from the result files of scripts/run/run.sh.

    python scripts/tables/make_tables.py --results results [--out results/paper_assets] [--only T1,B2,...]

Runs every generator with the working directory = the results folder (the analysis scripts read the result files
by name from there) and writes the .tex / .pdf / .txt outputs to --out. Nothing in the results folder is changed
except the generators' own text outputs (*_result.txt) and cached helper files. Item ids as in README.md.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PY = sys.executable

# item -> list of (description, argv relative to scripts/tables, extra args)
STEPS = {
    "T1": [("selection protocol (Table 1)", ["make_paper_assets.py", "tab_selection_protocol"])],
    "T2": [("overview (Table 2), every method on REFILL's questions", ["regen_common.py", "{out}"]),
           ("SparseVILA rows with original positions (Tables 2, 3)", ["analyze_svpo.py", "{out}/svpo"])],
    "T4": [("schedule comparison (Table 4), InternVL", ["analyze_core.py"], "core_result.txt"),
           ("schedule comparison (Table 4), Qwen2.5-VL", ["analyze_core.py", "--qwen"], "qwen_core_result.txt"),
           ("first-turn columns with two-decimal intervals (Table 4)", ["make_paper_assets.py", "tab_schedule_pairs"]),
           ("GPU (+%) column: session GPU time vs Compute-All-First without the first question's re-answer "
            "(Table 4, column 'GPU+% (no qi0 re-answer)')", ["gpu_pct.py"], "gpu_pct_result.txt")],
    "T5": [("estimated eight-turn wait (Table 5)", ["-c", "import make_paper_assets as M; import os; "
                                                         "M.OUT=os.environ['REFILL_OUT']; t=M.dialogue(); "
                                                         "M.tab_session(t); M.tab_completion_abs(t)"]),
           ("Compute-All-First row from the same-run re-measurement dlgpp_* (Table 5; session_means_after.csv)",
            ["regen_session_pp.py", "{out}/session"], "session_result.txt")],
    "T6": [("dialogue evaluation (Table 6)", ["analyze_dialogue_qwen.py", "{out}/dialogue"])],
    "T7": [("components with / without s (Tables 7, 8)", ["make_nos_tables.py", "{out}"])],
    "T9": [("position preservation (Table 9)", ["make_paper_assets.py", "tab_position_abs"])],
    "F1": [("first-turn latency breakdown (Figure 1)", ["make_ttft_breakdown.py"]),
           ("visual share (Figure 1)", ["make_vis_share.py"])],
    "F8": [("accuracy vs eight-turn wait (Figure 8)", ["-c", "import make_paper_assets as M; import os; "
                                                             "M.OUT=os.environ['REFILL_OUT']; mt=M.multiturn(); "
                                                             "M.fig_multiturn_methods(mt)"])],
    "F9": [("L sweep (Figure 9)", ["make_paper_assets.py", "fig_lsweep"])],
    "S1": [("SparseVILA re-indexed vs original positions (supplementary S1)", ["analyze_svpo.py", "{out}/svpo"])],
    "S2": [("per-task first / later turns (supplementary S2)", ["regen_main_common.py"])],
    "S3": [("question-agnostic pruning at fixed ratios (supplementary S3)",
            ["make_paper_assets.py", "tab_appendix_public"])],
    "S4": [("pre- vs post-encoder pixel rule (supplementary S4)", ["make_previt_tables.py"]),
           ("pool share figure (supplementary S4)", ["make_paper_assets.py", "fig_adaptive_pool"])],
    "S5": [("LLaVA-NeXT (supplementary S5)", ["make_lnx_tables.py"])],
}
ALIAS = {"T3": "T2", "T8": "T7"}         # produced by the same step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/paper_assets")
    ap.add_argument("--only", default="", help="comma list of item ids (default: all)")
    args = ap.parse_args()
    res = os.path.abspath(args.results)
    out = os.path.abspath(args.out or os.path.join(res, "paper_assets"))
    os.makedirs(out, exist_ok=True)
    items = [ALIAS.get(i, i) for i in args.only.split(",") if i] or list(STEPS)
    items = list(dict.fromkeys(items))
    env = dict(os.environ, REFILL_RESULTS=res, REFILL_OUT=out, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([os.path.join(ROOT, d) for d in
                                           ("scripts/tables", "refill", "baselines", "eval")] +
                                          [os.environ.get("PYTHONPATH", "")]))
    done, fail, t0 = 0, [], time.time()
    steps = [(i, s) for i in items for s in STEPS[i]]
    for k, (item, st) in enumerate(steps):
        desc, argv = st[0], [a.format(out=out) for a in st[1]]
        cmd = [PY] + (argv if argv[0] == "-c" else [os.path.join(HERE, argv[0])] + argv[1:])
        el = time.time() - t0
        eta = f", about {el / k * (len(steps) - k) / 60:.0f} min left" if k else ""
        print(f"[{k + 1}/{len(steps)}] {item}: {desc}{eta}", flush=True)
        log = os.path.join(out, f"make_{item}_{k}.log")
        with open(log, "w") as fh:
            r = subprocess.run(cmd, cwd=res, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if len(st) > 2:                        # scripts that print their table: keep the text output
            with open(log) as fh, open(os.path.join(out, st[2]), "w") as fo:
                fo.write(fh.read())
        if r.returncode:
            fail.append((item, desc, log))
            print(f"    FAILED (see {log})", flush=True)
        else:
            done += 1
    print(f"{done}/{len(steps)} steps done; outputs in {out}")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
