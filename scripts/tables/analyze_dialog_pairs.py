#!/usr/bin/env python3
"""
Paired differences in the real-dialogue evaluation (dialog_eval.py output):
Ours - Frozen reuse, Ours - Compute-all-first, Ours - Ours+text recompute, with a
dialogue (VisDial) / graph (SciGraphQA) bootstrap 95% CI over the same units.
  VisDial    MRR x 100 per dialogue (all rounds, and later rounds only: round index >= 1,
             where the methods differ), both history modes
  SciGraphQA per-answer CIDEr (idf of the whole evaluation set, fixed: an approximation of
             the corpus score that makes the bootstrap cheap) and ROUGE-L, x 100, all turns
             and per turn index
Files: dlg_vdgt<m>.csv, dlg_vdself<m>.csv, dlg_sci<m>.csv.

    python analyze_dialog_pairs.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
MODELS = (("3", "InternVL3"), ("35", "InternVL3.5"))
OTHERS = (("frozen", "Frozen"), ("caf", "Compute-all-first"), ("ours_rt", "Ours+recompute"))
REPS = 2000
pd.set_option("display.width", 220)


def boot(per_unit_diff):
    """mean over units and bootstrap 95% CI; per_unit_diff: (sum of diffs, count) per unit"""
    s, c = per_unit_diff
    rng = np.random.default_rng(0)
    n = len(s)
    b = [s[i].sum() / c[i].sum() for i in (rng.integers(0, n, n) for _ in range(REPS))]
    lo, hi = np.percentile(b, [2.5, 97.5])
    mu = s.sum() / c.sum()
    tag = " *" if lo > 0 or hi < 0 else ""
    return f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]{tag}"


def paired(df, unit, key, val, a, b, mask=None):
    x = df if mask is None else df[mask]
    p = x.pivot_table(index=[unit, key], columns="method", values=val, aggfunc="first")
    d = (p[a] - p[b]).dropna()
    g = d.groupby(level=0)
    return g.sum().values, g.size().values.astype(float)


def visdial():
    out = []
    for m, mn in MODELS:
        for h, f in (("gt", f"dlg_vdgt{m}.csv"), ("self", f"dlg_vdself{m}.csv")):
            if not os.path.exists(f):
                continue
            x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str), rr=lambda y: y.rr * 100)
            for o, on in OTHERS:
                out.append({"model": mn, "history": h, "Ours minus": on,
                            "all rounds": boot(paired(x, "doc", "turn", "rr", "ours", o)),
                            "rounds >= 1": boot(paired(x, "doc", "turn", "rr", "ours", o, x.turn >= 1))})
    print("===== VisDial: MRR x 100, Ours - other, paired per dialogue (300), bootstrap 95% CI (* excludes 0) =====")
    print(pd.DataFrame(out).to_string(index=False))


def per_answer_scores(x):
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    x = x.reset_index(drop=True)
    tk = PTBTokenizer()
    keys = list(range(len(x)))
    pred = tk.tokenize({i: [{"caption": p if isinstance(p, str) else ""}] for i, p in zip(keys, x.pred)})
    gold = tk.tokenize({i: [{"caption": str(g)}] for i, g in zip(keys, x.gold)})
    # CIDEr idf from the references of the whole file (all methods share the same references)
    _, cs = Cider().compute_score(gold, pred)
    _, rs = Rouge().compute_score(gold, pred)
    return x.assign(cider=np.asarray(cs) * 100, rouge=np.asarray(rs) * 100)


def scigraph():
    out = []
    for m, mn in MODELS:
        f = f"dlg_sci{m}.csv"
        if not os.path.exists(f):
            continue
        x = per_answer_scores(pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)))
        for met in ("cider", "rouge"):
            for o, on in OTHERS:
                r = {"model": mn, "metric": "CIDEr" if met == "cider" else "ROUGE-L", "Ours minus": on,
                     "all turns": boot(paired(x, "doc", "turn", met, "ours", o))}
                for t in sorted(x.turn.unique()):
                    r[f"turn {t}"] = boot(paired(x, "doc", "turn", met, "ours", o, x.turn == t))
                out.append(r)
    print("\n===== SciGraphQA: per-answer CIDEr / ROUGE-L x 100, Ours - other, paired per graph (200), "
          "bootstrap 95% CI (* excludes 0) =====")
    print("(turn 0 is the same first turn for Ours, Frozen and Ours+recompute: differences there are 0)")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    visdial()
    scigraph()
