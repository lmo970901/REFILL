#!/usr/bin/env python3
"""
4-turn / 8-turn dialogue comparison (TASK_dialogue_turns.md section 3).
Latency from dlg_<d><m>_lat.csv (onepass_timing.py --dialog, 40 images, GPU
alone); accuracy from the existing accuracy files. Schedules:
  Dense               first: dense prefill        later: whole dense cache
  Compute-all-first   first: pv_k0 (whole pool at every layer)   later: 25% per question
                      (SparseVILA-style schedule; was "(2) K=0")
  Re-prefill          first: ours   later: our first-turn path from scratch per question
                      (encoder output reused; "+enc" also redoes encoder + mask)
  Frozen reuse        first: ours   later: the first turn's reduced cache (was "(3)")
  Ours                first: ours   completion between turns   later: 25% per question
For n = 1, 4, 8 ("standard session" from per-turn medians: first + (n-1) x
later; not every set has n questions per image) and for the set's real mean
number of questions per image:
  wait      first + (n-1) x later; completion not included (it runs while the
            user reads the answer)
  wait+c    Ours only: + completion (next question arrives at once)
  GPU       wait + completion (Ours)
  x Ours    wait / Ours' wait
Two clocks: "full" = measured turn time incl. decoding (answer lengths differ
per method), "ttft" = without decoding (time to the first answer token).
--acc-split main (default since 2026-10-27): accuracy on analyze_main's questions (mt_<d><m>_base Dense
rows, turn 0 = first, turns > 0 = later), as the main table. --acc-split all: the earlier layout below.
Accuracy vs dense (points; first turn over all questions, later turns over all
questions as later turns, as analyze_core.py): Dense 0; Compute-all-first
core_*_124 first fixed:1.0 / later fixed:0.25; Re-prefill = our first-turn
accuracy on every question (mt25_*_ours / qpv_*q_ours, first turn); Frozen
core_*_3 (reuse); Ours core_*_124 first fixed:0.25 / later fixed:0.25.

    python analyze_dialogue_turns.py            # full clock
    python analyze_dialogue_turns.py --ttft     # without decoding
"""
import os
import sys

import pandas as pd

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3", 20), ("35", "InternVL3.5", 26), ("q", "Qwen2.5-VL", 20)]
TTFT = "--ttft" in sys.argv
# accuracy split (2026-10-27): "main" = first turn is each image's first question, later turns the rest
# (analyze_main, the main table); "all" = every question both as a first and as a later turn (analyze_core,
# the earlier output of this script)
ACC_SPLIT = sys.argv[sys.argv.index("--acc-split") + 1] if "--acc-split" in sys.argv else "main"
NS = (1, 4, 8)
pd.set_option("display.width", 250)


def clock(y):
    return (y.ms - y.t_decode.fillna(0)) if TTFT else y.ms


def lat(f, L):
    x = pd.read_csv(f)
    first = lambda v: clock(x[(x.variant == v) & (x.stage == "first")]).median()
    later = lambda v: clock(x[(x.variant == v) & (x.stage == "later") & (x.turn >= 1)]).median()
    bg = x[(x.variant == f"pv_bg_L{L}") & (x.stage == "bg")].ms.median()
    rp = x[x.variant == f"reprefill_L{L}"]
    turns = x[(x.variant == "dense")].groupby("doc").size().mean()
    ours_first = first(f"pv_bg_L{L}")
    return {
        "Dense": (first("dense"), later("dense"), 0.0),
        "Compute-all-first": (first("pv_k0"), later("pv_k0"), 0.0),
        "Re-prefill": (ours_first, later(f"reprefill_L{L}"), 0.0),
        "Re-prefill +enc": (ours_first, (clock(rp) + rp.enc_ms).median(), 0.0),
        "Frozen reuse": (ours_first, later(f"frozen_L{L}"), 0.0),
        "Ours": (ours_first, later(f"pv_bg_L{L}"), bg),
    }, turns


def base_turns(d, m):
    """analyze_main's question sets: the Dense rows of mt_<d><m>_base, turn 0 = first, turns > 0 = later
    (the vark files hold more questions per image than the base run; the main table uses the base's)"""
    fb = f"mt_{d}{m}_base.csv"
    x = pd.read_csv(fb).assign(doc=lambda z: z.doc.astype(str))
    x = x[x.variant == "no_prune"].drop_duplicates(["doc", "question"])
    t = x.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, x[["doc", "question"]].values))
    return {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}


def acc_pairs(d, m):
    """(first, later) accuracy vs dense in points per schedule, None if a file is missing"""
    qs = base_turns(d, m) if ACC_SPLIT == "main" else None

    def keep(y, turn):
        """turn: "first" / "later" -> the questions of that turn under ACC_SPLIT"""
        if qs is None:
            return y
        return y[[(a, b) in qs[turn] for a, b in zip(y.doc, y.question)]]

    def sel(f, st, rule, turn=None):
        if not os.path.exists(f):
            return None
        y = pd.read_csv(f).assign(doc=lambda z: z.doc.astype(str))
        y = y[(y.stage == st) & (y.rule == rule)].drop_duplicates(["doc", "question"])
        y = keep(y, turn or st)
        return (y.anls - y.dense).mean() * 100 if len(y) else None
    c124, c3 = f"core_{d}{m}_124.csv", f"core_{d}{m}_3.csv"

    def frozen_later():
        # core_*_3 ran --reuse-only (no dense column): take dense of the same question from core_*_124
        if not (os.path.exists(c3) and os.path.exists(c124)):
            return None
        y = pd.read_csv(c3).assign(doc=lambda z: z.doc.astype(str))
        y = y[(y.stage == "reuse") & (y.rule == "fixed:0.25")].drop_duplicates(["doc", "question"])
        y = keep(y, "later")
        dn = pd.read_csv(c124).assign(doc=lambda z: z.doc.astype(str))
        dn = dn[dn.stage == "first"].drop_duplicates(["doc", "question"]).set_index(["doc", "question"]).dense
        y = y.set_index(["doc", "question"])
        j = y.index.intersection(dn.index)
        return (y.anls.loc[j] - dn.loc[j]).mean() * 100 if len(j) else None
    ofile = f"qpv_{d}q_ours.csv" if m == "q" else f"mt25_{d}{m}_ours.csv"
    ours_first = sel(c124, "first", "fixed:0.25")
    rp = sel(ofile, "first", "fixed:0.25")
    rpl = sel(ofile, "first", "fixed:0.25", "later")       # our first-turn path on the later questions
    return {"Dense": (0.0, 0.0),
            "Compute-all-first": (sel(c124, "first", "fixed:1.0"), sel(c124, "later", "fixed:0.25")),
            "Re-prefill": (rp, rpl), "Re-prefill +enc": (rp, rpl),
            "Frozen reuse": (ours_first, frozen_later()),
            "Ours": (ours_first, sel(c124, "later", "fixed:0.25"))}


rows = []
for m, mn, L in MODELS:
    for d, dn in DATA:
        f = f"dlg_{d}{m}_lat.csv"
        if not os.path.exists(f):
            continue
        T, turns = lat(f, L)
        A = acc_pairs(d, m)
        o_first, o_later, o_bg = T["Ours"]
        for meth, (fi, la, bg) in T.items():
            r = {"model": mn, "set": dn, "method": meth, "first": fi, "later": la, "compl": bg,
                 "acc first": A[meth][0], "acc later": A[meth][1], "turns (real)": turns}
            for n in list(NS) + ["real"]:
                nn = turns if n == "real" else n
                w = fi + (nn - 1) * la
                wo = o_first + (nn - 1) * o_later
                r[f"wait n={n}"] = w
                r[f"x Ours n={n}"] = w / wo
                if meth == "Ours":
                    r[f"wait+c n={n}"] = w + bg
                r[f"GPU n={n}"] = w + bg
            rows.append(r)

if not rows:
    print("no dlg_*_lat.csv yet")
    sys.exit()
t = pd.DataFrame(rows)
print(f"clock: {'time to first answer token (no decoding)' if TTFT else 'full turn incl. decoding'}; "
      f"n=4/8 = standard session from per-turn medians (not every set has that many questions per image); "
      f"'real' = the set's mean questions per image; completion is not in 'wait' (Ours: see wait+c)")
cols = ["method", "first", "later", "compl", "acc first", "acc later"] + \
       [f"wait n={n}" for n in NS] + ["wait n=real", "x Ours n=4", "x Ours n=8", "GPU n=8"]
for (mn, dn), g in t.groupby(["model", "set"], sort=False):
    print(f"\n===== {mn}, {dn} (real mean {g['turns (real)'].iloc[0]:.1f} questions per image) =====")
    print(g[cols].round(2).to_string(index=False))
print("\n===== mean over sets per model (x Ours = ratio of means: mean wait / Ours' mean wait) =====")
num = [c for c in cols if c != "method"] + ["wait+c n=4", "wait+c n=8"]
mt = t.groupby(["model", "method"], sort=False)[num].mean()
for n in (4, 8):
    ow = mt.xs("Ours", level="method")[f"wait n={n}"]
    mt[f"x Ours n={n}"] = [mt.loc[k, f"wait n={n}"] / ow[k[0]] for k in mt.index]
print(mt.round(2).to_string())
