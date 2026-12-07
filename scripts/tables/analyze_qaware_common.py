#!/usr/bin/env python3
"""
Multi-turn comparison with published methods (TASK_question_aware_baselines.md 5;
user decision 2026-10-27: the manuscript's multi-turn table uses real methods).

Methods, each in its own pipeline over the whole image:
  Dense
  VisionZip       time-matched budget (InternVL: analyze_vz_all; Qwen: qab_match.json),
                  question-agnostic, so later turns read the same selection
  SparseVILA A/B  paper settings 55%/5% and 40%/25% (decode share of the pool)
  FastV           K=2, official selection; paper (keep 50%) and time-matched keep
  PyramidDrop     official ranking, stages at 1/4, 1/2, 3/4 depth; paper ratios
                  [0.5, 0.25, 0.125] and time-matched lambda
                  FastV / PyramidDrop later turns two ways: first-cache reuse (the
                  first question's pruned cache) and re-prefill (every question as a
                  first turn; its accuracy = the method's first-turn accuracy on that
                  question)
  Ours            analyze_main --k-later 0.25 --qwen-ours qpv

Accuracy: official metric, points vs Dense on the same questions; first turn =
the image's first question, later = the rest (analyze_main's split). Latency:
qab_<d><m>_lat.csv (40 images, every method in one run, one worker per GPU):
medians per set of the first turn and the later turn; 8-turn wait = first +
7 x later (decoding included, completion excluded, as analyze_dialogue_turns).
Model means = means of the per-set values; speed-ups = ratio of the means.
Ours - method: later-turn and first-turn accuracy and the 8-turn wait, image
bootstrap 95% (wait per image = its first turn + 7 x its median later turn).

    python analyze_qaware.py            # -> qaware_result.txt (tee), qaware_rows.csv, qaware_abs_acc.csv
"""
import contextlib
import io
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

from tradeoff_all import ci

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3"), ("35", "InternVL3.5"), ("q", "Qwen2.5-VL")]
K = ["doc", "question"]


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


def drop_turn0(L):
    """later-turn rows without the image's first question (2026-11-06): onepass_timing re-answers it on the
    completed cache for Ours (pv_bg_L*, turn 0) and on the VisionZip cache (qa_visionzip, no turn column ->
    the row order within image, as written); Dense and the other baselines start at turn 1 already"""
    L = L.copy()
    k = ["variant", "ratio", "doc", "stage"]
    pos = L.groupby(k, sort=False, dropna=False).cumcount()
    L["turn"] = L["turn"].fillna(pos) if "turn" in L else pos
    return L[(L.stage != "later") | ~((L.turn == 0) & L.variant.str.match(r"pv_bg_L\d+$|qa_visionzip$"))]


def pd_tag(stages, lam):
    return f"pdropo{stages[0]}_" + "_".join(f"{int(round(lam ** j * 1000))}" for j in (1, 2, 3))


STAGES = {"3": [7, 14, 21], "35": [9, 18, 27], "q": [7, 14, 21]}


_DENSE = {}


def dense_of(f):
    """Dense per question for a result file run with --no-dense: the Dense of mt25_<d><m>_ours (InternVL) /
    qpv_<d>q_ours (Qwen) -- same images, questions, prompts; checked 2026-10-27: scores 100% equal to the
    accuracy harness's own no_prune on every model x set"""
    import re
    m_ = re.search(r"_(doc|info|chart|text|gqa|pope)(3|35|q)(?:_|\.)", os.path.basename(f))
    d, m = m_.group(1), m_.group(2)
    src = f"qpv_{d}q_ours.csv" if m == "q" else f"mt25_{d}{m}_ours.csv"
    if src not in _DENSE:
        o = pd.read_csv(src).assign(doc=lambda y: y.doc.astype(str))
        _DENSE[src] = o.drop_duplicates(K).set_index(K).dense
    return _DENSE[src]


def load_acc(f, variant, ratio=None):
    """(method, dense) per question: the file's own no_prune as Dense, or (runs with --no-dense) the
    Dense of the matching mt25 / qpv file"""
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))
    y = x[x.variant == variant]
    if ratio is not None:
        y = y[np.isclose(y.keep_ratio, ratio)]
    if not len(y):
        return None
    s = y.drop_duplicates(K).set_index(K).anls
    dn = x[x.variant == "no_prune"].drop_duplicates(K).set_index(K).anls
    if not len(dn):
        dn = dense_of(f)
    j = s.index.intersection(dn.index)
    return s.loc[j], dn.loc[j], x


def first_set(x):
    order = x.drop_duplicates(K)[K]
    return set(map(tuple, order.groupby("doc", sort=False).head(1).values))


def base_turns(fb):
    """analyze_main's question sets: Dense rows of mt_<d><m>_base, turn 0 = first, turns > 0 = later"""
    x = pd.read_csv(fb).assign(doc=lambda y: y.doc.astype(str))
    x = x[x.variant == "no_prune"].drop_duplicates(K)
    t = x.groupby("doc", sort=False).cumcount().values
    q = list(map(tuple, x[K].values))
    return {"first": {k for k, i in zip(q, t) if i == 0}, "later": {k for k, i in zip(q, t) if i > 0}}


REF = {}      # 2026-11-18 (A03): REFILL's questions of the current model x set; every method is restricted to them


def split(s, dn, fq):
    j = s.index.intersection(dn.index)
    isf = np.array([t in fq for t in j])
    out = {"first": (s.loc[j[isf]], dn.loc[j[isf]]), "later": (s.loc[j[~isf]], dn.loc[j[~isf]])}
    if REF.get("cur") is not None:
        for st in ("first", "later"):
            a, b = out[st]
            keep = a.index.isin(list(REF["cur"][st]))
            out[st] = (a[keep], b[keep])
    return out


def ms_ci(d, reps=2000):
    """mean of per-image ms differences with an image-bootstrap 95% CI"""
    v = d.values
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{v.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def strat_ci(diffs, reps=2000):
    """mean over sets of the per-set mean difference, with a 95% CI from resampling
    images within each set (diffs: list of per-question Series indexed (doc, question))"""
    rng = np.random.default_rng(0)
    per = []
    for s in diffs:
        g = s.groupby(level=0)
        per.append((g.sum().values, g.size().values))
    est = np.mean([a.sum() / n.sum() for a, n in per]) * 100
    bs = []
    for _ in range(reps):
        v = []
        for a, n in per:
            i = rng.integers(0, len(a), len(a))
            v.append(a[i].sum() / n[i].sum())
        bs.append(np.mean(v) * 100)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def boot_diff(a, b, by_image=True, reps=2000):
    """image-bootstrap 95% CI of mean(a - b) over common keys (points)"""
    j = a.index.intersection(b.index)
    return ci(a.loc[j] - b.loc[j])


def main():
    g = quiet_run("analyze_main.py", "--k-later", "0.25", "--qwen-ours", "qpv")
    vark_file, vark_load = g["vark_file"], g["vark_load"]
    vzg = quiet_run("analyze_vz_all.py")
    vz_iv = {(r["model"], r["set"]): r["keep"] for r in vzg["rows"] if "keep" in r}
    match = json.load(open("qab_match.json")) if os.path.exists("qab_match.json") else {}
    rows, abs_rows, pair_rows = [], [], []
    for m, mn in MODELS:
        for d, dn in DATA:
            key = f"{d}{m}"
            mt = match.get(key, {})
            fo = vark_file(d, m, "ours")
            O = vark_load(fo)
            # ---- accuracy sources: (label, setting, schedule) -> {"first": (s, dense), "later": (s, dense)}
            fq = None
            fb = f"mt_{d}{m}_base.csv"
            if os.path.exists(fb):
                fq = first_set(pd.read_csv(fb).assign(doc=lambda y: y.doc.astype(str)))
            # the ours file has every question in both stages (analyze_core layout) and more questions per
            # image than the baselines run: keep, as analyze_main, the Dense questions of mt_<d><m>_base --
            # turn 0 in "first", turns > 0 in "later"
            qs = base_turns(fb) if os.path.exists(fb) else None
            if qs is not None:
                O = {st: tuple(v[v.index.isin(qs[st])] for v in O[st]) for st in ("first", "later")}
            acc = {("Ours", "", "hidden completion"): O}
            REF["cur"] = {st: set(O[st][0].index) for st in ("first", "later")}
            # VisionZip
            # VisionZip with the official merge at the re-matched budget (vzo_* InternVL, qab_vz_* Qwen)
            rz = mt.get("vz")
            fz = f"qab_vz_{d}q.csv" if m == "q" else f"vzo_{d}{m}_acc.csv"
            if fz and os.path.exists(fz) and rz is not None:
                s, dn_, x = load_acc(fz, "qa_visionzip", rz)
                acc[("VisionZip", f"{rz:.2f}", "question-agnostic")] = split(s, dn_, fq or first_set(x))
            # SparseVILA paper settings
            for tag, v in (("A 55/5", "svila55pf"), ("B 40/25", "svila40pf")):
                f_ = f"svp_{d}{m}_{tag[0]}.csv"
                if os.path.exists(f_):
                    r_ = load_acc(f_, v)
                    if r_:
                        acc[("SparseVILA", tag, "independent")] = split(r_[0], r_[1], fq or first_set(r_[2]))
            # FastV / PyramidDrop
            # paper settings in qab_<key>_p.csv, time-matched ones in qab_<key>_m.csv (the paper file
            # when the matched value equals the paper one)
            fpp, fpm = f"qab_{key}_p.csv", f"qab_{key}_m.csv"

            def src(v, paper):
                return fpp if abs(v - paper) < 1e-9 else fpm
            if os.path.exists(fpp):
                for setting, r_fv in (("paper", 0.5), ("matched", mt.get("fastv"))):
                    if r_fv is None:
                        continue
                    fq_ = src(r_fv, 0.5)
                    if not os.path.exists(fq_):
                        continue
                    a = load_acc(fq_, "fastv_k2", r_fv)
                    b = load_acc(fq_, "fastv_k2_reuse", r_fv)
                    lab = f"{setting} {r_fv:.2f}"
                    if a:
                        sa = split(a[0], a[1], fq or first_set(a[2]))
                        acc[("FastV", lab, "re-prefill")] = sa
                        if b:
                            sb = split(b[0], b[1], fq or first_set(b[2]))
                            acc[("FastV", lab, "first-cache reuse")] = {"first": sa["first"], "later": sb["later"]}
                for setting, lam in (("paper", 0.5), ("matched", mt.get("pdrop"))):
                    if lam is None:
                        continue
                    fq_ = src(lam, 0.5)
                    if not os.path.exists(fq_):
                        continue
                    tg = pd_tag(STAGES[m], lam)
                    a, b = load_acc(fq_, tg), load_acc(fq_, tg + "_reuse")
                    lab = f"{setting} l={lam:.2f}"
                    if a:
                        sa = split(a[0], a[1], fq or first_set(a[2]))
                        acc[("PyramidDrop", lab, "re-prefill")] = sa
                        if b:
                            sb = split(b[0], b[1], fq or first_set(b[2]))
                            acc[("PyramidDrop", lab, "first-cache reuse")] = {"first": sa["first"], "later": sb["later"]}
            # ---- latency (one run per model x set)
            fl = f"qab_{key}_lat.csv"
            L = drop_turn0(pd.read_csv(fl).assign(doc=lambda y: y.doc.astype(str))) if os.path.exists(fl) else None

            def lat(v, ratio=None, stage="first"):
                if L is None:
                    return None
                y = L[(L.variant == v) & (L.stage == stage)]
                if ratio is not None:
                    y = y[np.isclose(y.ratio, ratio)]
                return y if len(y) else None

            def lat_of(meth, setting, sched):
                if L is None:
                    return None
                if meth == "Dense":
                    return lat("dense"), lat("dense", stage="later")
                if meth == "Ours":
                    v = [u for u in L.variant.unique() if u.startswith("pv_bg_L")][0]
                    return lat(v), lat(v, stage="later")
                if meth == "VisionZip":
                    return lat("qa_visionzip", float(setting)), lat("qa_visionzip", float(setting), "later")
                if meth == "SparseVILA":
                    v = "svila_pf_p55_r5" if setting.startswith("A") else "svila_pf_p40_r25"
                    return lat(v), lat(v, stage="later")
                if meth == "FastV":
                    r_ = float(setting.split()[1])
                    later = lat("fastv_k2", r_, "later") if sched == "first-cache reuse" else \
                        lat("fastv_k2_reprefill", r_, "later")
                    return lat("fastv_k2", r_), later
                if meth == "PyramidDrop":
                    tg = pd_tag(STAGES[m], float(setting.split("=")[1]))
                    later = lat(tg, stage="later") if sched == "first-cache reuse" else lat(tg + "_reprefill", stage="later")
                    return lat(tg), later

            dense_l = lat_of("Dense", "", "")
            items = [(("Dense", "", "full cache"), None)] + list(acc.items())
            ours_w = None
            for (meth, setting, sched), A in items:
                r = {"model": mn, "set": dn, "method": meth, "setting": setting, "schedule": sched,
                     "cfg": cfg_of(meth, setting)}
                if A is not None:
                    for st in ("first", "later"):
                        s, dd = A[st]
                        r[f"acc {st}"] = (s - dd.reindex(s.index)).mean() * 100
                        r[f"n {st}"] = len(s)
                        abs_rows.append({"model": mn, "set": dn, "method": meth, "setting": setting,
                                         "cfg": cfg_of(meth, setting), "schedule": sched, "turn": st, "n_questions": len(s),
                                         "acc": s.mean() * 100, "dense_same_q": dd.reindex(s.index).mean() * 100})
                else:
                    r["acc first"] = r["acc later"] = 0.0
                lt = lat_of(meth, setting, sched)
                if lt and lt[0] is not None and lt[1] is not None:
                    f_, l_ = lt
                    r["first ms"] = f_.ms.median()
                    r["later ms"] = l_.ms.median()
                    r["wait8"] = r["first ms"] + 7 * r["later ms"]
                    w = f_.set_index("doc").ms + 7 * l_.groupby("doc").ms.median()
                    r["_w"] = w.dropna()
                    if meth == "Ours":
                        ours_w = r["_w"]
                rows.append(r)
            # ours - method, paired over images (accuracy) and images (8-turn wait)
            for r in rows:
                if r["model"] != mn or r["set"] != dn or r["method"] in ("Ours", "Dense"):
                    continue
                A = acc.get((r["method"], r["setting"], r["schedule"]))
                pr = {"model": mn, "set": dn, "method": r["method"], "setting": r["setting"],
                      "schedule": r["schedule"], "cfg": r["cfg"]}
                if A is not None:
                    for st in ("first", "later"):
                        pr[f"ours - m {st}"] = boot_diff(O[st][0], A[st][0])
                        j = O[st][0].index.intersection(A[st][0].index)
                        pr[f"_d {st}"] = O[st][0].loc[j] - A[st][0].loc[j]
                        pr[f"n {st}"] = len(j)                 # paired questions (2026-11-06)
                if ours_w is not None and "_w" in r:
                    pr["wait8 m - ours ms"] = ms_ci((r["_w"] - ours_w.reindex(r["_w"].index)).dropna())
                pair_rows.append(pr)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    cols = ["model", "set", "method", "setting", "schedule", "acc first", "acc later", "first ms", "later ms", "wait8"]
    cols = [c for c in cols if c in t]
    print("== per set (accuracy points vs Dense; ms medians over 40 images)")
    print(t[cols].round(2).to_string(index=False))
    print("\n== model means over the sets (speed-up = Dense mean / method mean)")
    num = [c for c in ("acc first", "acc later", "first ms", "later ms", "wait8") if c in t]
    # time-matched values differ per set -> one model-level row per cfg ("matched"), value kept per set
    mm = t.groupby(["model", "method", "cfg", "schedule"], sort=False)[num].mean().reset_index()
    mm["sets"] = t.groupby(["model", "method", "cfg", "schedule"], sort=False).size().values
    mm = mm.rename(columns={"cfg": "setting"})
    for c in ("first ms", "wait8"):
        if c in mm:
            dref = mm[mm.method == "Dense"].set_index("model")[c]
            mm[f"x {c}"] = mm.model.map(dref) / mm[c]
    print(mm.round(2).to_string(index=False))
    pt = pd.DataFrame(pair_rows)
    # model level: ours - method over the six sets, images resampled within each set
    pm = []
    if len(pt):
        for (mn_, me, se, sc), u in pt.groupby(["model", "method", "cfg", "schedule"], sort=False):
            e = {"model": mn_, "method": me, "setting": se, "schedule": sc, "sets": len(u)}
            for st in ("first", "later"):
                ds = [d_ for d_ in u.get(f"_d {st}", []) if isinstance(d_, pd.Series) and len(d_)]
                if ds:
                    e[f"ours - m {st}"] = strat_ci(ds)
            pm.append(e)
    pm = pd.DataFrame(pm)
    if len(pm):
        print("\n== model level, mean over the sets: ours - method (points, images resampled within each set)")
        print(pm.to_string(index=False))
        pm.to_csv("qaware_pairs_model.csv", index=False)
    pt = pt.drop(columns=[c for c in pt if c.startswith("_")])
    if len(pt):
        print("\n== ours - method (accuracy points; 8-turn wait method - ours in ms; image bootstrap 95%)")
        print(pt.to_string(index=False))
    t.drop(columns=[c for c in t if c.startswith("_")]).to_csv("qaware_rows.csv", index=False)
    mm.to_csv("qaware_means.csv", index=False)
    pt.to_csv("qaware_pairs.csv", index=False)
    pd.DataFrame(abs_rows).to_csv("qaware_abs_acc.csv", index=False)
    return t, mm, pt, pm


def cfg_of(meth, setting):
    """model-level grouping: the time-matched value differs per set."""
    if meth == "VisionZip" or setting.startswith("matched"):
        return "matched"
    return setting


if __name__ == "__main__":
    main()
