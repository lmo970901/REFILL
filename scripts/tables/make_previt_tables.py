#!/usr/bin/env python3
"""
tab_previt_vs_postvit (2026-10-28 request; existing results only, CPU): the same pixel mask removed BEFORE
the vision encoder (ours) vs applied AFTER it, per model x set.

Accuracy (points, ViT-before - ViT-after, image bootstrap 95%, 2000 resamples), first and later turns,
both question rules: "all" = every question in both stages (vark rule, analyze_core / analyze_rv),
"main" = the main table's split (first = the image's first question in mt_<d><m>_base, later = the rest).
  InternVL3 / 3.5  before mt25_<d><m>_ours.csv   after rv_post_<d><m>.csv (10-28 night, same mask and pool)
  Qwen2.5-VL       before qpv_<d>q_ours.csv      after mt25_<d>q_ours03.csv (analyze_qwen_previt.py)
Latency (ms, 40 images, medians over images; first turn decoding included):
  Qwen2.5-VL  qpv_<d>q_lat_gpumask.csv: pv_bg_L20 (before) and qpost_bg_L20 (after) measured in one run;
              encoder = t_vit + t_mask
  InternVL    lat9_<d><m>_p70(_g01).csv (the main table's latency runs): before = pv_bg_L* (t_vit + t_mask);
              after is not a measured variant: per image, the ours first turn with its pruned-encoder
              time replaced by the same run's Dense encoder time (Dense ms - t_prefill - t_decode) plus the
              same mask time; the LLM part is the same computation (same pool rows), so this is derived,
              not timed (marked in the table)
Writes paper_assets/tab_previt_vs_postvit.tex and previt_vs_postvit_result.txt.

    CUDA_VISIBLE_DEVICES="" python make_previt_tables.py
"""
import os

import numpy as np
import pandas as pd

from latfile import lat_path
from make_paper_assets import ci_tex, write_tab

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3", 20), ("35", "InternVL3.5", 26), ("q", "Qwen2.5-VL", 20)]
K = ["doc", "question"]
B = 2000


def rd(f):
    return pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str))


def rows(f, stage):
    x = rd(f).drop_duplicates(["doc", "question", "stage", "rule"])
    return x[(x.stage == stage) & (x.rule == "fixed:0.25")].set_index(K)


def base_turns(d, m):
    x = rd(f"mt_{d}{m}_base.csv")
    x = x[x.variant == "no_prune"].drop_duplicates(K).copy()
    x["turn"] = x.groupby("doc", sort=False).cumcount()
    x = x.set_index(K)
    return {"first": x.index[x.turn == 0], "later": x.index[x.turn > 0]}


def boot(v):
    v = v.dropna()
    g = v.groupby(level=0)
    s, n = g.sum().values, g.size().values
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(s), (B, len(s)))
    bs = s[i].sum(1) / n[i].sum(1)
    return v.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, len(v)


def s(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def lat(d, m, L):
    if m == "q":
        x = pd.read_csv(f"qpv_{d}q_lat_gpumask.csv")
        x = x[x.stage == "first"].assign(doc=lambda y: y.doc.astype(str))
        pre = x[x.variant == f"pv_bg_L{L}"].set_index("doc")
        post = x[x.variant == f"qpost_bg_L{L}"].set_index("doc")
        j = pre.index.intersection(post.index)
        enc_pre = pre.t_vit.loc[j] + pre.t_mask.loc[j]
        enc_post = post.t_vit.loc[j] + post.t_mask.loc[j]
        return enc_pre, enc_post, pre.ms.loc[j], post.ms.loc[j], "measured"
    f = lat_path(f"lat9_{d}{m}_p70.csv")
    x = pd.read_csv(f)
    x = x[x.stage == "first"].assign(doc=lambda y: y.doc.astype(str))
    pre = x[x.variant == f"pv_bg_L{L}"].set_index("doc")
    de = x[x.variant == "dense"].set_index("doc")
    j = pre.index.intersection(de.index)
    enc_dense = de.ms.loc[j] - de.t_prefill.loc[j] - de.t_decode.loc[j]
    enc_pre = pre.t_vit.loc[j] + pre.t_mask.loc[j]
    enc_post = enc_dense + pre.t_mask.loc[j]
    post_ms = pre.ms.loc[j] - enc_pre + enc_post
    return enc_pre, enc_post, pre.ms.loc[j], post_ms, f"derived ({os.path.basename(f)})"


def main():
    out, tex, grp = [], [], []
    for m, mn, L in MODELS:
        if tex:
            grp.append(len(tex))
        for i, (d, dn) in enumerate(DATA):
            fb = f"qpv_{d}q_ours.csv" if m == "q" else f"mt25_{d}{m}_ours.csv"
            fa = f"mt25_{d}q_ours03.csv" if m == "q" else f"rv_post_{d}{m}.csv"
            qs = base_turns(d, m)
            r = {"model": mn, "set": dn}
            for st in ("first", "later"):
                b, a = rows(fb, st), rows(fa, st)
                j = b.index.intersection(a.index)
                dv = b.anls.loc[j] - a.anls.loc[j]
                r[f"{st} all"] = boot(dv)
                r[f"{st} main"] = boot(dv[dv.index.isin(qs[st])])
            pb = rd(fb).groupby("doc").pool_frac.first().mean()
            pa = rd(fa).groupby("doc").pool_frac.first().mean()
            ep, eq, fp, fq, how = lat(d, m, L)
            r.update({"pool before": pb, "pool after": pa, "enc before": ep.median(), "enc after": eq.median(),
                      "first before": fp.median(), "first after": fq.median(),
                      "first diff": (fp - fq).median(), "enc diff": (ep - eq).median(), "lat": how,
                      "lat images": len(fp)})
            out.append(r)
            tex.append([mn if i == 0 else "", dn] +
                       [ci_tex(s(r[c])) for c in ("first all", "later all", "first main", "later main")] +
                       [f"{r['enc before']:.1f} / {r['enc after']:.1f}",
                        f"{r['first before']:.1f} / {r['first after']:.1f}",
                        f"${r['first diff']:+.1f}$" + (r"$^\dagger$" if how != "measured" else "")])
    T = pd.DataFrame(out)
    with open("previt_vs_postvit_result.txt", "w") as f:
        def p(*a):
            print(*a)
            print(*a, file=f)
        p("ViT-before removal - ViT-after application of the same mask (points, image bootstrap 95%)")
        for _, r in T.iterrows():
            p(f"  {r.model:12s} {r.set:8s} pool {r['pool before']:.3f}/{r['pool after']:.3f} | all: first "
              f"{s(r['first all'])} n={r['first all'][3]} later {s(r['later all'])} n={r['later all'][3]} | main: first "
              f"{s(r['first main'])} n={r['first main'][3]} later {s(r['later main'])} n={r['later main'][3]} | enc "
              f"{r['enc before']:.1f}/{r['enc after']:.1f} ms first {r['first before']:.1f}/{r['first after']:.1f} "
              f"(paired median {r['first diff']:+.1f}) [{r.lat}, {r['lat images']} images]")
        for mn, g in T.groupby("model", sort=False):
            sig = {c: int(sum((t[1] > 0) or (t[2] < 0) for t in g[c])) for c in
                   ("first all", "later all", "first main", "later main")}
            p(f"  {mn}: mean " + " ".join(f"{c} {np.mean([t[0] for t in g[c]]):+.2f}" for c in sig) +
              " | significant " + ", ".join(f"{c} {v}/6" for c, v in sig.items()) +
              f" | enc {g['enc before'].mean():.1f}/{g['enc after'].mean():.1f} ms, first "
              f"{g['first before'].mean():.1f}/{g['first after'].mean():.1f} ms "
              f"(ratio of means {g['first after'].mean() / g['first before'].mean():.3f})")
    write_tab("tab_previt_vs_postvit.tex",
              [], tex,
              r"The same pixel mask removed before the vision encoder (ours) vs.\ applied after it: accuracy "
              r"difference (before $-$ after, official metric $\times$100, image-bootstrap 95\% CI, bold when it "
              r"excludes 0) under both question rules (all: every question as a first and as a later turn; main: "
              r"the main table's split), and encoder and first-turn times (ms, median over 40 images, before / "
              r"after; last column the median paired difference). $^\dagger$InternVL: the after-encoder first "
              r"turn is not a timed variant; it is the same run's ours first turn with the pruned-encoder time "
              r"replaced by the Dense encoder time (the language-model part is the same computation). " +
              r"Times run until the answer is complete (decoding included). Source: make\_previt\_tables.py.",
              "tab:previt_vs_postvit", groups=grp, colspec="llccccccc",
              header=[r" & & \multicolumn{2}{c}{All questions} & \multicolumn{2}{c}{Main split} & "
                      r"\multicolumn{3}{c}{Time (ms)} \\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
                      r"Model & Set & First & Later & First & Later & Encoder & First turn & $\Delta$ first \\"])


if __name__ == "__main__":
    main()
