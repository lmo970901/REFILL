"""tab_components with a 'REFILL (no s, s = 1)' row per model, and an appendix table of s vs s = 1 per task.
Existing rows: make_paper_assets.tab_components run as is in addcrit/shadow_iv3f32 (InternVL3 fp32 eager accuracy).
New row (main split, six-task means, as tab_components):
  accuracy     nos_<d>3_f32.csv / nos_<d>35.csv vs their dense column, split by mt_<d><m>_base[_f32] turns
  first answer mean Dense ms / mean s=1 ms, both from nos_<d><m>_lat (s=1 run, 40 images; tab_components takes
               the Dense / REFILL ms from lat6_*_abl, a separate run)
  completion   median 'bg' ms of pv_bg_L* in nos_<d><m>_lat, six-task mean
Output to the scratch folder only (nothing in the working folder is written).
    CUDA_VISIBLE_DEVICES="" python make_nos_tables.py [<output folder>]"""
import builtins
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("REFILL_OUT", "paper_assets"))   # output folder
WD = os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd()))   # folder with the result files
SHADOW = WD
_open = builtins.open


def guarded_open(file, mode="r", *a, **kw):
    if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
        p = os.path.abspath(os.fsdecode(file))
        if p.startswith(WD + "/") and not p.startswith(HERE + "/"):   # the output folder may sit inside the results folder
            file = os.path.join(HERE, "sink_" + os.path.basename(p))
    return _open(file, mode, *a, **kw)


builtins.open = guarded_open
os.chdir(SHADOW)
sys.path.insert(0, SHADOW)
import make_paper_assets as M  # noqa: E402

M.OUT = HERE
K = ["doc", "question"]
DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"), ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3", "_f32"), ("35", "InternVL3.5", "")]
S_IMG = pd.read_csv(f"{WD}/nos_s_per_image.csv", dtype={"doc": str}).set_index("doc").s
B = 2000


def W(f):
    return os.path.join(WD, f)


def turns(d, m, suf):
    b = pd.read_csv(W(f"mt_{d}{m}_base{suf}.csv")).assign(doc=lambda y: y.doc.astype(str))
    b = b[b.variant == "no_prune"].drop_duplicates(K).copy()
    b["turn"] = b.groupby("doc", sort=False).cumcount()
    return b.set_index(K).turn


def acc(f, tr):
    x = pd.read_csv(W(f)).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(K + ["stage", "rule"])
    out = {}
    for st in ("first", "later"):
        y = x[(x.stage == st) & (x.rule == "fixed:0.25")].set_index(K)
        t = tr.reindex(y.index)
        out[st] = y[(t == 0) if st == "first" else (t > 0)]
    return out, x.drop_duplicates("doc").set_index("doc").pool_frac


def boot(d):
    g = d.groupby(level=0)
    s, c = g.sum().values, g.size().values
    rng = np.random.default_rng(0)
    return np.array([s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(B))])


def ci_str(d):
    lo, hi = np.percentile(boot(d), [2.5, 97.5])
    return f"{d.mean() * 100:+.6f} [{lo * 100:+.6f}, {hi * 100:+.6f}]"


def lat(f):
    x = pd.read_csv(W(f))
    v = [u for u in x.variant.unique() if u.startswith("pv_bg")][0]
    first = x[(x.stage == "first")]
    return (first[first.variant == "dense"].ms.median(), first[first.variant == v].ms.median(),
            x[(x.stage == "bg") & (x.variant == v)].ms.median())


# ---------------------------------------------------------------- new rows and the appendix table
new_rows, app_rows, check = {}, [], []
for m, mn, suf in MODELS:
    a = {"first": [], "later": []}
    T = {"first": [], "later": [], "all": []}                  # per-task differences for the six-task mean
    dms, nms, cms, sdms, sms, scms = [], [], [], [], [], []
    for d, dn in DATA:
        tr = turns(d, m, suf)
        S, ps = acc(f"mt25_{d}{m}_ours{suf}.csv", tr)
        N, pn = acc(f"nos_{d}{m}{suf}.csv", tr)
        row = [mn if d == "doc" else "", dn, f"{ps.mean() * 100:.0f} / {pn.mean() * 100:.0f}"]
        both = []
        for st in ("first", "later"):
            a[st].append(((N[st].anls - N[st].dense) * 100).mean())
            j = S[st].index.intersection(N[st].index)
            both.append(S[st].loc[j].anls - N[st].loc[j].anls)
            T[st].append(both[-1])
            row.append(M.ci_tex(ci_str(both[-1])))
        T["all"].append(pd.concat(both))
        row.append(M.ci_tex(ci_str(pd.concat(both))))
        dn_, n_, c_ = lat(f"nos_{d}{m}_lat.csv")
        ds_, s_, cs_ = lat(f"nos_{d}{m}_slat.csv")
        dms.append(dn_); nms.append(n_); cms.append(c_); sdms.append(ds_); sms.append(s_); scms.append(cs_)
        row += [f"{ds_ / s_:.2f} / {dn_ / n_:.2f}"]
        app_rows.append(row)
        if d in ("doc", "info"):                                 # images with s > 1 only
            sub = ["", dn + r" ($s>1$)"]
            up_imgs = [i for i in ps.index if S_IMG.get(i, 1.0) > 1 + 1e-9]
            sub.append(f"{ps.loc[up_imgs].mean() * 100:.0f} / {pn.loc[up_imgs].mean() * 100:.0f}")
            both = []
            for st in ("first", "later"):
                j = S[st].index.intersection(N[st].index)
                dd = S[st].loc[j].anls - N[st].loc[j].anls
                dd = dd[np.isin(dd.index.get_level_values(0), up_imgs)]
                both.append(dd)
                sub.append(M.ci_tex(ci_str(dd)) if len(dd) else "--")
            sub.append(M.ci_tex(ci_str(pd.concat(both))))
            sub.append(f"({len(up_imgs)} images)")
            app_rows.append(sub)
    mrow = ["", "Six-task mean", "--"]
    for st in ("first", "later", "all"):                      # equal task weights, images resampled per task
        mu = np.mean([d_.mean() for d_ in T[st]])
        lo, hi = np.percentile(np.mean([boot(d_) for d_ in T[st]], axis=0), [2.5, 97.5])
        mrow.append(M.ci_tex(f"{mu * 100:+.6f} [{lo * 100:+.6f}, {hi * 100:+.6f}]"))
    mrow.append(f"{np.mean(sdms) / np.mean(sms):.2f} / {np.mean(dms) / np.mean(nms):.2f}")
    app_rows.append(mrow)
    new_rows[mn] = [f"{np.mean(dms) / np.mean(nms):.2f}", f"${np.mean(a['first']):+.2f}$",
                    f"${np.mean(a['later']):+.2f}$", f"{np.mean(cms):.1f}"]
    check.append(f"{mn}: in the paired runs, REFILL (s) x{np.mean(sdms) / np.mean(sms):.2f}, completion "
                 f"{np.mean(scms):.1f} ms; s=1 x{np.mean(dms) / np.mean(nms):.2f}, completion {np.mean(cms):.1f} ms")

# ---------------------------------------------------------------- tab_components with the new row
cap = {}
real_write = M.write_tab


def capture(name, cols, rows, caption, label, **kw):
    cap.update(name=name, cols=cols, rows=rows, caption=caption, label=label, kw=kw)


M.write_tab = capture
M.tab_components()
M.write_tab = real_write
rows, out, grp = cap["rows"], [], []
for r in rows:
    if r[0].startswith(r"\multirow"):
        mn = r[0].split("{")[-1].rstrip("}")
        if out:
            grp.append(len(out))
        r = [r[0].replace(r"\multirow{3}", r"\multirow{4}")] + r[1:]
    out.append(r)
    if r"\textbf{" in r[1]:                                   # after the REFILL row of this model
        out.append(["", r"REFILL (no $s$, $s = 1$)"] + new_rows[mn])
kw = dict(cap["kw"], groups=grp)
real_write("tab_components_nos.tex", cap["cols"], out, cap["caption"], cap["label"], **kw)

real_write("tab_nos_appendix.tex", [], app_rows,
           r"REFILL with and without the resolution correction $s$ (InternVL3 fp32 attention, InternVL3.5; main split). "
           r"Accuracy columns report REFILL with $s$ minus REFILL with $s = 1$ in points, with image-bootstrap 95\% "
           r"intervals; pool and first-answer speed-up (vs.\ dense, 40 images, both timed back to back on the same GPU) "
           r"are given as with $s$ / $s = 1$. All turns pools the first- and later-turn questions of the same images. Rows marked $s>1$ use only the images whose correction factor exceeds 1.",
           "tab:nos_appendix", colspec="llccccc",
           header=[" & ".join(r"\textbf{" + c + "}" for c in
                              ["Model", "Task", r"Pool (\%)", r"First $\Delta$acc.", r"Later $\Delta$acc.",
                               r"All turns $\Delta$acc.", r"First answer ($\times$)"]) + r" \\"],
           groups=sorted({i for i, r in enumerate(app_rows) if i and r[0]} |
                  {i for i, r in enumerate(app_rows) if r[1] == "Six-task mean"}))
print("\n".join(check))
