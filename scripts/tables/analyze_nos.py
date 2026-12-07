"""REFILL with vs without the resolution correction s (grads:0.04 vs grad:0.04 = s fixed to 1), InternVL3 (fp32 eager)
and InternVL3.5, six main-split tasks; first turn = each image's first question, later turns = the rest (order from
mt_<d><m>_base[_f32].csv no_prune rows, as analyze_main.py). Differences are s - (s=1), image-bootstrap 95% (2000,
seed 0). Six-task mean: mean of the per-task means, interval from the mean of per-task bootstrap draws (images
resampled within each task). DocVQA / InfoVQA also on the images with s > 1 only.
Latency: same 40 images, s and s=1 timed back to back on the same GPU (nos_<d><m>_slat / _lat); first turn = median
ms of pv_bg_L* (as analyze_main.py); speed-up over Dense = mean of the task medians of Dense / mean of the method's.
Reads only; run from the working folder:
    CUDA_VISIBLE_DEVICES="" python analyze_nos.py"""
import io
import os

import numpy as np
import pandas as pd

K = ["doc", "question"]
MODELS = [("3", "InternVL3", "_f32"), ("35", "InternVL3.5", "")]
DATA = [("doc", "DocVQA", "docvqa_holdout"), ("info", "InfoVQA", "infovqa_holdout"), ("chart", "ChartQA", "chartqa_holdout"),
        ("text", "TextVQA", "textvqa_holdout"), ("gqa", "GQA", "gqa_eval"), ("pope", "POPE", "pope_eval")]
SC = os.path.join(os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd())), "nos_s_per_image.csv")
B = 2000


def s_per_image():
    """InternVL s per image (previt.py grads), cached in the scratch folder"""
    if os.path.exists(SC):
        return pd.read_csv(SC, dtype={"doc": str}).set_index("doc").s
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("OpenGVLab/InternVL3-8B-hf")
    rows = []
    for d, _, pq in DATA:
        x = pd.read_parquet(f"{pq}.parquet").assign(docId=lambda y: y.docId.astype(str)).drop_duplicates("docId")
        for _, r in x.iterrows():
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            t = proc.image_processor(images=img, crop_to_patches=True, return_tensors="pt")["pixel_values"].shape[0]
            n_main = t - 1 if t > 1 else 1
            w, h = img.size
            rows.append((d, r.docId, max(1.0, (n_main * 448.0 * 448.0 / max(1.0, w * h)) ** 0.5)))
    s = pd.DataFrame(rows, columns=["task", "doc", "s"])
    s.to_csv(SC, index=False)
    return s.set_index("doc").s


def turns(d, m, suf):
    b = pd.read_csv(f"mt_{d}{m}_base{suf}.csv").assign(doc=lambda y: y.doc.astype(str))
    dn = b[b.variant == "no_prune"].drop_duplicates(K).copy()
    dn["turn"] = dn.groupby("doc").cumcount()
    return dn.set_index(K).turn


def acc(f, tr):
    x = pd.read_csv(f).assign(doc=lambda y: y.doc.astype(str)).drop_duplicates(K + ["stage", "rule"])
    out = {}
    for st in ("first", "later"):
        y = x[(x.stage == st) & (x.rule == "fixed:0.25")].set_index(K)
        t = tr.reindex(y.index)
        out[st] = y[(t == 0) if st == "first" else (t > 0)]
    return out, x.drop_duplicates("doc").set_index("doc").pool_frac


def boot(d):
    """d: per-question differences indexed by (doc, question); bootstrap draws of the mean over images"""
    g = d.groupby(level=0)
    s, c = g.sum().values, g.size().values
    rng = np.random.default_rng(0)
    return np.array([s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(B))])


def fmt(m, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return f"{m * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"


def first_lat(f):
    x = pd.read_csv(f)
    v = [u for u in x.variant.unique() if u.startswith("pv_bg")][0]
    y = x[(x.variant == v) & (x.stage == "first")].drop_duplicates("doc").set_index("doc")
    dz = x[(x.variant == "dense") & (x.stage == "first")].drop_duplicates("doc").set_index("doc")
    return y, dz


S_IMG = s_per_image()
A, SUB, LT, MEAN = [], [], [], []
for m, mn, suf in MODELS:
    draws = {"first": [], "later": [], "all": []}
    means = {"first": [], "later": [], "all": []}
    lat = {"dense_s": [], "dense_n": [], "s": [], "n": []}
    for d, dn, _ in DATA:
        fs, fn = f"mt25_{d}{m}_ours{suf}.csv", f"nos_{d}{m}{suf}.csv"
        if os.path.exists(fs) and os.path.exists(fn):
            tr = turns(d, m, suf)
            S, ps = acc(fs, tr)
            N, pn = acc(fn, tr)
            r = {"model": mn, "task": dn, "pool s %": ps.mean() * 100, "pool s=1 %": pn.mean() * 100}
            sub = {"model": mn, "task": dn}
            both = []
            for st in ("first", "later"):
                j = S[st].index.intersection(N[st].index)
                s, n = S[st].loc[j], N[st].loc[j]
                diff = s.anls - n.anls
                both.append(diff)
                bd = boot(diff)
                draws[st].append(bd)
                means[st].append(diff.mean())
                r[f"{st} n"] = len(j)
                r[f"{st}: s - dense"] = (s.anls - s.dense).mean() * 100
                r[f"{st}: s=1 - dense"] = (n.anls - n.dense).mean() * 100
                r[f"{st}: s - (s=1) [95%]"] = fmt(diff.mean(), bd)
                r[f"{st}: dense same"] = bool((s.dense - n.dense).abs().max() < 1e-9)
                if d in ("doc", "info"):
                    up = S_IMG.reindex(diff.index.get_level_values(0)).values > 1 + 1e-9
                    du = diff[up]
                    sub["images s>1"] = int(diff[up].index.get_level_values(0).nunique()) if st == "first" else sub["images s>1"]
                    sub[f"{st} n"] = len(du)
                    sub[f"{st}: s - (s=1) [95%]"] = fmt(du.mean(), boot(du)) if len(du) else ""
            da = pd.concat(both)                      # first and later questions of the same images together
            ba = boot(da)
            draws["all"].append(ba)
            means["all"].append(da.mean())
            r["all n"] = len(da)
            r["all: s - (s=1) [95%]"] = fmt(da.mean(), ba)
            if d in ("doc", "info"):
                upa = S_IMG.reindex(da.index.get_level_values(0)).values > 1 + 1e-9
                sub["all: s - (s=1) [95%]"] = fmt(da[upa].mean(), boot(da[upa]))
                ups = [i for i in ps.index if S_IMG.get(i, 1) > 1 + 1e-9]
                sub["pool s %"], sub["pool s=1 %"] = ps.loc[ups].mean() * 100, pn.loc[ups].mean() * 100
                SUB.append(sub)
            A.append(r)
        fl, fls = f"nos_{d}{m}_lat.csv", f"nos_{d}{m}_slat.csv"
        if os.path.exists(fl) and os.path.exists(fls):
            ys, ds = first_lat(fls)
            yn, dn_ = first_lat(fl)
            j = ys.index.intersection(yn.index)
            dd = (ys.loc[j].ms - yn.loc[j].ms).values
            rng = np.random.default_rng(0)
            bm = [np.median(dd[rng.integers(0, len(dd), len(dd))]) for _ in range(B)]
            lo, hi = np.percentile(bm, [2.5, 97.5])
            for k, v in (("dense_s", ds.ms.median()), ("dense_n", dn_.ms.median()),
                         ("s", ys.loc[j].ms.median()), ("n", yn.loc[j].ms.median())):
                lat[k].append(v)
            LT.append({"model": mn, "task": dn, "images": len(j),
                       "dense ms": f"{ds.ms.median():.1f} / {dn_.ms.median():.1f}",
                       "first ms s": ys.loc[j].ms.median(), "first ms s=1": yn.loc[j].ms.median(),
                       "x dense s": ds.ms.median() / ys.loc[j].ms.median(),
                       "x dense s=1": dn_.ms.median() / yn.loc[j].ms.median(),
                       "paired median s - (s=1) ms [95%]": f"{np.median(dd):+.1f} [{lo:+.1f}, {hi:+.1f}]",
                       "pool s % (40)": ys.loc[j].pool_frac.mean() * 100,
                       "pool s=1 % (40)": yn.loc[j].pool_frac.mean() * 100})
    if len(means["first"]) == len(DATA):
        r = {"model": mn}
        for st in ("first", "later", "all"):
            r[f"{st}: s - (s=1) [95%]"] = fmt(np.mean(means[st]), np.mean(draws[st], axis=0))
        if len(lat["s"]) == len(DATA):
            r["x dense s"] = np.mean(lat["dense_s"]) / np.mean(lat["s"])
            r["x dense s=1"] = np.mean(lat["dense_n"]) / np.mean(lat["n"])
            r["first ms s / s=1"] = f"{np.mean(lat['s']):.1f} / {np.mean(lat['n']):.1f}"
        MEAN.append(r)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 40)
for title, rows in (("accuracy, all images (points)", A), ("DocVQA / InfoVQA, images with s > 1 only", SUB),
                    ("first-turn latency, 40 images (dense ms: s run / s=1 run)", LT), ("six-task mean", MEAN)):
    if rows:
        print(f"\n### {title}")
        print(pd.DataFrame(rows).round(2).to_string(index=False))
