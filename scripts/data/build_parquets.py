#!/usr/bin/env python3
"""
Rebuild the evaluation parquets used in the paper from the public Hugging Face copies of the benchmarks.

Each file in data/splits/parquet_rows/<name>.csv lists, in order, the rows of one parquet the harnesses read
(docId, question, an MD5 of the decoded RGB image with its size, an MD5 of the answer list). This script downloads
the source shards, takes the image and the answers of every listed (docId, question), writes
<out>/<name>.parquet in the listed order (docId / question / answers / image{bytes, path}) and checks both hashes
row by row. Row order matters: the harnesses group questions by image in file order.

    python scripts/data/build_parquets.py --out data/parquet                   # every benchmark below
    python scripts/data/build_parquets.py --out data/parquet --only gqa_eval   # one file

VisDial and SciGraphQA are not on the Hugging Face hub in this form; build them with prep_visdial.py and
prep_scigraphqa.py (see README) and check them with --check-only.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = os.path.join(HERE, "..", "..", "data", "splits", "parquet_rows")

# name -> (repo, shard prefixes, how the docId is formed, answer field)
SOURCES = {
    "docvqa":  ("lmms-lab/DocVQA", ["DocVQA/validation-"], "docId", "answers"),
    "infovqa": ("lmms-lab/DocVQA", ["InfographicVQA/validation-"], "image_url", "answers"),
    "chartqa": ("lmms-lab/ChartQA", ["data/test-"], "md5png", "answer"),
    "textvqa": ("lmms-lab/textvqa", ["data/validation-"], "image_id", "answers"),
    "pope":    ("lmms-lab/POPE", ["data/test-"], "image_source", "answer"),
    "gqa":     ("lmms-lab/GQA", ["testdev_balanced_instructions/", "testdev_balanced_images/"], "imageId", "answer"),
}
FILES = {"docvqa_holdout": "docvqa", "docvqa_sel": "docvqa", "infovqa_holdout": "infovqa", "infovqa_sel": "infovqa",
         "chartqa_holdout": "chartqa", "chartqa_sel": "chartqa", "textvqa_holdout": "textvqa",
         "textvqa_sel": "textvqa", "gqa_eval": "gqa", "pope_eval": "pope"}


def answer_list(v):
    """as make_holdout.as_answer_list: InfographicVQA stores the list as a string"""
    if isinstance(v, (list, tuple)):
        return [str(a) for a in v]
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("[") and t.endswith("]"):
            try:
                p = ast.literal_eval(t)
                if isinstance(p, (list, tuple)):
                    return [str(a) for a in p]
            except (ValueError, SyntaxError):
                pass
        return [v]
    return [] if v is None else [str(v)]


def png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def rgb_md5(b):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    return hashlib.md5(im.tobytes()).hexdigest()[:16] + f"_{im.size[0]}x{im.size[1]}"


def ans_md5(a):
    return hashlib.md5(json.dumps([str(x) for x in a]).encode()).hexdigest()[:12]


def shards(repo, prefixes):
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and any(f.startswith(p) for p in prefixes))
    return {p: [hf_hub_download(repo, f, repo_type="dataset") for f in files if f.startswith(p)] for p in prefixes}


def iter_rows(paths, columns=None):
    for p in paths:
        f = pq.ParquetFile(p)
        for g in range(f.num_row_groups):
            yield from f.read_row_group(g, columns=columns).to_pylist()


def collect(src, want):
    """docId -> {"image": bytes, "qa": [(question, answers), ...]} for the wanted docIds"""
    repo, prefixes, key, afield = SOURCES[src]
    sh = shards(repo, prefixes)
    out = defaultdict(lambda: {"image": None, "qa": []})
    if src == "gqa":
        for r in iter_rows(sh[prefixes[0]], ["imageId", "question", "answer"]):
            k = str(r["imageId"])
            if k in want:
                out[k]["qa"].append((r["question"], [str(r["answer"])]))
        for r in iter_rows(sh[prefixes[1]]):
            k = str(r["id"])
            if k in want and out[k]["image"] is None:
                out[k]["image"] = png(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
        return out
    for r in iter_rows(sh[prefixes[0]]):
        if key == "md5png":
            blob = png(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
            k = hashlib.md5(blob).hexdigest()
        else:
            k, blob = str(r[key]), None
        if k not in want:
            continue
        if out[k]["image"] is None:
            out[k]["image"] = blob or r["image"]["bytes"]
        a = r[afield]
        out[k]["qa"].append((r["question"], answer_list(a) if src == "infovqa" else
                             ([str(x) for x in a] if isinstance(a, (list, tuple)) else [str(a)])))
    return out


def build(name, out_dir):
    spec = list(csv.DictReader(open(os.path.join(ROWS, f"{name}.csv"))))
    want = {r["docId"] for r in spec}
    got = collect(FILES[name], want)
    rows, bad = [], []
    used = defaultdict(set)
    for r in spec:
        d = got.get(r["docId"])
        if d is None or d["image"] is None:
            bad.append((r["row"], "image not found"))
            continue
        cands = [i for i, (q, a) in enumerate(d["qa"]) if q == r["question"] and ans_md5(a) == r["answers_md5"]
                 and i not in used[r["docId"]]]
        if not cands:
            bad.append((r["row"], "question/answers not found"))
            continue
        used[r["docId"]].add(cands[0])
        rows.append({"docId": r["docId"], "question": r["question"], "answers": d["qa"][cands[0]][1],
                     "image": {"bytes": d["image"], "path": None}})
    if bad:
        raise SystemExit(f"{name}: {len(bad)} rows could not be matched, e.g. {bad[:3]}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.parquet")
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=32)
    check(name, path)


def check(name, path):
    spec = list(csv.DictReader(open(os.path.join(ROWS, f"{name}.csv"))))
    f = pq.ParquetFile(path)
    rows, cache = [], {}
    for g in range(f.num_row_groups):
        rows += f.read_row_group(g).to_pylist()
    if len(rows) != len(spec):
        raise SystemExit(f"{name}: {len(rows)} rows, expected {len(spec)}")
    for r, s in zip(rows, spec):
        d = str(r["docId"])
        if d not in cache:
            cache[d] = rgb_md5(r["image"]["bytes"])
        ok = (d == s["docId"] and r["question"] == s["question"] and cache[d] == s["image_rgb_md5"]
              and ans_md5(r["answers"] or []) == s["answers_md5"])
        if not ok:
            raise SystemExit(f"{name}: row {s['row']} differs from the split file")
    print(f"  {name}: {len(rows)} rows, {len(cache)} images -- identical to the paper's file", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/parquet")
    ap.add_argument("--only", default="", help="comma list of file names (default: every Hugging Face benchmark)")
    ap.add_argument("--check-only", action="store_true", help="only compare existing <out>/<name>.parquet files")
    args = ap.parse_args()
    names = [n for n in args.only.split(",") if n] or list(FILES)
    for n in names:
        if args.check_only:
            check(n, os.path.join(args.out, f"{n}.parquet"))
        elif n in FILES:
            print(f"  building {n} ...", flush=True)
            build(n, args.out)
        else:
            sys.exit(f"{n}: not built here (see README); use --check-only")


if __name__ == "__main__":
    main()
