#!/usr/bin/env python3
"""
GQA (testdev balanced), POPE and OCRBench in the harness's format: one row
per question, grouped by image (docId), answers as a list, the image as PNG
bytes. Several questions of one image make a multi-turn group (up to
--per-image, chosen by a fixed seed); OCRBench has one question per image.

    python make_bench_parquet.py              # writes gqa_eval / pope_eval /
                                              # ocrbench_eval .parquet + bench_<name>.done
"""

import argparse
import io
import os
import random
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq


def png(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def pick(r, *names):
    for n in names:
        if n in r and r[n] is not None:
            return r[n]
    raise KeyError(f"none of {names} in {sorted(r.keys())}")


def as_list(a):
    if isinstance(a, (list, tuple)):
        return [str(x) for x in a]
    return [str(a)]


def write(name, groups, blobs, per_image, seed):
    rng = random.Random(seed)
    rows = []
    for key in sorted(groups):
        qs = groups[key]
        rng.shuffle(qs)
        for q, ans in qs[:per_image]:
            rows.append({"docId": str(key), "question": q, "answers": ans,
                         "image": {"bytes": blobs[key], "path": None}})
    pq.write_table(pa.Table.from_pylist(rows), f"{name}.parquet", row_group_size=32)
    print(f"  wrote {name}.parquet: {len(groups)} images, {len(rows)} questions", flush=True)


def gqa(args):
    from datasets import load_dataset
    ins = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev")
    print(f"  GQA question fields: {ins.column_names}", flush=True)
    groups = defaultdict(list)
    for r in ins:
        groups[str(pick(r, "imageId", "image_id"))].append(
            (pick(r, "question"), as_list(pick(r, "answer"))))
    imgs = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
    print(f"  GQA image fields: {imgs.column_names}", flush=True)
    blobs = {}
    for r in imgs:
        k = str(pick(r, "id", "imageId", "image_id"))
        if k in groups:
            blobs[k] = png(r["image"])
    groups = {k: v for k, v in groups.items() if k in blobs}
    write("gqa_eval", groups, blobs, args.per_image, args.seed)


def pope(args):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", split="test")
    print(f"  POPE fields: {ds.column_names}", flush=True)
    groups, blobs = defaultdict(list), {}
    for r in ds:
        k = str(pick(r, "image_source", "image_id"))
        groups[k].append((pick(r, "question"), as_list(pick(r, "answer"))))
        if k not in blobs:
            blobs[k] = png(r["image"])
    write("pope_eval", groups, blobs, args.per_image, args.seed)


def ocrbench(args):
    from datasets import load_dataset
    ds = load_dataset("echo840/OCRBench", split="test")
    print(f"  OCRBench fields: {ds.column_names}", flush=True)
    groups, blobs = {}, {}
    for i, r in enumerate(ds):
        groups[i] = [(pick(r, "question"), as_list(pick(r, "answer", "answers")))]
        blobs[i] = png(r["image"])
    write("ocrbench_eval", groups, blobs, 1, args.seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="gqa,pope,ocrbench")
    args = ap.parse_args()
    for name in args.only.split(","):
        print(f"== {name}", flush=True)
        try:
            {"gqa": gqa, "pope": pope, "ocrbench": ocrbench}[name](args)
            open(f"bench_{name}.done", "w").write("ok\n")      # per benchmark
        except Exception as e:                                   # noqa: BLE001
            print(f"  {name} FAILED: {type(e).__name__}: {e}", flush=True)
            open(f"bench_{name}.failed", "w").write(f"{e}\n")
    os._exit(0)


if __name__ == "__main__":
    main()
