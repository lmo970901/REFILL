#!/usr/bin/env python3
"""
ChartQA (lmms-lab/ChartQA, test) and TextVQA (lmms-lab/textvqa, validation)
in the schema the harness reads: docId / question / answers / image.

    ChartQA  no image id: questions on the same chart are grouped by an MD5
             of the image bytes; answers = [answer]; metric relaxed accuracy
    TextVQA  grouped by image_id; answers = the ten annotator answers;
             metric VQA accuracy

Only images with at least --min-questions questions are kept (the study is
multi-turn). Images are shuffled with a fixed seed and split into a
selection set (--sel images) and a disjoint holdout (--holdout images).

    python make_task_parquet.py --task chartqa
    python make_task_parquet.py --task textvqa
Writes <task>_sel.parquet and <task>_holdout.parquet.
Score with VLM_METRIC=relaxed (ChartQA) or VLM_METRIC=vqa (TextVQA).
"""

import argparse
import hashlib
import io
import os
import random
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

TASKS = {
    "chartqa": {"repo": "lmms-lab/ChartQA", "split": "test"},
    "textvqa": {"repo": "lmms-lab/textvqa", "split": "validation"},
}


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--min-questions", type=int, default=2)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--sel", type=int, default=80)
    ap.add_argument("--holdout", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = TASKS[args.task]

    from datasets import load_dataset
    ds = load_dataset(cfg["repo"], split=cfg["split"], streaming=True)
    groups = defaultdict(list)
    images = {}
    n = 0
    for r in ds:
        n += 1
        if args.task == "chartqa":
            blob = png_bytes(r["image"].convert("RGB"))
            key = hashlib.md5(blob).hexdigest()
            answers = [str(r["answer"])]
        else:
            key = str(r["image_id"])
            blob = None if key in images else png_bytes(r["image"].convert("RGB"))
            answers = [str(a) for a in r["answers"]]
        if key not in images:
            images[key] = blob
        groups[key].append({"question": r["question"], "answers": answers})
        if n % 500 == 0:
            print(f"  {n} questions, {len(groups)} images", flush=True)

    counts = [len(v) for v in groups.values()]
    keep = [k for k, v in groups.items() if len(v) >= args.min_questions]
    print(f"{args.task}: {n} questions on {len(groups)} images "
          f"(mean {sum(counts) / len(counts):.2f} per image); "
          f"{len(keep)} images with >= {args.min_questions} questions")
    random.Random(args.seed).shuffle(keep)
    need = args.sel + args.holdout
    if len(keep) < need:
        print(f"  [!] only {len(keep)} usable images for {need} requested; "
              f"the holdout gets what is left after the selection set")
    parts = {"sel": keep[:args.sel], "holdout": keep[args.sel:need]}
    for name, ids in parts.items():
        rows = []
        for k in ids:
            for q in groups[k][:args.max_questions]:
                rows.append({"docId": k, "question": q["question"],
                             "answers": q["answers"],
                             "image": {"bytes": images[k], "path": None}})
        out = f"{args.task}_{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), out, row_group_size=64)
        print(f"  wrote {out}: {len(ids)} images, {len(rows)} questions")
    os._exit(0)          # skip the streaming reader's teardown crash


if __name__ == "__main__":
    main()
