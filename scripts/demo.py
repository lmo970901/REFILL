#!/usr/bin/env python3
"""
REFILL on one image: first answer, completion between turns, later questions.

    python scripts/demo.py --image examples/doc.png \
        --question "What is the title of this document?" --question "Who signed it?" [--model internvl3]

Builds a one-image parquet in a temporary folder and runs the latency harness (eval/onepass_timing.py, SDPA,
bfloat16) with the paper's REFILL settings for the chosen model (configs/<model>.env). The harness also runs
dense inference on the same image, so the printout compares both: per turn the answer and the GPU time;
for REFILL also the completion time (the full-depth cache is completed after the first answer).
Needs one GPU with about 20 GB free.
"""
import argparse
import io
import os
import shlex
import subprocess
import sys
import tempfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_env(name):
    cfg = {}
    for ln in open(os.path.join(ROOT, "configs", f"{name}.env")):
        ln = ln.split("#", 1)[0].strip()
        if "=" in ln:
            k, v = ln.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"')
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", action="append", required=True, help="repeat for each turn (first = turn 1)")
    ap.add_argument("--model", default="internvl3", choices=["internvl3", "internvl35", "qwen25vl"])
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()
    cfg = load_env(args.model)

    work = tempfile.mkdtemp(prefix="refill_demo_")
    buf = io.BytesIO()
    Image.open(args.image).convert("RGB").save(buf, format="PNG")
    rows = [{"docId": "demo", "question": q, "answers": [""], "image": {"bytes": buf.getvalue(), "path": None}}
            for q in args.question]
    pq.write_table(pa.Table.from_pylist(rows), os.path.join(work, "demo.parquet"))

    cmd = [sys.executable, "-u", os.path.join(ROOT, "eval", "onepass_timing.py"), "--model", cfg["MODEL"],
           "--local-parquet", "demo.parquet", "--limit-images", "1", "--min-questions", "1",
           "--max-questions", str(len(rows)), "--ctx", "''", "--qa", "''", "--ratios", "''", "--no-svila",
           "--early-layers", cfg["L"], "--early-ratios", cfg["RHO"], "--early-bg", "--pool", "0.7",
           "--previt-rule", cfg["BLANK_RULE"], "--max-new-tokens", str(args.max_new_tokens), "--out", "demo.csv"]
    if args.model == "qwen25vl":
        cmd += ["--qwen-previt", "--recv-block", cfg["RECV_BLOCK"]]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(os.path.join(ROOT, d) for d in ("refill", "baselines", "eval")),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", VLM_METRIC="anls")
    print("running:", " ".join(shlex.quote(c) if c != "''" else c for c in cmd), flush=True)
    r = subprocess.run(" ".join(c if c == "''" else shlex.quote(c) for c in cmd), shell=True, cwd=work, env=env)
    if r.returncode:
        sys.exit(r.returncode)

    x = pd.read_csv(os.path.join(work, "demo.csv"))
    refill = [v for v in x.variant.unique() if v.startswith("pv_bg_L")][0]
    for name, v in (("Dense", "dense"), ("REFILL", refill)):
        y = x[x.variant == v]
        print(f"\n== {name}")
        first = y[y.stage == "first"].iloc[0]
        print(f"  turn 1  {first.ms:7.1f} ms  Q: {args.question[0]}\n                    A: {first.pred}")
        if name == "REFILL" and (y.stage == "bg").any():
            print(f"  completion after turn 1: {y[y.stage == 'bg'].ms.iloc[0]:.1f} ms (runs while the user reads)")
        later = y[y.stage == "later"]
        later = later.iloc[1:] if len(later) == len(args.question) else later   # the first question re-asked
        for t, (_, rr) in enumerate(later.iterrows(), start=2):
            print(f"  turn {t}  {rr.ms:7.1f} ms  Q: {args.question[t - 1]}\n                    A: {rr.pred}")
    print(f"\n(raw rows: {os.path.join(work, 'demo.csv')})")


if __name__ == "__main__":
    main()
