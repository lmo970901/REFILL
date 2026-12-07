#!/usr/bin/env python3
"""
Fix a held-out evaluation set, disjoint from the images every result so far
was measured on.

The configuration was chosen by looking at results on docvqa_sel /
infovqa_sel, so a confidence interval on those images does not account for
the choice. This draws a fresh set of documents from the same split, with
every docId already used excluded, sampled with a fixed seed (not taken
from the front, in case the existing set was), and writes it in the same
four-column form load_groups reads.

Freeze the configuration before running anything on this set, run it once,
and do not tune on what comes back.

Usage:
    python make_holdout.py --sel docvqa_sel.parquet \\
        --dataset lmms-lab/DocVQA --subset DocVQA --split validation \\
        --n-images 150 --seed 20260925 --out docvqa_holdout.parquet
    python make_holdout.py --sel infovqa_sel.parquet \\
        --dataset lmms-lab/DocVQA --subset InfographicVQA \\
        --split validation --n-images 150 --seed 20260925 \\
        --out infovqa_holdout.parquet
"""

import argparse
import ast
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["docId", "question", "answers", "image"]


def as_answer_list(v):
    """InfographicVQA ships answers as the STRING "['a', 'b']". Iterating
    that would score against single characters, so parse it back into a
    list; lists pass through, a bare string becomes a one-item list."""
    if isinstance(v, (list, tuple)):
        return [str(a) for a in v]
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("[") and t.endswith("]"):
            try:
                parsed = ast.literal_eval(t)
                if isinstance(parsed, (list, tuple)):
                    return [str(a) for a in parsed]
            except (ValueError, SyntaxError):
                pass
        return [v]
    return [] if v is None else [str(v)]


def read_ids(path):
    pf = pq.ParquetFile(path)
    ids = set()
    for i in range(pf.num_row_groups):
        ids.update(pf.read_row_group(i, columns=["docId"]).column(0)
                   .to_pylist())
    return ids


def read_rows(path):
    pf = pq.ParquetFile(path)
    rows = []
    for i in range(pf.num_row_groups):
        rows.extend(pf.read_row_group(i, columns=COLS).to_pylist())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", nargs="+", required=True,
                    help="parquet(s) whose docIds must be excluded")
    ap.add_argument("--source-parquet", default=None,
                    help="a local normalised parquet of the whole split; "
                         "otherwise the HF shards are read")
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--id-col", default="docId",
                    help="source column that identifies the image and was "
                         "used as docId when the existing *_sel.parquet was "
                         "built (DocVQA: docId; InfographicVQA has no docId "
                         "column -- run --inspect and match the values)")
    ap.add_argument("--inspect", action="store_true",
                    help="print the source schema, a few rows' id-like "
                         "fields, and a few docIds from --sel, then exit")
    ap.add_argument("--n-images", type=int, default=150)
    ap.add_argument("--max-questions", type=int, default=None,
                    help="only draw documents with at most this many "
                         "questions. load_groups drops (does not truncate) "
                         "documents above its --max-questions (8), so "
                         "without this a set of 150 can evaluate as ~100")
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    used = set()
    for p in args.sel:
        used |= {str(x) for x in read_ids(p)}
    print(f"  excluding {len(used)} docIds from {args.sel}")

    if args.source_parquet:
        rows = read_rows(args.source_parquet)
    else:
        import pyarrow.dataset as pads
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        pattern = (f"datasets/{args.dataset}/{args.subset}/"
                   f"{args.split}-*.parquet")
        files = fs.glob(pattern)
        if not files:
            raise SystemExit(f"no shards matching {pattern}")
        ds = pads.dataset(files, filesystem=fs, format="parquet")
        names = ds.schema.names
        if args.inspect:
            print(f"  {len(files)} shards; columns: {names}")
            head = ds.head(3, columns=[c for c in names if c != "image"])
            for r in head.to_pylist():
                print("   ", {k: (str(v)[:60]) for k, v in r.items()})
            print("  docIds in --sel (first 5):", sorted(used)[:5])
            print("  -> pick the column whose values look like those docIds "
                  "and pass it as --id-col")
            return
        need = [args.id_col, "question", "answers", "image"]
        missing = [c for c in need if c not in names]
        if missing:
            raise SystemExit(f"columns {missing} absent; available: {names}. "
                             f"Run with --inspect and set --id-col.")
        print(f"  reading {len(files)} shards of {pattern}")
        rows = ds.to_table(columns=need).to_pylist()
        for r in rows:
            r["docId"] = str(r.pop(args.id_col)) if args.id_col != "docId" \
                else str(r["docId"])

    for r in rows:
        r["answers"] = as_answer_list(r.get("answers"))
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["docId"], []).append(r)
    pool = sorted(d for d in by_doc if str(d) not in used)
    before = len(pool)
    pool = [d for d in pool
            if len(by_doc[d]) >= args.min_questions and
            (args.max_questions is None
             or len(by_doc[d]) <= args.max_questions)]
    if len(pool) != before:
        print(f"  question-count filter [{args.min_questions}, "
              f"{args.max_questions}]: {before} -> {len(pool)} documents")
    hit = sum(1 for d in by_doc if str(d) in used)
    print(f"  {hit} of the split's documents match an excluded docId")
    if used and hit == 0:
        raise SystemExit("no source id matches any excluded docId -- the "
                         "--id-col is not the one the existing set used, so "
                         "overlap cannot be ruled out. Check with --inspect.")
    print(f"  {len(by_doc)} documents in the split, {len(pool)} unused")
    if len(pool) < args.n_images:
        print(f"  [!] only {len(pool)} eligible unused documents; taking all "
              f"of them instead of {args.n_images}")
    rng = random.Random(args.seed)
    pick = sorted(rng.sample(pool, min(args.n_images, len(pool))))
    out = [r for d in pick for r in by_doc[d]]
    assert not ({str(x) for x in pick} & used), \
        "overlap with the excluded sets"

    # small row groups: load_groups reads one at a time, and nested columns
    # spanning several chunks break pyarrow's conversion
    tbl = pa.Table.from_pylist(out)
    pq.write_table(tbl, args.out, row_group_size=64)
    print(f"wrote {args.out}: {len(pick)} documents, {len(out)} questions, "
          f"seed {args.seed}, overlap with excluded sets: 0")
    with open(args.out + ".docids.txt", "w") as f:
        f.write("\n".join(map(str, pick)) + "\n")
    print(f"  docId list saved to {args.out}.docids.txt")
    print(f"  answers check: first row -> {out[0]['answers']!r}")


if __name__ == "__main__":
    main()
    # HfFileSystem leaves background threads that crash the interpreter on
    # shutdown ("PyGILState_Release ... finalizing"). Everything is written
    # and closed by now, so leave without running finalisers.
    os.sys.stdout.flush()
    os._exit(0)
