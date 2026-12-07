#!/usr/bin/env python3
"""
VisDial v1.0 val -> multi-turn dialogue parquet for dialog_eval.py
(real_dialogue_plan.md 1).

Dialogues (2,064) shuffled with a fixed seed; the first 50 are the selection
split, the next 300 the evaluation split. Ten rounds each, with the official
100 answer options, the ground-truth index and, for the one densely annotated
round per dialogue, the relevance of every option (NDCG).

Inputs (rawdata/visdial/): visdial_1.0_val.zip, visdial_1.0_val_dense_annotations.json
(visualdialog.org), hf_validation.parquet (HuggingFaceM4/VisDial, images).
Output (one row per round, in dialogue order):
    visdial_sel.parquet / visdial_eval.parquet
    docId, turn, question, answers [gt answer], options [100], gt_index,
    dense_rel [100] or None, image {bytes, path}, caption

    python -I prep_visdial.py
"""
import json
import os
import random
import zipfile

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "rawdata", "visdial")
N_SEL, N_EVAL, SEED = 50, 300, 0


def main():
    with zipfile.ZipFile(os.path.join(RAW, "visdial_1.0_val.zip")) as z:
        d = json.load(z.open("visdial_1.0_val.json"))["data"]
    Q, A = d["questions"], d["answers"]
    dense = {(x["image_id"], x["round_id"]): x["gt_relevance"]
             for x in json.load(open(os.path.join(RAW, "visdial_1.0_val_dense_annotations.json")))}
    pf = pq.ParquetFile(os.path.join(RAW, "hf_validation.parquet"))
    images = {}
    for i in range(pf.num_row_groups):
        for r in pf.read_row_group(i, columns=["global_image_id", "image"]).to_pylist():
            images[int(r["global_image_id"].split(".")[-1])] = r["image"]
    dl = d["dialogs"]
    idx = list(range(len(dl)))
    random.Random(SEED).shuffle(idx)
    for split, ids in (("sel", idx[:N_SEL]), ("eval", idx[N_SEL:N_SEL + N_EVAL])):
        rows, miss = [], 0
        for i in ids:
            g = dl[i]
            img = images.get(g["image_id"])
            if img is None:
                miss += 1
                continue
            for t, r in enumerate(g["dialog"]):
                rows.append({"docId": str(g["image_id"]), "turn": t, "question": Q[r["question"]] + "?",
                             "answers": [A[r["answer"]]], "options": [A[o] for o in r["answer_options"]],
                             "gt_index": int(r["gt_index"]), "dense_rel": dense.get((g["image_id"], t + 1)),
                             "image": img, "caption": g["caption"]})
        out = os.path.join(ROOT, f"visdial_{split}.parquet")
        pd.DataFrame(rows).to_parquet(out)
        n_dense = sum(r["dense_rel"] is not None for r in rows)
        print(f"{out}: {len(ids) - miss} dialogues, {len(rows)} rounds, dense-annotated rounds {n_dense}, "
              f"missing images {miss}")


if __name__ == "__main__":
    main()
