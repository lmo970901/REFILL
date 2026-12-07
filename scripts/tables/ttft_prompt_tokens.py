#!/usr/bin/env python3
"""
Prompt token counts for fig_ttft_breakdown (2026-10-28): the Dense first-turn prompt of each image in the
main-table latency runs (lat9_<d><m>_p70, 40 images, first question of each image), rebuilt on the CPU with
the same processor call as the timing harness (prune_accuracy.build_prompt: chat template, answer hint,
InternVL max 12 tiles, Qwen max_pixels 1280*28*28). The image-placeholder count is checked against the
run's n_vis. Writes ttft_prompt_tokens.csv (model, set, doc, n_vis, prompt_tokens, image_placeholders).

    CUDA_VISIBLE_DEVICES="" python ttft_prompt_tokens.py
"""
import argparse

import pandas as pd
from transformers import AutoConfig, AutoProcessor

from latfile import lat_path
from prune_accuracy import build_prompt, image_token_id, load_groups, to_pil

DATA = [("doc", "docvqa_holdout"), ("info", "infovqa_holdout"), ("chart", "chartqa_holdout"),
        ("text", "textvqa_holdout"), ("gqa", "gqa_eval"), ("pope", "pope_eval")]
MODELS = [("3", "OpenGVLab/InternVL3-8B-hf"), ("35", "OpenGVLab/InternVL3_5-8B-HF"),
          ("q", "Qwen/Qwen2.5-VL-7B-Instruct")]


def main():
    out = []
    for m, name in MODELS:
        processor = AutoProcessor.from_pretrained(name)
        if m == "q":                               # prune_accuracy.install_qwen
            ip = processor.image_processor
            ip.max_pixels = 1280 * 28 * 28
            if isinstance(getattr(ip, "size", None), dict):
                ip.size["longest_edge"] = 1280 * 28 * 28
        tok = image_token_id(AutoConfig.from_pretrained(name), processor)
        for d, pq in DATA:
            lat = pd.read_csv(lat_path(f"lat9_{d}{m}_p70.csv"))
            lat = lat[(lat.variant == "dense") & (lat.stage == "first")].assign(doc=lambda y: y.doc.astype(str))
            nv = dict(zip(lat.doc, lat.n_vis))
            a = argparse.Namespace(local_parquet=f"{pq}.parquet", limit_images=40, min_questions=2,
                                   max_questions=8, target_questions=8)
            for gi, g in enumerate(load_groups(a)):
                doc = str(g[0].get("docId", gi))
                if doc not in nv:
                    continue
                enc = build_prompt(processor, to_pil(g[0]["image"]), g[0]["question"], 12, True)
                ids = enc["input_ids"][0]
                out.append({"model": m, "set": d, "doc": doc, "n_vis": int(nv[doc]),
                            "prompt_tokens": int(ids.numel()), "image_placeholders": int((ids == tok).sum())})
            x = pd.DataFrame([r for r in out if r["model"] == m and r["set"] == d])
            print(f"{m:3s} {d:6s} images {len(x)}/{len(nv)}  placeholders == n_vis: "
                  f"{int((x.image_placeholders == x.n_vis).sum())}/{len(x)}", flush=True)
    pd.DataFrame(out).to_csv("ttft_prompt_tokens.csv", index=False)


if __name__ == "__main__":
    main()
