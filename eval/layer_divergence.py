#!/usr/bin/env python3
"""
Do different layers need different visual tokens?

Why it matters. Sequence-level pruning removes tokens, so every layer sees
the same set by construction. Masking does not: the whole visual span stays
cached, and nothing stops a different mask being applied at each layer. That
is a design space removal cannot enter -- but only if the layers actually
disagree about which tokens matter.

This measures the disagreement, before building anything on it. The oracle
already computes, per layer, the attention the gold answer's positions pay to
each visual token; it normally averages those layers away. Here they are kept
apart and compared.

Reported:
  pairwise overlap   agreement between each pair of layers' top-k sets
  vs-mean overlap    each layer against the averaged ranking, which is what
                     a single shared mask would use
  union growth       how many distinct tokens appear in ANY layer's top-k,
                     as a multiple of k. A union near 1x means one mask
                     serves every layer. It cannot reach L: with 28 layers,
                     k=832 and 3328 visual tokens the ceiling is
                     3328/832 = 4.0x, so read it against that, not against
                     the layer count
  early vs late      the same numbers within the first and second halves,
                     since adjacent layers plausibly agree more than distant
                     ones

How to read the result. High agreement (say above 0.8 against the mean)
means a single mask already captures what every layer wants, and per-layer
masking would spend complexity for nothing. Low agreement means the shared
mask is a compromise none of the layers wanted, and there is headroom -- but
headroom in a proxy. Whether exploiting it improves answers is a separate
experiment; this one only decides whether that experiment is worth running.

Usage:
    python layer_divergence.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 40 \\
        --ratios 0.25,0.1 --out layerdiv.csv
"""

import argparse

import pandas as pd
import torch

from prune_accuracy import (get_vision_embeds, image_token_id, load_groups,
                            prompt_pieces, to_pil)
from oracle_score import OracleScorer, build_teacher_forced

DEFAULT_RATIOS = [0.25, 0.1]


class PerLayerOracle(OracleScorer):
    """OracleScorer, but returning every layer instead of their aggregate."""

    @torch.inference_mode()
    def layer_scores(self, embeds, ans_slice, vis_slice):
        captured = []

        def make(idx):
            def pre_hook(_mod, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                pe = kwargs.get("position_embeddings")
                if h is not None:
                    captured.append((idx, h.detach(),
                                     tuple(t.detach() for t in pe)
                                     if pe is not None else None))
                return None
            return pre_hook

        handles = [m.register_forward_pre_hook(make(i), with_kwargs=True)
                   for i, m in enumerate(self.attns)]
        try:
            mask = torch.ones(embeds.shape[:2], dtype=torch.long,
                              device=embeds.device)
            self.model(inputs_embeds=embeds, attention_mask=mask,
                       use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if not captured:
            return None
        rows = [self._row_scores(self.attns[i], h, pe, ans_slice, vis_slice)
                for i, h, pe in captured]
        return torch.stack(rows)                 # [layers, n_vis]


def topk_sets(stack, k):
    """Top-k indices per layer, as python sets for fast intersection."""
    idx = torch.topk(stack, k, dim=-1).indices
    return [set(r.tolist()) for r in idx]


def summarise(sets, k):
    """Pairwise agreement, plus how far the union spreads."""
    L = len(sets)
    pair = []
    for i in range(L):
        for j in range(i + 1, L):
            pair.append(len(sets[i] & sets[j]) / k)
    union = set()
    for s in sets:
        union |= s
    return {
        "pairwise_mean": sum(pair) / len(pair) if pair else 1.0,
        "pairwise_min": min(pair) if pair else 1.0,
        "pairwise_max": max(pair) if pair else 1.0,
        "union_over_k": len(union) / k,
    }


# ==========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--agg", default="mean", choices=["mean", "late", "max"])
    ap.add_argument("--block", type=int, default=16,
                    help="also report agreement over blocks of this many tokens")
    ap.add_argument("--limit-images", type=int, default=40)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--ratios", default=None)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--out", default="layer_divergence.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    ratios = ([float(r) for r in args.ratios.split(",")]
              if args.ratios else DEFAULT_RATIOS)

    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)

    orc = PerLayerOracle(model, args.agg, verbose=True)
    if not orc.ok:
        raise SystemExit("oracle unavailable")

    groups = load_groups(args)
    print(f"  {len(groups)} images, {sum(len(g) for g in groups)} questions")
    print(f"  ratios={ratios} block={args.block}")

    rows = []
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok, args.answer_hint)
        if first is None:
            continue
        vis_embeds = get_vision_embeds(model, first["enc"]["pixel_values"],
                                       first["enc"].get("image_sizes"))
        n_vis = vis_embeds.shape[0]

        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok, args.answer_hint)
            if pieces is None:
                continue
            golds = [str(a) for a in rec["answers"]]
            if not golds:
                continue
            tf, ans_sl = build_teacher_forced(model, tok, pieces["prefix"],
                                              vis_embeds, pieces["suffix"],
                                              golds[0])
            if tf is None:
                continue
            vis_sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
            stack = orc.layer_scores(tf, ans_sl, vis_sl)
            del tf
            if stack is None:
                continue
            L = stack.shape[0]
            mean_row = stack.mean(0)

            # Block-pooled view: a mask addresses blocks, not tokens, so
            # layers could differ on tokens yet agree on blocks.
            nb = (n_vis + args.block - 1) // args.block
            pad = nb * args.block - n_vis
            padded = (torch.cat([stack, stack.new_zeros(L, pad)], 1)
                      if pad else stack)
            blk = padded.reshape(L, nb, args.block).sum(-1)
            blk_mean = blk.mean(0)

            for ratio in ratios:
                k = max(1, int(round(n_vis * ratio)))
                sets = topk_sets(stack, k)
                s = summarise(sets, k)
                mean_set = set(torch.topk(mean_row, k).indices.tolist())
                vs_mean = [len(x & mean_set) / k for x in sets]
                half = L // 2
                early = summarise(sets[:half], k)
                late = summarise(sets[half:], k)

                kb = max(1, int(round(nb * ratio)))
                bsets = topk_sets(blk, kb)
                bs = summarise(bsets, kb)
                bmean_set = set(torch.topk(blk_mean, kb).indices.tolist())
                b_vs_mean = [len(x & bmean_set) / kb for x in bsets]

                rows.append({
                    "doc": rec["docId"], "question": rec["question"],
                    "keep_ratio": ratio, "k": k, "n_layers": L,
                    "vision_tokens": n_vis,
                    "tok_pairwise_mean": round(s["pairwise_mean"], 4),
                    "tok_pairwise_min": round(s["pairwise_min"], 4),
                    "tok_union_over_k": round(s["union_over_k"], 4),
                    "tok_vs_mean": round(sum(vs_mean) / L, 4),
                    "tok_vs_mean_min": round(min(vs_mean), 4),
                    "early_pairwise": round(early["pairwise_mean"], 4),
                    "late_pairwise": round(late["pairwise_mean"], 4),
                    "blk_pairwise_mean": round(bs["pairwise_mean"], 4),
                    "blk_union_over_k": round(bs["union_over_k"], 4),
                    "blk_vs_mean": round(sum(b_vs_mean) / L, 4),
                })

        del vis_embeds
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] doc={str(group[0]['docId'])[:40]} "
              f"vis={n_vis} rows={len(rows)}")

    if not rows:
        raise SystemExit("no rows collected")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    report(df)


def report(df):
    L = int(df["n_layers"].iloc[0])
    print("\n" + "=" * 70)
    print(f"layer agreement over {L} layers")
    print("=" * 70)
    cols = ["tok_pairwise_mean", "tok_pairwise_min", "tok_vs_mean",
            "tok_vs_mean_min", "tok_union_over_k"]
    print("\ntoken level:")
    print(df.groupby("keep_ratio")[cols].mean().round(3).to_string())
    print("\nblock level (16 tokens):")
    print(df.groupby("keep_ratio")[["blk_pairwise_mean", "blk_vs_mean",
                                    "blk_union_over_k"]].mean()
          .round(3).to_string())
    print("\nearly half vs late half (token level, pairwise):")
    print(df.groupby("keep_ratio")[["early_pairwise", "late_pairwise"]]
          .mean().round(3).to_string())

    print("\n" + "-" * 70)
    for r, d in df.groupby("keep_ratio"):
        vm = d["tok_vs_mean"].mean()
        un = d["tok_union_over_k"].mean()
        bvm = d["blk_vs_mean"].mean()
        print(f"keep={r}: a layer's top-k shares {vm:.1%} with the averaged "
              f"ranking ({bvm:.1%} at block level); the union across layers "
              f"is {un:.1f}x k.")

    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions.")
    print("""
What this decides:
  vs_mean high (>0.8) and union near 1x
      one mask already serves every layer. Per-layer masking would add
      control logic and descriptor traffic for nothing; drop the idea.
  vs_mean low (<0.5) and union near its ceiling (n_vis/k)
      the shared mask is a compromise. Each layer is denied tokens it ranked
      highly, and a per-layer schedule has something to recover.
  block level much higher than token level
      the layers disagree on tokens but agree on regions. Since a mask
      addresses blocks anyway, that disagreement is already absorbed and
      per-layer masking buys little.
  Either way this is agreement with an oracle ranking, not accuracy. A gap
  here is permission to run the accuracy experiment, not evidence that it
  will pay off.""")


if __name__ == "__main__":
    main()
