#!/usr/bin/env python3
"""
Is a per-layer mask worth more than one shared mask?

The opening. Sequence-level pruning removes tokens, so every layer is stuck
with the same set. Masking is not: the whole visual span stays cached and
each layer could be given its own mask at no extra fetch cost, since the
layers read their KV separately anyway. Measured disagreement says there is
something to recover -- a layer's oracle top-k shares only 59.7% with the
averaged ranking at keep 0.10, and the union across 28 layers reaches 3.96x
k against a ceiling of 4.0 -- but disagreement in a ranking is not accuracy.

This settles the accuracy question at the ceiling, using oracle scores
directly. If a per-layer schedule cannot help even when the per-layer
rankings are handed to it, no scorer predicting them will help either.

Variants, all at the same per-layer budget k:

  no_prune         nothing hidden
  oracle_shared    one mask from the layer-averaged ranking, applied to
                   every layer. What the method does today
  oracle_perlayer  each layer masked by its OWN oracle top-k
  oracle_schedule  per-layer rankings, but budget redistributed across
                   depth -- more early, less late, same average. The
                   measured disagreement concentrates in the first half
                   (pairwise 0.523 early against 0.606 late), so the early
                   layers are the ones a shared mask shortchanges
  shared_shuffled  the shared mask, but each layer gets a random subset of
                   the same size drawn from the shared top-2k. A control:
                   it varies per layer without carrying per-layer
                   information, so any gain it shows is variety, not
                   knowledge

The oracle needs the gold answer, so none of this is deployable. It measures
headroom. oracle_perlayer beating oracle_shared by more than shared_shuffled
does is the result that would justify building a per-layer scorer.

Needs eager attention: sdpa drops the 4D mask when it is all ones, which
silently disables per-layer gating.

Usage:
    python perlayer_mask.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --attn eager \\
        --limit-images 60 --ratios 0.25,0.1 --out perlayer.csv
"""

import argparse

import pandas as pd
import torch

from prune_accuracy import (anls, choice_accuracy, exact_match,
                            get_vision_embeds, image_token_id, load_groups,
                            prompt_pieces, to_pil, vqa_accuracy)
from oracle_score import build_teacher_forced
from layer_divergence import PerLayerOracle

VARIANTS = ["no_prune", "oracle_shared", "oracle_perlayer",
            "oracle_schedule", "shared_shuffled"]
DEFAULT_RATIOS = [0.25, 0.1]


# ==========================================================================
# Per-layer gating
#
# The attention mask passed to forward() applies uniformly, so a per-layer
# schedule needs hooks that rewrite each layer's additive mask. Each layer
# gets its own hidden set rather than sharing one.
# ==========================================================================

class PerLayerGate:
    def __init__(self, layers):
        self.layers = layers
        self.handles = []
        self.hidden = None          # list[BoolTensor] or None, per layer
        self.failed = 0

    def install(self, hidden_per_layer):
        self.remove()
        self.hidden = hidden_per_layer
        if hidden_per_layer is None:
            return

        def make(idx):
            def pre_hook(_m, args, kwargs):
                am = kwargs.get("attention_mask")
                # A 2D or integer mask means this layer takes a path where
                # -inf cannot be injected; count it rather than crash.
                if am is None or am.dim() != 4 or not am.is_floating_point():
                    self.failed += 1
                    return None
                h = self.hidden[idx]
                if h is None or not bool(h.any()):
                    return None
                am = am.clone()
                am[..., h] = torch.finfo(am.dtype).min
                kw = dict(kwargs)
                kw["attention_mask"] = am
                return (args, kw)
            return pre_hook

        for i in range(len(self.layers)):
            self.handles.append(
                self.layers[i].register_forward_pre_hook(make(i),
                                                         with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def hidden_from_keep(n_total, vis_start, n_vis, keep_idx, device):
    """Boolean over the full sequence: True where a key must be hidden."""
    hide = torch.zeros(n_total, dtype=torch.bool, device=device)
    hide[vis_start:vis_start + n_vis] = True
    hide[vis_start + keep_idx] = False
    return hide


def budget_schedule(L, k, n_vis, tilt):
    """Per-layer budgets summing to L*k, linearly tilted toward early layers.

    tilt=0 gives every layer k. tilt=1 gives the first layer 2k and the last
    almost nothing. The total is held fixed so this trades depth allocation,
    not total fetch.
    """
    if tilt <= 0:
        return [k] * L
    out = []
    for i in range(L):
        frac = 1.0 + tilt * (1.0 - 2.0 * i / max(1, L - 1))
        out.append(max(1, min(n_vis, int(round(k * frac)))))
    # Renormalise so the mean budget is exactly k despite the clamping.
    scale = (k * L) / max(1, sum(out))
    out = [max(1, min(n_vis, int(round(b * scale)))) for b in out]
    return out


@torch.inference_mode()
def greedy_gated(model, tok, embeds, gate, hidden_per_layer, max_new_tokens):
    """Greedy decode with a per-layer gate reinstalled as the mask grows."""
    dev = embeds.device
    L = embeds.shape[1]
    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    pos = torch.arange(L, device=dev)[None]

    gate.install(hidden_per_layer)
    out = model(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                use_cache=True)
    cache = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    ids, last_pos = [nxt], L - 1
    eos = {tok.eos_token_id}
    eos.discard(None)
    emb = model.get_input_embeddings()

    for _ in range(max_new_tokens - 1):
        if nxt in eos:
            break
        last_pos += 1
        if hidden_per_layer is not None:
            hidden_per_layer = [
                torch.cat([h, torch.zeros(1, dtype=torch.bool, device=dev)])
                for h in hidden_per_layer]
        gate.install(hidden_per_layer)
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last_pos]], device=dev),
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)

    gate.remove()
    del cache
    return tok.decode([i for i in ids if i not in eos],
                      skip_special_tokens=True).strip()


# ==========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--attn", default="eager",
                    choices=["sdpa", "eager", "flash_attention_2"],
                    help="eager is required: sdpa drops the 4D mask when it "
                         "is all ones and the gate silently does nothing")
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--agg", default="mean", choices=["mean", "late", "max"])
    ap.add_argument("--tilt", type=float, default=0.5,
                    help="budget tilt toward early layers for "
                         "oracle_schedule; 0 is uniform")
    ap.add_argument("--limit-images", type=int, default=60)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--ratios", default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="perlayer_mask.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    torch.manual_seed(args.seed)

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    ratios = ([float(r) for r in args.ratios.split(",")]
              if args.ratios else DEFAULT_RATIOS)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    print(f"loading {args.model} (attn={args.attn})")
    if args.attn == "sdpa":
        print("  [!] sdpa will disable the gate on layers whose mask is all "
              "ones; use --attn eager")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)

    orc = PerLayerOracle(model, args.agg, verbose=True)
    if not orc.ok:
        raise SystemExit("oracle unavailable")
    gate = PerLayerGate(orc.attns)
    L = orc.n_layers
    print(f"  per-layer gate over {L} layers")

    groups = load_groups(args)
    print(f"  {len(groups)} images, {sum(len(g) for g in groups)} questions")
    print(f"  variants={variants} ratios={ratios} tilt={args.tilt}")

    rows, gate_fail = [], 0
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
            vis_start = pieces["vis_start"]
            vis_sl = slice(vis_start, vis_start + n_vis)
            stack = orc.layer_scores(tf, ans_sl, vis_sl)
            del tf
            if stack is None:
                continue

            embeds = torch.cat([pieces["prefix"], vis_embeds,
                                pieces["suffix"]], 0)[None]
            n_total = embeds.shape[1]
            dev = embeds.device
            mean_row = stack.mean(0)

            def emit(name, ratio, hidden, visible):
                pred = greedy_gated(model, tok, embeds, gate, hidden,
                                    args.max_new_tokens)
                rows.append({
                    "doc": rec["docId"], "question": rec["question"],
                    "variant": name, "keep_ratio": ratio,
                    "mean_visible": visible, "vision_tokens": n_vis,
                    "n_layers": L, "tilt": (args.tilt
                                            if name == "oracle_schedule"
                                            else 0.0),
                    "answer_hint": args.answer_hint,
                    "pred": pred[:200], "gold": golds[0],
                    "anls": round(anls(pred, golds), 4),
                    "exact_match": exact_match(pred, golds),
                    "vqa_acc": round(vqa_accuracy(pred, golds), 4),
                    "choice_acc": choice_accuracy(pred, golds),
                })

            if "no_prune" in variants:
                emit("no_prune", 1.0, None, n_vis)

            for ratio in ratios:
                k = max(1, int(round(n_vis * ratio)))

                if "oracle_shared" in variants:
                    keep = torch.topk(mean_row, k).indices
                    h = hidden_from_keep(n_total, vis_start, n_vis, keep, dev)
                    emit("oracle_shared", ratio, [h] * L, k)

                if "oracle_perlayer" in variants:
                    hs = []
                    for li in range(L):
                        keep = torch.topk(stack[li], k).indices
                        hs.append(hidden_from_keep(n_total, vis_start, n_vis,
                                                   keep, dev))
                    emit("oracle_perlayer", ratio, hs, k)

                if "oracle_schedule" in variants:
                    budgets = budget_schedule(L, k, n_vis, args.tilt)
                    hs = []
                    for li in range(L):
                        keep = torch.topk(stack[li], budgets[li]).indices
                        hs.append(hidden_from_keep(n_total, vis_start, n_vis,
                                                   keep, dev))
                    emit("oracle_schedule", ratio, hs,
                         round(sum(budgets) / L, 1))

                if "shared_shuffled" in variants:
                    # Same size, drawn from the shared top-2k: varies per
                    # layer without carrying per-layer information.
                    pool = torch.topk(mean_row, min(2 * k, n_vis)).indices
                    hs = []
                    for _ in range(L):
                        sel = pool[torch.randperm(pool.numel(),
                                                  device=dev)[:k]]
                        hs.append(hidden_from_keep(n_total, vis_start, n_vis,
                                                   sel, dev))
                    emit("shared_shuffled", ratio, hs, k)

            gate_fail += gate.failed
            gate.failed = 0
            del embeds, stack

        del vis_embeds
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] doc={str(group[0]['docId'])[:40]} "
              f"vis={n_vis} rows={len(rows)}")

    if gate_fail:
        print(f"  [!] {gate_fail} gate applications fell back to dense; "
              f"with --attn sdpa this is expected and the numbers are "
              f"meaningless. Re-run with --attn eager.")
    if not rows:
        raise SystemExit("no rows collected")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")
    report(df)


def report(df):
    order = [v for v in VARIANTS if v in set(df["variant"])]
    for metric in ("anls", "exact_match"):
        print(f"\n{'=' * 68}\n{metric}\n{'=' * 68}")
        if (df["variant"] == "no_prune").any():
            print(f"reference (no pruning): "
                  f"{df[df['variant'] == 'no_prune'][metric].mean():.4f}")
        sub = df[df["variant"] != "no_prune"]
        if not len(sub):
            continue
        piv = sub.groupby(["keep_ratio", "variant"])[metric].mean().unstack()
        cols = [c for c in order if c in piv.columns]
        print(piv[cols].round(4).to_string())

        if "oracle_shared" in piv.columns:
            print("\nvs oracle_shared (one mask for every layer):")
            for c in cols:
                if c == "oracle_shared":
                    continue
                d = (piv[c] - piv["oracle_shared"]) * 100
                print(f"  {c:>16}: "
                      + "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))

    vis = df[df["variant"] != "no_prune"].groupby(
        ["keep_ratio", "variant"])["mean_visible"].mean()
    print("\nmean tokens visible per layer (budgets must match):")
    print(vis.round(1).to_string())

    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions -- gaps under about "
          f"{100 * 1.96 * 0.5 / max(1, n_q) ** 0.5:.1f} points are noise.")
    print("""
Reading this:
  oracle_perlayer must beat oracle_shared by clearly more than
  shared_shuffled does. shared_shuffled varies the mask per layer without
  knowing anything per-layer, so whatever it gains is the value of variety
  alone; only the excess over it is the value of per-layer information.
  A gain here is an upper bound reached with the gold answer in hand. The
  deployable version would need a scorer predicting 28 rankings instead of
  one, and the existing scorer already tops out around 0.75 agreement on a
  single ranking -- so a small oracle gain will not survive that gap.
  oracle_schedule tests depth allocation rather than per-layer selection: it
  can pay off even if oracle_perlayer does not, since it only needs the
  early layers to want a larger share.""")


if __name__ == "__main__":
    main()
