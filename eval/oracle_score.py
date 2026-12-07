#!/usr/bin/env python3
"""
Output-aware oracle: which visual tokens actually produced the answer?

An upper reference for attention-based selection: how far a selector could
get if it knew which tokens the answer actually uses.

The oracle. FastV asks which tokens the model attends to after reading the
question. That is a proxy. The thing actually wanted is which tokens the
model attends to while PRODUCING THE ANSWER -- which cannot be known at
inference, but can be measured here by teacher-forcing the gold answer and
collecting the attention its positions pay to the visual span. AsymVLM calls
this output-aware, and reports it beats attention-pattern scorers on
text-extraction tasks for exactly this reason.

This is an oracle, not a method: it needs the answer. Its value is the
ceiling it establishes. If oracle >> fastv, attention-based selection leaves
room; if oracle ~= fastv, it is already near its limit.

Also emitted: per-token oracle scores to --dump, with block-level scores
(default 16 tokens) alongside.

Aggregation over layers and heads is a design choice, so --agg exposes it:
  mean    every layer weighted equally
  late    second half of the layers, where answer formation concentrates
  max     strongest single layer per token

Usage:
    python oracle_score.py --model OpenGVLab/InternVL3-8B-hf \
        --local-parquet docvqa_sel.parquet --probe
    python oracle_score.py --model OpenGVLab/InternVL3-8B-hf \
        --local-parquet docvqa_sel.parquet --limit-images 150 \
        --ratios 0.25,0.1 --dump oracle_labels.pt --out oracle.csv
"""

import argparse
import math

import pandas as pd
import torch

from prune_accuracy import (FastVScorer, anls, apply_rope, dig, exact_match,
                            find_first, find_layers, find_attn,
                            get_vision_embeds, image_token_id, load_groups,
                            prompt_pieces, repeat_kv, to_pil, topk_set,
                            LLM_PATHS)

DEFAULT_RATIOS = [0.25, 0.1]
DEFAULT_BLOCK = 16


# ==========================================================================
# Oracle scorer
#
# Runs [prompt || gold answer] through the decoder once with teacher forcing
# and, at every layer, recomputes the attention the answer's positions pay to
# the visual span. Only those rows of QK^T are needed, so the full S x S map
# is never materialised.
# ==========================================================================

class OracleScorer:
    def __init__(self, model, agg="mean", verbose=True):
        self.ok = False
        self.agg = agg
        _p, llm = find_first(model, LLM_PATHS)
        if llm is None:
            if verbose:
                print("  oracle: no language model found")
            return
        _lp, layers = find_layers(llm)
        if layers is None:
            if verbose:
                print("  oracle: decoder layers not found")
            return

        self.attns, bad = [], 0
        for lyr in layers:
            a = find_attn(lyr)
            if a is None:
                bad += 1
                continue
            kids = dict(a.named_children())
            if not ("q_proj" in kids and "k_proj" in kids) and "qkv" not in kids:
                bad += 1
                continue
            self.attns.append(a)
        if bad or not self.attns:
            if verbose:
                print(f"  oracle: {bad} layers unusable, {len(self.attns)} ok")
            if not self.attns:
                return

        a0 = self.attns[0]
        kids = dict(a0.named_children())
        self.mode = "split" if "q_proj" in kids else "fused"
        cfg = getattr(llm, "config", None) or model.config
        cfg = getattr(cfg, "text_config", cfg)
        self.heads = (getattr(a0, "num_heads", None)
                      or getattr(cfg, "num_attention_heads", None))
        self.kv_heads = (getattr(a0, "num_key_value_heads", None)
                         or getattr(cfg, "num_key_value_heads", None)
                         or self.heads)
        self.head_dim = (getattr(a0, "head_dim", None)
                         or getattr(cfg, "head_dim", None)
                         or (getattr(cfg, "hidden_size", 0) // self.heads
                             if self.heads else None))
        if not (self.heads and self.head_dim):
            if verbose:
                print("  oracle: head geometry unknown")
            return
        self.model = model
        self.n_layers = len(self.attns)
        self.ok = True
        if verbose:
            print(f"  oracle: enabled ({self.n_layers} layers, "
                  f"heads={self.heads}, kv_heads={self.kv_heads}, agg={agg})")

    def _row_scores(self, mod, h, pe, ans_slice, vis_slice):
        """Attention from the answer rows to the visual columns, one layer."""
        B, S, D = h.shape
        nh, nkv, hd = self.heads, self.kv_heads, self.head_dim
        kids = dict(mod.named_children())
        with torch.inference_mode():
            if self.mode == "split":
                q, k = kids["q_proj"](h), kids["k_proj"](h)
            else:
                q, k, _ = kids["qkv"](h).split(
                    [nh * hd, nkv * hd, nkv * hd], -1)
            q = q.reshape(B, S, nh, hd).transpose(1, 2)
            k = k.reshape(B, S, nkv, hd).transpose(1, 2)
            if kids.get("q_norm") is not None:
                q = kids["q_norm"](q)
            if kids.get("k_norm") is not None:
                k = kids["k_norm"](k)
            if pe is not None and len(pe) == 2:
                q, k = apply_rope(q, k, pe[0], pe[1])
            k = repeat_kv(k, nh // nkv).float()

            q_ans = q[:, :, ans_slice].float()          # answer rows only
            logits = (q_ans @ k.transpose(-1, -2)) / math.sqrt(hd)
            # Causal: answer positions may attend to anything before them,
            # and the visual span always precedes them, so no mask needed.
            attn = logits.softmax(-1)
            return attn[..., vis_slice].mean(dim=(1, 2))[0]   # heads, rows

    def scores(self, embeds, ans_slice, vis_slice, verbose=False):
        """Per-visual-token oracle score, or None."""
        if not self.ok:
            return None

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
            with torch.inference_mode():
                self.model(inputs_embeds=embeds, attention_mask=mask,
                           use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if not captured:
            if verbose:
                print("  oracle: nothing captured")
            return None

        per_layer = []
        for idx, h, pe in captured:
            per_layer.append(self._row_scores(self.attns[idx], h, pe,
                                              ans_slice, vis_slice))
        stack = torch.stack(per_layer)                  # [layers, n_vis]

        if self.agg == "late":
            stack = stack[self.n_layers // 2:]
            return stack.mean(0)
        if self.agg == "max":
            return stack.max(0).values
        return stack.mean(0)


def block_scores(scores, block, n_vis):
    """Pool token scores into aligned blocks of `block` tokens."""
    if block <= 1:
        return scores
    n_blocks = (n_vis + block - 1) // block
    pad = n_blocks * block - n_vis
    padded = torch.cat([scores, scores.new_zeros(pad)]) if pad else scores
    return padded.reshape(n_blocks, block).sum(dim=1)


def expand_blocks(bscores, block, n_vis, k):
    """Top blocks by mass, expanded back to token indices at budget k."""
    want = max(1, min(int(round(k / block)), bscores.numel()))
    chosen = torch.topk(bscores, want).indices.sort().values
    idx = (chosen[:, None] * block
           + torch.arange(block, device=bscores.device)[None, :]).reshape(-1)
    return idx[idx < n_vis]


# ==========================================================================
# Assembly and generation
# ==========================================================================

def assemble(prefix, vis_embeds, suffix, visible_idx):
    dev = vis_embeds.device
    n_pre, n_vis = prefix.shape[0], vis_embeds.shape[0]
    embeds = torch.cat([prefix, vis_embeds, suffix], 0)[None]
    pos = torch.arange(embeds.shape[1], device=dev)[None]
    mask = torch.ones(1, embeds.shape[1], dtype=torch.long, device=dev)
    if visible_idx is not None:
        vm = torch.zeros(n_vis, dtype=torch.bool, device=dev)
        vm[visible_idx] = True
        mask[0, n_pre:n_pre + n_vis] = vm.long()
    return embeds, mask, pos


@torch.inference_mode()
def greedy(model, tokenizer, embeds, mask, pos, max_new_tokens):
    out = model(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                use_cache=True)
    cache = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    ids, last_pos = [nxt], int(pos[0, -1])
    eos = {tokenizer.eos_token_id}
    eos.discard(None)
    emb_layer = model.get_input_embeddings()
    for _ in range(max_new_tokens - 1):
        if nxt in eos:
            break
        last_pos += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=mask.device)], 1)
        out = model(inputs_embeds=emb_layer(
                        torch.tensor([[nxt]], device=embeds.device)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last_pos]],
                                              device=embeds.device),
                    past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)
    del cache
    return tokenizer.decode([i for i in ids if i not in eos],
                            skip_special_tokens=True).strip()


def build_teacher_forced(model, tokenizer, prefix, vis_embeds, suffix, gold):
    """[prompt || gold answer] embeddings, plus the answer's row span."""
    ids = tokenizer(gold, return_tensors="pt",
                    add_special_tokens=False)["input_ids"].to(model.device)
    if ids.numel() == 0:
        return None, None
    with torch.inference_mode():
        ans = model.get_input_embeddings()(ids)[0]
    embeds = torch.cat([prefix, vis_embeds, suffix, ans], 0)[None]
    start = prefix.shape[0] + vis_embeds.shape[0] + suffix.shape[0]
    return embeds, slice(start, start + ans.shape[0])


# ==========================================================================

def run_probe(model, processor, args):
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    groups = load_groups(argparse.Namespace(**{**vars(args),
                                               "limit_images": 1}))
    if not groups:
        raise SystemExit("no image groups available")
    group = groups[0]
    img = to_pil(group[0]["image"])
    rec = group[0]
    pieces = prompt_pieces(model, processor, img, rec["question"], args.tiles,
                           img_tok, getattr(args, "answer_hint", True))
    vis = get_vision_embeds(model, pieces["enc"]["pixel_values"],
                              pieces["enc"].get("image_sizes"))
    n_vis = vis.shape[0]
    vis_sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
    print(f"  probe image {img.size}, visual={n_vis}")
    print(f"  question: {rec['question']!r}")
    golds = [str(a) for a in rec["answers"]]
    print(f"  gold: {golds[:2]}")

    fv = FastVScorer(model, args.fastv_layer, verbose=True)
    orc = OracleScorer(model, args.agg, verbose=True)
    if not (fv.ok and orc.ok):
        raise SystemExit("both scorers are required")

    prompt_emb = torch.cat([pieces["prefix"], vis, pieces["suffix"]], 0)[None]
    fs = fv.scores(prompt_emb, vis_sl)
    tf, ans_sl = build_teacher_forced(model, tok, pieces["prefix"], vis,
                                      pieces["suffix"], golds[0])
    if tf is None:
        raise SystemExit("empty gold answer")
    os_ = orc.scores(tf, ans_sl, vis_sl, verbose=True)
    if os_ is None:
        raise SystemExit("oracle produced nothing")

    k = max(1, int(round(n_vis * (float(args.ratios.split(",")[0])
                                  if args.ratios else 0.25))))
    fi, oi = topk_set(fs, k), topk_set(os_, k)
    ov = torch.isin(fi, oi).sum().item() / fi.numel()
    top = torch.topk(os_, max(1, n_vis // 4)).values.sum() / os_.sum()
    print(f"\n  budget k={k}, answer rows={ans_sl.stop - ans_sl.start}")
    print(f"  oracle top-25% holds {top:.1%} of the mass "
          f"(~25% would mean it carries no information)")
    print(f"  oracle vs fastv overlap: {ov:.3f}")

    for label, idx in (("no_prune", None), ("fastv", fi), ("oracle", oi)):
        e, m, p = assemble(pieces["prefix"], vis, pieces["suffix"], idx)
        pred = greedy(model, tok, e, m, p, args.max_new_tokens)
        print(f"  {label:>9} -> {pred[:60]!r}")
    print("\n  probe complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--attn", default="sdpa",
                    choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--fastv-layer", type=int, default=2)
    ap.add_argument("--agg", default="mean", choices=["mean", "late", "max"])
    ap.add_argument("--block", type=int, default=DEFAULT_BLOCK,
                    help="block size for the pooled labels")
    ap.add_argument("--limit-images", type=int, default=150)
    ap.add_argument("--image-offset", type=int, default=0,
                    help="skip this many documents first, so two runs can "
                         "cover disjoint halves in parallel")
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--ratios", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--dump", default=None,
                    help="write per-token and per-block labels for training")
    ap.add_argument("--labels-only", action="store_true",
                    help="collect labels without generating. The oracle needs "
                         "one teacher-forced forward per question; generation "
                         "costs far more and contributes nothing to a label "
                         "set, so this is the mode for building training data")
    ap.add_argument("--skip-fastv", action="store_true",
                    help="with --labels-only, drop the fastv reference pass "
                         "too (it is only there for comparison)")
    ap.add_argument("--out", default="oracle_score.csv")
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

    if args.probe:
        run_probe(model, processor, args)
        return

    need_fastv = not (args.labels_only and args.skip_fastv)
    fv = FastVScorer(model, args.fastv_layer, verbose=True) if need_fastv \
        else None
    orc = OracleScorer(model, args.agg, verbose=True)
    if not orc.ok or (need_fastv and not fv.ok):
        raise SystemExit("required scorer unavailable")
    if args.labels_only and not args.dump:
        raise SystemExit("--labels-only needs --dump")

    # Splitting the document list lets two GPUs collect disjoint halves of
    # the same label set in parallel; merge the dumps afterwards.
    if args.image_offset:
        want = args.limit_images
        args.limit_images = args.image_offset + want
        groups = load_groups(args)[args.image_offset:]
        args.limit_images = want
        print(f"  offset {args.image_offset}: {len(groups)} documents in "
              f"this shard")
    else:
        groups = load_groups(args)
    total_q = sum(len(g) for g in groups)
    print(f"  {len(groups)} images, {total_q} questions")
    print(f"  agg={args.agg} block={args.block}"
          + ("  [labels only]" if args.labels_only else f"  ratios={ratios}"))

    rows, labels = [], []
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
            vis_sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)

            fs = None
            if fv is not None:
                prompt_emb = torch.cat([pieces["prefix"], vis_embeds,
                                        pieces["suffix"]], 0)[None]
                fs = fv.scores(prompt_emb, vis_sl)
                del prompt_emb
            tf, ans_sl = build_teacher_forced(model, tok, pieces["prefix"],
                                              vis_embeds, pieces["suffix"],
                                              golds[0])
            os_ = orc.scores(tf, ans_sl, vis_sl) if tf is not None else None
            del tf
            if os_ is None or (fv is not None and fs is None):
                continue

            if args.dump:
                entry = {
                    "doc": rec["docId"], "question": rec["question"],
                    "gold": golds[0], "n_vis": n_vis, "block": args.block,
                    "split": args.split, "subset": args.subset,
                    "oracle_token": os_.half().cpu(),
                    "oracle_block": block_scores(os_, args.block,
                                                 n_vis).half().cpu(),
                }
                if fs is not None:
                    entry["fastv_token"] = fs.half().cpu()
                labels.append(entry)

            if args.labels_only:
                continue

            for ratio in ratios:
                k = max(1, int(round(n_vis * ratio)))
                fi = topk_set(fs, k)
                oi = topk_set(os_, k)
                ob = expand_blocks(block_scores(os_, args.block, n_vis),
                                   args.block, n_vis, k)
                for name, idx in (("fastv", fi), ("oracle", oi),
                                  ("oracle_blk", ob)):
                    e, m, p = assemble(pieces["prefix"], vis_embeds,
                                       pieces["suffix"], idx)
                    pred = greedy(model, tok, e, m, p, args.max_new_tokens)
                    rows.append({
                        "doc": rec["docId"], "question": rec["question"],
                        "scorer": name, "keep_ratio": ratio,
                        "visible_tokens": int(idx.numel()),
                        "vision_tokens": n_vis,
                        "overlap_with_fastv": round(
                            torch.isin(fi, idx).sum().item() / fi.numel(), 4),
                        "answer_hint": args.answer_hint, "agg": args.agg,
                        "pred": pred[:200], "gold": golds[0],
                        "anls": round(anls(pred, golds), 4),
                        "exact_match": exact_match(pred, golds),
                "vqa_acc": round(vqa_accuracy(pred, golds), 4),
                "choice_acc": choice_accuracy(pred, golds),
                    })

            # Unpruned reference, once per question.
            e, m, p = assemble(pieces["prefix"], vis_embeds,
                               pieces["suffix"], None)
            pred = greedy(model, tok, e, m, p, args.max_new_tokens)
            rows.append({
                "doc": rec["docId"], "question": rec["question"],
                "scorer": "no_prune", "keep_ratio": 1.0,
                "visible_tokens": n_vis, "vision_tokens": n_vis,
                "overlap_with_fastv": 1.0,
                "answer_hint": args.answer_hint, "agg": args.agg,
                "pred": pred[:200], "gold": golds[0],
                "anls": round(anls(pred, golds), 4),
                "exact_match": exact_match(pred, golds),
                "vqa_acc": round(vqa_accuracy(pred, golds), 4),
                "choice_acc": choice_accuracy(pred, golds),
            })

        del vis_embeds
        torch.cuda.empty_cache()
        n_done = len(labels) if args.labels_only else len(rows)
        unit = "labels" if args.labels_only else "rows"
        print(f"  [{gi + 1}/{len(groups)}] doc={group[0]['docId']} "
              f"vis={n_vis} {unit}={n_done}")

    if args.dump:
        torch.save(labels, args.dump)
        n_vis = sum(l["n_vis"] for l in labels) / max(1, len(labels))
        print(f"\nwrote {args.dump}  ({len(labels)} label sets, "
              f"mean {n_vis:.0f} visual tokens)")
    if args.labels_only:
        return
    if not rows:
        raise SystemExit("no rows collected")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(df)} rows)")
    report(df)


def report(df):
    order = ["fastv", "oracle", "oracle_blk"]
    for metric in ("anls", "exact_match"):
        print(f"\n{'=' * 62}\n{metric}\n{'=' * 62}")
        if (df["scorer"] == "no_prune").any():
            print(f"reference (no pruning): "
                  f"{df[df['scorer'] == 'no_prune'][metric].mean():.4f}")
        sub = df[df["scorer"] != "no_prune"]
        piv = sub.groupby(["keep_ratio", "scorer"])[metric].mean().unstack()
        cols = [c for c in order if c in piv.columns]
        print(piv[cols].round(4).to_string())
        if "fastv" in piv.columns:
            print("\nheadroom over fastv, in points:")
            for c in cols:
                if c == "fastv":
                    continue
                d = (piv[c] - piv["fastv"]) * 100
                print(f"  {c:>11}: " +
                      "  ".join(f"r={r}: {v:+.1f}pt" for r, v in d.items()))

    ov = df[df["scorer"] != "no_prune"].groupby(
        ["keep_ratio", "scorer"])["overlap_with_fastv"].mean()
    print("\noverlap with the fastv selection:")
    print(ov.round(3).to_string())

    n_q = df[["doc", "question"]].drop_duplicates().shape[0]
    print(f"\nbased on {n_q} questions -- gaps under about "
          f"{100 * 1.96 * 0.5 / max(1, n_q) ** 0.5:.1f} points are noise.")
    print("""
The decision this run exists to make:
  oracle >> fastv   attention-based selection leaves room below the
                    answer-aware ceiling.
  oracle ~= fastv   attention-based selection is already near its ceiling.
  oracle_blk ~= oracle
                    block-level scores lose nothing against token-level ones.""")


if __name__ == "__main__":
    main()
