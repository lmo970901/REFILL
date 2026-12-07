#!/usr/bin/env python3
"""
Where the time goes: every selector and every serving path, measured.

What is timed (CUDA events, medians over questions, first image discarded
as warm-up):

  per image, once
    vit            vision tower + projector
    cls            CLS attention scores (InternVL only)
    vis_prefill    prompt prefix + all visual tokens, unmasked -> the cache
                   the masked methods reuse
    vis_select     VisPruner selection (question-agnostic, so once per k)
    pruned_prefill prefix + the k VisPruner tokens -> the reusable cache a
                   query-agnostic removal method gets

  per question
    fastv_score    FastV scores as implemented here: a separate forward over
                   the full prompt. A cache-based implementation would be
                   cheaper; q_prefill_cached bounds that from above
    q_prefill_cached
                   the question alone against the visual cache, all layers,
                   unmasked -- an upper bound for scoring from the cache,
                   since scoring only needs layers up to the FastV layer
    sel_topk / sel_blend / sel_mmr / sel_dpp
                   the selection step alone, on precomputed scores. mmr and
                   dpp are greedy loops of k steps and may cost more than
                   the scoring
    ans_mask       question prefill against the full cache with the mask,
                   plus D decode steps. Attends to every cached key: on a
                   GPU the mask removes no work
    ans_prune      a fresh prefill of prefix + k tokens + question, plus D
                   decode steps -- what a query-dependent removal method pays
                   every turn
    ans_pruned_cache
                   the question against the reusable VisPruner cache, plus
                   D decode steps

Decoding is forced to exactly D tokens (EOS ignored) so answer length does
not confound the comparison; DocVQA answers are a few tokens, hence the
small default.

Multi-turn totals for T turns are then assembled from the medians:

  ours (mask)      vit + cls + vis_prefill + T * (score + sel_mmr + ans_mask)
  FastV (remove)   vit + T * (score + sel_topk + ans_prune)
  CDPruner (rm)    vit + T * (sel_dpp + ans_prune)
  VisPruner (rm)   vit + cls + vis_select + pruned_prefill
                       + T * ans_pruned_cache

"score" is reported both as implemented (fastv_score) and as the cache-based
bound (q_prefill_cached), since the two differ by a whole-prompt forward.

Run it alone on its GPU: anything else sharing the device distorts every
number here.

Usage:
    python selection_timing.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 20 \\
        --keep 0.25 --decode 8 --out timing_doc.csv
"""

import argparse
import inspect

import numpy as np
import pandas as pd
import torch

from prune_accuracy import (ClsScorer, FastVScorer, get_vision_embeds,
                            image_token_id, load_groups, prompt_pieces,
                            to_pil, topk_set)
from qk_score import dpp_greedy, mmr_select, rank_norm, vispruner_select


def cut_at_eos(ids, eos_ids):
    """Tokens up to the first EOS. Decoding is forced past EOS for timing,
    so anything after it is filler and should not count as disagreement."""
    for i, t in enumerate(ids):
        if t in eos_ids:
            return ids[:i]
    return ids


def timed(fn):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    out = fn()
    e.record()
    torch.cuda.synchronize()
    return out, s.elapsed_time(e)


def logits_kwarg(model):
    try:
        ps = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None
    for n in ("logits_to_keep", "num_logits_to_keep"):
        if n in ps:
            return n
    return None


@torch.inference_mode()
def prefill(model, embeds, lk):
    dev = embeds.device
    L = embeds.shape[1]
    kw = {"inputs_embeds": embeds,
          "attention_mask": torch.ones(1, L, dtype=torch.long, device=dev),
          "position_ids": torch.arange(L, device=dev)[None],
          "use_cache": True}
    if lk:
        kw[lk] = 1
    return model(**kw).past_key_values, L


@torch.inference_mode()
def question_and_decode(model, cache, cache_len, suffix, mask_vis, n_pre,
                        n_vis_cached, decode):
    """Question prefill against a cache, then exactly `decode` greedy steps.
    mask_vis (bool over the cached visual span) or None for unmasked."""
    dev = suffix.device
    n_suf = suffix.shape[0]
    mask = torch.ones(1, cache_len + n_suf, dtype=torch.long, device=dev)
    if mask_vis is not None:
        mask[0, n_pre:n_pre + n_vis_cached] = mask_vis.long()
    pos = torch.arange(cache_len, cache_len + n_suf, device=dev)[None]
    out = model(inputs_embeds=suffix[None], attention_mask=mask,
                position_ids=pos, past_key_values=cache, use_cache=True)
    emb = model.get_input_embeddings()
    last = int(pos[0, -1])
    ids = []
    for _ in range(decode):
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)
        last += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last]], device=dev),
                    past_key_values=out.past_key_values, use_cache=True)
    cache.crop(cache_len)
    return ids


# ==========================================================================
# Masking semantics, dense execution
#
# A mask over the full cache and attention over only the selected keys are
# the same computation: the softmax runs over the same key set with the
# same values. So instead of masking, gather the selected tokens' K and V
# out of the full cache into a compact dense one. The K/V are still the
# ones computed with every visual token present -- the property worth +7.9
# points -- and RoPE was applied at the original positions when they were
# written, so positions survive the gather. What changes is only the
# execution: attention now runs over k keys with no mask, on the fast
# kernel, instead of over all of them with a mask the kernel cannot exploit.
# ==========================================================================

def _cache_layers(cache):
    if hasattr(cache, "layers"):                       # transformers >= 4.56
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


@torch.inference_mode()
def gather_cache(cache, keep_pos):
    """A new dense cache holding only the sequence positions in keep_pos."""
    from transformers import DynamicCache
    out = DynamicCache()
    for li, (k, v) in enumerate(_cache_layers(cache)):
        out.update(k.index_select(2, keep_pos), v.index_select(2, keep_pos),
                   li)
    return out


@torch.inference_mode()
def gathered_answer(model, compact, n_ctx, orig_len, suffix, decode):
    """Question and decode on the compact cache.

    Position ids continue from the ORIGINAL sequence length, exactly as the
    masked path uses them, so the question sees the same relative offsets
    to every visual key. No mask is needed: everything in the compact cache
    is meant to be visible.
    """
    dev = suffix.device
    n_suf = suffix.shape[0]
    mask = torch.ones(1, n_ctx + n_suf, dtype=torch.long, device=dev)
    pos = torch.arange(orig_len, orig_len + n_suf, device=dev)[None]
    out = model(inputs_embeds=suffix[None], attention_mask=mask,
                position_ids=pos, past_key_values=compact, use_cache=True)
    emb = model.get_input_embeddings()
    last = int(pos[0, -1])
    ids = []
    for _ in range(decode):
        nxt = int(out.logits[0, -1].argmax())
        ids.append(nxt)
        last += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last]], device=dev),
                    past_key_values=out.past_key_values, use_cache=True)
    return ids


class _StopForward(Exception):
    pass


@torch.inference_mode()
def fastv_from_cache(fv, model, cache, cache_len, suffix, layer):
    """FastV scores computed from the cache, running only layers < `layer`.

    FastV needs the last question token's attention at the FastV layer. The
    prefix and visual keys at that layer are already in the cache, rotated
    and normalised; only the question's own states are missing. So run the
    question alone against the cache, capture the FastV layer's input, and
    stop there -- the layers above it are never executed. Question keys are
    projected from the captured states, the full key set is the cached keys
    followed by them, and the rest is FastV's own recipe.
    """
    from prune_accuracy import apply_rope, repeat_kv
    dev = suffix.device
    n_suf = suffix.shape[0]
    got = {}

    def hook(_m, args, kwargs):
        got["h"] = (args[0] if args else kwargs["hidden_states"]).detach()
        got["pe"] = kwargs.get("position_embeddings")
        raise _StopForward

    handle = fv.attn.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(inputs_embeds=suffix[None],
              attention_mask=torch.ones(1, cache_len + n_suf,
                                        dtype=torch.long, device=dev),
              position_ids=torch.arange(cache_len, cache_len + n_suf,
                                        device=dev)[None],
              past_key_values=cache, use_cache=True)
    except _StopForward:
        pass
    finally:
        handle.remove()
    k_cache = _cache_layers(cache)[layer][0][:, :, :cache_len]
    cache.crop(cache_len)                   # drop the question's lower layers

    h = got["h"]
    B, S, _ = h.shape
    nh, nkv, hd = fv.heads, fv.kv_heads, fv.head_dim
    if fv.mode == "split":
        q, kq = fv.q(h), fv.k(h)
    else:
        q, kq, _ = fv.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
    q = q.reshape(B, S, nh, hd).transpose(1, 2)
    kq = kq.reshape(B, S, nkv, hd).transpose(1, 2)
    if fv.q_norm is not None:
        q = fv.q_norm(q)
    if fv.k_norm is not None:
        kq = fv.k_norm(kq)
    pe = got.get("pe")
    if pe is not None and len(pe) == 2:
        q, kq = apply_rope(q, kq, pe[0], pe[1])
    keys = repeat_kv(torch.cat([k_cache, kq], dim=2), nh // nkv).float()
    logits = (q[:, :, -1:].float() @ keys.transpose(-1, -2)) / hd ** 0.5
    att = torch.softmax(logits, dim=-1)[:, :, 0].mean(1)[0]
    return att                                   # over cache + question


@torch.inference_mode()
def mmr_select_cpu(base, vis_embeds, k, lam, pool=2.0):
    """The same greedy MMR as qk_score.mmr_select, with the loop on the CPU.

    The GPU version launches a handful of tiny kernels per step, k times,
    and is launch-bound rather than compute-bound. The similarity among the
    candidates is still computed on the GPU in one matmul; only the k-step
    loop over a vector of a few thousand floats moves to numpy.
    """
    n = base.numel()
    k = min(k, n)
    c = min(n, max(k, int(round(pool * k))))
    cand = torch.topk(base, c).indices
    rel = base[cand].float().cpu().numpy()
    e = torch.nn.functional.normalize(
        vis_embeds.index_select(0, cand).float(), dim=-1)
    sim = (e @ e.T).cpu().numpy()
    mx = np.full(c, -1.0, dtype=np.float32)
    taken = np.zeros(c, dtype=bool)
    picks = np.empty(k, dtype=np.int64)
    for t in range(k):
        pen = np.maximum(mx, 0.0) if lam >= 0 else mx
        sc = rel - lam * pen
        sc[taken] = -np.inf
        j = int(sc.argmax())
        picks[t] = j
        taken[j] = True
        np.maximum(mx, sim[j], out=mx)
    return cand[torch.from_numpy(picks).to(cand.device)].sort().values


@torch.inference_mode()
def fresh_prefill_and_decode(model, embeds, decode):
    """A removal method's turn: full prefill of the shortened prompt, then
    exactly `decode` greedy steps."""
    dev = embeds.device
    L = embeds.shape[1]
    mask = torch.ones(1, L, dtype=torch.long, device=dev)
    out = model(inputs_embeds=embeds, attention_mask=mask,
                position_ids=torch.arange(L, device=dev)[None],
                use_cache=True)
    emb = model.get_input_embeddings()
    last = L - 1
    for _ in range(decode):
        nxt = int(out.logits[0, -1].argmax())
        last += 1
        mask = torch.cat(
            [mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
        out = model(inputs_embeds=emb(torch.tensor([[nxt]], device=dev)),
                    attention_mask=mask,
                    position_ids=torch.tensor([[last]], device=dev),
                    past_key_values=out.past_key_values, use_cache=True)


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
    ap.add_argument("--fastv-layer", type=int, default=2)
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--mmr-lambda", type=float, default=1.0)
    ap.add_argument("--mmr-pool", type=float, default=2.0)
    ap.add_argument("--cdp-theta", type=float, default=1.0)
    ap.add_argument("--vis-imp-ratio", type=float, default=0.5)
    ap.add_argument("--decode", type=int, default=8)
    ap.add_argument("--turns", default="1,4,8")
    ap.add_argument("--limit-images", type=int, default=20)
    ap.add_argument("--min-questions", type=int, default=3)
    ap.add_argument("--max-questions", type=int, default=8)
    ap.add_argument("--target-questions", type=int, default=4)
    ap.add_argument("--no-answer-hint", action="store_true")
    ap.add_argument("--out", default="selection_timing.csv")
    args = ap.parse_args()
    args.answer_hint = not args.no_answer_hint
    turns = [int(t) for t in args.turns.split(",")]

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    print(f"loading {args.model} (attn={args.attn})")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation=args.attn).eval()
    tok = processor.tokenizer
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    dev = model.device
    eos_ids = {t for t in (tok.eos_token_id,
                           getattr(model.generation_config, "eos_token_id",
                                   None)) if t is not None}
    flat = set()
    for t in eos_ids:
        flat |= set(t) if isinstance(t, (list, tuple)) else {t}
    eos_ids = flat

    fv = FastVScorer(model, args.fastv_layer, verbose=True)
    cls = ClsScorer(model, verbose=True)
    has_cls = cls.ok
    if not fv.ok:
        raise SystemExit("FastV scorer unavailable")

    groups = load_groups(args)
    print(f"  {len(groups)} images, {sum(len(g) for g in groups)} questions,"
          f" keep={args.keep} decode={args.decode}")

    img_rows, q_rows = [], []
    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        first = prompt_pieces(model, processor, img, group[0]["question"],
                              args.tiles, img_tok, args.answer_hint)
        if first is None:
            continue
        pv = first["enc"]["pixel_values"]
        isz = first["enc"].get("image_sizes")
        vis, t_vit = timed(lambda: get_vision_embeds(model, pv, isz))
        n_vis = vis.shape[0]
        n_pre = first["prefix"].shape[0]
        k = max(1, int(round(n_vis * args.keep)))

        cls_s, t_cls = (timed(lambda: cls.scores(pv, n_vis))
                        if has_cls else (None, float("nan")))
        if has_cls and cls_s is None:
            has_cls = False

        (cache, clen), t_vpre = timed(lambda: prefill(
            model, torch.cat([first["prefix"], vis], 0)[None], lk))

        fnorm = torch.nn.functional.normalize(vis.float(), dim=-1)
        sim, t_sim = timed(lambda: fnorm @ fnorm.T)

        t_vsel = t_ppre = float("nan")
        pcache = pclen = None
        vis_idx = None
        if has_cls:
            vis_idx, t_vsel = timed(lambda: vispruner_select(
                cls_s, vis, k, args.vis_imp_ratio, sim=sim))
            (pcache, pclen), t_ppre = timed(lambda: prefill(
                model, torch.cat([first["prefix"],
                                  vis.index_select(0, vis_idx)], 0)[None],
                lk))

        img_rows.append({"doc": group[0]["docId"], "n_vis": n_vis, "k": k,
                         "vit": t_vit, "cls": t_cls, "vis_prefill": t_vpre,
                         "sim_matrix": t_sim, "vis_select": t_vsel,
                         "pruned_prefill": t_ppre})

        for rec in group:
            pieces = prompt_pieces(model, processor, img, rec["question"],
                                   args.tiles, img_tok, args.answer_hint)
            if pieces is None:
                continue
            emb = torch.cat([pieces["prefix"], vis, pieces["suffix"]], 0)[None]
            sl = slice(pieces["vis_start"], pieces["vis_start"] + n_vis)
            fs, t_fs = timed(lambda: fv.scores(emb, sl))
            del emb
            if fs is None:
                continue
            suf = pieces["suffix"]

            att_c, t_fsc = timed(lambda: fastv_from_cache(
                fv, model, cache, clen, suf, args.fastv_layer))
            fs_c = att_c[n_pre:n_pre + n_vis]
            a_ = set(topk_set(fs, k).tolist())
            b_ = set(topk_set(fs_c, k).tolist())
            fastv_cache_overlap = len(a_ & b_) / max(1, len(a_))

            _, t_qc = timed(lambda: question_and_decode(
                model, cache, clen, suf, None, n_pre, n_vis, 0))

            idx_top, t_top = timed(lambda: topk_set(fs, k))
            if has_cls:
                mix, t_bl = timed(lambda: (
                    args.alpha * rank_norm(cls_s.float())
                    + (1 - args.alpha) * rank_norm(fs.float())))
            else:
                mix, t_bl = rank_norm(fs.float()), float("nan")
            idx_mmr, t_mmr = timed(lambda: mmr_select(
                mix, vis, k, args.mmr_lambda, args.mmr_pool))

            q_ids = tok(rec["question"], return_tensors="pt",
                        add_special_tokens=False)["input_ids"].to(dev)
            q_e = model.get_input_embeddings()(q_ids)[0].float()

            def cdp():
                r = (fnorm @ torch.nn.functional.normalize(q_e, dim=-1).T
                     ).mean(1)
                r = (r - r.min()) / (r.max() - r.min()).clamp(min=1e-12)
                return dpp_greedy(torch.exp(args.cdp_theta * r), sim, k)
            idx_dpp, t_dpp = timed(cdp)

            idx_cpu, t_mmr_cpu = timed(lambda: mmr_select_cpu(
                mix, vis, k, args.mmr_lambda, args.mmr_pool))
            same_sel = bool(torch.equal(idx_cpu, idx_mmr))

            mv = torch.zeros(n_vis, dtype=torch.bool, device=dev)
            mv[idx_mmr] = True
            ids_mask, t_am = timed(lambda: question_and_decode(
                model, cache, clen, suf, mv, n_pre, n_vis, args.decode))

            keep_pos = torch.cat([torch.arange(n_pre, device=dev),
                                  n_pre + idx_mmr])
            compact, t_gather = timed(lambda: gather_cache(cache, keep_pos))
            ids_gath, t_ag = timed(lambda: gathered_answer(
                model, compact, int(keep_pos.numel()), clen, suf,
                args.decode))
            del compact

            pe = torch.cat([pieces["prefix"], vis.index_select(0, idx_top),
                            suf], 0)[None]
            _, t_ap = timed(lambda: fresh_prefill_and_decode(
                model, pe, args.decode))
            del pe

            t_apc = float("nan")
            if pcache is not None:
                _, t_apc = timed(lambda: question_and_decode(
                    model, pcache, pclen, suf, None, n_pre,
                    int(vis_idx.numel()), args.decode))

            q_rows.append({"doc": rec["docId"], "fastv_score": t_fs,
                           "q_prefill_cached": t_qc, "sel_topk": t_top,
                           "sel_blend": t_bl, "sel_mmr": t_mmr,
                           "sel_dpp": t_dpp, "sel_mmr_cpu": t_mmr_cpu,
                           "mmr_cpu_same": same_sel, "gather": t_gather,
                           "ans_gather": t_ag,
                           "gather_same_tokens": ids_mask == ids_gath,
                           "gather_same_answer":
                               cut_at_eos(ids_mask, eos_ids)
                               == cut_at_eos(ids_gath, eos_ids),
                           "gather_same_first": ids_mask[:1] == ids_gath[:1],
                           "fastv_cache": t_fsc,
                           "fastv_cache_overlap": fastv_cache_overlap,
                           "ans_mask": t_am,
                           "ans_prune": t_ap, "ans_pruned_cache": t_apc})

        del cache, pcache, vis, sim, fnorm
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis} k={k} "
              f"questions={len(q_rows)}")

    if len(img_rows) < 2:
        raise SystemExit("too few images to time")
    di = pd.DataFrame(img_rows).iloc[1:]           # first image is warm-up
    first_doc = img_rows[0]["doc"]
    dq = pd.DataFrame(q_rows)
    dq = dq[dq["doc"] != first_doc]
    di.to_csv(args.out.replace(".csv", "_image.csv"), index=False)
    dq.to_csv(args.out, index=False)
    report(di, dq, turns, args)


def report(di, dq, turns, args):
    mi, mq = di.median(numeric_only=True), dq.median(numeric_only=True)
    print("\n" + "=" * 70)
    print(f"component medians (ms), keep={args.keep}, decode={args.decode}")
    print("=" * 70)
    print("  per image")
    for c in ("vit", "cls", "vis_prefill", "sim_matrix", "vis_select",
              "pruned_prefill"):
        print(f"    {c:>16}: {mi[c]:8.2f}")
    print("  per question")
    for c in ("fastv_score", "fastv_cache", "q_prefill_cached", "sel_topk",
              "sel_blend",
              "sel_mmr", "sel_mmr_cpu", "sel_dpp", "gather", "ans_mask",
              "ans_gather", "ans_prune", "ans_pruned_cache"):
        if c in mq.index:
            print(f"    {c:>16}: {mq[c]:8.2f}")
    if "gather_same_tokens" in dq.columns:
        print(f"\n  equivalence checks")
        print(f"    gathered answer == masked answer (all {args.decode} "
              f"tokens): {dq['gather_same_tokens'].mean():.1%}")
        print(f"    CPU MMR selects the same tokens as GPU MMR: "
              f"{dq['mmr_cpu_same'].mean():.1%}")
    if "gather_same_answer" in dq.columns:
        print(f"    gathered == masked, up to the answer's EOS: "
              f"{dq['gather_same_answer'].mean():.1%}")
        print(f"    gathered == masked, first token: "
              f"{dq['gather_same_first'].mean():.1%}")
    if "fastv_cache_overlap" in dq.columns:
        print(f"    FastV-from-cache top-k overlap with FastV: "
              f"{dq['fastv_cache_overlap'].mean():.1%}")

    for label, score in (("score as implemented", mq["fastv_score"]),
                         ("score from the cache (bound)",
                          mq["q_prefill_cached"])):
        print("\n" + "=" * 70)
        print(f"multi-turn totals (ms), {label}")
        print("=" * 70)
        cls_t = mi["cls"] if mi["cls"] == mi["cls"] else 0.0
        rows = {
            "ours (mask)": lambda T: (mi["vit"] + cls_t + mi["vis_prefill"]
                                      + T * (score + mq["sel_mmr"]
                                             + mq["ans_mask"])),
            "ours (gather)": lambda T: (mi["vit"] + cls_t
                                        + mi["vis_prefill"]
                                        + T * (score + mq["sel_mmr_cpu"]
                                               + mq["gather"]
                                               + mq["ans_gather"])),
            "ours (gather, cached score)": lambda T: (
                mi["vit"] + cls_t + mi["vis_prefill"]
                + T * (mq["fastv_cache"] + mq["sel_mmr_cpu"]
                       + mq["gather"] + mq["ans_gather"])),
            "FastV (remove)": lambda T: (mi["vit"] + T * (
                score + mq["sel_topk"] + mq["ans_prune"])),
            "CDPruner (remove)": lambda T: (mi["vit"] + mi["sim_matrix"]
                                            + T * (mq["sel_dpp"]
                                                   + mq["ans_prune"])),
        }
        if mq["ans_pruned_cache"] == mq["ans_pruned_cache"]:
            rows["VisPruner (remove)"] = lambda T: (
                mi["vit"] + cls_t + mi["sim_matrix"] + mi["vis_select"]
                + mi["pruned_prefill"] + T * mq["ans_pruned_cache"])
        print(f"  {'method':>28} " + "".join(f"{'T=' + str(t):>10}"
                                             for t in turns))
        for name, f in rows.items():
            print(f"  {name:>28} " + "".join(f"{f(t):10.1f}" for t in turns))

    print("""
Reading this:
  On a GPU, ans_mask attends to every cached key, so masking saves no
  attention work; its advantage over FastV-style removal is only that the
  visual prefill is paid once instead of per turn. VisPruner, being
  question-agnostic, can reuse its pruned cache and will usually be the
  cheapest per turn on a GPU -- say so rather than hide it. The accuracy
  tables are where the masked method earns its cost.
  If sel_mmr or sel_dpp rival the answer time, the greedy loop is the
  bottleneck and wants a batched implementation before any latency claim.""")


if __name__ == "__main__":
    main()
