#!/usr/bin/env python3
"""
Question-dependent selection budgets on the current design (InternVL3, CLS
70% pool, first turn L=20, later turns masking the completed pool). The
token ranking is unchanged; only how many tokens are kept changes.

Every question is answered
    dense
    first turn  (L=20 selection inside the pool) under every --first rule
    later turn  (masking on the completed pool)  under every --later rule
Rules: fixed:f (top f x image tokens), cum:tau, tile:r:tau (krule.py).

Report per stage: mean kept fraction and ANLS vs dense; each threshold rule
against fixed k at the same mean budget (per question, interpolated between
the two fixed budgets around it; paired image-bootstrap 95%); and by tercile
of the rule's own per-question budget, the rule's and the fixed budget's
loss on the same questions (do the questions it trims hardest fail?).

Usage:
    python vark.py --model OpenGVLab/InternVL3-8B-hf \\
        --local-parquet docvqa_sel.parquet --limit-images 80 --out vk_doc.csv
"""

import argparse
import copy

import numpy as np
import pandas as pd
import torch

import fastv_inllm as fi
import frozen_eval as fe
import krule
import lnx
from pool_timing import LastRowGrab, build_pool_cache
from int8_kv import quantize_rows
from prune_accuracy import (FastVScorer, LLM_PATHS, anls, eta, find_attn,
                            find_first, find_layers, image_extra,
                            image_token_id, install_qwen, load_groups,
                            make_pool_scorer, prompt_pieces, to_pil, topk_set)
from qset_pool import norm
from selection_timing import logits_kwarg

FIRST = ("fixed:0.10,fixed:0.15,fixed:0.25,fixed:0.35,cum:0.5,cum:0.6,"
         "cum:0.7,cum:0.8,tile:0.5:0.6,tile:0.5:0.8")
LATER = ("fixed:0.25,fixed:0.40,fixed:0.55,cum:0.6,cum:0.7,cum:0.8,cum:0.9,"
         "tile:0.5:0.7,tile:0.5:0.9")


def make_rule(spec, n_vis):
    kind, v = krule.parse(spec)
    if kind == "fixed":
        return krule.fixed(int(round(v[0] * n_vis)))
    if kind == "cum":
        return krule.cum(v[0])
    if kind == "block":                 # block:bh:bw:frac
        return krule.block(int(v[0]), int(v[1]), int(round(v[2] * n_vis)))
    if kind == "page":                  # page:size:frac
        return krule.kvpage(int(v[0]), int(round(v[1] * n_vis)))
    if kind == "tokmatch":
        return krule.tokmatch(v[0], n_tiles=n_vis // krule.TOK)
    return krule.tile_cum(v[0], v[1], n_tiles=n_vis // krule.TOK)


# --kv-quant variants as in int8_kv.py: (bits, rows per scale block, K per channel / V per row)
KVQ = {"int8_blk": (8, 16, False), "int8_tok": (8, 1, False), "int4_blk": (4, 16, False),
       "int8_kc": (8, 16, True), "int4_kc": (4, 16, True)}

LOO_MAPS = {}
CHECKS = {}
REUSE_CHECK = {"n": 0, "same": 0}


@torch.inference_mode()
def reuse_generate(model, tok, rgate, cache, sfx, plan, start, dev, max_new):
    """continue `cache` (prefix + image, built under `plan`) with this question,
    every row gated by the same plan; greedy decode"""
    total = start + sfx.shape[0]
    mask = torch.ones(1, total, dtype=torch.long, device=dev)
    emb_layer = model.get_input_embeddings()
    eos = {tok.eos_token_id} - {None}
    ids = []
    rgate.install(plan(total))
    try:
        out = model(inputs_embeds=sfx[None], attention_mask=mask,
                    position_ids=torch.arange(start, total, device=dev)[None],
                    past_key_values=cache, use_cache=True)
        cache, last = out.past_key_values, total - 1
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new):
            if nxt in eos:
                break
            ids.append(nxt)
            last += 1
            rgate.install(plan(last + 1))
            mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype, device=dev)], 1)
            out = model(inputs_embeds=emb_layer(torch.tensor([[nxt]], device=dev)),
                        attention_mask=mask, position_ids=torch.tensor([[last]], device=dev),
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
    finally:
        rgate.remove()
    return tok.decode(ids, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="lmms-lab/DocVQA")
    ap.add_argument("--subset", default="DocVQA")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--local-parquet", default=None)
    ap.add_argument("--tiles", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=80)
    ap.add_argument("--min-questions", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=1000)
    ap.add_argument("--target-questions", type=int, default=8)
    ap.add_argument("--per-image", type=int, default=8)
    ap.add_argument("--pool", type=float, default=0.7)
    ap.add_argument("--loo-maps", default="pool_maps.pt",
                    help="--front loo:<frac>: per-question attention maps from viz_pool.py")
    ap.add_argument("--front", default="",
                    help="front pool rule instead of the CLS token top --pool: "
                         "'tilecls:r' keeps whole high-res tiles whose summed "
                         "CLS score is at least r x the best tile, plus the "
                         "thumbnail (size varies per image)")
    ap.add_argument("--previt", action="store_true",
                    help="with --front blankcls:f, drop the blank tokens BEFORE "
                         "the ViT (previt.py): the pool rows and their CLS "
                         "scores come from a tower pass over the kept patches "
                         "only; dense still uses the full tower")
    ap.add_argument("--blank-rule", default="grad:0.01",
                    help="blank detection for blankcls: 'grad:<e>' (mean pixel variation "
                         "below e; current .01), 'bg:<t>' (DocPrune-style background "
                         "colour share at least t) or 'gradtop:<e>' (ablation: same count "
                         "as grad:<e>, highest-variation tokens, no neighbour rule)")
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--first", default=FIRST)
    ap.add_argument("--later", default=LATER)
    ap.add_argument("--compact-pos", action="store_true",
                    help="position ablation (TASK_position_ablation.md): feed only the pool rows, "
                         "contiguous, so the kept image tokens take positions prefix+0,1,2,... and "
                         "the question follows the compacted image, in the first turn, the pool "
                         "cache and the later turns alike; k stays a share of the ORIGINAL image")
    ap.add_argument("--reuse-only", action="store_true",
                    help="only the no-completion reuse (implies --reuse): no dense cache, pool "
                         "cache, dense answers or later-turn masking, only the first --first rule; "
                         "pair with another run on the same images and questions")
    ap.add_argument("--reuse", action="store_true",
                    help="also answer every later question from the FIRST question's reduced "
                         "cache without completion (stage 'reuse'): layers below L hold the "
                         "pool, layers from L on only the tokens the first turn kept (first "
                         "--first rule). Checked: the first question answered from that cache "
                         "must equal the first turn's own answer")
    ap.add_argument("--kv-quant", default="",
                    help="comma list of int8_kv.py variants (int8_kc, int8_blk, int8_tok, int4_kc, "
                         "int4_blk): also answer every --later rule from a fake-quantized copy of the "
                         "completed pool cache (image rows only), rule recorded as '<rule>+<variant>'")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--attn", default="eager",
                    help="must give the attention layers a 4-D mask: the row "
                         "gate and the gated last-row hook skip silently "
                         "without one (sdpa passes none when nothing is "
                         "padded)")
    ap.add_argument("--dump-sel", default="",
                    help="save every later-turn selection (pool-row indices, "
                         "pool size, prefix and suffix lengths) to this .pt file")
    ap.add_argument("--match-csv", default="",
                    help="use exactly the images, questions and question order "
                         "of this harness result file (its no_prune rows)")
    ap.add_argument("--recv-block", type=int, default=None,
                    help="Qwen: vision block whose received attention is the "
                         "pool signal (7 in this study)")
    ap.add_argument("--out", default="vk.csv")
    args = ap.parse_args()
    if getattr(args, "reuse_only", False):
        args.reuse = True
    if args.recv_block is not None:
        import prune_accuracy as _pa
        _pa.RECV_BLOCK = args.recv_block
    first_specs = [s for s in args.first.split(",") if s.strip()]
    later_specs = [s for s in args.later.split(",") if s.strip()]
    kvq_specs = [s for s in args.kv_quant.split(",") if s.strip()]
    for vq in kvq_specs:
        if vq not in KVQ:
            raise SystemExit(f"--kv-quant: unknown variant {vq}")
    if any(sp.startswith("upper:") for sp in later_specs) and (kvq_specs or args.compact_pos):
        raise SystemExit("--later upper:<k> is not combined with --kv-quant / --compact-pos")
    if kvq_specs and (args.compact_pos or args.front.startswith("loo:")):
        raise SystemExit("--kv-quant is not combined with --compact-pos / loo")

    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=lnx.load_dtype(args.model), device_map="cuda",
        attn_implementation=args.attn).eval()
    install_qwen(model, processor)
    img_tok = image_token_id(model.config, processor)
    lk = logits_kwarg(model)
    if lk:
        fe.LAST_ONLY[lk] = 1
    _p, llm = find_first(model, LLM_PATHS)
    lpath, layers = find_layers(llm)
    layers = list(layers)
    n_layers = len(layers)
    attns = [find_attn(l) for l in layers]
    grab = LastRowGrab(attns)
    scorers = {li: FastVScorer(model, li, verbose=False)
               for li in range(n_layers)}
    rgate = fi.RowGate(attns)
    glhook = fi.GatedLastRow(attns, {li: FastVScorer(model, li, verbose=False)
                                     for li in range(n_layers)})
    cls = make_pool_scorer(model, verbose=True, layer_index=-2)
    if args.match_csv:
        ref = pd.read_csv(args.match_csv)
        ref = ref[ref.variant == "no_prune"].drop_duplicates(["doc", "question"])
        order = list(dict.fromkeys(ref.doc.astype(str)))
        want = {d: list(g.question) for d, g in ref.groupby(ref.doc.astype(str),
                                                            sort=False)}
        lim, args.limit_images = args.limit_images, 10 ** 9
        mq, args.max_questions = args.max_questions, 10 ** 9
        allg = {str(g[0]["docId"]): g for g in load_groups(args)}
        args.limit_images, args.max_questions = lim, mq
        groups = []
        for d in order:
            if d not in allg:
                continue
            byq = {r_["question"]: r_ for r_ in allg[d]}
            g = [byq[q] for q in want[d] if q in byq]
            if g:
                groups.append(g)
        print(f"  matched {len(groups)} of {len(order)} images from "
              f"{args.match_csv}", flush=True)
    else:
        groups = load_groups(args)
    rows = []
    dumps = []
    previt_checked = False
    n_allblank = 0

    for gi, group in enumerate(groups):
        img = to_pil(group[0]["image"])
        if img is None:
            continue
        qrs = [(r_["question"], [str(a) for a in r_["answers"]])
               for r_ in group if r_["answers"]][:args.per_image]
        if not qrs:
            continue
        p0 = prompt_pieces(model, processor, img, qrs[0][0], args.tiles,
                           img_tok)
        if p0 is None:
            continue
        vis, cd = cls.embeds_and_scores(model, p0["enc"]["pixel_values"],
                                        image_extra(p0["enc"]))
        if not cd or cd.get("mean") is None:
            continue
        n_vis = vis.shape[0]
        dev = vis.device
        prefix = p0["prefix"]
        n_pre = prefix.shape[0]
        cls_n = norm(cd["mean"].to(dev))
        vis_pool = vis            # rows the pool caches and the first turn read
        if args.front.startswith("tilecls:") and n_vis % krule.TOK == 0 \
                and n_vis // krule.TOK > 1:
            r_f = float(args.front.split(":")[1])
            n_t = n_vis // krule.TOK
            ts = cls_n.reshape(n_t, krule.TOK).sum(1)
            keep_t = torch.zeros(n_t, dtype=torch.bool, device=dev)
            keep_t[:-1] = ts[:-1] >= r_f * ts[:-1].max()
            keep_t[-1] = True                                  # thumbnail
            pool = torch.nonzero(keep_t.repeat_interleave(krule.TOK)).squeeze(1)
        elif args.front.startswith(("blankcls:", "blankcap:")):
            # blankcls:f  -> CLS top f of the tokens that survive the blank rule
            # blankcap:f  -> keep every survivor, unless more than f of the IMAGE's
            #                tokens survive: then the CLS top f of the image
            # drop the blank tokens, then keep the top f of the CONTENT tokens by
            # CLS: an adaptive pool whose size follows each image's content
            from blank_diag import blank_keep, token_grad
            f = float(args.front.split(":")[1])
            pv0 = p0["enc"]["pixel_values"]
            grid = p0["enc"].get("image_grid_thw") if hasattr(p0["enc"], "get") else None
            if grid is not None and args.blank_rule.startswith("grads:"):
                # Qwen2.5-VL: the same pixel rule, applied after the vision encoder
                import previt as pvt
                keep = pvt.qwen_blank_keep(img, grid[0], float(args.blank_rule.split(":")[1]), dev)
                if keep.numel() != n_vis:
                    raise SystemExit(f"Qwen blank mask has {keep.numel()} tokens, image has {n_vis}")
                if int(keep.sum()) == 0:
                    keep = torch.ones_like(keep)
                    n_allblank += 1
                cidx = torch.nonzero(keep).squeeze(1)
                if args.previt:
                    # Qwen2.5-VL, pruned BEFORE the ViT: the removed patches never
                    # enter the tower; pool = every kept token (no CLS stand-in
                    # from a pruned pass, so only blankcls:1.0)
                    if f < 1.0:
                        raise SystemExit("Qwen --previt supports only --front blankcls:1.0")
                    vt = pvt.qwen_visual(model)
                    if not previt_checked:
                        print(f"  pixel rule {args.blank_rule} (Qwen, before ViT): tokens removed in this image "
                              f"{1 - keep.float().mean().item():.1%}", flush=True)
                        same = pvt.qwen_vit_pruned(vt, pv0, grid, torch.ones_like(keep))
                        ok = torch.equal(same.to(vis.dtype), vis)
                        print(f"  previt self-check (Qwen, keep all = original ViT, bitwise): "
                              f"{'pass' if ok else 'FAIL'}", flush=True)
                        if not ok:
                            raise SystemExit("previt self-check failed: do not use these results")
                        previt_checked = True
                    with torch.inference_mode():
                        vis_pool = torch.zeros_like(vis)
                        vis_pool[cidx] = pvt.qwen_vit_pruned(vt, pv0, grid, keep).to(vis.dtype)
                    pool = cidx
                else:
                    if not previt_checked:
                        print(f"  pixel rule {args.blank_rule} (Qwen, after ViT): tokens removed in this image "
                              f"{1 - keep.float().mean().item():.1%}", flush=True)
                        previt_checked = True
                    kk = max(1, int(round(f * cidx.numel())))
                    pool = cidx if kk >= cidx.numel() else \
                        cidx[torch.topk(cls_n[cidx], kk).indices].sort().values
            elif lnx.is_llava_next(model):
                # LLaVA-NeXT (lnx.py): the same pixel rule on 14x14-pixel tokens, base image and
                # newline tokens always kept; with --previt the removed patches (and those unpad
                # cuts) never enter CLIP. Pool = every kept token, so only blankcls:1.0
                if f < 1.0:
                    raise SystemExit("LLaVA-NeXT supports only --front blankcls:1.0")
                lay = lnx.layout(model, p0["enc"])
                kp = lnx.keep_patches(model, processor, p0["enc"], img.size, args.blank_rule, dev)
                keep = lnx.llm_keep(lay, kp)
                if keep.numel() != n_vis:
                    raise SystemExit(f"LLaVA-NeXT keep mask has {keep.numel()} tokens, image has {n_vis}")
                cidx = torch.nonzero(keep).squeeze(1)
                if args.previt:
                    if not previt_checked:
                        print(f"  pixel rule {args.blank_rule} (LLaVA-NeXT, before ViT): tokens removed in this image "
                              f"{1 - keep.float().mean().item():.1%}", flush=True)
                        ok, d_ = lnx.selfcheck(model, p0["enc"], vis)
                        print(f"  previt self-check (LLaVA-NeXT, keep all = original CLIP, bitwise): "
                              f"{'pass' if ok else 'FAIL'} (max diff {d_:.3g})", flush=True)
                        if not ok:
                            raise SystemExit("previt self-check failed: do not use these results")
                        previt_checked = True
                    ep = lnx.encoded_patches(lay, kp, kp.numel() // lnx.TOKS)
                    vp = lnx.vis_pruned(model, p0["enc"], ep)
                    vis_pool = torch.zeros_like(vis)
                    vis_pool[cidx] = vp[cidx].to(vis.dtype)
                elif not previt_checked:
                    print(f"  pixel rule {args.blank_rule} (LLaVA-NeXT, after ViT): tokens removed in this image "
                          f"{1 - keep.float().mean().item():.1%}", flush=True)
                    previt_checked = True
                pool = cidx
            elif n_vis == pv0.shape[0] * 256:
                import previt as pvt
                pvt.ORIG_SIZE = img.size
                keep = pvt.blank_mask(pv0, processor, dev, args.blank_rule)
                if int(keep.sum()) == 0:
                    # a rule removed every token (e.g. a tiny word crop upscaled into
                    # one tile with no thumbnail): keep the whole image instead
                    keep = torch.ones_like(keep)
                    n_allblank += 1
                if args.previt:
                    if not previt_checked and args.blank_rule == "grad:0.01":
                        keep_cpu = blank_keep(token_grad(pv0, processor).to(dev), 0.01)
                        print(f"  previt pixel mask GPU/CPU mismatch "
                              f"{(keep != keep_cpu).float().mean().item():.4%}", flush=True)
                    if not previt_checked:
                        print(f"  pixel rule {args.blank_rule}: tokens removed in this image "
                              f"{1 - keep.float().mean().item():.1%}", flush=True)
                        check = pvt.selfcheck_sdpa if pvt.FORCE_SDPA else pvt.selfcheck
                        if not check(model, cls, pv0, vis, cd["mean"], -2):
                            raise SystemExit("previt self-check failed: do not use these results")
                        previt_checked = True
                    vis_pool, sc_p = pvt.previt_embeds_and_scores(model, pv0, keep, -2)
                    vis_pool = vis_pool.to(vis.dtype)
                    cidx = torch.nonzero(keep).squeeze(1)
                    kk = max(1, int(round(f * cidx.numel())))
                    if args.front.startswith("blankcap:"):
                        kk = min(cidx.numel(), max(1, int(round(f * keep.numel()))))
                    pool = cidx[torch.topk(sc_p[cidx], kk).indices].sort().values
                else:
                    cidx = torch.nonzero(keep).squeeze(1)
                    kk = max(1, int(round(f * cidx.numel())))
                    if args.front.startswith("blankcap:"):
                        kk = min(cidx.numel(), max(1, int(round(f * keep.numel()))))
                    pool = cidx[torch.topk(cls_n[cidx], kk).indices].sort().values
            else:
                pool = topk_set(cls_n, int(round(n_vis * 0.7))).sort().values
        elif args.front.startswith("blankreg:"):
            # content tokens (non-blank) + the top r of the blank tokens by CLS
            # (register-like background tokens); if over 70%, the CLS 70% pool
            from blank_diag import blank_keep, token_grad
            parts = args.front.split(":")
            r = float(parts[1])
            cap = float(parts[2]) if len(parts) > 2 else 0.7   # blankreg:r:cap
            pv0 = p0["enc"]["pixel_values"]
            n70 = int(round(n_vis * cap))
            if n_vis == pv0.shape[0] * 256:
                keep = blank_keep(token_grad(pv0, processor).to(dev), 0.01)
                bidx = torch.nonzero(~keep).squeeze(1)
                kk = int(round(r * bidx.numel()))
                reg = bidx[torch.topk(cls_n[bidx], kk).indices] if kk > 0 else bidx[:0]
                pool = torch.cat([torch.nonzero(keep).squeeze(1), reg]).sort().values
                if pool.numel() > n70:
                    pool = topk_set(cls_n, n70).sort().values
            else:
                pool = topk_set(cls_n, n70).sort().values
        elif args.front.startswith("clscum:"):
            # adaptive pool size: the fewest top-CLS tokens whose raw CLS mass
            # reaches tau, clamped to [lo, hi] of the image; same ranking as
            # the fixed pool, only the size changes per image
            parts = args.front.split(":")
            tau = float(parts[1])
            lo = float(parts[2]) if len(parts) > 2 else 0.3
            hi = float(parts[3]) if len(parts) > 3 else 0.9
            m = cd["mean"].to(dev).float().clamp(min=0)
            m = m / m.sum().clamp(min=1e-12)
            cum = torch.cumsum(torch.sort(m, descending=True).values, 0)
            n_keep = int(torch.searchsorted(cum, torch.tensor(tau, device=dev)).item()) + 1
            n_keep = max(int(round(lo * n_vis)), min(n_keep, int(round(hi * n_vis))))
            pool = topk_set(cls_n, n_keep).sort().values
        else:
            pool = topk_set(cls_n, int(round(n_vis * args.pool))).sort().values

        if args.compact_pos:
            if args.reuse or args.reuse_only or args.front.startswith("loo:"):
                raise SystemExit("--compact-pos is not combined with --reuse / --reuse-only / loo")
            vis_cp = vis_pool[pool]                 # only the kept rows, in their original order
            n_cp = int(pool.numel())
            pool_cp = torch.arange(n_cp, device=dev)

        def cache_for(idx, v=None):
            pc, ol, kp, *_ = build_pool_cache(model, llm, lpath, layers,
                                              n_layers, 0, prefix,
                                              vis_pool if v is None else v,
                                              idx, lk)
            return pc, ol, int(kp.numel())
        if args.reuse_only:
            dc = pc = None
            dol = pol = None
            dclen = pclen = 0
        else:
            dc, dol, dclen = cache_for(torch.arange(n_vis, device=dev), vis)
            pc, pol, pclen = cache_for(pool_cp, vis_cp) if args.compact_pos else cache_for(pool)
            if args.compact_pos and not CHECKS.get("compact"):
                vs0 = p0["vis_start"]
                print(f"  re-indexed position check: pool {n_cp} of {n_vis} image tokens, image positions "
                      f"{vs0}..{vs0 + n_cp - 1} (no gaps), question start in the pool cache {pol} "
                      f"(= prefix {vs0} + {n_cp}: {'ok' if pol == vs0 + n_cp else 'WRONG'}); "
                      f"with original positions: image {vs0 + int(pool[0])}..{vs0 + int(pool[-1])} ("
                      f"{n_vis - n_cp} gaps), question start {vs0 + n_vis}; pool rows = original pool rows: "
                      f"{bool(torch.equal(vis_cp, vis_pool.index_select(0, pool)))}", flush=True)
                if pol != vs0 + n_cp:
                    raise SystemExit("re-indexed position check failed")
                CHECKS["compact"] = True
        loo = None
        if args.front.startswith("loo:"):
            # ceiling of a question-agnostic scorer: for each question, the pool
            # is the top tokens by the mean attention of the OTHER questions of
            # the same image (cheating; not deployable)
            if LOO_MAPS.get("maps") is None:
                LOO_MAPS["maps"] = torch.load(args.loo_maps)
            mm = LOO_MAPS["maps"].get(str(group[0]["docId"]))
            if mm is not None and mm["n"] == n_vis and mm["qatt"].shape[0] > 1:
                loo = (float(args.front.split(":")[1]), mm["qatt"].float())
        reuse = None                     # (image cache, gating plan, n below L, n from L)
        qcaches = None                   # --kv-quant: quantized copies of the pool cache
        for qi, (q, gold) in enumerate(qrs):
            p = prompt_pieces(model, processor, img, q, args.tiles, img_tok)
            if p is None:
                continue
            pool_q, pc_q, pol_q, pclen_q = pool, pc, pol, pclen
            if loo is not None and qi < loo[1].shape[0]:
                other = torch.cat([loo[1][:qi], loo[1][qi + 1:]]).mean(0).to(dev)
                pool_q = torch.topk(other, int(round(loo[0] * n_vis))).indices.sort().values
                pc_q, pol_q, pclen_q = cache_for(pool_q)
            sfx = p["suffix"]
            fe.KRULE = None
            a_d, _, _ = ("", None, None) if args.reuse_only else fe.answer_turn(model, tok, grab, scorers, dc, dclen,
                                       dol, n_pre, sfx, n_vis,
                                       args.max_new_tokens)
            base = {"doc": group[0]["docId"], "qidx": qi, "question": q,
                    "n_vis": n_vis, "pool_frac": pool_q.numel() / n_vis,
                    "front": (args.front or f"cls:{args.pool:g}") +
                             ("+previt" if args.previt and vis_pool is not vis else "") +
                             (f"+{args.blank_rule}" if args.blank_rule != "grad:0.01" else "") +
                             ("+compactpos" if args.compact_pos else ""),
                    "dense": float("nan") if args.reuse_only else anls(a_d, gold),
                    "dense_pred": a_d[:200], "gold": gold[0]}
            emb = torch.cat([p["prefix"], vis_cp if args.compact_pos else vis_pool, sfx], 0)[None]
            vs = p["vis_start"]
            if args.previt and vis_pool is not vis and not CHECKS.get("outside") and not args.compact_pos:
                # the first turn must not read rows outside the pool: zero them
                # in the full-tower embeddings and the answer must not change
                vz = vis.clone()
                outside = torch.ones(n_vis, dtype=torch.bool, device=dev)
                outside[pool_q] = False
                vz[outside] = 0
                fi.EARLY_KRULE = make_rule(first_specs[0], n_vis)
                outs = [fi.early_generate(model, tok, rgate, glhook, n_layers,
                                          args.L, torch.cat([p["prefix"], v_, sfx], 0)[None],
                                          vs, n_vis, n_vis, args.max_new_tokens, "avg",
                                          pool_idx=pool_q) for v_ in (vis, vz)]
                fi.EARLY_KRULE = None
                same = outs[0] == outs[1]
                print(f"  previt check that rows outside the pool are unused: {'pass' if same else 'FAIL'}"
                      f" ({outs[0]!r} / {outs[1]!r})", flush=True)
                if not same:
                    raise SystemExit("the first turn read rows outside the pool: previt results are invalid")
                CHECKS["outside"] = True
            for spec in first_specs:
                fi.EARLY_KRULE = make_rule(spec, n_vis)
                nv_ = n_cp if args.compact_pos else n_vis
                a = fi.early_generate(model, tok, rgate, glhook, n_layers,
                                      args.L, emb, vs, nv_, nv_,
                                      args.max_new_tokens, "avg",
                                      pool_idx=pool_cp if args.compact_pos else pool_q)
                rows.append({**base, "stage": "first", "rule": spec,
                             "anls": anls(a, gold), "pred": a[:200],
                             "k_frac": fi.EARLY_STATE["last_k"] / n_vis})
                if args.reuse and qi == 0 and spec == first_specs[0]:
                    # (3) the first turn's own selection, kept for every later question
                    keep0 = fi.EARLY_STATE["keep"].clone()
                    cand0 = fi.EARLY_STATE["cand"].clone()
                    vend = vs + n_vis

                    def hide_except(total, visible):
                        # total can be shorter than the image while the cache is built in chunks
                        h = torch.zeros(total, dtype=torch.bool, device=dev)
                        e = min(vend, total)
                        if e > vs:
                            h[vs:e] = True
                            idx = vs + visible
                            h[idx[idx < total]] = False
                        return h

                    def plan0(total, _c=cand0, _k=keep0):
                        return [("all", hide_except(total, _c)) if li < args.L
                                else ("all", hide_except(total, _k)) for li in range(n_layers)]
                    torch.cuda.empty_cache()
                    # prefill prefix + image in chunks under the same gating, so the
                    # eager attention matrix is chunk x length instead of length x length
                    kw = {lk: 1} if lk else {}
                    img_cache, CH = None, 512
                    for c0 in range(0, vend, CH):
                        c1 = min(vend, c0 + CH)
                        rgate.install(plan0(c1))
                        try:
                            # forward only: main() is not under inference mode, so without this
                            # autograd would keep every layer's activations
                            with torch.inference_mode():
                                out_c = model(inputs_embeds=emb[:, c0:c1],
                                              attention_mask=torch.ones(1, c1, dtype=torch.long, device=dev),
                                              position_ids=torch.arange(c0, c1, device=dev)[None],
                                              past_key_values=img_cache, use_cache=True,
                                              **kw)
                            img_cache = out_c.past_key_values
                            del out_c
                        finally:
                            rgate.remove()
                    reuse = (img_cache, plan0, int(cand0.numel()), int(keep0.numel()), a)
            fi.EARLY_KRULE = None
            if reuse is not None:
                img_cache, plan0, n_lo, n_hi, a_first = reuse
                # the question is appended to the image cache in place and cut off again,
                # so no copy of the cache is made per question
                a_r = reuse_generate(model, tok, rgate, img_cache, sfx, plan0,
                                     vs + n_vis, dev, args.max_new_tokens)
                img_cache.crop(vs + n_vis)
                if qi == 0:
                    REUSE_CHECK["n"] += 1
                    REUSE_CHECK["same"] += int(a_r == a_first)
                else:
                    rows.append({**base, "stage": "reuse", "rule": first_specs[0],
                                 "anls": anls(a_r, gold), "pred": a_r[:200],
                                 "k_frac": n_hi / n_vis, "kv_below_L": n_lo, "kv_from_L": n_hi})
            fe.KRULE_POOL = pool_cp if args.compact_pos else pool_q
            if kvq_specs and qcaches is None and pc_q is not None:
                # fake-quantized copies of the completed pool cache, image rows only (built once per image)
                qcaches = {}
                for vq in kvq_specs:
                    bits, block, kch = KVQ[vq]
                    c_ = copy.deepcopy(pc_q)
                    quantize_rows(c_, n_pre, pclen_q, bits, block, kch)
                    qcaches[vq] = c_
            for spec_ in ([] if args.reuse_only else later_specs + [f"{s_}+{v_}" for v_ in kvq_specs
                                                                      for s_ in later_specs]):
                spec, vq = (spec_.split("+") + [None])[:2]
                if spec.startswith("upper:"):
                    # per-turn upper recompute (no completion): the question is answered on the
                    # first-turn path -- pool below L (the image rows there do not depend on the
                    # question), its own top k from L on, layers L.. recomputed for those and the
                    # question only. Without dialogue history this is the first-turn computation.
                    fe.KRULE = None
                    fi.EARLY_KRULE = make_rule("fixed:" + spec.split(":")[1], n_vis)
                    a = fi.early_generate(model, tok, rgate, glhook, n_layers, args.L, emb, vs, n_vis,
                                          n_vis, args.max_new_tokens, "avg", pool_idx=pool_q)
                    fi.EARLY_KRULE = None
                    fe.KSTATE.update(last_k=int(fi.EARLY_STATE["last_k"]), pages16=None, pages64=None)
                else:
                    fe.KRULE = make_rule(spec, n_vis)
                    a, _, _ = fe.answer_turn(model, tok, grab, scorers, qcaches[vq] if vq else pc_q, pclen_q,
                                             pol_q, n_pre, sfx, pool_q.numel(),
                                             args.max_new_tokens)
                if args.dump_sel:
                    dumps.append({"doc": base["doc"], "question": q, "rule": spec,
                                  "n_pool": fe.KSTATE["n_pool"], "n_pre": n_pre,
                                  "n_suf": int(sfx.shape[0]),
                                  "sel": fe.KSTATE["sel"].to(torch.int32)})
                rows.append({**base, "stage": "later", "rule": spec_,
                             "anls": anls(a, gold), "pred": a[:200],
                             "k_frac": fe.KSTATE["last_k"] / n_vis,
                             "pages16": fe.KSTATE.get("pages16"),
                             "pages64": fe.KSTATE.get("pages64")})
            fe.KRULE, fe.KRULE_POOL = None, None
            if pc_q is not pc:
                del pc_q
        del dc, pc
        qcaches = None
        torch.cuda.empty_cache()
        reuse = None
        torch.cuda.empty_cache()
        print(f"  [{gi + 1}/{len(groups)}] vis={n_vis}  "
              f"{eta(gi + 1, len(groups))}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    if args.reuse:
        print(f"  reuse check: first question from the reduced cache = first-turn answer in "
              f"{REUSE_CHECK['same']} / {REUSE_CHECK['n']} images", flush=True)
    if n_allblank:
        print(f"  {n_allblank} images where the pixel rule removed every token: the whole image was kept", flush=True)
    if args.dump_sel:
        torch.save(dumps, args.dump_sel)
        print(f"  saved {len(dumps)} selections to {args.dump_sel}")
    report(df)


def boot(d, reps=3000):
    d = d.dropna()
    g = d.groupby(level=0)
    docs = list(g.groups)
    s, c = g.sum().reindex(docs).values, g.size().reindex(docs).values
    rng = np.random.default_rng(0)
    bs = [s[ix].sum() / c[ix].sum() for ix in
          (rng.integers(0, len(docs), len(docs)) for _ in range(reps))]
    return np.percentile(bs, [2.5, 97.5])


def ci(d):
    lo, hi = boot(d)
    return f"{d.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"


def report(df):
    print("\n" + "=" * 92)
    print(f"vark  images={df.doc.nunique()}  questions="
          f"{df.drop_duplicates(['doc', 'qidx']).shape[0]}")
    print("=" * 92)
    for stage, target in (("first", 0.25), ("later", 0.40)):
        d = df[df.stage == stage]
        if d.empty:
            continue
        acc = d.pivot_table(index=["doc", "qidx"], columns="rule",
                            values="anls")
        kf = d.pivot_table(index=["doc", "qidx"], columns="rule",
                           values="k_frac")
        dense = d.drop_duplicates(["doc", "qidx"]).set_index(
            ["doc", "qidx"]).dense
        print(f"\n  {stage} turn (current fixed budget {target:.0%})")
        print(f"   {'rule':14s} {'kept (mean / p10 / p90)':>26s}   "
              f"{'vs dense':>24s}")
        means = {}
        for r in acc.columns:
            means[r] = kf[r].mean()
            print(f"   {r:14s} {kf[r].mean():6.1%} / {kf[r].quantile(.1):5.1%} /"
                  f" {kf[r].quantile(.9):5.1%}   {ci((acc[r] - dense) * 100):>24s}")
        fixed = sorted([r for r in acc.columns if r.startswith("fixed")],
                       key=lambda r: means[r])
        print(f"\n   threshold rule vs fixed k at the same mean budget "
              f"(per question, interpolated)")
        for r in acc.columns:
            if r.startswith("fixed") or not fixed:     # e.g. --later upper:0.25 alone
                continue
            m = means[r]
            lo_ = [f for f in fixed if means[f] <= m]
            hi_ = [f for f in fixed if means[f] >= m]
            if not lo_ or not hi_:
                print(f"   {r:14s} mean {m:5.1%}: outside the fixed budgets "
                      f"({means[fixed[0]]:.0%}..{means[fixed[-1]]:.0%})")
                continue
            a, b = lo_[-1], hi_[0]
            w = 0.0 if a == b else (m - means[a]) / (means[b] - means[a])
            ref = (1 - w) * acc[a] + w * acc[b]
            print(f"   {r:14s} mean {m:5.1%}  vs {a}/{b}  "
                  f"{ci((acc[r] - ref) * 100)}")
        # per-question budget: the threshold rule closest to the target
        thr = [r for r in acc.columns if not r.startswith("fixed")]
        if not thr or not fixed:
            continue
        r = min(thr, key=lambda x: abs(means[x] - target))
        f = min(fixed, key=lambda x: abs(means[x] - target))
        q = pd.qcut(kf[r].rank(method="first"), 3,
                    labels=["low", "mid", "high"])
        print(f"\n   by tercile of {r}'s own budget (mean {means[r]:.1%}), "
              f"against {f} on the same questions")
        for t in ("low", "mid", "high"):
            m_ = q == t
            print(f"   {t:4s} kept {kf[r][m_].mean():5.1%}   {r} vs dense "
                  f"{ci((acc[r][m_] - dense[m_]) * 100)}   {f} vs dense "
                  f"{ci((acc[f][m_] - dense[m_]) * 100)}")


if __name__ == "__main__":
    main()