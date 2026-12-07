#!/usr/bin/env python3
"""
fig_ttft_breakdown (section 2.1, 2026-10-28 request; existing results only, CPU).

Source: the Dense first turn of the main table's latency runs, lat9_<d><m>_p70(_g01).csv (40 images per
set, first question of each image, GPU alone), and ttft_prompt_tokens.csv (ttft_prompt_tokens.py: the same
prompt rebuilt with the processor; image placeholders = n_vis on all 720 images).
  encoder   InternVL: ms - t_prefill - t_decode (the harness's tower pass, which also reads the [CLS]
            attention used by the pool; the same Dense time as the main table); Qwen2.5-VL: t_vit (plain ViT)
  prefill   t_prefill: one forward over the whole prompt; its last logits give the first answer token
  decoding  t_decode: one step per further token, to EOS
  TTFT      encoder + prefill (= ms - t_decode)
Left (DocVQA and GQA only; all six sets in the table): stacked bars of the per-component medians over the 40 images (so a bar's height is the sum of the
three medians, not the median total), with the mean visual-token count and the mean visual share of the
prompt above each bar. Right: per image, visual tokens vs TTFT, without the first image of each run
(a warm-up: InternVL encoder 206-300 ms vs 33-58 ms; it stays in the medians, as in the main table).
Writes paper_assets/fig_ttft_breakdown.pdf/.png, paper_assets/tab_ttft_breakdown.tex,
ttft_breakdown.csv and ttft_breakdown_result.txt.

    CUDA_VISIBLE_DEVICES="" python make_ttft_breakdown.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from latfile import lat_path  # noqa: E402
from make_paper_assets import save_fig, write_tab  # noqa: E402

DATA = [("doc", "DocVQA"), ("info", "InfoVQA"), ("chart", "ChartQA"), ("text", "TextVQA"),
        ("gqa", "GQA"), ("pope", "POPE")]
MODELS = [("3", "InternVL3", "C0"), ("35", "InternVL3.5", "C1"), ("q", "Qwen2.5-VL", "C2")]
BAR_SETS = ("DocVQA", "GQA")                    # left panel only
PARTS = [("enc", "Vision encoder", 1.0), ("prefill", "LLM prefill", 0.6), ("decode", "Decoding", 0.25)]


def load():
    P = pd.read_csv("ttft_prompt_tokens.csv", dtype={"doc": str})
    out = []
    for m, mn, _ in MODELS:
        for d, dn in DATA:
            f = lat_path(f"lat9_{d}{m}_p70.csv")
            x = pd.read_csv(f)
            x = x[(x.variant == "dense") & (x.stage == "first")].assign(doc=lambda y: y.doc.astype(str))
            x = x.reset_index(drop=True)
            enc = x.t_vit if m == "q" else x.ms - x.t_prefill - x.t_decode
            y = pd.DataFrame({"model": mn, "set": dn, "doc": x.doc, "n_vis": x.n_vis, "ms": x.ms,
                              "enc": enc, "prefill": x.t_prefill, "decode": x.t_decode, "tokens": x.tokens,
                              "first_in_run": x.index == 0, "source": f})
            y = y.merge(P[(P.model == m) & (P.set == d)][["doc", "prompt_tokens"]], on="doc", how="left")
            assert y.prompt_tokens.notna().all() and len(y) == 40, (m, d)
            if m == "q":                       # ms is the sum of the three parts
                assert np.allclose(y.ms, y.enc + y.prefill + y.decode, atol=1e-3)
            out.append(y)
    T = pd.concat(out, ignore_index=True)
    T["ttft"] = T.enc + T.prefill
    T["vis_share"] = T.n_vis / T.prompt_tokens
    return T


def summary(T):
    rows = []
    for (mn, dn), g in T.groupby(["model", "set"], sort=False):
        rows.append({"model": mn, "set": dn, "images": len(g), "n_vis_mean": g.n_vis.mean(),
                     "prompt_mean": g.prompt_tokens.mean(), "vis_share_mean": g.vis_share.mean(),
                     "ms_med": g.ms.median(), "enc_med": g.enc.median(), "prefill_med": g.prefill.median(),
                     "decode_med": g.decode.median(), "ttft_med": g.ttft.median(),
                     "answer_tokens_med": g.tokens.median(),
                     "prefill_share_med": (g.prefill / g.ms).median(),
                     "enc_share_med": (g.enc / g.ms).median(), "decode_share_med": (g.decode / g.ms).median(),
                     "prefill_share_of_means": g.prefill.mean() / g.ms.mean(),
                     "decode_gt_prefill_images": int((g.decode > g.prefill).sum()),
                     "source": g.source.iloc[0]})
    return pd.DataFrame(rows)


def figure(T, S):
    # left: motivation bars, two representative sets only (all six sets are in tab_ttft_breakdown)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    w = 0.27
    sets = [dn for _, dn in DATA if dn in BAR_SETS]
    for j, (m, mn, c) in enumerate(MODELS):
        s = S[S.model == mn].set_index("set").loc[sets]
        x = np.arange(len(sets)) + (j - 1) * w
        bot = np.zeros(len(sets))
        for k, lab, al in PARTS:
            v = s[f"{k}_med"].values
            a.bar(x, v, w * 0.92, bottom=bot, color=c, alpha=al, edgecolor=c, lw=0.4)
            bot += v
        for xi, top, nv, sh in zip(x, bot, s.n_vis_mean, s.vis_share_mean):
            a.text(xi, top + 6, f"{nv:,.0f}\n{100 * sh:.0f}%", ha="center", va="bottom", fontsize=6.5,
                   linespacing=0.95)
    a.set_xticks(np.arange(len(sets)))
    a.set_xticklabels(sets, fontsize=7.5)
    a.set_ylabel("Dense first turn (ms, median)", fontsize=7)
    a.set_ylim(0, S[S.set.isin(sets)][["enc_med", "prefill_med", "decode_med"]].sum(axis=1).max() * 1.25)
    a.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch
    h = [Patch(color=c, label=mn) for _, mn, c in MODELS] + \
        [Patch(facecolor="0.3", alpha=al, edgecolor="0.3", label=lab) for _, lab, al in PARTS]
    a.legend(handles=h, fontsize=5.5, ncol=2, frameon=False, loc="upper right")
    for _, mn, c in MODELS:
        g = T[(T.model == mn) & ~T.first_in_run]
        b.scatter(g.n_vis, g.ttft, s=4, color=c, alpha=0.55, lw=0, label=mn)
    b.set_xlabel("Visual tokens", fontsize=7)
    b.set_ylabel("Time to first answer token (ms)", fontsize=7)
    b.tick_params(labelsize=6.5)
    b.legend(fontsize=5.5, frameon=False, markerscale=2)
    fig.tight_layout()
    save_fig(fig, "fig_ttft_breakdown")


def table(S):
    rows, grp = [], []
    for i, (_, mn, _) in enumerate(MODELS):
        if i:
            grp.append(len(rows))
        for j, (_, dn) in enumerate(DATA):
            r = S[(S.model == mn) & (S.set == dn)].iloc[0]
            rows.append([mn if j == 0 else "", dn, f"{r.n_vis_mean:,.0f}", f"{100 * r.vis_share_mean:.1f}",
                         f"{r.ms_med:.1f}", f"{r.enc_med:.1f}", f"{r.prefill_med:.1f}", f"{r.decode_med:.1f}",
                         f"{r.ttft_med:.1f}", f"{100 * r.prefill_share_med:.0f}",
                         f"{100 * r.decode_share_med:.0f}"])
    write_tab("tab_ttft_breakdown.tex", [], rows,
              r"Dense first turn by stage (40 images per set, medians; shares are the median over images of "
              r"stage time / first-turn time). Visual tokens and their share of the prompt are means. TTFT = "
              r"encoder + prefill (the prefill's last logits give the first answer token); decoding = the "
              r"remaining steps to EOS. InternVL encoder time is the harness's tower pass, which also reads the "
              r"[CLS] attention used by our pool (as in the main table). Source: make\_ttft\_breakdown.py "
              r"(lat9\_*\_p70).", "tab:ttft_breakdown", groups=grp, colspec="llrrrrrrrrr",
              header=[r" & & \multicolumn{2}{c}{Visual tokens} & \multicolumn{5}{c}{Time (ms)} & "
                      r"\multicolumn{2}{c}{Share (\%)} \\",
                      r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-11}",
                      r"Model & Set & Mean & \% prompt & First turn & Encoder & Prefill & Decoding & TTFT & "
                      r"Prefill & Decoding \\"])


def main():
    T = load()
    S = summary(T)
    S.to_csv("ttft_breakdown.csv", index=False)
    figure(T, S)
    table(S)
    with open("ttft_breakdown_result.txt", "w") as f:
        def p(*a):
            print(*a)
            print(*a, file=f)
        p("Dense first turn by stage, 40 images per set (medians over images; shares = median of per-image share)")
        for _, r in S.iterrows():
            p(f"  {r.model:11s} {r.set:8s} vis {r.n_vis_mean:6.0f} ({100 * r.vis_share_mean:4.1f}% of prompt) | "
              f"first {r.ms_med:6.1f} = enc {r.enc_med:5.1f} + prefill {r.prefill_med:6.1f} + decode "
              f"{r.decode_med:5.1f} ms (answer {r.answer_tokens_med:.0f} tok) | TTFT {r.ttft_med:6.1f} | prefill "
              f"{100 * r.prefill_share_med:3.0f}% (ratio of means {100 * r.prefill_share_of_means:3.0f}%) enc "
              f"{100 * r.enc_share_med:3.0f}% decode {100 * r.decode_share_med:3.0f}% | decode > prefill "
              f"{r.decode_gt_prefill_images}/{r.images} images")
        big = S[S.decode_med > S.prefill_med]
        p("\nsets whose median decoding exceeds the median prefill: " +
          (", ".join(f"{r.model} {r.set}" for _, r in big.iterrows()) if len(big) else "none"))
        for mn, g in S.groupby("model", sort=False):
            p(f"  {mn}: prefill share {100 * g.prefill_share_med.min():.0f}-{100 * g.prefill_share_med.max():.0f}%, "
              f"visual share of prompt {100 * g.vis_share_mean.min():.1f}-{100 * g.vis_share_mean.max():.1f}%")
        w = T[T.first_in_run]
        p("\nfirst image of each run (warm-up; kept in the medians as in the main table, left out of the scatter "
          "and r): " + ", ".join(f"{r.model} {r.set} enc {r.enc:.0f} ms / TTFT {r.ttft:.0f} ms" for _, r in w.iterrows()))
        for mn, g in T[~T.first_in_run].groupby("model", sort=False):
            p(f"  {mn}: Pearson r(visual tokens, TTFT) over {len(g)} images = {np.corrcoef(g.n_vis, g.ttft)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
