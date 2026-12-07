#!/usr/bin/env python3
"""
fig_vis_share (2026-11-12 request; existing results only, CPU): for the Dense first turn of fig_ttft_breakdown,
the share of each stage's time that the visual tokens account for.

Same data as make_ttft_breakdown.py (lat9_<d><m>_p70(_g01).csv, 40 images per set, first image of each run
left out of the fits). Visual part of each stage = Dense time - estimated time of the same stage without the
image:
  encoder   all of it (no image, no encoder)
  prefill   prefill - a, a = intercept of a per-model linear fit of prefill ms on visual tokens over all six
            sets (text tokens are 25-66 per prompt, nearly constant); a = estimated text-only prefill
  decoding  per-step time = decode / (answer tokens - 1); per-model fit on visual tokens. The slope is not
            distinguishable from 0 (CI printed), so the visual part of decoding is taken as 0
Shares per set use the per-stage medians (as the bars of fig_ttft_breakdown): prefill share = (median prefill
- a) / median prefill; first turn = (encoder + prefill - a) / (sum of the three medians).
For comparison the result file also gives the plain token share (visual tokens / prompt tokens).
--total: the whole first turn only (visual part = encoder + prefill - a; rest = a + decoding), all six sets,
fig_vis_share_total.pdf/.png (+ --pptx: slide 1 ms split with the share on top, slide 2 share only).
Writes paper_assets/fig_vis_share.pdf/.png, vis_share.csv, vis_share_result.txt, and with --pptx <file>
an editable PowerPoint (native charts; needs python-pptx on --pptx-lib or the path).

    CUDA_VISIBLE_DEVICES="" python make_vis_share.py [--pptx X.pptx --pptx-lib DIR]
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_ttft_breakdown as M  # noqa: E402
from make_paper_assets import save_fig  # noqa: E402

STAGES = [("enc", "Vision encoder"), ("prefill", "LLM prefill"), ("decode", "Decoding"), ("total", "First turn")]
COL = {"InternVL3": "#1f77b4", "InternVL3.5": "#ff7f0e", "Qwen2.5-VL": "#2ca02c"}
B = 2000


def fits(T):
    rng = np.random.default_rng(0)
    out = {}
    for mn, g in T[~T.first_in_run].groupby("model", sort=False):
        b, a = np.polyfit(g.n_vis, g.prefill, 1)
        h = g[g.tokens > 1]
        step = h.decode / (h.tokens - 1)
        d, c = np.polyfit(h.n_vis, step, 1)
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(g), len(g))
            j = rng.integers(0, len(h), len(h))
            bs.append((np.polyfit(g.n_vis.values[i], g.prefill.values[i], 1)[1],
                       np.polyfit(h.n_vis.values[j], step.values[j], 1)[0]))
        bs = np.array(bs)
        out[mn] = dict(a=a, b=b, r=np.corrcoef(g.n_vis, g.prefill)[0, 1], a_lo=np.percentile(bs[:, 0], 2.5),
                       a_hi=np.percentile(bs[:, 0], 97.5), c=c, d=d, d_lo=np.percentile(bs[:, 1], 2.5),
                       d_hi=np.percentile(bs[:, 1], 97.5), n=len(g), n_dec=len(h))
    return out


def shares(S, F):
    rows = []
    for _, r in S.iterrows():
        f = F[r.model]
        pv = max(0.0, r.prefill_med - f["a"])
        tot = r.enc_med + r.prefill_med + r.decode_med
        rows.append({"model": r.model, "set": r.set, "enc_ms": r.enc_med, "prefill_ms": r.prefill_med,
                     "decode_ms": r.decode_med, "prefill_vis_ms": pv, "text_only_prefill_ms": f["a"],
                     "enc": 100.0, "prefill": 100 * pv / r.prefill_med, "decode": 0.0,
                     "total": 100 * (r.enc_med + pv) / tot, "ttft": 100 * (r.enc_med + pv) / (r.enc_med + r.prefill_med),
                     "token_share": 100 * r.vis_share_mean})
    return pd.DataFrame(rows)


def figure(V, sets):
    fig, axs = plt.subplots(1, len(sets), figsize=(7.2, 2.6), sharey=True)
    w = 0.27
    for ax, dn in zip(axs, sets):
        for j, mn in enumerate(COL):
            r = V[(V.model == mn) & (V.set == dn)].iloc[0]
            x = np.arange(len(STAGES)) + (j - 1) * w
            v = [r[k] for k, _ in STAGES]
            ax.bar(x, v, w * 0.92, color=COL[mn], label=mn)
            for xi, vi in zip(x, v):
                ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(np.arange(len(STAGES)))
        ax.set_xticklabels([s for _, s in STAGES], fontsize=6.5)
        ax.set_title(dn, fontsize=8)
        ax.set_ylim(0, 112)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel("Visual tokens' share of stage time (%)", fontsize=7)
    axs[-1].legend(fontsize=5.5, frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig_vis_share")


def pptx(V, S, sets, out, lib):
    if lib:
        sys.path.append(lib)
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
    from pptx.util import Inches, Pt

    def rgb(h):
        return RGBColor.from_string(h.lstrip("#"))

    def axis_title(ax, text):
        ax.has_title = True
        ax.axis_title.text_frame.text = text
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(5.6)
    # slide 1: share (%) per stage, one chart per set, series = models
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    for i, dn in enumerate(sets):
        cd = CategoryChartData()
        cd.categories = [s for _, s in STAGES]
        for mn in COL:
            r = V[(V.model == mn) & (V.set == dn)].iloc[0]
            cd.add_series(mn, [round(r[k], 1) for k, _ in STAGES])
        ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.3 + 6.5 * i), Inches(0.3),
                                 Inches(6.4), Inches(5.0), cd).chart
        ch.font.size, ch.font.name = Pt(12), "Arial"
        ch.has_title = True
        ch.chart_title.text_frame.text = dn
        ch.has_legend = True
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
        p = ch.plots[0]
        p.gap_width, p.overlap = 60, 0
        p.has_data_labels = True
        p.data_labels.number_format, p.data_labels.number_format_is_linked = '0"%"', False
        p.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        p.data_labels.font.size = Pt(10)
        for ser, mn in zip(p.series, COL):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = rgb(COL[mn])
        va = ch.value_axis
        va.minimum_scale, va.maximum_scale, va.major_unit = 0, 110, 20
        va.has_major_gridlines = False
        axis_title(va, "Visual tokens' share of stage time (%)")
    # slide 2: the same split in ms (visual part dark, the rest light), categories = set > model
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    for i, (k, lab) in enumerate(STAGES[:3]):
        cd = CategoryChartData()
        for dn in sets:
            c = cd.add_category(dn)
            for mn in COL:
                c.add_sub_category(mn)
        rs = [V[(V.model == mn) & (V.set == dn)].iloc[0] for dn in sets for mn in COL]
        vis = [r.enc_ms if k == "enc" else r.prefill_vis_ms if k == "prefill" else 0.0 for r in rs]
        cd.add_series("Visual tokens", [round(v, 1) for v in vis])
        cd.add_series("Rest", [round(r[f"{k}_ms"] - v, 1) for r, v in zip(rs, vis)])
        ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.3 + 4.3 * i), Inches(0.3),
                                 Inches(4.2), Inches(5.0), cd).chart
        ch.font.size, ch.font.name = Pt(11), "Arial"
        ch.has_title = True
        ch.chart_title.text_frame.text = lab
        ch.has_legend = i == 0
        if i == 0:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
        p = ch.plots[0]
        p.gap_width, p.overlap = 40, 100
        for si, ser in enumerate(p.series):
            for pi, r in enumerate(rs):
                c = np.array([int(COL[r.model][q:q + 2], 16) for q in (1, 3, 5)])
                c = c if si == 0 else np.round(c * 0.3 + 255 * 0.7).astype(int)
                pt = ser.points[pi]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = RGBColor(*[int(q) for q in c])
        ch.value_axis.has_major_gridlines = False
        axis_title(ch.value_axis, "Dense first turn (ms, median)")
    prs.save(out)


def rest_parts(r):
    return r.enc_ms + r.prefill_vis_ms, r.prefill_ms - r.prefill_vis_ms + r.decode_ms


def figure_total(V):
    """whole first turn per set: visual-token part (encoder + visual prefill) dark, the rest light"""
    sets = [dn for _, dn in M.DATA]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.27
    for j, mn in enumerate(COL):
        x = np.arange(len(sets)) + (j - 1) * w
        for xi, dn in zip(x, sets):
            r = V[(V.model == mn) & (V.set == dn)].iloc[0]
            vis, rest = rest_parts(r)
            ax.bar(xi, vis, w * 0.92, color=COL[mn], edgecolor=COL[mn], lw=0.4)
            ax.bar(xi, rest, w * 0.92, bottom=vis, color=COL[mn], alpha=0.3, edgecolor=COL[mn], lw=0.4)
            ax.text(xi, vis + rest + 4, f"{r.total:.0f}%", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(np.arange(len(sets)))
    ax.set_xticklabels(sets, fontsize=7)
    ax.set_ylabel("Dense first turn (ms, median)", fontsize=7)
    ax.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch
    h = [Patch(color=c, label=mn) for mn, c in COL.items()] + \
        [Patch(facecolor="0.3", label="Visual tokens"), Patch(facecolor="0.3", alpha=0.3, label="Rest")]
    ax.legend(handles=h, fontsize=5.5, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig_vis_share_total")


def pptx_total(V, out, lib):
    if lib:
        sys.path.append(lib)
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    def rgb(h, a=1.0):
        c = [int(h[q:q + 2], 16) for q in (1, 3, 5)]
        return RGBColor(*[round(v * a + 255 * (1 - a)) for v in c])

    def axis_title(ax, text):
        ax.has_title = True
        ax.axis_title.text_frame.text = text
        ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)

    sets = [dn for _, dn in M.DATA]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(5.6)
    # slide 1: ms, stacked visual / rest, categories = set > model, share above each bar
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    cd = CategoryChartData()
    for dn in sets:
        c = cd.add_category(dn)
        for mn in COL:
            c.add_sub_category(mn)
    rs = [V[(V.model == mn) & (V.set == dn)].iloc[0] for dn in sets for mn in COL]
    parts = [rest_parts(r) for r in rs]
    cd.add_series("Visual tokens", [round(p[0], 1) for p in parts])
    cd.add_series("Rest", [round(p[1], 1) for p in parts])
    cd.add_series("label", [40.0] * len(rs))          # invisible, carries the share labels
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.3), Inches(0.3), Inches(12.7), Inches(5.0),
                             cd).chart
    ch.font.size, ch.font.name = Pt(11), "Arial"
    ch.has_legend = False
    p = ch.plots[0]
    p.gap_width, p.overlap = 30, 100
    for si in range(2):
        for pi, r in enumerate(rs):
            pt = p.series[si].points[pi]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(COL[r.model], 1.0 if si == 0 else 0.3)
    lab = p.series[2]
    lab.format.fill.background()
    for pi, r in enumerate(rs):
        dl = lab.points[pi].data_label
        dl.position = XL_LABEL_POSITION.INSIDE_BASE
        dl.text_frame.text = f"{r.total:.0f}%"
        dl.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        dl.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.minimum_scale = 0
    axis_title(ch.value_axis, "Dense first turn (ms, median)")
    lx = Inches(9.6)
    items = [(mn, rgb(c)) for mn, c in COL.items()] + [("Visual tokens", rgb("#4d4d4d")),
                                                         ("Rest", rgb("#4d4d4d", 0.3))]
    for i, (t, colr) in enumerate(items):
        cx, cy = lx + (Inches(1.6) if i >= 3 else 0), Inches(0.45) + Inches(0.27) * (i % 3)
        b = sl.shapes.add_shape(1, cx, cy + Inches(0.04), Inches(0.28), Inches(0.15))
        b.fill.solid()
        b.fill.fore_color.rgb = colr
        b.line.fill.background()
        tb = sl.shapes.add_textbox(cx + Inches(0.32), cy - Inches(0.03), Inches(1.3), Inches(0.25))
        tb.text_frame.text = t
        tb.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    # slide 2: share only (%), series = models
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    cd = CategoryChartData()
    cd.categories = sets
    for mn in COL:
        cd.add_series(mn, [round(V[(V.model == mn) & (V.set == dn)].iloc[0].total, 1) for dn in sets])
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.3), Inches(0.3), Inches(12.7), Inches(5.0),
                             cd).chart
    ch.font.size, ch.font.name = Pt(11), "Arial"
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    p = ch.plots[0]
    p.gap_width = 60
    p.has_data_labels = True
    p.data_labels.number_format, p.data_labels.number_format_is_linked = '0"%"', False
    p.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    p.data_labels.font.size = Pt(10)
    for ser, mn in zip(p.series, COL):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(COL[mn])
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 20
    va.has_major_gridlines = False
    axis_title(va, "Visual tokens' share of first-turn time (%)")
    prs.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pptx")
    ap.add_argument("--pptx-lib")
    ap.add_argument("--total", action="store_true", help="whole first turn only: fig_vis_share_total(.pptx)")
    args = ap.parse_args()
    T = M.load()
    S = M.summary(T)
    F = fits(T)
    V = shares(S, F)
    V.to_csv("vis_share.csv", index=False)
    sets = [dn for _, dn in M.DATA if dn in M.BAR_SETS]
    if args.total:
        figure_total(V)
        if args.pptx:
            pptx_total(V, args.pptx, args.pptx_lib)
    else:
        figure(V, sets)
        if args.pptx:
            pptx(V, S, sets, args.pptx, args.pptx_lib)
    with open("vis_share_result.txt", "w") as f:
        def p(*a):
            print(*a)
            print(*a, file=f)
        p("Visual tokens' share of each Dense first-turn stage (40 images per set; per-stage medians)")
        p("fits over all six sets per model, first image of each run left out; 95% CI from 2000 bootstrap resamples of images")
        for mn, q in F.items():
            p(f"  {mn:11s} prefill = {q['a']:.1f} [{q['a_lo']:.1f}, {q['a_hi']:.1f}] + {q['b']:.4f} ms/visual token "
              f"(r {q['r']:.3f}, {q['n']} images) | decode step = {q['c']:.2f} + {1000 * q['d']:+.3f} "
              f"[{1000 * q['d_lo']:+.3f}, {1000 * q['d_hi']:+.3f}] us/visual token ({q['n_dec']} images with >1 answer token)")
        p("\n  model       set       encoder  prefill(vis/all ms)       decoding  first turn  TTFT   token share")
        for _, r in V.iterrows():
            p(f"  {r.model:11s} {r.set:8s} {r.enc:6.0f}%  {r.prefill:5.1f}% ({r.prefill_vis_ms:5.1f}/{r.prefill_ms:5.1f})"
              f"  {r.decode:5.0f}%   {r.total:6.1f}%  {r.ttft:5.1f}%  {r.token_share:5.1f}%")


if __name__ == "__main__":
    main()
