#!/usr/bin/env python3
"""Panel functions for the last row of Figure 8: draw_d (MasSpec Pen box plot) and draw_e (MSI tumour-rich vs tumour-poor tissue).

fig8_row3_v19.py uses draw_d for the published panel d. draw_e, a proposed companion panel, is not part of the published figure.
d  Patient-mean PQN-normalised intensity (log scale) of the four candidates the pen detects and of glutamate, the pen positive
   control (bracketed and labelled as such). Box = median and IQR of the detected patients, whiskers = range; m/z 221.067
   (1 patient) = point and median line. Points = patients: Okabe-Ito colours (blue, vermillion, bluish green, reddish purple;
   palette check: contrast >= 3:1, colour-vision-deficiency separation 7.6, so a secondary encoding is required) plus one marker
   shape per patient. With show_nd=True, undetected patients are drawn as open markers below the axis. No tumour-content
   information is shown. Data: data/figure_inputs/Fig8/panel_d/pen_long_wildtype.tsv (4 IDH-wildtype patients; P11, P18, P33
   excluded).
e  For the three ROIs with >= 5 low-purity (< 30% tumour cells) and >= 5 high-purity (>= 60%) 100-um squares: AUC that a
   high-purity square has the higher MSI value (0.5 = no difference); same five metabolites as d.
   Data: purity_low_vs_high_same_roi.tsv (not included in this repository).
draw_d(...) / draw_e(...) draw into a figure laid out in mm (L = full-figure axes, xlim (0, WMM), ylim (0, HMM)).
Stand-alone: python fig8_row3_v18.py -> figures/Fig8/pen_boxplot_standalone.{png,pdf} and tma_purity_panel_e_standalone.{png,pdf}
"""
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BASE = Path(__file__).resolve().parents[3]   # repository root
INP = BASE / 'data/figure_inputs/Fig8/panel_d'   # read-only
PEN = INP / "pen_long_wildtype.tsv"
TMA = INP / "purity_low_vs_high_same_roi.tsv"   # panel e only; not part of the published figure and not included in this repository
INK, MUTED, BOXEDGE, CAND = "#222222", "0.40", "#333333", "#c0392b"
PATIENTS = ["P1", "P2", "P22", "P35"]
PCOL = dict(zip(PATIENTS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]))   # Okabe-Ito subset, validated
PSHAPE = dict(zip(PATIENTS, ["o", "s", "^", "D"]))
FEATS = [("GSH", "Glutathione"), ("Gln", "Glutamine"), ("Tau", "Taurine"), ("mz221", "m/z 221.067"), ("Glu", "Glutamate")]
CTRL = "Glu"
TITLE_D = "MasSpec Pen detection in fresh glioblastoma edge tissue"
TITLE_E = "MSI: tumour-rich vs tumour-poor tissue"


def _mm(fig, WMM, HMM):
    return lambda x, y, w, h: fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6, pad=1, length=1.5, width=.5)


def draw_d(fig, L, WMM, HMM, x0, y0, w=98.0, h=33.0, show_nd=True):
    """Box plot of panel d in the mm box (x0, y0, w, h); show_nd=False: no n.d. row under the axis, and the plot uses that space (taller)."""
    ax_mm = _mm(fig, WMM, HMM)
    D = pd.read_csv(PEN, sep="\t").pivot(index="patient", columns="key", values="intensity")
    assert sorted(D.index) == sorted(PATIENTS), list(D.index)
    LEG_W = 15.0
    AX0, AX1 = x0 + 12.5, x0 + w - LEG_W
    ay0, ay1 = y0 + (7.5 if show_nd else 3.8), y0 + h - 5.0
    ax = ax_mm(AX0, ay0, AX1 - AX0, ay1 - ay0); _clean(ax); ax.set_facecolor("none")
    ax.set_yscale("log"); ax.set_ylim(.05, 5000)
    ax.yaxis.set_major_locator(FixedLocator([.1, 1, 10, 100, 1000])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    for v in (.1, 1, 10, 100, 1000):
        ax.axhline(v, color="0.93", lw=.4, zorder=0)
    ax.set_ylabel("Mean intensity per patient\n(PQN-normalized, a.u.)", fontsize=6, labelpad=1.5, linespacing=1.0)
    n = len(FEATS); ax.set_xlim(-.6, n - .4)
    jit = dict(zip(PATIENTS, np.linspace(-.18, .18, len(PATIENTS))))
    for i, (k, _) in enumerate(FEATS):
        ctrl = k == CTRL
        v = D[k].dropna()
        if len(v) >= 3:
            q1, med, q3 = np.percentile(v.values, [25, 50, 75])
            ax.add_patch(plt.Rectangle((i - .28, q1), .56, q3 - q1, facecolor="white", edgecolor="#777777" if ctrl else BOXEDGE, lw=.6,
                                       ls=(0, (2.2, 1.2)) if ctrl else "-", zorder=1))
            for a_, b_ in ((v.min(), q1), (q3, v.max())):
                ax.plot([i, i], [a_, b_], color="#777777" if ctrl else BOXEDGE, lw=.6, zorder=1)
            for e_ in (v.min(), v.max()):
                ax.plot([i - .1, i + .1], [e_, e_], color="#777777" if ctrl else BOXEDGE, lw=.6, zorder=1)
        else:
            med = float(np.median(v.values))
        ax.plot([i - .28, i + .28], [med, med], color="#777777" if ctrl else INK, lw=1.1, solid_capstyle="butt", zorder=2)
        for p in v.index:
            ax.scatter([i + jit[p]], [v[p]], marker=PSHAPE[p], s=13, color=PCOL[p], edgecolors="white", linewidths=.4, zorder=4)
        nd = [p for p in PATIENTS if p not in v.index] if show_nd else []
        for j, p in enumerate(nd):                                     # undetected patients: open markers below the axis
            ax.scatter([i + (j - (len(nd) - 1) / 2) * .17], [-.19], marker=PSHAPE[p], s=10, facecolors="white", edgecolors=PCOL[p],
                       linewidths=.6, transform=ax.get_xaxis_transform(), clip_on=False, zorder=4)
    ax.set_xticks(range(n)); ax.set_xticklabels([nm for _, nm in FEATS], fontsize=6)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.get_xticklabels()[-1].set_color(MUTED)
    if show_nd:
        ax.text(-.62, -.19, "n.d.", ha="right", va="center", fontsize=6, color=INK, transform=ax.get_xaxis_transform(), clip_on=False)
    # brackets: candidate metabolites | positive control
    xt = ax.get_xaxis_transform()
    ax.axvline(n - 1.5, color="0.75", lw=.5, ls=(0, (2, 1.5)), zorder=0)
    for xa, xb, lab, col in ((-.35, n - 1.65, "Candidate metabolites", INK), (n - 1.35, n - .65, "Positive control", MUTED)):
        ax.plot([xa, xb], [1.04, 1.04], color=col, lw=.6, transform=xt, clip_on=False)
        ax.text((xa + xb) / 2, 1.07, lab, ha="center", va="bottom", fontsize=6, color=col, transform=xt, clip_on=False,
                fontweight="bold" if lab.startswith("Positive") else "normal")
    # patient legend
    h_ = [Line2D([], [], ls="none", marker=PSHAPE[p], ms=3.8, mfc=PCOL[p], mec="white", mew=.4) for p in PATIENTS]
    leg = ax.legend(h_, PATIENTS, title="Patient", loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=6,
                    title_fontsize=6, handletextpad=.3, labelspacing=.5, borderaxespad=0)
    leg._legend_box.align = "left"
    return ax


def draw_e(fig, L, WMM, HMM, x0, y0, w=77.0, h=33.0):
    ax_mm = _mm(fig, WMM, HMM)
    T = pd.read_csv(TMA, sep="\t"); T = T[(T.B == 100) & (T.scope == "all ROIs")]
    ROIS = {"GBM2_Core": "o", "GBM6_Core": "s", "GBM9_Core": "^"}
    DY = {"GBM2_Core": -.18, "GBM6_Core": 0.0, "GBM9_Core": .18}
    LEG_W = 18.5
    AX0, AX1 = x0 + 15.5, x0 + w - LEG_W
    ay0, ay1 = y0 + 7.5, y0 + h - 5.0
    ax = ax_mm(AX0, ay0, AX1 - AX0, ay1 - ay0); _clean(ax); ax.set_facecolor("none")
    n = len(FEATS)
    for i, (k, _) in enumerate(FEATS):
        col = "#6b6b6b" if k == CTRL else CAND
        for r, mk in ROIS.items():
            q = T[(T.feature == k) & (T.spot == r)]
            assert len(q) == 1, (k, r)
            ax.scatter([q.auc_high_vs_low.iloc[0]], [i + DY[r]], marker=mk, s=10, color=col, edgecolors="white", linewidths=.35, zorder=3)
    ax.axvline(.5, color="0.7", lw=.5, zorder=0)
    ax.axhline(n - 1.5, color="0.8", lw=.4, zorder=0)
    ax.set_xlim(.2, 1.0); ax.set_xticks([.2, .4, .6, .8, 1.0]); ax.set_ylim(n - .5, -.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([nm for _, nm in FEATS], fontsize=6); ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[-1].set_color(MUTED)
    ax.set_xlabel("AUC, high- vs low-purity squares\n(same ROI)", fontsize=6, labelpad=1, linespacing=1.0)
    xt = ax.get_xaxis_transform()
    for xx, lab, ha in ((.48, "← higher in\ntumour-poor", "right"), (.52, "higher in →\ntumour-rich", "left")):
        ax.text(xx, 1.04, lab, ha=ha, va="bottom", fontsize=5.5, color=MUTED, transform=xt, clip_on=False, linespacing=1.0)
    h_ = [Line2D([], [], ls="none", marker=mk, ms=3.6, mfc="0.35", mec="white", mew=.35) for mk in ROIS.values()]
    leg = ax.legend(h_, [r.replace("_", " ") for r in ROIS], title="ROI", loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                    fontsize=6, title_fontsize=6, handletextpad=.3, labelspacing=.5, borderaxespad=0)
    leg._legend_box.align = "left"
    return ax


def _font():
    from matplotlib import font_manager as fm
    for f in [f for f in fm.fontManager.ttflist if f.name == "Liberation Sans"]:
        fm.fontManager.ttflist.append(dataclasses.replace(f, name="Arial"))
    plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5})


if __name__ == "__main__":
    matplotlib.use("Agg"); _font()
    for name, fn, w, out in (("d", draw_d, 98.0, BASE / "figures/Fig8/pen_boxplot_standalone"),
                             ("e", draw_e, 77.0, BASE / "figures/Fig8/tma_purity_panel_e_standalone")):
        WMM, HMM = w + 4.0, 38.5
        fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
        L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
        L.text(1.5, HMM - 1.8, name, fontsize=9, fontweight="bold", va="center")
        L.text(5.5, HMM - 1.8, TITLE_D if name == "d" else TITLE_E, fontsize=7, fontweight="bold", va="center")
        fn(fig, L, WMM, HMM, 2.0, 1.0, w=w, h=33.0)
        for ext in ("png", "pdf"):
            fig.savefig(f"{out}.{ext}", dpi=600)
        plt.close(fig)
        print("wrote", f"{out}.png")
