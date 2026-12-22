#!/usr/bin/env python3
"""Draw Figure 3 panel d: Core-to-Edge changes in cell-type and tumour-state shares in glioblastoma (8 paired patients).

Inputs (data/figure_inputs/Fig3/Figures/Glioma_Landscape/core_edge_diff/output/): counts_v1/fractions.tsv (fraction of each category per
patient and region) and summary_v2.tsv (sccomp results); glioblastoma rows only.
Seven literature-backed contrasts in three groups: brain at the margin (Ivy GAP): Tumour, Neuron | myeloid cells (Darmanis 2017; Landry 2020):
Macrophage, Microglia | tumour states (Minata 2019; Neftel 2019): MES-like, OPC-like, NPC-like (% of tumour cells; the others % of all cells).
Each arrow runs from 0 to the patient-mean Edge - Core difference in percentage points (asserted equal to mean_pp of summary_v2 and of the same
sign as the sccomp effect; every category must be robust in sccomp).  The sccomp coefficient is a sum-to-zero (centred log-ratio) coefficient,
not a log odds ratio, so the plot shows percentage points.  Left = higher in Core (#5a1e1e), right = higher in Edge (#d0758a), the Core / Edge
colours of the brain in Figure 1a; smaller arrow heads below 5 percentage points; x axis -40 to 30.  Right-hand columns: patient-mean shares
"Core -> Edge (%)" and the sccomp Bayesian FDR.  Key under the plot: "higher in Core" / "higher in Edge" in black with coloured arrows.
58 x 58 mm, plot area 22 mm wide.  Output: figures/Fig3/panel_d_dumbbell_v12.{png,pdf} (600 dpi); refuses to overwrite."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; HERE = CFG.inputs("Fig3") / "Figures/Glioma_Landscape/core_edge_diff"; OUT = CFG.drafts("Fig3")   # inputs under data/figure_inputs/Fig3/ (project-relative paths); output: figures/Fig3/
F = pd.read_csv(HERE / "output/counts_v1/fractions.tsv", sep="\t"); F = F[F.cohort == "Glioblastoma"]
S = pd.read_csv(HERE / "output/summary_v2.tsv", sep="\t"); S = S[S.cohort == "Glioblastoma"].set_index(["level", "category"])
CORE, EDGE = "#5a1e1e", "#d0758a"
GROUPS = [("Brain at the margin", [("celltypes", "Tumour"), ("celltypes", "Neuron")]),
          ("Myeloid cells", [("celltypes", "Macrophage"), ("celltypes", "Microglia")]),
          ("Tumour states", [("states", "MES-like"), ("states", "OPC-like"), ("states", "NPC-like")])]   # proneural = OPC-/NPC-like
WMM, HMM = 58, 58; fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})   # as tall as b + c with their legend
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "d", fontsize=9, fontweight="bold", va="center")
fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "Core-to-Edge changes (glioblastoma)", fontsize=7, fontweight="bold", va="center")
AX0, AW, AY0, AY1 = 16.0, 22.0, 10.0, HMM - 7.5   # plot area 22 mm wide; values and FDR in two columns on the right
import matplotlib.transforms as _mt
VX, FX = 49.6, 57.4                                                                    # right edges (mm) of the Core -> Edge and FDR columns
ax = fig.add_axes([AX0 / WMM, AY0 / HMM, AW / WMM, (AY1 - AY0) / HMM]); XL = (-40.0, 30.0); ax.set_xlim(*XL); OFF = 0.035 * (XL[1] - XL[0]); ax.axvline(0, color="0.4", lw=0.6, zorder=1)   # x axis -40 to 30 percentage points
rows, y, ylab = [], 0.0, []
for gi, (head, items) in enumerate(GROUPS):
    ylab.append((y + 0.15, head + (" (% of tumour cells)" if head == "Tumour states" else ""))); y -= 0.85
    for lv, cat in items:
        g = F[(F.level == lv) & (F.category == cat)].pivot(index="patient", columns="region", values="fraction") * 100
        c, e = g.Core.mean(), g.Edge.mean(); q = S.loc[(lv, cat)]; assert bool(q.robust)
        nd = int(((g.Edge - g.Core) * np.sign(e - c) > 0).sum())
        eff = e - c   # patient-mean Edge - Core difference, percentage points
        assert abs(eff - float(q.mean_pp)) < 1e-3 and np.sign(eff) == np.sign(float(q.c_effect)), (cat, eff, q.mean_pp, q.c_effect)
        assert XL[0] < eff < XL[1]; colr = EDGE if eff > 0 else CORE
        ax.annotate("", xy=(eff, y), xytext=(0, y), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=colr, mutation_scale=7 if abs(eff) >= 5 else 4.0, shrinkA=0, shrinkB=0))   # smaller head on short arrows (< 5 percentage points)
        fmt = lambda v: f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 0.1 else "<0.1")
        _tr = _mt.blended_transform_factory(fig.transFigure, ax.transData)
        ax.text(VX / WMM, y, f"{fmt(c)} \u2192 {fmt(e)}", ha="right", va="center", fontsize=6, transform=_tr, clip_on=False)   # patient-mean shares, one aligned column
        ptxt = "<0.001" if q.c_FDR < 0.001 else f"{q.c_FDR:.3f}"                       # sccomp FDR (column "FDR")
        ax.text(FX / WMM, y, ptxt, va="center", ha="right", fontsize=6, clip_on=False, transform=_tr)
        rows.append((y, cat)); y -= 1.0
    y -= 0.35
ax.set_ylim(y + 0.55, 0.75)
_tr = _mt.blended_transform_factory(fig.transFigure, ax.transData)
ax.text(FX / WMM, 0.75, "FDR", va="bottom", ha="right", fontsize=6, fontweight="bold", clip_on=False, transform=_tr)
ax.text(VX / WMM, 0.75, "Core \u2192 Edge (%)", va="bottom", ha="right", fontsize=6, fontweight="bold", clip_on=False, transform=_tr)
ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels([r[1] for r in rows], fontsize=6); ax.tick_params(axis="y", length=0, pad=2)
for yy, head in ylab: ax.text(0.006, yy, head, ha="right", va="center", fontsize=6, fontweight="bold", clip_on=False, transform=ax.transData,
                              bbox=dict(fc="none", ec="none", pad=0)) if False else fig.text(1.5 / WMM, ax.transData.transform((1, yy))[1] / fig.bbox.height, head, fontsize=6, fontweight="bold", va="center", bbox=dict(fc="white", ec="none", pad=0.6))   # white box so the zero line does not cross the text
ax.set_xticks([-40, -20, 0, 20]); ax.tick_params(axis="x", labelsize=6, length=1.5, pad=1)
ax.set_xlabel("Edge \u2212 Core difference (percentage points)", fontsize=6, labelpad=1)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.spines["bottom"].set_linewidth(0.6)
for yy in [r[0] for r in rows]: ax.axhline(yy, color="0.93", lw=0.4, zorder=0)
# legend: Core dot -> Edge arrow
lg = fig.add_axes([0, 0, 1, 1], facecolor="none"); lg.set_xlim(0, WMM); lg.set_ylim(0, HMM); lg.axis("off")
ZX = AX0 + AW * (0 - XL[0]) / (XL[1] - XL[0])   # x of the zero line (mm)
t1 = lg.text(ZX - 1.0, 2.0, "higher in Core", ha="right", va="center", fontsize=6, color="black", fontweight="bold")   # black text, coloured arrows
t2 = lg.text(ZX + 1.0, 2.0, "higher in Edge", ha="left", va="center", fontsize=6, color="black", fontweight="bold")
fig.canvas.draw(); _r = fig.canvas.get_renderer(); _inv = lg.transData.inverted()
_x1 = _inv.transform(t1.get_window_extent(_r))[0, 0]; _x2 = _inv.transform(t2.get_window_extent(_r))[1, 0]
lg.annotate("", xy=(_x1 - 5.0, 2.0), xytext=(_x1 - 0.8, 2.0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=CORE, mutation_scale=7, shrinkA=0, shrinkB=0))
lg.annotate("", xy=(_x2 + 5.0, 2.0), xytext=(_x2 + 0.8, 2.0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=EDGE, mutation_scale=7, shrinkA=0, shrinkB=0))
assert not any((OUT / f"panel_d_dumbbell_v12.{e}").exists() for e in ("png", "pdf")), "v12 exists"
for ext in ("png", "pdf"): fig.savefig(OUT / f"panel_d_dumbbell_v12.{ext}", dpi=600)
print(rows)
