#!/usr/bin/env python3
"""Draw Figure 1 panel d: quality of the H&E-Xenium nucleus registration in the 35 analysed ROIs.

Input: data/figure_inputs/Fig1/per_core_alignment_qc.tsv (per-ROI alignment QC); GBM8, GBM2_Edge and the controls are excluded (35 ROIs, asserted).
  x  final median distance of matched nuclei (um; log scale, 0.4-3.2; ticks 0.5, 1, 2, 3)
  y  H&E (CellViT) nuclei matched to a Xenium nucleus within 5 um, % (final_cellvit_target_coverage = n_final_matched_5um / n_cellvit_new, asserted)
Medians as dashed lines (0.73 um and 97.7 %; pooled 92.3 %).  Broken y axis so that every ROI stays on the plot: upper part 93.5-100.5 % (32 ROIs;
ticks 96, 98, 100), lower part 61-83 % (the 3 ROIs with the most Xenium nuclei, GBM10_Core, GBM5_Core, AA4_Core; ticks 65, 75, the 75 about
3 mm below the break).  Points coloured by glioma type as in a (AA4 as oligodendroglioma); red ring = the ROI shown in c (GBM3_Edge).
50 x 52 mm.  Output: figures/Fig1/panel_d_he_metric_v84_archive.{png,pdf} (600 dpi); refuses to overwrite."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter, FixedLocator
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.inputs("Fig1"); OUT = CFG.drafts("Fig1"); R = "GBM3_Edge"; OUTNAME = "panel_d_he_metric_v84_archive"   # inputs: data/figure_inputs/Fig1/; output: figures/Fig1/
assert not any((OUT / f"{OUTNAME}.{e}").exists() for e in ("png", "pdf")), OUTNAME
CC = {"GBM": "#333333", "AA": "#d4a017", "Oligo": "#2a9d8f"}
q = pd.read_csv(D / "per_core_alignment_qc.tsv", sep="\t").set_index("spot_id")   # per-ROI H&E-Xenium alignment QC
q = q[~q.index.str.contains("GBM8|GBM2_Edge|Control")]; assert len(q) == 35
coh = pd.Series(["Oligo" if s.startswith(("Oligo", "AA4")) else "AA" if s.startswith("AA") else "GBM" for s in q.index], index=q.index)
x, y = q.final_median_matched_distance_um, 100 * q.final_cellvit_target_coverage
assert np.allclose(y, 100 * q.n_final_matched_5um / q.n_cellvit_new)
DENSE = ["GBM10_Core", "GBM5_Core", "AA4_Core"]; assert set(q.n_xenium.nlargest(3).index) == set(DENSE)
up = y >= 93.5; assert up.sum() == 32 and not up[DENSE].any() and y[DENSE].between(61, 83).all() and x.between(0.4, 3.2).all()
WMM, HMM = 50, 52
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "d", fontsize=9, fontweight="bold", va="center"); fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "Registration, 35 ROIs", fontsize=7, fontweight="bold", va="center")
X0, W = 10.5, 34.0
axT = fig.add_axes([X0 / WMM, 20.0 / HMM, W / WMM, 25.0 / HMM]); axB = fig.add_axes([X0 / WMM, 10.0 / HMM, W / WMM, 8.0 / HMM])
for ax in (axT, axB):
    for c in ["GBM", "AA", "Oligo"]:
        m = coh == c; ax.scatter(x[m], y[m], s=13, color=CC[c], edgecolors="white", linewidths=0.4, zorder=3)
    ax.scatter([x[R]], [y[R]], s=38, facecolors="none", edgecolors="#c0392b", linewidths=0.9, zorder=4)
    ax.axvline(x.median(), color="0.55", lw=0.6, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.4, 3.2)
    ax.tick_params(labelsize=6, length=1.5, pad=1); ax.spines["right"].set_visible(False)
    for s_ in ("left", "bottom", "top"): ax.spines[s_].set_linewidth(0.6)
axT.axhline(y.median(), color="0.55", lw=0.6, ls="--", zorder=1)
axT.set_ylim(93.5, 100.5); axT.set_yticks([96, 98, 100]); axB.set_ylim(61, 83); axB.set_yticks([65, 75])   # 75 sits ~3 mm below the break; tick labels clear of the break marks
axT.spines["bottom"].set_visible(False); axT.spines["top"].set_visible(False); axT.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
axB.spines["top"].set_visible(False)
axB.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3])); axB.xaxis.set_major_formatter(ScalarFormatter()); axB.xaxis.set_minor_formatter(NullFormatter())
axB.tick_params(axis="x", which="minor", length=1.0)
for ax, yy in ((axT, 0.0), (axB, 1.0)):                                                            # break marks on the y axis
    ax.plot([-0.03, 0.03], [yy - 0.012 * (1 if yy else -1) * 3, yy + 0.012 * (1 if yy else -1) * 3], transform=ax.transAxes, color="black", lw=0.6, clip_on=False)
axT.text(x.median() * 1.04, 100.7, f"median {x.median():.2f} µm", fontsize=6, ha="left", va="bottom", clip_on=False)
axT.text(3.15, y.median() + 0.15, f"median {y.median():.1f}%", fontsize=6, ha="right", va="bottom")
axB.text(2.45, 70, "3 densest ROIs", fontsize=6, ha="right", va="center")
axB.set_xlabel("Matched-nucleus residual (µm, log scale)", fontsize=6, labelpad=1.5)
fig.text(3.2 / WMM, 27.5 / HMM, "H&E nuclei matched (%)", rotation=90, ha="center", va="center", fontsize=6)
from matplotlib.lines import Line2D
axT.legend([Line2D([], [], ls="none", marker="o", ms=5, mfc="none", mec="#c0392b", mew=0.9)], ["ROI shown in c"], loc="lower right", frameon=False, fontsize=6, handletextpad=0.1, borderaxespad=0.2)
for ext in ("png", "pdf"): fig.savefig(OUT / f"{OUTNAME}.{ext}", dpi=600)
print(f"median residual {x.median():.3f}  median match {y.median():.1f}  upper {int(up.sum())}  lower {int((~up).sum())}")
