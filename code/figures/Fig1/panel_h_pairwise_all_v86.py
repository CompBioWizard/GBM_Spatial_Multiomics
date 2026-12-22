#!/usr/bin/env python3
"""Draw Figure 1 panel h: pairwise registration agreement between Xenium, IMC and MSI in the 33 ROIs that have all three.

Input: data/figure_inputs/Fig1/msi_v3_register_all_qc.tsv (per-ROI registration QC, all glioma types).  ROIs: the 35 analysed ROIs minus
Oligo2_Edge (MSI position unconfirmed: 'UNCERTAIN' in the MSI mapping table) and Oligo3_Core (IMC acquisition almost empty, not usable);
33 ROIs (asserted), the same in every box.
  IMC-Xenium  density r: multiscale normalised cross-correlation of IMC nuclei vs Xenium cell density after the selected per-ROI IMC fit; it is
              the 0.40-weight term of the morphology objective; the IMC method of each ROI is chosen by a quality score.
  MSI-Xenium  Dice: the MSI fit objective.
  MSI-IMC     Dice inside the IMC field: IMC outlines are not used in the MSI fit; both transforms share the Xenium reference (not ground truth).
The metrics differ, so values are not comparable across pairs: two plots with their own y axes (left density r, 0.15-0.85; right the two Dice
values, 0.65-1.0).  Box plots (median, IQR, no outliers drawn) with jittered points (seed 1) coloured by glioma type as in d; medians written
above the columns; red ring = the ROI shown in e and g (GBM3_Edge); the legend shows only the ring (glioma-type colours are keyed in a).
Visible text says 'ROI', not 'core', to avoid confusion with the tumour Core region.
46 x 46 mm.  Output: figures/Fig1/panel_h_pairwise_all_v86_archive.{png,pdf} (600 dpi); refuses to overwrite."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.inputs("Fig1"); OUT = CFG.drafts("Fig1"); R = "GBM3_Edge"   # inputs: data/figure_inputs/Fig1/; output: figures/Fig1/
OUTNAME = "panel_h_pairwise_all_v86_archive"
assert not any((OUT / f"{OUTNAME}.{e}").exists() for e in ("png", "pdf")), OUTNAME   # never overwrite

Q = pd.read_csv(D / "msi_v3_register_all_qc.tsv", sep="\t").set_index("roi"); Q = Q.drop(index="Oligo3_Core"); assert len(Q) == 33   # per-ROI registration QC, all glioma types
CC = {"Glioblastoma": "#333333", "Astrocytoma": "#d4a017", "Oligodendroglioma": "#2a9d8f"}
cols = [("imc_density_r", "IMC–\nXenium"), ("dice_msi_xenium", "MSI–\nXenium"), ("dice_msi_imc_in_fov", "MSI–IMC\n(via Xenium)")]
for c, _ in cols: Q[c] = Q[c].astype(float)
METRIC = {"imc_density_r": "Density r", "dice_msi_xenium": "Dice", "dice_msi_imc_in_fov": "Dice"}
WMM, HMM = 46, 46; TOP = HMM - 13.0; BOT = 9.5   # 46 x 46 mm; two plots with their own y axes; one-line legend (ring only) under them
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "h", fontsize=9, fontweight="bold", va="center"); fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "Pairwise agreement", fontsize=7, fontweight="bold", va="center")
fig.text(5.5 / WMM, (HMM - 5.4) / HMM, "33 ROIs with Xenium, IMC and MSI", fontsize=6.5, va="center")   # why 33 ROIs, not 35
i = list(Q.index).index(R)
def boxes(ax, cs, ylab, ylim, yt):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_linewidth(0.6)
    ax.boxplot([Q[c] for c, _ in cs], positions=range(len(cs)), widths=0.5, showfliers=False, medianprops=dict(color="black", lw=0.9), boxprops=dict(lw=0.6),
               whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    jit = np.random.default_rng(1).uniform(-0.15, 0.15, len(Q))
    for k, (c, _) in enumerate(cs):
        ax.scatter(k + jit, Q[c], s=8, color=Q.cohort.map(CC).values, edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter([k + jit[i]], [Q.loc[R, c]], s=28, facecolors="none", edgecolors="#c0392b", linewidths=0.8, zorder=4)
        ax.text(k, 1.02, f"{Q[c].median():.2f}", transform=ax.get_xaxis_transform(), fontsize=6, ha="center", va="bottom")   # median above the column
    ax.set_xticks(range(len(cs))); ax.set_xticklabels([l for _, l in cs], fontsize=6); ax.set_xlim(-0.55, len(cs) - 0.45)
    ax.set_ylim(*ylim); ax.set_yticks(yt); ax.tick_params(labelsize=6, length=1.5, pad=1); ax.set_ylabel(ylab, fontsize=6, labelpad=1)
assert Q["imc_density_r"].between(0.15, 0.85).all() and Q[["dice_msi_xenium", "dice_msi_imc_in_fov"]].stack().between(0.65, 1.0).all()   # nothing clipped
axL = fig.add_axes([7.0 / WMM, BOT / HMM, 8.5 / WMM, (TOP - BOT) / HMM]); boxes(axL, cols[:1], "Density r", (0.15, 0.85), [0.2, 0.4, 0.6, 0.8])
axR = fig.add_axes([24.5 / WMM, BOT / HMM, 21.0 / WMM, (TOP - BOT) / HMM]); boxes(axR, cols[1:], "Dice", (0.65, 1.0), [0.7, 0.8, 0.9, 1.0])   # gap leaves room for the Dice axis label
hs = [Line2D([], [], ls="none", marker="o", ms=3.5, mfc=CC[k], mec="white", mew=0.3) for k in CC] + [Line2D([], [], ls="none", marker="o", ms=5, mfc="none", mec="#c0392b", mew=0.8)]
fig.legend(hs[-1:], ["ROI shown in e, g"], loc="lower left", bbox_to_anchor=(0.5 / WMM, 0.2 / HMM), ncol=1, frameon=False, fontsize=6,   # glioma-type colours are keyed in panel a only
           handletextpad=0.1, columnspacing=0.6, labelspacing=0.3, borderaxespad=0)
for ext in ("png", "pdf"): fig.savefig(OUT / f"{OUTNAME}.{ext}", dpi=600)
print({l.replace("\n", " "): (round(Q[c].median(), 3), round(Q[c].quantile(0.25), 3), round(Q[c].quantile(0.75), 3), round(Q[c].min(), 3)) for c, l in cols},
      R, [round(float(Q.loc[R, c]), 3) for c, _ in cols])
# Visible text says 'ROI', not 'core', to avoid confusion with the tumour Core region.
