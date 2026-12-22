#!/usr/bin/env python3
"""Figure 1 panel f: IMC protein vs Xenium mRNA density maps of the same molecule after the per-ROI fit, on the example ROI GBM3_Edge.

Maps from Figures/Figure2_Alignment/scripts/imc_maps.py (Gaussian sigma 50 um on 10-um bins, joint IMC-Xenium mask).  Pairs CD68 and Ki67 /
MKI67 (the two highest of five pre-specified pairs on this ROI, a selected example).  No rho is drawn under the maps; the within-ROI rho and the
across-ROI rho (audit_stats_imc.tsv, rho_core) are printed to the console.  Colour map magma (protein / mRNA density magma, MSI viridis);
each map has its own 1-99th percentile range, so colour shows relative level within one map.  Maps are padded to squares on the light-grey
canvas shared with panels e and g; one 500-um scale bar without text (length in the legend).
Layout: 42 x 46 mm, maps 15.5 mm, 5.0 mm between rows; title size and padding from fig1_style_v83.
Output: drafts/panel_f_imc_maps_v86_archive.{png,pdf} (an existing output is never overwritten)."""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure1"; R = "GBM3_Edge"
OUTNAME = "panel_f_imc_maps_v86_archive"; CMAP = "magma"   # each modality keeps its own colour map (IMC / density magma, MSI viridis, as Figure 7)
assert not any((FIG / f"drafts/{OUTNAME}.{e}").exists() for e in ("png", "pdf")), OUTNAME   # never overwrite an existing output
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fig1_style_v83 import bar, CANVAS, pad_square, TITLE_FS, TITLE_PAD

sys.path.insert(0, str(ROOT / "Figures/Figure2_Alignment/scripts")); from imc_maps import protein_mrna_maps
PAIRS = [("CD68", "CD68"), ("Ki67", "MKI67")]
S = pd.read_csv(ROOT / "Figures/Figure2_Alignment/explore/data/audit_stats_imc.tsv", sep="\t").set_index("protein")
MAPS, RHO, _ = protein_mrna_maps(R, PAIRS)
FLIP = lambda a: a[::-1, ::-1]
WMM, HMM = 42, 46; TOP = HMM - 7.0; T_, G0 = 15.5, 1.5;   # 42 x 46 mm, maps 15.5 mm
YT = TOP - T_; Y0 = YT - 5.0 - T_; XL = 2.0   # 5.0 mm between the rows; no labels below the maps
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "f", fontsize=9, fontweight="bold", va="center")
fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "Protein vs mRNA", fontsize=7, fontweight="bold", va="center")
cmap = plt.get_cmap(CMAP).copy(); cmap.set_bad(CANVAS)   # outside the tissue = canvas grey
for j, (prot, gene) in enumerate(PAIRS):
    x = XL + j * (T_ + G0)
    for yy, k, lab in ((YT, 0, f"{prot} protein"), (Y0, 1, f"{gene} mRNA")):
        a = fig.add_axes([x / WMM, yy / HMM, T_ / WMM, T_ / HMM]); a.set_xticks([]); a.set_yticks([]); [(s_.set_linewidth(0.4), s_.set_color("0.55")) for s_ in a.spines.values()]   # thin frames
        v = pad_square(FLIP(MAPS[prot][k])); lo_, hi_ = np.nanpercentile(v, [1, 99])   # square canvas
        a.imshow(v, cmap=cmap, vmin=lo_, vmax=hi_, origin="upper", interpolation="nearest"); a.set_title(lab, fontsize=TITLE_FS, pad=TITLE_PAD)
        if j == 0 and k == 1:                                                                         # one 500-um bar (10-um bins), same scale in all four maps
            bar(a, [v.shape[1] * 0.03, v.shape[1] * 0.03 + 50], [v.shape[0] * 0.97] * 2, "black")   # bottom-left, outside the tissue
            pass   # no text on the bar (500 um, given in the legend)
    # no rho under the maps; maps only
cx = XL + 2 * T_ + G0 + 1.2; cb = fig.add_axes([cx / WMM, (Y0 + 4) / HMM, 1.1 / WMM, (YT + T_ - Y0 - 8) / HMM])
cb.imshow(np.linspace(1, 0, 100)[:, None], cmap=CMAP, aspect="auto"); cb.set_xticks([]); cb.set_yticks([]); [s_.set_visible(False) for s_ in cb.spines.values()]
cb.text(0.5, 1.02, "high", transform=cb.transAxes, fontsize=6, ha="center", va="bottom"); cb.text(0.5, -0.02, "low", transform=cb.transAxes, fontsize=6, ha="center", va="top")
for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/{OUTNAME}.{ext}", dpi=600)
print({p: round(float(RHO[p]), 3) for p, _ in PAIRS}, {p: float(S.loc[p, "rho_core"]) for p, _ in PAIRS})
