#!/usr/bin/env python3
"""Draw Figure 1 panel a (study design): a brain with a tumour and its Core and Edge sampling sites, and the tissue microarray (TMA).

  brain   Servier Medical Art brain (data/figure_inputs/Fig1/brain-2.png, CC BY; credit in the figure legend), recoloured from orange to a
          neutral warm grey ramp (luminance preserved, so gyri and outlines are unchanged)
  tumour  drawn here: infiltrative Edge as soft pink layers fading into the brain, Core as an irregular dark-red mass; one sampling site on each
          (Core filled disc, Edge ring - the symbols of the key and the TMA)
  TMA     drawn as a paraffin block on a cassette with 4 x 10 core positions, coloured by the real layout (xenium_40core_spot_centers.tsv):
          colour = glioma type (AA4 shown as oligodendroglioma); Core filled disc, Edge ring; grey = not analysed (GBM8 Core and Edge,
          GBM2_Edge, 2 spleen controls); 35 analysed ROIs (asserted)
All elements are drawn from publishable parts (no generative-AI imagery).  All text Arial, black; 90 x 66 mm.
Output: figures/Fig1/panel_a_compact90_v4_archive.{png,pdf} (600 dpi); refuses to overwrite."""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, FancyArrowPatch
from matplotlib.transforms import Affine2D
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.inputs("Fig1"); OUT = CFG.drafts("Fig1"); OUTNAME = "panel_a_compact90_v4_archive"   # inputs: data/figure_inputs/Fig1/; output: figures/Fig1/
assert not any((OUT / f"{OUTNAME}.{e}").exists() for e in ("png", "pdf")), OUTNAME
# ---- brain: Servier, recoloured (luminance -> warm grey ramp)
br = np.asarray(Image.open(D / "brain-2.png").convert("RGBA")).astype(float) / 255   # Servier Medical Art brain (CC BY)
ys, xs = np.where(br[..., 3] > 0.04); br = br[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
L = br[..., :3] @ np.array([0.299, 0.587, 0.114]); lo, hi = np.percentile(L[br[..., 3] > 0.5], [1, 99]); t = np.clip((L - lo) / (hi - lo), 0, 1) ** 0.75
DARK, LIGHT = np.array([0.29, 0.28, 0.27]), np.array([0.93, 0.91, 0.87])
brain = np.dstack([DARK + (LIGHT - DARK) * t[..., None], br[..., 3]])
# ---- canvas
WMM, HMM = 90, 66
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial", "pdf.fonttype": 42})
A = fig.add_axes([0, 0, 1, 1]); A.set_xlim(0, WMM); A.set_ylim(0, HMM); A.axis("off")
def head(x, y, s): A.text(x, y, s, ha="center", va="center", fontsize=7, fontweight="bold")
A.text(1.5, 64.5, "a", fontsize=9, fontweight="bold", va="center"); A.text(5.5, 64.5, "Study design", fontsize=7, fontweight="bold", va="center")
BW = 31.0; BH = BW * brain.shape[0] / brain.shape[1]; BX, BY = 6.0, 22.5   # top stays below the heading
A.imshow(brain, extent=(BX, BX + BW, BY, BY + BH), interpolation="lanczos", zorder=1)
head(BX + BW / 2, 58.5, "Diffuse gliomas, 18 patients")
# ---- tumour (parietal cortex): soft Edge layers, irregular Core
CORE, EDGE = "#5A1E1E", "#F4B6C2"; TX_, TY_ = BX + 0.62 * BW, BY + 0.70 * BH
rng = np.random.default_rng(7); th = np.linspace(0, 2 * np.pi, 400)
def blob(r, amp, nh, seed):
    g = np.random.default_rng(seed); k = g.normal(size=nh); ph = g.uniform(0, 2 * np.pi, nh)
    rad = r * (1 + amp * sum(k[i] * np.sin((i + 2) * th + ph[i]) for i in range(nh)) / np.sqrt(nh))
    return np.column_stack([TX_ + rad * np.cos(th), TY_ + 0.80 * rad * np.sin(th)])
for r, a_ in ((6.6, 0.22), (5.7, 0.35), (4.8, 0.55), (4.0, 0.80)):                  # infiltrative edge fading into the brain
    A.add_patch(Polygon(blob(r, 0.16, 6, 11), closed=True, fc=EDGE, ec="none", alpha=a_, zorder=2))
A.add_patch(Polygon(blob(2.9, 0.20, 6, 5), closed=True, fc=CORE, ec="none", zorder=3))
GREY = "#555555"
A.add_patch(Circle((TX_, TY_), 0.85, fc=GREY, ec="white", lw=0.7, zorder=4))                     # sampling site: Core
A.add_patch(Circle((TX_ + 4.4, TY_ + 1.6), 0.80, fc="white", ec=GREY, lw=1.3, zorder=4))          # sampling site: Edge
# key (same symbols on the TMA)
A.add_patch(Circle((44.5, 47.5), 1.05, fc=GREY, ec="none")); A.text(46.8, 47.5, "Core", va="center", fontsize=7, fontweight="bold")
A.add_patch(Circle((44.5, 41.5), 0.90, fc="white", ec=GREY, lw=1.4)); A.text(46.8, 41.5, "Edge", va="center", fontsize=7, fontweight="bold")
A.add_patch(FancyArrowPatch((53.5, 37.0), (59.0, 37.0), arrowstyle="-|>", mutation_scale=7, lw=1.0, color="#444444"))
# ---- TMA paraffin block on a cassette, slightly rotated
CX, CY = 72.5, 33.0; tr = Affine2D().rotate_deg_around(CX, CY, 4.0) + A.transData
LINE = "#4A4A4A"
def poly(pts, fc, z, lw=0.6): A.add_patch(Polygon(pts, closed=True, fc=fc, ec=LINE, lw=lw, transform=tr, zorder=z))
x0, x1, y0, y1 = 64.0, 81.0, 15.5, 53.0                                                   # paraffin top face
poly([(x0 - 1.4, y0 - 4.6), (x1 + 1.4, y0 - 4.6), (x1 + 1.4, y1 - 1.0), (x0 - 1.4, y1 - 1.0)], "#B9C0C8", 1)   # cassette
poly([(x0 - 1.4, y0 - 4.6), (x1 + 1.4, y0 - 4.6), (x1 + 1.4, y0 - 2.6), (x0 - 1.4, y0 - 2.6)], "#A3ABB5", 1.1)  # cassette front edge
for k in range(8):                                                                            # cassette slots
    sx = x0 - 0.3 + k * (x1 - x0 + 0.6) / 8 + 0.5
    A.add_patch(Rectangle((sx, y0 - 4.1), 1.2, 0.9, fc="#E4E8EC", ec=LINE, lw=0.35, transform=tr, zorder=1.2))
poly([(x0, y0 - 2.0), (x1, y0 - 2.0), (x1, y0), (x0, y0)], "#E6E0D3", 1.5)                  # block front (thickness)
poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "#F3EFE6", 1.6)                              # top face
SP = pd.read_csv(D / "xenium_40core_spot_centers.tsv", sep="\t")   # centres of the 40 TMA core positions
CT = {"IDHmut_Oligo": "#2a9d8f", "IDHmut_AA": "#d4a017", "IDHwt_GBM": "#333333"}; EXCL = {"GBM8_Core", "GBM8_Edge", "GBM2_Edge"}
SP["c"] = pd.cut(SP.x_center, 4, labels=False); SP["r"] = 9 - pd.cut(SP.y_center, 10, labels=False)
assert SP.groupby(["c", "r"]).size().max() == 1 and len(SP) == 40
DXC, DYR = (x1 - x0) / 4, (y1 - y0) / 10; n_an = 0
for s in SP.itertuples():
    xy = (x0 + (s.c + 0.5) * DXC, y0 + (s.r + 0.5) * DYR)
    A.add_patch(Circle(xy, 1.35, fc="white", ec="#9a9a9a", lw=0.4, transform=tr, zorder=2))          # empty punch position
    grey = s.spot_id in EXCL or s.cancer_type_analysis.startswith("Control"); c = "#c4c4c4" if grey else CT[s.cancer_type_analysis]; n_an += not grey
    if s.core_edge == "Edge": A.add_patch(Circle(xy, 0.82, fc="white", ec=c, lw=1.3, transform=tr, zorder=3))
    else: A.add_patch(Circle(xy, 1.05, fc=c, ec="none", transform=tr, zorder=3))
assert n_an == 35
head(CX, 58.5, "Tissue microarray")
A.text(CX, 6.6, "35 ROIs analysed", ha="center", va="center", fontsize=6.5)
# ---- glioma-type legend
COH = [("Glioblastoma, IDH-wildtype", 9, "#333333"), ("Astrocytoma, IDH-mutant", 3, "#d4a017"), ("Oligodendroglioma, IDH-mutant and\n1p/19q-codeleted", 6, "#2a9d8f")]
for (name, n_, c), yt, yd in zip(COH, (19.3, 15.6, 10.6), (19.3, 15.6, 12.0)):
    A.add_patch(Circle((5.5, yd), 1.1, fc=c, ec="none")); A.text(8, yt, f"{name} (n = {n_})", va="center", fontsize=6.5, linespacing=1.15)
A.add_patch(Circle((5.5, 5.9), 1.1, fc="#c4c4c4", ec="none")); A.text(8, 5.9, "Not analysed (spleen controls, excluded ROIs)", va="center", fontsize=6.5)
for ext in ("png", "pdf"): fig.savefig(OUT / f"{OUTNAME}.{ext}", dpi=600)
print("brain mm", BW, round(BH, 1), "analysed", n_an)
