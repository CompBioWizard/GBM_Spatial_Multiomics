#!/usr/bin/env python3
"""Figure 1 panel e: IMC to Xenium registration on the example ROI GBM3_Edge (as panels b and c), in the 2 x 2 method layout of panel c.

The computation follows Figures/Figure2_Alignment/scripts/panel_c_imc_align.py (functions imported from IMC_HE_Alignment/imc_he_complete_pipeline.py,
not re-implemented); the drawing shows only the method tiles (no whole-ROI DNA, no protein / mRNA maps).
Method: slide level, 40 IMC acquisition centres -> 40 Xenium core centres (projective); per core, IMC nuclei (Ir191 + Ir193, segment_imc_nuclei) ->
nuclei density, affine refined against the Xenium cell density within tight bounds (rotation +-5 deg, scale 0.90-1.10, shear +-0.08, shift +-100 um);
four candidates per core (direct, similarity, morphology affine, hybrid affine); morphology objective = 0.40 multiscale NCC + 0.30 hard + 0.30 soft
two-way tissue coverage; hybrid = 0.60 morphology + 0.15 DNA NCC + 0.25 VIM/EGFR/PTPRC composite NCC; the method is chosen by a quality score that
includes held-out marker agreement (CD163, CD4, CD68, CX3CR1, AIF1, CD3, P2RY12).  17 GBM cores: 12 morphology affine, 4 hybrid, 1 similarity.
GBM3_Edge: morphology affine (nuclei / tissue only, no markers in the fit), NCC 0.54 -> 0.65.
Zoom counts: 114 IMC nuclei and 163 Xenium cell centroids inside the 150-um window; 227 nucleus outlines are read from the window
+ 15 um so that edge nuclei are not cut, and clipped for display.
Zoom window by a fixed rule (150 um, dense on both sections; data/panel_e_imc_zoom.json).  Orientation rotated 180 deg as the other panels.
Visible text says 'ROI' rather than 'core', to avoid confusion with the tumour Core region.
Output: drafts/panel_e_imc_align_archive.{png,pdf} (42 x 52 mm)"""
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, pyarrow.dataset as ds
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from readimc import MCDFile
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure1"; R = "GBM3_Edge"
sys.path.insert(0, str(ROOT / "IMC_HE_Alignment")); import imc_he_complete_pipeline as P
TRF = json.load(open(ROOT / f"IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms/{R}_transforms.json"))
def tr_of(m): return {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in TRF["imc_methods"][m].items()}
PAIRS = [("CD68", "CD68"), ("Ki67", "MKI67")]
BEST = TRF["imc_best_method"]; assert BEST == "geometry_morph_affine"; TD, TB = tr_of("geometry_direct"), tr_of(BEST)
with MCDFile(ROOT / "Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd") as mcd:
    acq = [a for s in mcd.slides for a in s.acquisitions if P.normalize_spot_name(a.description) == R][0]
    img = mcd.read_acquisition(acq); names = list(acq.channel_names); dna_raw = img[names.index("Ir191")] + img[names.index("Ir193")]
nd, nuc = P.segment_imc_nuclei(dna_raw)
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id").loc[R]
o = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").obs; o = o[o["sample"].astype(str) == R]
xl, yl = o.x_centroid.values - SC.x_center, o.y_centroid.values - SC.y_center
xd = P.scatter_grid(xl, yl); NCC = {k: P.multiscale_ncc(xd, P.warp_to_canvas(nd, t)) for k, t in (("direct", TD), ("best", TB))}
assert abs(NCC["direct"] - 0.5355) < 0.01 and abs(NCC["best"] - 0.6547) < 0.01, NCC   # GBM3_Edge, alignment_method_metrics.tsv
ZW = 150.0
# ---------------------------------------------------------------- images in the Xenium-local frame
def imc_to_local(t, xy): return xy @ t["linear"].T + t["translation"]                     # IMC (col, row) px -> local um (as warp_to_canvas)
def sample_imc(t, ext, step):
    gx = np.arange(ext[0], ext[1], step) + step / 2; gy = np.arange(ext[2], ext[3], step) + step / 2; GX, GY = np.meshgrid(gx, gy)
    cr = (np.column_stack((GX.ravel(), GY.ravel())) - t["translation"]) @ np.linalg.inv(t["linear"]).T
    v = ndimage.map_coordinates(np.arcsinh(np.maximum(dna_raw, 0) / 5).astype(np.float32), [cr[:, 1], cr[:, 0]], order=1, cval=0)
    return v.reshape(GX.shape)
EXT = (-690.0, 770.0, -690.0, 770.0)
dna_full = sample_imc(TB, EXT, 1.0)
nxy = imc_to_local(TB, nuc[["x_px", "y_px"]].to_numpy(float))
# zoom rule: 150-um windows on a 25-um step that are >= 90 % IMC tissue (DNA smoothed 10 um > 0.25 x P99) and whose 8 x 8 sub-bins are >= 90 %
# occupied by Xenium cells; pick the window with the highest min(IMC nuclei / median, Xenium cells / median), i.e. dense on both sections
tis_full = ndimage.gaussian_filter(dna_full, 10) > 0.25 * np.percentile(ndimage.gaussian_filter(dna_full, 10), 99)
cand = []
for cx in np.arange(EXT[0] + ZW / 2, EXT[1] - ZW / 2, 25.0):
    for cy in np.arange(EXT[2] + ZW / 2, EXT[3] - ZW / 2, 25.0):
        sx, sy = slice(int(cx - ZW / 2 - EXT[0]), int(cx + ZW / 2 - EXT[0])), slice(int(cy - ZW / 2 - EXT[2]), int(cy + ZW / 2 - EXT[2]))
        if tis_full[sy, sx].mean() < 0.9: continue
        inx = (np.abs(xl - cx) < ZW / 2) & (np.abs(yl - cy) < ZW / 2)
        occ = np.histogram2d(xl[inx], yl[inx], bins=[np.linspace(cx - ZW / 2, cx + ZW / 2, 9), np.linspace(cy - ZW / 2, cy + ZW / 2, 9)])[0]
        if (occ > 0).mean() < 0.9: continue
        cand.append((cx, cy, int(((np.abs(nxy[:, 0] - cx) < ZW / 2) & (np.abs(nxy[:, 1] - cy) < ZW / 2)).sum()), int(inx.sum())))
cand = pd.DataFrame(cand, columns=["cx", "cy", "n_imc", "n_xen"]); cand["score"] = np.minimum(cand.n_imc / cand.n_imc.median(), cand.n_xen / cand.n_xen.median())
bz = cand.loc[cand.score.idxmax()]; ZC = np.array([bz.cx, bz.cy])
json.dump({"roi": R, "zoom_um": ZW, "zoom_centre_local_um": ZC.tolist(), "n_windows": len(cand), "n_imc_nuclei": int(bz.n_imc), "n_xenium_cells": int(bz.n_xen),
           "median_imc": float(cand.n_imc.median()), "median_xen": float(cand.n_xen.median())}, open(FIG / "data/panel_e_imc_zoom.json", "w"), indent=1)
zext = (ZC[0] - ZW / 2, ZC[0] + ZW / 2, ZC[1] - ZW / 2, ZC[1] + ZW / 2); dna_zoom = sample_imc(TB, zext, 0.5)
inz = (np.abs(nxy[:, 0] - ZC[0]) < ZW / 2) & (np.abs(nxy[:, 1] - ZC[1]) < ZW / 2)
ids = list(o.index[(np.abs(xl - ZC[0]) < ZW / 2 + 15) & (np.abs(yl - ZC[1]) < ZW / 2 + 15)])
nb = ds.dataset(ROOT / "Xenium Dataset/nucleus_boundaries.parquet").to_table(filter=ds.field("cell_id").isin(ids)).to_pandas()
def overlay(t):
    ci = P.CANVAS_SIZE; lo = -P.HALF_CANVAS_UM; r = P.RESOLUTION_UM
    i0, i1 = int((EXT[0] - lo) / r), int((EXT[1] - lo) / r); j0, j1 = int((EXT[2] - lo) / r), int((EXT[3] - lo) / r)
    a = P.robust01(P.warp_to_canvas(nd, t))[j0:j1, i0:i1]; b = P.robust01(xd)[j0:j1, i0:i1]
    MAG, GRN = np.array([1.0, 0.15, 0.85]), np.array([0.95, 0.70, 0.0])   # Xenium in gold, as the nucleus outlines
    return np.clip(a[..., None] * MAG + b[..., None] * GRN, 0, 1)
OV = {k: overlay(t) for k, t in (("direct", TD), ("best", TB))}
FLIP = lambda a: a[::-1, ::-1]

# ---------------------------------------------------------------- layout (mm): 2 x 2 method tiles, as panels c and g
WMM, HMM = 42, 52; TOP = HMM - 7.0; S1 = 40.5; y0 = TOP - S1; T_, G0 = 18.4, 1.7; XL = 2.0; YT = y0 + S1 - T_
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
def ax_mm(x, y, w, h, frame=True):
    a = fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM]); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_linewidth(0.4); s_.set_color("0.55"); s_.set_visible(frame)
    return a
def sub(a, t, c="black"): a.set_title(t, fontsize=6.5, pad=1.6, color=c)
def arrow(x0, y0_, x1, y1):
    fig.patches.append(FancyArrowPatch((x0 / WMM, y0_ / HMM), (x1 / WMM, y1 / HMM), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=4.5, lw=0.5, color="0.45"))
fig.text(1.5 / WMM, (HMM - 1.5) / HMM, "e", fontsize=9, fontweight="bold", va="center")
fig.text(5.5 / WMM, (HMM - 1.5) / HMM, "IMC to Xenium", fontsize=7, fontweight="bold", va="center")
v = dna_full; lo, hi = np.percentile(v[v > 0.05], [2, 99.7])
a1 = ax_mm(XL, YT, T_, T_); vz = dna_zoom; a1.imshow(FLIP(np.clip((vz - lo) / (hi - lo), 0, 1)), cmap="gray", origin="upper", extent=(0, ZW, ZW, 0), interpolation="lanczos")
fx = zext[1] - nxy[inz, 0]; fy = zext[3] - nxy[inz, 1]; a1.scatter(fx, fy, s=2.2, color="#ff3fd2", lw=0); a1.set_xlim(0, ZW); a1.set_ylim(ZW, 0); sub(a1, "IMC nuclei", "#c2188f")
a2 = ax_mm(XL + T_ + G0, YT, T_, T_); a2.set_xlim(0, ZW); a2.set_ylim(ZW, 0)
for cid, gq in nb.groupby("cell_id"):
    a2.add_patch(Polygon(np.column_stack([zext[1] - gq.vertex_x.values + SC.x_center, zext[3] - gq.vertex_y.values + SC.y_center]), closed=True, fill=False, ec="#e0a800", lw=0.45))
sub(a2, "Xenium nuclei", "#b38600")
for a_, col_ in ((a1, "white"), (a2, "black")):                                                     # 50-um bars on the 150-um zoom tiles
    a_.plot([ZW * 0.94 - 50, ZW * 0.94], [ZW * 0.92] * 2, color=col_, lw=1.0, solid_capstyle="butt"); a_.text(ZW * 0.94 - 25, ZW * 0.89, "50 µm", color=col_, fontsize=6, ha="center", va="bottom")
a3 = ax_mm(XL, y0, T_, T_); a3.imshow(FLIP(OV["best"]), origin="upper", interpolation="bilinear"); sub(a3, "Density after fit")
a3.text(0.03, 0.97, "IMC", transform=a3.transAxes, color="#ff3fd2", fontsize=6, fontweight="bold", va="top")
a3.text(0.03, 0.84, "Xenium", transform=a3.transAxes, color="#f2b600", fontsize=6, fontweight="bold", va="top")
nyo, nxo = OV["best"].shape[:2]; L5 = 500 / P.RESOLUTION_UM                                        # 500-um bar on the overlay (canvas px)
a3.plot([nxo * 0.94 - L5, nxo * 0.94], [nyo * 0.93] * 2, color="white", lw=1.0, solid_capstyle="butt"); a3.text(nxo * 0.94 - L5 / 2, nyo * 0.90, "500 µm", color="white", fontsize=6, ha="center", va="bottom")
a3.text(0.5, -0.03, f"r = {NCC['best']:.2f}", transform=a3.transAxes, fontsize=6, va="top", ha="center")   # as "Dice = " under g; same metric as h
bx = XL + T_ + G0; ic = ax_mm(bx, y0 + 8.5, T_, T_ - 8.5, frame=False); ic.set_xlim(0, 10); ic.set_ylim(0, 5.2); ic.set_zorder(5)
for k in range(4):
    ic.plot([0.8 + k * 0.9, 0.8 + k * 0.9], [1.2, 3.9], color="0.6", lw=0.4); ic.plot([0.8, 3.5], [1.2 + k * 0.9, 1.2 + k * 0.9], color="0.6", lw=0.4)
Mx = np.array([[1.0, 0.28], [-0.18, 1.05]])
for k in range(4):
    p = np.array([[k * 0.9, 0], [k * 0.9, 2.7]]) @ Mx.T + [6.0, 1.3]; ic.plot(p[:, 0], p[:, 1], color="black", lw=0.5)
    p = np.array([[0, k * 0.9], [2.7, k * 0.9]]) @ Mx.T + [6.0, 1.3]; ic.plot(p[:, 0], p[:, 1], color="black", lw=0.5)
ic.annotate("", (5.5, 2.55), (4.1, 2.55), arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.45", mutation_scale=4))
fig.text((bx + T_ / 2) / WMM, (y0 + 6.3) / HMM, "Per-ROI affine", ha="center", va="center", fontsize=6.5, fontweight="bold")
fig.text((bx + T_ / 2) / WMM, (y0 + 3.4) / HMM, "density fit", ha="center", va="center", fontsize=6.5, fontweight="bold")
arrow(XL + T_ + G0 + T_ / 2, YT - 0.4, XL + T_ + G0 + T_ / 2, y0 + T_ - 1.0)
arrow(XL + T_ - 0.6, YT - 0.4, XL + T_ + G0 + 1.2, y0 + T_ - 1.0)
arrow(bx - 0.2, y0 + T_ / 2, XL + T_ + 0.2, y0 + T_ / 2)
for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/panel_e_imc_align_archive.{ext}", dpi=600)
print({k: round(v_, 3) for k, v_ in NCC.items()}, "IMC nuclei", len(nuc), "in zoom", int(inz.sum()), "Xenium centroids in zoom", int(((np.abs(xl - ZC[0]) < ZW / 2) & (np.abs(yl - ZC[1]) < ZW / 2)).sum()), "nucleus outlines read (zoom + 15 um)", nb.cell_id.nunique(), "zoom centre", ZC.round(1))
