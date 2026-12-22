#!/usr/bin/env python3
"""Figure 1 panel b: one region (GBM3_Edge) in four modalities, aligned to Xenium (93 x 66 mm, 600 dpi).

Layout: the whole tissue (H&E of the Xenium section, framed canvas square) with the zoom box on the left, and under it the Xenium cell-type key
and a dataset table (35 ROIs; Xenium 361 genes and 148,702 cells, IMC 21 antibodies, MSI 430 metabolite peaks); on the right the same window
(window_um of data/panel_g_region.json) in Xenium, H&E, IMC and MSI as a 2 x 2 grid with modality titles only.  The zoom lines run from the
box to the Xenium image only (top-left tile, the reference frame).  Scale bars carry no text (500 um on the whole tissue, 100 um on the tiles;
lengths in the legend).  Cell types with < 100 cells in the ROI are not coloured or listed.
Region and transforms exactly as Figures/Figure2_Alignment/scripts/panel_g_same_region.py (region read from its data/panel_g_region.json):
  Xenium  cell boundaries (Xenium 1.5 nuclear expansion) by frozen v1 label on DAPI (morphology_focus, 0.2125 um/px); tumour as faint outlines,
          non-tumour filled
  H&E     same section, Xenium -> H&E affine (validated_per_core_tight_affine), resampled at 0.5 um
  IMC     adjacent section, per-ROI affine (imc_best_method); DNA grey, CD34 blue, CD68 orange (asinh(raw/5), 00_prepare npz)
  MSI     separate section, slide-level similarity + per-ROI scale / shift (msi_v2_register); mean of the 430 reliable peaks
Orientation rotated 180 deg as in the alignment panels.
Output: drafts/panel_b_modalities_v87_archive.{png,pdf} (an existing output is never overwritten)."""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, tifffile, zarr
from scipy import ndimage
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle, FancyArrowPatch, ConnectionPatch, Patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fig1_style_v8 import bar, CANVAS
OVERVIEW = sys.argv[1] if len(sys.argv) > 1 else "he"; assert OVERVIEW in ("he", "dapi", "poly")
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure1"; R = "GBM3_Edge"; PS = 0.2125
OUTNAME = "panel_b_modalities_v87_archive"; assert OVERVIEW == "he"
assert not any(((Path(os.environ["GBM_ROOT"]) / "Figures/Figure1") / f"drafts/{OUTNAME}.{e}").exists() for e in ("png", "pdf")), OUTNAME   # never overwrite an existing output
REG = json.load(open(ROOT / "Figures/Figure2_Alignment/data/panel_g_region.json")); assert REG["roi"] == R
W_UM = REG["window_um"]; ZC = np.asarray(REG["centre_local_um"]); zx0, zx1, zy0, zy1 = ZC[0] - W_UM / 2, ZC[0] + W_UM / 2, ZC[1] - W_UM / 2, ZC[1] + W_UM / 2
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
c0 = SC.loc[R, ["x_center", "y_center"]].values.astype(float)
TJ = json.load(open(ROOT / f"IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms/{R}_transforms.json"))
# ---------------- Xenium cells and polygons
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
LMAP = {"macrophage-like": "Macrophage-like", "microglia-like": "Microglia-like", "T-like": "T-like", "oligodendrocyte": "Oligodendrocyte", "normal OPC": "OPC (non-malignant)",
        "normal astrocyte": "Astrocyte-lineage", "neuron": "Neuron", "vascular": "Vascular", "fibroblast-like": "Fibroblast/stromal"}
o = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").obs; o = o[o["sample"].astype(str) == R].copy()
o["disp"] = ["Tumour" if c == "malignant" else LMAP.get(a, "QC") for a, c in zip(o.annotation.astype(str), o.call.astype(str))]
xl, yl = o.x_centroid - c0[0], o.y_centroid - c0[1]
TUM = "#d9d9d9"; vc = o.disp.value_counts(); SHOW = [k for k in vc.index if k not in ("Tumour", "QC") and vc[k] >= 100]   # types with < 100 cells (T-like, 23 cells) are left out of colours and key
COL = {"Tumour": TUM, "QC": "#f0f0f0", **{k: PAL[k] for k in SHOW}}
bd = pd.read_parquet(ROOT / "Xenium Dataset/cell_boundaries.parquet"); bd = bd[bd.cell_id.isin(o.index)]
bd = bd.assign(x=bd.vertex_x - c0[0], y=bd.vertex_y - c0[1])
POLY = {cid: g[["x", "y"]].to_numpy() for cid, g in bd.groupby("cell_id", sort=False)}
ids = [i for i in o.index if i in POLY]; assert len(ids) >= 0.99 * len(o)
fcol = lambda i: COL.get(o.disp[i], TUM)
# DAPI around the window (level 0)
arr = zarr.open(tifffile.TiffFile(ROOT / "Xenium Dataset/morphology_focus.ome.tif").series[0].aszarr(level=0), mode="r")
gx0, gx1, gy0, gy1 = zx0 + c0[0] - 10, zx1 + c0[0] + 10, zy0 + c0[1] - 10, zy1 + c0[1] + 10
dapi = np.asarray(arr[int(gy0 / PS):int(gy1 / PS), int(gx0 / PS):int(gx1 / PS)]).astype(np.float32)
lo, hi = np.percentile(dapi, [1, 99.7]); dapi = np.clip((dapi - lo) / (hi - lo), 0, 1) ** 0.8
dext = [gx0 - c0[0], gx1 - c0[0], gy1 - c0[1], gy0 - c0[1]]
# ---------------- H&E (same section)
he = TJ["he_methods"]["validated_per_core_tight_affine"]; A, cb = he["xenium_to_he_fullpx_selected"], he["tight_crop_bounds_level0"]
img = tifffile.imread(ROOT / f"HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff/{R}_HE_tight_level0_0p25um.ome.tif")[..., :3]
def he_px(xlocal, ylocal):
    X, Y = xlocal + c0[0], ylocal + c0[1]; return A["a"] * X + A["b"] * Y + A["c"] - cb[0], A["d"] * X + A["e"] * Y + A["f"] - cb[1]
# ---------------- IMC (adjacent section)
d = np.load(ROOT / f"multimodal_integration/00_prepare/output/imc/roi/{R}.npz"); mm = TJ["imc_methods"][TJ["imc_best_method"]]
L, Tr = np.asarray(mm["linear"], float), np.asarray(mm["translation"], float); Li = np.linalg.inv(L)
def imc_rc(xlocal, ylocal):
    cr = (np.column_stack((np.ravel(xlocal), np.ravel(ylocal))) - Tr) @ Li.T - 0.5; return cr[:, 1], cr[:, 0]
# ---------------- MSI (separate section)
MS = ROOT / "imc_xenium_proliferation/output"; z = np.load(MS / f"msi_v1_prep/{R}.npz"); T = json.load(open(MS / "msi_v2_register/transforms.json"))["transforms"][R]
reg = (z["xy_local"].astype(float) - np.asarray(T["centre_um"])) * T["scale"] + np.asarray(T["centre_um"]) + np.asarray(T["shift_um"])
ann = pd.read_csv(ROOT / "multimodal_integration/00_prepare/output/msi/metabolite_annotation.tsv", sep="\t"); rel = ann.j.values[ann.reliable.values.astype(bool)]; assert len(rel) == 430
with np.errstate(all="ignore"): msi_val = np.nanmean(z["vals"].astype(float)[:, rel], axis=1)
msi_tree = cKDTree(reg); MSI_CUT = 0.75 * 20.8 * T["scale"]
# ---------------- crops (as panel_g_same_region.py)
def grid(step):
    gx = np.arange(zx0, zx1, step) + step / 2; gy = np.arange(zy0, zy1, step) + step / 2; return np.meshgrid(gx, gy)
GX, GY = grid(0.5); px, py = he_px(GX, GY)
he_crop = np.stack([ndimage.map_coordinates(img[..., k].astype(np.float32), [py, px], order=1, cval=255) for k in range(3)], -1) / 255
GX, GY = grid(1.0); r_, c_ = imc_rc(GX, GY)
def imc_ch(ch): return ndimage.map_coordinates(np.asarray(d[ch], np.float32), [r_, c_], order=1, cval=0).reshape(GX.shape)
IMC_COL = {"dna": (0.5, 0.5, 0.5), "CD34": (0.35, 0.8, 1.0), "CD68": (1.0, 0.55, 0.15)}
rgb = np.zeros(GX.shape + (3,))
for ch, pct in (("dna", 99.5), ("CD34", 99.7), ("CD68", 99.7)):
    ref = np.asarray(d[ch], np.float32)[d["tissue"]]; lo_, hi_ = np.percentile(ref, 5), np.percentile(ref, pct)
    rgb += np.clip((imc_ch(ch) - lo_) / (hi_ - lo_), 0, 1)[..., None] * np.asarray(IMC_COL[ch])
imc_crop = np.clip(rgb, 0, 1)
GX, GY = grid(2.0); dist, idx = msi_tree.query(np.column_stack((GX.ravel(), GY.ravel()))); msi_crop = np.where(dist <= MSI_CUT, msi_val[idx], np.nan).reshape(GX.shape)
mlo, mhi = np.nanpercentile(msi_val, [1, 99])
FLIP = lambda a: a[::-1, ::-1]
# ---------------- layout (mm): whole tissue on the left, the same window in four modalities as a 2 x 2 grid on the right
import anndata as _ad
_tot, _smp = 0, set()                                                     # dataset totals for the table in the left column
for _p in ("gbm", "aa", "oligo"):
    _a = _ad.read_h5ad(ROOT / f"{_p}/pipeline/annotate/output/v1/{_p}_annotated.h5ad", backed="r"); _tot += _a.n_obs; _smp |= set(_a.obs["sample"].astype(str)); _ng = _a.n_vars; _a.file.close()
assert _tot == 148702 and len(_smp) == 35 and _ng == 361
ANTIBODIES = 21                                                           # IMC panel (multimodal_integration/08_imc_panel_review); GFAP not analysed (legend)
WMM, HMM = 93, 66
plt.rcParams.update({"font.size": 6, "font.family": "Arial", "pdf.fonttype": 42})
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
def ax_mm(x, y, w, h, frame=True):
    a = fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM]); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_linewidth(0.4); s_.set_color("0.55"); s_.set_visible(frame)
    return a
def ftxt(x, y, s, **k): fig.text(x / WMM, y / HMM, s, **k)
ftxt(1.5, HMM - 1.5, "b", fontsize=9, fontweight="bold", va="center"); ftxt(5.5, HMM - 1.5, "One region, four modalities, aligned to Xenium", fontsize=7, fontweight="bold", va="center")
TITLE_Y = 60.3
# whole tissue (H&E of the Xenium section), zoom box
S0, OX, OY = 30.0, 3.0, 28.6; ov = ax_mm(OX, OY, S0, S0, frame=True)   # framed canvas square, as the grid
qx, qy = np.percentile(xl, [0.2, 99.8]), np.percentile(yl, [0.2, 99.8]); half = max(qx[1] - qx[0], qy[1] - qy[0]) / 2 + 25; mx, my = qx.mean(), qy.mean()
ovx = np.arange(mx - half, mx + half, 1.5) + 0.75; ovy = np.arange(my - half, my + half, 1.5) + 0.75; OGX, OGY = np.meshgrid(ovx, ovy); oext = [ovx[0], ovx[-1], ovy[0], ovy[-1]]
H4, W4 = img.shape[0] // 4, img.shape[1] // 4; img_ds = img[:H4 * 4, :W4 * 4].reshape(H4, 4, W4, 4, 3).astype(np.float32).mean((1, 3))
opx, opy = he_px(OGX, OGY)
ov_img = np.stack([ndimage.map_coordinates(img_ds[..., k], [opy / 4 - 0.375, opx / 4 - 0.375], order=1, cval=255) for k in range(3)], -1) / 255
bg = ~ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.gaussian_filter(ov_img.mean(2), 2) < 215 / 255, iterations=2)); ov_img[bg] = CANVAS
ov.imshow(np.clip(ov_img, 0, 1), origin="lower", extent=oext, interpolation="lanczos")
ov.set_xlim(mx + half, mx - half); ov.set_ylim(my - half, my + half); ov.set_aspect("equal")
ov.add_patch(Rectangle((zx0, zy0), W_UM, W_UM, fill=False, ec="black", lw=0.7))
bar(ov, [mx + half - 40, mx + half - 540], [my - half + 40] * 2, "black")                                      # 500 um (legend)
ftxt(OX + S0 / 2, TITLE_Y, "Whole tissue", fontsize=7, fontweight="bold", ha="center", va="center")
# Xenium cell-type key under the whole tissue
LBL = {"Tumour": "Tumour / other", **{k: k for k in SHOW}, "Macrophage-like": "Macrophage"}
for j, k in enumerate(["Tumour"] + SHOW):
    yy = 22.8 - j * 3.0
    fig.add_artist(Rectangle(((OX + 1.0) / WMM, (yy - 1.0) / HMM), 2.2 / WMM, 2.0 / HMM, transform=fig.transFigure, fc="white" if k == "Tumour" else COL[k], ec="0.45" if k == "Tumour" else COL[k], lw=0.4))
    ftxt(OX + 4.0, yy, LBL[k], fontsize=6.5, va="center")
ftxt(OX + 1.0, 25.8, "Xenium cells", fontsize=6.5, va="center")
# dataset totals as a small table (the 2 x 2 grid carries only titles)
ftxt(OX + 1.0, 12.9, "Dataset, 35 ROIs", fontsize=6.5, fontweight="bold", va="center")
for k_, (m_, t_) in enumerate((("Xenium", f"361 genes, {_tot:,} cells"), ("IMC", f"{ANTIBODIES} antibodies"), ("MSI", "430 metabolite peaks"))):
    ftxt(OX + 1.0, 10.3 - 2.6 * k_, m_, fontsize=6.5, va="center"); ftxt(OX + 11.0, 10.3 - 2.6 * k_, t_, fontsize=6.5, va="center")   # bottom line level with the grid
# 2 x 2 grid, same 400-um window
TS, GX0, GAPX = 24.0, 41.0, 3.0; ROWTOP = (58.6, 58.6 - 24.0 - 4.2)   # equal gaps, titles only
cm_ = plt.get_cmap("viridis").copy(); cm_.set_bad("black")
GRID = [("Xenium", [], 0, 0), ("H&E", [], 1, 0), ("IMC", [], 0, 1), ("MSI", [], 1, 1)]
for name, lines, col, row in GRID:
    x = GX0 + col * (TS + GAPX); yt = ROWTOP[row]; a = ax_mm(x, yt - TS, TS, TS)
    if name == "Xenium":
        a.imshow(dapi, cmap="gray", extent=dext, interpolation="lanczos", vmin=0, vmax=1)
        inz = [i for i in ids if zx0 - 25 < xl[i] < zx1 + 25 and zy0 - 25 < yl[i] < zy1 + 25]
        tz = [i for i in inz if o.disp[i] not in SHOW]; nz = [i for i in inz if o.disp[i] in SHOW]
        a.add_collection(PolyCollection([POLY[i] for i in tz], facecolors="none", edgecolors=(1, 1, 1, 0.28), linewidths=0.25))
        a.add_collection(PolyCollection([POLY[i] for i in nz], facecolors=[fcol(i) for i in nz], alpha=0.62, edgecolors=[fcol(i) for i in nz], linewidths=0.35))
        a.set_xlim(zx1, zx0); a.set_ylim(zy0, zy1)
        bar(a, [zx1 - 20, zx1 - 120], [zy0 + 20] * 2, "white")                                                  # 100 um
    else:
        im = {"H&E": FLIP(he_crop), "IMC": FLIP(imc_crop), "MSI": FLIP(msi_crop)}[name]
        if name == "MSI": a.imshow(im, cmap=cm_, vmin=mlo, vmax=mhi, interpolation="nearest")
        else: a.imshow(im, interpolation="lanczos")
        npx = im.shape[1]; L100 = npx * 100.0 / W_UM
        bar(a, [npx * 0.94 - L100, npx * 0.94], [im.shape[0] * 0.92] * 2, "black" if name == "H&E" else "white")   # 100 um
        if name == "IMC":
            for lab_, c_, yy in (("DNA", (0.8, 0.8, 0.8), 0.96), ("CD34", IMC_COL["CD34"], 0.84), ("CD68", IMC_COL["CD68"], 0.72)):
                a.text(0.04, yy, lab_, transform=a.transAxes, color=c_, fontsize=6, fontweight="bold", va="top")   # channel key in the channel colours
    ftxt(x + TS / 2, yt + 1.7, name, fontsize=7, fontweight="bold", ha="center", va="center")
    for k, line in enumerate(lines): ftxt(x + TS / 2, yt - TS - 1.7 - 2.4 * k, line, fontsize=6.5, ha="center", va="center")
# zoom lines: box on the whole tissue -> the grid (all four images show this window)
for (bx, by), fy in (((zx0, zy1), ROWTOP[0]), ((zx0, zy0), ROWTOP[0] - TS)):   # to the Xenium image (reference frame) only, short lines clear of the text
    fig.add_artist(ConnectionPatch((bx, by), (GX0 / WMM, fy / HMM), coordsA="data", coordsB="figure fraction", axesA=ov, color="0.55", lw=0.4))
out = FIG / f"drafts/{OUTNAME}"
for ext in ("png", "pdf"): fig.savefig(f"{out}.{ext}", dpi=600)
print({"region": REG, "cells": len(o), "polygons": len(ids), "shown_types": {k: int(vc[k]) for k in ["Tumour"] + SHOW}})
