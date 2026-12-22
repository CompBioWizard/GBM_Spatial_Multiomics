#!/usr/bin/env python3
"""Figure 2 panel g: one region of GBM3_Edge (the MSI example of panel e) in every modality, all in the Xenium frame through the transforms
of panels a, c and e; the region is marked on the Xenium overview and linked to the same region in the other modalities.
  Xenium  cell centroids coloured by cell type (frozen v1 labels; malignant cells by state; Figure 1 palette)
  H&E     same section, Xenium -> H&E affine (validated_per_core_tight_affine), resampled at 0.5 um
  IMC     adjacent section, per-ROI affine (imc_methods[imc_best_method]); DNA blue, CD34 green, CD68 magenta (asinh(raw/5), 00_prepare npz)
  MSI     another section, slide-level similarity + per-ROI scale / shift (msi_v2_register); mean of the 430 reliable peaks
Region rule (fixed before the region was inspected): 400-um windows on a 20-um step lying >= 95 % inside the Xenium, H&E, IMC and MSI tissue; pick the window with
the most vascular cells (vessels are the landmark visible in all four).  Choice saved in data/panel_g_region.json.  Orientation rotated 180 deg as
panels a, c and e.  Output: drafts/panel_g_same_region_archive.{png,pdf} (89 x 52 mm; no cell-type legend)"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure2_Alignment"; R = "GBM3_Edge"; W_UM = 400.0
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
c0 = SC.loc[R, ["x_center", "y_center"]].values.astype(float)
TJ = json.load(open(ROOT / f"IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms/{R}_transforms.json"))
# ---------------- Xenium cells
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
LMAP = {"macrophage-like": "Macrophage-like", "microglia-like": "Microglia-like", "T-like": "T-like", "oligodendrocyte": "Oligodendrocyte", "normal OPC": "OPC (non-malignant)",
        "normal astrocyte": "Astrocyte-lineage", "neuron": "Neuron", "vascular": "Vascular", "fibroblast-like": "Fibroblast/stromal"}
o = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").obs; o = o[o["sample"].astype(str) == R].copy()
o["disp"] = [a if c == "malignant" else LMAP.get(a, "QC") for a, c in zip(o.annotation.astype(str), o.call.astype(str))]
xl, yl = o.x_centroid.values - c0[0], o.y_centroid.values - c0[1]
# ---------------- H&E (same section)
he = TJ["he_methods"]["validated_per_core_tight_affine"]; A, cb = he["xenium_to_he_fullpx_selected"], he["tight_crop_bounds_level0"]
img = tifffile.imread(ROOT / f"HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff/{R}_HE_tight_level0_0p25um.ome.tif")[..., :3]
def he_px(xlocal, ylocal):
    X, Y = xlocal + c0[0], ylocal + c0[1]; return A["a"] * X + A["b"] * Y + A["c"] - cb[0], A["d"] * X + A["e"] * Y + A["f"] - cb[1]
he_tis = ndimage.binary_opening(ndimage.gaussian_filter(img.mean(2), 8) < 215, iterations=3)
# ---------------- IMC (adjacent section)
d = np.load(ROOT / f"multimodal_integration/00_prepare/output/imc/roi/{R}.npz"); mm = TJ["imc_methods"][TJ["imc_best_method"]]
L, Tr = np.asarray(mm["linear"], float), np.asarray(mm["translation"], float); Li = np.linalg.inv(L)
def imc_rc(xlocal, ylocal):
    cr = (np.column_stack((np.ravel(xlocal), np.ravel(ylocal))) - Tr) @ Li.T - 0.5; return cr[:, 1], cr[:, 0]
# ---------------- MSI (another section)
MS = ROOT / "imc_xenium_proliferation/output"; z = np.load(MS / f"msi_v1_prep/{R}.npz"); T = json.load(open(MS / "msi_v2_register/transforms.json"))["transforms"][R]
reg = (z["xy_local"].astype(float) - np.asarray(T["centre_um"])) * T["scale"] + np.asarray(T["centre_um"]) + np.asarray(T["shift_um"])
ann = pd.read_csv(ROOT / "multimodal_integration/00_prepare/output/msi/metabolite_annotation.tsv", sep="\t"); rel = ann.j.values[ann.reliable.values.astype(bool)]; assert len(rel) == 430
with np.errstate(all="ignore"): msi_val = np.nanmean(z["vals"].astype(float)[:, rel], axis=1)
msi_tree = cKDTree(reg); MSI_CUT = 0.75 * 20.8 * T["scale"]
# ---------------- region rule
def inside_fracs(cx, cy, n=21):
    g = np.linspace(-W_UM / 2, W_UM / 2, n); GX, GY = np.meshgrid(cx + g, cy + g); gx, gy = GX.ravel(), GY.ravel()
    xen = cKDTree(np.column_stack((xl, yl))).query(np.column_stack((gx, gy)))[0] <= 30
    px, py = he_px(gx, gy); ok = (px >= 0) & (px < img.shape[1]) & (py >= 0) & (py < img.shape[0])
    hh = np.zeros_like(ok); hh[ok] = he_tis[py[ok].astype(int), px[ok].astype(int)]
    r_, c_ = imc_rc(gx, gy); im = ndimage.map_coordinates(d["tissue"].astype(np.float32), [r_, c_], order=0, cval=0) > 0.5
    ms = msi_tree.query(np.column_stack((gx, gy)))[0] <= MSI_CUT
    return xen.mean(), hh.mean(), im.mean(), ms.mean()
vas = o.disp.values == "Vascular"; cand = []
for cx in np.arange(xl.min() + W_UM / 2, xl.max() - W_UM / 2, 20.0):
    for cy in np.arange(yl.min() + W_UM / 2, yl.max() - W_UM / 2, 20.0):
        f = inside_fracs(cx, cy)
        if min(f) < 0.95: continue
        cand.append((cx, cy, int(((np.abs(xl - cx) < W_UM / 2) & (np.abs(yl - cy) < W_UM / 2) & vas).sum()), *f))
cand = pd.DataFrame(cand, columns=["cx", "cy", "n_vascular", "f_xen", "f_he", "f_imc", "f_msi"]); b = cand.loc[cand.n_vascular.idxmax()]; ZC = np.array([b.cx, b.cy])
json.dump({"roi": R, "window_um": W_UM, "centre_local_um": ZC.tolist(), "n_windows": len(cand), **{k: float(b[k]) for k in ["n_vascular", "f_xen", "f_he", "f_imc", "f_msi"]}},
          open(FIG / "data/panel_g_region.json", "w"), indent=1)
zx0, zx1, zy0, zy1 = ZC[0] - W_UM / 2, ZC[0] + W_UM / 2, ZC[1] - W_UM / 2, ZC[1] + W_UM / 2
# ---------------- crops in the Xenium-local frame (array rows = y up the frame; displayed rotated 180 deg)
def grid(step):
    gx = np.arange(zx0, zx1, step) + step / 2; gy = np.arange(zy0, zy1, step) + step / 2; return np.meshgrid(gx, gy)
GX, GY = grid(0.5); px, py = he_px(GX, GY)
he_crop = np.stack([ndimage.map_coordinates(img[..., k].astype(np.float32), [py, px], order=1, cval=255) for k in range(3)], -1) / 255
GX, GY = grid(1.0); r_, c_ = imc_rc(GX, GY)
def imc_ch(ch): return ndimage.map_coordinates(np.asarray(d[ch], np.float32), [r_, c_], order=1, cval=0).reshape(GX.shape)
tis_all = d["tissue"]; rgb = np.zeros(GX.shape + (3,))
IMC_COL = {"dna": (0.5, 0.5, 0.5), "CD34": (0.35, 0.8, 1.0), "CD68": (1.0, 0.55, 0.15)}   # CD34 / CD68 coloured like Xenium vascular / macrophage
for ch, col, pct in (("dna", IMC_COL["dna"], 99.5), ("CD34", IMC_COL["CD34"], 99.7), ("CD68", IMC_COL["CD68"], 99.7)):
    ref = np.asarray(d[ch], np.float32)[tis_all]; lo, hi = np.percentile(ref, 5), np.percentile(ref, pct)
    rgb += np.clip((imc_ch(ch) - lo) / (hi - lo), 0, 1)[..., None] * np.asarray(col)
imc_crop = np.clip(rgb, 0, 1)
GX, GY = grid(2.0); dist, idx = msi_tree.query(np.column_stack((GX.ravel(), GY.ravel()))); msi_crop = np.where(dist <= MSI_CUT, msi_val[idx], np.nan).reshape(GX.shape)
mlo, mhi = np.nanpercentile(msi_val, [1, 99])
FLIP = lambda a: a[::-1, ::-1]
# ---------------- layout
WMM, HMM = 89, 52; TOP = HMM - 7.0; S1 = 40.0; y0 = TOP - S1; T_, G0 = 18.2, 1.6; XL = 2 + S1 + 6.0; YT = y0 + S1 - T_
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); plt.rcParams.update({"font.size": 6, "font.family": "Arial"})
def ax_mm(x, y, w, h):
    a = fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM]); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_linewidth(0.4); s_.set_color("0.55")
    return a
def sub(a, t): a.set_title(t, fontsize=6, pad=1.6)
fig.text(1.5 / WMM, (HMM - 1.8) / HMM, "g", fontsize=9, fontweight="bold", va="center"); fig.text(5.5 / WMM, (HMM - 1.8) / HMM, "One region, four modalities", fontsize=7, fontweight="bold", va="center")
# tumour cells light grey so the landmark cells (vessels, macrophages) stand out; non-tumour types with >= 10 cells in the core, Figure 1 palette
TUM = "#d4d4d4"; tum = (o.call.astype(str) == "malignant").values; vc = o.disp[~tum].value_counts(); order = [k for k in PAL if vc.get(k, 0) >= 10]
col = np.where(tum, TUM, o.disp.map(PAL).fillna("#bbbbbb").values); show = tum | o.disp.isin(order).values
# overview (x and y reversed = 180 deg, as the other panels)
ov = ax_mm(2, y0, S1, S1); pad = 40; qx, qy = np.percentile(xl, [0.2, 99.8]), np.percentile(yl, [0.2, 99.8]); ex = (qx[0] - pad, qx[1] + pad, qy[0] - pad, qy[1] + pad); half = max(ex[1] - ex[0], ex[3] - ex[2]) / 2
mx, my = (ex[0] + ex[1]) / 2, (ex[2] + ex[3]) / 2; ov.set_xlim(mx + half, mx - half); ov.set_ylim(my - half, my + half)
ov.scatter(xl[tum], yl[tum], s=0.6, c=TUM, lw=0, rasterized=True); nt = ~tum & show; ov.scatter(xl[nt], yl[nt], s=1.4, c=col[nt], lw=0, rasterized=True); sub(ov, f"{R}, Xenium")
ov.add_patch(Rectangle((zx0, zy0), W_UM, W_UM, fill=False, ec="black", lw=0.7))
ov.plot([mx + half - 60, mx + half - 560], [my - half + 60] * 2, color="black", lw=1.2, solid_capstyle="butt"); ov.text(mx + half - 310, my - half + 85, "500 µm", fontsize=5.5, ha="center", va="bottom")
tiles = {}
for k, (x, y, lab) in enumerate([(XL, YT, "Xenium"), (XL + T_ + G0, YT, "H&E"), (XL, y0, "IMC"), (XL + T_ + G0, y0, "MSI")]):
    a = ax_mm(x, y, T_, T_); sub(a, lab); tiles[lab] = a
a = tiles["Xenium"]; m = (xl > zx0) & (xl < zx1) & (yl > zy0) & (yl < zy1); a.scatter(xl[m & tum], yl[m & tum], s=1.8, c=TUM, lw=0)
a.scatter(xl[m & nt], yl[m & nt], s=3.5, c=col[m & nt], lw=0); a.set_xlim(zx1, zx0); a.set_ylim(zy0, zy1)
tiles["H&E"].imshow(FLIP(he_crop), origin="upper", interpolation="lanczos")
tiles["IMC"].imshow(FLIP(imc_crop), origin="upper", interpolation="lanczos")
cm_ = plt.get_cmap("viridis").copy(); cm_.set_bad("black"); tiles["MSI"].imshow(FLIP(msi_crop), cmap=cm_, vmin=mlo, vmax=mhi, origin="upper", interpolation="nearest")
for lab_, c_, yy in (("DNA", (0.75, 0.75, 0.75), 0.97), ("CD34", IMC_COL["CD34"], 0.86), ("CD68", IMC_COL["CD68"], 0.75)):
    tiles["IMC"].text(0.03, yy, lab_, transform=tiles["IMC"].transAxes, color=c_, fontsize=4.6, fontweight="bold", va="top")
# zoom connectors: box corners -> tile block corners
for (bxp, byp), (fx, fy) in (((zx0, zy1), (XL, YT + T_)), ((zx0, zy0), (XL, y0))):
    fig.add_artist(ConnectionPatch((bxp, byp), (fx / WMM, fy / HMM), coordsA="data", coordsB="figure fraction", axesA=ov, color="0.5", lw=0.4))
for ext in ("png", "pdf"): fig.savefig(FIG / f"drafts/panel_g_same_region_archive.{ext}", dpi=600)
print(json.load(open(FIG / "data/panel_g_region.json")), dict(o.disp[m].value_counts()))
