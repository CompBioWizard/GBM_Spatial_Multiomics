#!/usr/bin/env python3
"""Figure 2 (alignment), IMC verification: similarity of IMC protein and Xenium mRNA density maps of the same molecule in each registered ROI.
Rules were written before the run.
Pairs (protein on IMC, its own gene on Xenium): channels rated reliable in multimodal_integration/08_imc_panel_review whose gene is on the 361-gene panel:
  main     CD163-CD163, Iba1-AIF1, P2Y12-P2RY12, CX3CR1-CX3CR1, CD68-CD68, CD45-PTPRC, CD4-CD4, CD3-CD3G, Ki67-MKI67
  caution  Vimentin-VIM, EGFR-EGFR (reported separately; EGFR may carry GFAP crosstalk)
Cores: every ROI usable for IMC with a transform (multimodal_integration/09_imc_xenium_tiles/tiles_core.cores()).
Maps (Xenium-local um = global minus the core's spot centre; 10 um grid):
  IMC     channel = asinh(max(raw,0)/5) smoothed 1 px (multimodal_integration/00_prepare/output/imc/roi/<spot>.npz); each 1-um tissue pixel mapped by the
          per-core affine (imc_methods[imc_best_method]); mean intensity per 10-um bin over tissue pixels
  Xenium  transcripts of the gene (Xenium Dataset/transcripts.parquet, qv >= 20) within 1,200 um of the spot centre, counted per 10-um bin
  both smoothed by a Gaussian (sigma 25 um main, 50 um sensitivity) with normalised convolution over their own tissue masks
  joint mask = IMC tissue bins (>= 50 % covered) AND Xenium footprint (bins within 20 um of a cell centroid)
Similarity: Spearman rho over joint-mask bins.  Null: the IMC map rotated about the core centre by 30, 60, ..., 330 degrees (11 rotations, as the MSI
null), each scored over its own joint mask.  Per core: true rho, rotation median, true above all 11 rotations (yes / no).
Outputs: data/protein_mrna_similarity.tsv (core x pair x sigma), data/maps/<spot>.npz (sigma 25 maps for drawing), data/protein_mrna_summary.tsv"""
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, pyarrow.dataset as ds
from scipy import ndimage
from scipy.stats import rankdata
ROOT = Path(os.environ["GBM_ROOT"]); OUT = ROOT / "Figures/Figure2_Alignment/explore/data"; (OUT / "maps").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "multimodal_integration/09_imc_xenium_tiles")); import tiles_core as tc
PAIRS = [("CD163", "CD163", "main"), ("Iba1", "AIF1", "main"), ("P2Y12", "P2RY12", "main"), ("CX3CR1", "CX3CR1", "main"), ("CD68", "CD68", "main"),
         ("CD45", "PTPRC", "main"), ("CD4", "CD4", "main"), ("CD3", "CD3G", "main"), ("Ki67", "MKI67", "main"), ("Vimentin", "VIM", "caution"), ("EGFR", "EGFR", "caution")]
BIN, HALF, SIGMAS = 10.0, 1200.0, (25.0, 50.0)
cores = tc.cores(); SC = tc.SC
genes = sorted({g for _, g, _ in PAIRS})
TX = ds.dataset(ROOT / "Xenium Dataset/transcripts.parquet").to_table(columns=["feature_name", "x_location", "y_location", "qv"],
        filter=ds.field("feature_name").isin(genes) & (ds.field("qv") >= 20)).to_pandas(); TX["feature_name"] = TX.feature_name.astype(str)
print("transcripts", len(TX))
OBS = {}
for c, f in tc.H5.items():
    o = ad.read_h5ad(f, backed="r").obs[["sample", "x_centroid", "y_centroid"]]; OBS.update({s: q[["x_centroid", "y_centroid"]].to_numpy(float) for s, q in o.groupby(o["sample"].astype(str))})
n = int(2 * HALF / BIN); edges = np.linspace(-HALF, HALF, n + 1)
def binsum(xy, w=None): return np.histogram2d(xy[:, 1], xy[:, 0], bins=[edges, edges], weights=w)[0]     # rows = y, cols = x
def smooth(val, wt, sig):
    s = sig / BIN; num = ndimage.gaussian_filter(val, s); den = ndimage.gaussian_filter(wt, s); out = np.full(val.shape, np.nan); ok = den > 1e-3; out[ok] = num[ok] / den[ok]; return out
def spearman(a, b):
    if len(a) < 30 or np.std(a) == 0 or np.std(b) == 0: return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
def rotate(img, deg): return ndimage.rotate(img, deg, reshape=False, order=1, cval=np.nan if img.dtype.kind == "f" else 0, mode="constant")
rows = []
for spot in cores.index:
    if spot not in OBS: continue
    c0 = SC.loc[spot, ["x_center", "y_center"]].values.astype(float)
    d = np.load(tc.NPZ / f"{spot}.npz"); t = json.load(open(tc.TRF / f"{spot}_transforms.json")); mm = t["imc_methods"][t["imc_best_method"]]
    L, Tr = np.asarray(mm["linear"], float), np.asarray(mm["translation"], float); tis = d["tissue"]
    rr, cc = np.nonzero(tis); pxy = np.column_stack((cc + 0.5, rr + 0.5)) @ L.T + Tr
    imc_cov = binsum(pxy); imc_mask = imc_cov >= 0.5 * (BIN * BIN) / abs(np.linalg.det(L))
    cell = OBS[spot] - c0; xen_occ = binsum(cell) > 0; xen_mask = ndimage.binary_dilation(xen_occ, iterations=2)
    T = TX[(np.abs(TX.x_location - c0[0]) < HALF) & (np.abs(TX.y_location - c0[1]) < HALF)]
    maps = {"imc_mask": imc_mask, "xen_mask": xen_mask}
    for prot, gene, role in PAIRS:
        iv = binsum(pxy, d[prot][rr, cc].astype(np.float64)); xv = binsum(T[T.feature_name == gene][["x_location", "y_location"]].to_numpy(float) - c0)
        for sig in SIGMAS:
            im = smooth(np.where(imc_mask, iv / np.maximum(imc_cov, 1), 0.0), imc_mask.astype(float), sig)
            xm = smooth(np.where(xen_mask, xv, 0.0), xen_mask.astype(float), sig)
            joint = imc_mask & xen_mask & np.isfinite(im) & np.isfinite(xm)
            r_true = spearman(im[joint], xm[joint]); null = []
            for k in range(1, 12):
                imr = rotate(im, 30 * k); mr = rotate(imc_mask.astype(np.uint8), 30 * k).astype(bool)
                j = mr & xen_mask & np.isfinite(imr) & np.isfinite(xm); null.append(spearman(imr[j], xm[j]))
            null = np.array(null, float)
            rows.append({"spot": spot, "cohort": cores.loc[spot, "cohort"], "patient": cores.loc[spot, "patient"], "region": cores.loc[spot, "region"],
                         "protein": prot, "gene": gene, "role": role, "sigma_um": sig, "n_bins": int(joint.sum()), "rho": r_true,
                         "null_median": np.nanmedian(null), "null_max": np.nanmax(null), "above_all_rotations": bool(r_true > np.nanmax(null)),
                         "n_transcripts": int(len(T[T.feature_name == gene]))})
            if sig == SIGMAS[0]: maps[f"imc_{prot}"] = im.astype(np.float32); maps[f"xen_{gene}"] = xm.astype(np.float32)
    np.savez_compressed(OUT / "maps" / f"{spot}.npz", **maps)
    print(spot, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "protein_mrna_similarity.tsv", sep="\t", index=False, float_format="%.4g")
S = R.groupby(["sigma_um", "role", "protein", "gene"]).agg(cores=("rho", "count"), median_rho=("rho", "median"), median_null=("null_median", "median"),
        above_all=("above_all_rotations", "sum")).reset_index()
S.to_csv(OUT / "protein_mrna_summary.tsv", sep="\t", index=False, float_format="%.3g"); pd.set_option("display.width", 200); print(S.to_string(index=False))
