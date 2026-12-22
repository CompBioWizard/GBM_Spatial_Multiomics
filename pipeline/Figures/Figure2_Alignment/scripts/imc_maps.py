"""Shared by Figure 2 panels: IMC protein and Xenium mRNA density maps of one core (same pipeline as explore/scripts/01 and 04: IMC channel =
asinh(raw/5) 1-px smoothed from multimodal_integration/00_prepare npz, each tissue pixel mapped by the per-core affine imc_methods[imc_best_method],
mean per 10-um bin; Xenium = transcripts (qv >= 20) per 10-um bin; Gaussian sigma 50 um normalised by the mask; rho = Spearman over joint-mask bins,
checked against explore/data/protein_mrna_similarity.tsv)."""
import os  # package edit: GBM_ROOT
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, pyarrow.dataset as ds
from scipy import ndimage
from scipy.stats import spearmanr
ROOT = Path(os.environ["GBM_ROOT"]); EXP = ROOT / "Figures/Figure2_Alignment/explore"
sys.path.insert(0, str(ROOT / "multimodal_integration/09_imc_xenium_tiles")); import tiles_core as tc
BIN, HALF, SIG = 10.0, 1200.0, 50.0

def protein_mrna_maps(R, pairs):
    R01 = pd.read_csv(EXP / "data/protein_mrna_similarity.tsv", sep="\t"); R01 = R01[(R01.spot == R) & (R01.sigma_um == SIG)].set_index("protein").rho
    TX = ds.dataset(ROOT / "Xenium Dataset/transcripts.parquet").to_table(columns=["feature_name", "x_location", "y_location", "qv"],
            filter=ds.field("feature_name").isin([g for _, g in pairs]) & (ds.field("qv") >= 20)).to_pandas(); TX["feature_name"] = TX.feature_name.astype(str)
    o = ad.read_h5ad(tc.H5["GBM"], backed="r").obs; o = o[o["sample"].astype(str) == R]
    c0 = tc.SC.loc[R, ["x_center", "y_center"]].values.astype(float); cells = o[["x_centroid", "y_centroid"]].to_numpy(float) - c0
    d = np.load(tc.NPZ / f"{R}.npz"); t = json.load(open(tc.TRF / f"{R}_transforms.json")); mm = t["imc_methods"][t["imc_best_method"]]
    L, Tr = np.asarray(mm["linear"], float), np.asarray(mm["translation"], float)
    n = int(2 * HALF / BIN); edges = np.linspace(-HALF, HALF, n + 1)
    def binsum(xy, w=None): return np.histogram2d(xy[:, 1], xy[:, 0], bins=[edges, edges], weights=w)[0]
    def smooth(val, wt):
        s = SIG / BIN; num = ndimage.gaussian_filter(val, s); den = ndimage.gaussian_filter(wt, s); out = np.full(val.shape, np.nan); ok = den > 1e-3; out[ok] = num[ok] / den[ok]; return out
    rr, cc = np.nonzero(d["tissue"]); pxy = np.column_stack((cc + 0.5, rr + 0.5)) @ L.T + Tr; cov = binsum(pxy); imask = cov >= 0.5 * (BIN * BIN) / abs(np.linalg.det(L))
    xmask = ndimage.binary_dilation(binsum(cells) > 0, iterations=2); joint = imask & xmask
    T = TX[(np.abs(TX.x_location - c0[0]) < HALF) & (np.abs(TX.y_location - c0[1]) < HALF)]
    ys, xs = np.nonzero(joint); sl = (slice(ys.min() - 3, ys.max() + 4), slice(xs.min() - 3, xs.max() + 4))
    ext = (edges[sl[1].start], edges[sl[1].stop], edges[sl[0].start], edges[sl[0].stop])
    MAPS, RHO = {}, {}
    for prot, gene in pairs:
        im = smooth(np.where(imask, binsum(pxy, d[prot][rr, cc].astype(np.float64)) / np.maximum(cov, 1), 0), imask.astype(float))
        xm = smooth(np.where(xmask, binsum(T[T.feature_name == gene][["x_location", "y_location"]].to_numpy(float) - c0), 0), xmask.astype(float))
        ok = joint & np.isfinite(im) & np.isfinite(xm); RHO[prot] = spearmanr(im[ok], xm[ok])[0]
        assert abs(RHO[prot] - R01[prot]) < 0.02, (prot, RHO[prot], R01[prot])
        MAPS[prot] = [np.where(joint, m, np.nan)[sl] for m in (im, xm)]
    return MAPS, RHO, ext
