"""Shared functions for the tile-level IMC-Xenium comparisons: per-core inputs, tiles under a given extra rigid transform, tile readouts and within-core correlations.

Frames: Xenium-local um (cell centroid minus the core's spot centre, xenium_40core_spot_centers.tsv); IMC pixel (1 um) -> Xenium-local um
by the validated per-core affine (IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms, imc_methods[imc_best_method]); an extra
rigid transform (rotation about the Xenium-local origin = core centre, then translation) is applied after that affine for the diagnostic
and stress analyses (identity for the observed data)."""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy import ndimage, stats

ROOT = Path(os.environ["GBM_ROOT"]); MM = ROOT / "multimodal_integration"
NPZ = MM / "00_prepare/output/imc/roi"; TRF = ROOT / "IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms"
THR = pd.read_csv(MM / "00_prepare/output/imc/thresholds.tsv", sep="\t", index_col=0).iloc[:, 0]
H5 = {"GBM": ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", "AA": ROOT / "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
      "Oligo": ROOT / "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
SCALES = [50, 100, 200, 400]; MIN_X = {50: 5, 100: 10, 200: 20, 400: 50}; MIN_N = {50: 3, 100: 8, 200: 20, 400: 60}
COV, RASTER, XEN_DIL, MIN_TILES, KI67_NUC, DISC_R = 0.80, 5.0, 20.0, 8, 0.5, 3
GENESETS = {"prolif": ["MKI67", "TOP2A", "CENPF", "CDK1", "CCNB2", "PCNA", "GAS2L3", "EZH2"], "P2RY12": ["P2RY12"], "CD163": ["CD163"], "AIF1": ["AIF1"],
            "endothelial": ["PECAM1", "FLT1", "KDR", "ESAM"], "Tcell": ["CD3G", "TRAC"], "EGFR": ["EGFR"]}
MARKERS = ["P2Y12", "CD163", "Iba1", "EGFR"]                      # positive area over IMC tissue
DISC_MARKERS = ["CD34", "CD3"]                                     # positive area over IMC tissue minus Ki67+ nucleus discs (both sides)
PAIRS = [  # (id, xenium readout, imc readout, role)
    ("R0", "xen_log_density", "imc_log_density", "positive control (raw only)"),
    ("R1", "xen_prolif", "imc_ki67_frac", "main"), ("R2", "xen_P2RY12", "imc_P2Y12", "main"), ("R3", "xen_CD163", "imc_CD163", "main"),
    ("R4", "xen_AIF1", "imc_Iba1", "main"), ("R5", "xen_endothelial", "imc_CD34", "main"), ("R5b", "xen_vascular_share", "imc_CD34", "parallel"),
    ("R6", "xen_Tcell", "imc_CD3", "secondary (T-cell channels pending screen)"), ("R7", "xen_EGFR", "imc_EGFR", "secondary (possible GFAP crosstalk)")]

def cores():
    """IMC-usable ROIs with an IMC npz and a transform (34: GBM 17, AA 6, Oligo 11); cohort / patient / region from roi_features"""
    R = pd.read_csv(MM / "02_features/output/roi_features.tsv", sep="\t", index_col=0); R = R[R.imc_usable.astype(bool)]
    R = R[[(NPZ / f"{s}.npz").exists() and (TRF / f"{s}_transforms.json").exists() for s in R.index]]
    q = {s: json.load(open(TRF / f"{s}_transforms.json"))["qc"] for s in R.index}
    R["boundary_p90_um"] = [q[s].get("imc_he_boundary_p90_um") for s in R.index]
    R["coverage_ok"] = [(q[s].get("imc_he_fixed_tissue_coverage", 0) >= 0.8) and (q[s].get("imc_he_moving_tissue_coverage", 0) >= 0.8) for s in R.index]
    return R[["cohort", "patient", "region", "boundary_p90_um", "coverage_ok"]]

def load_xenium(cohort):
    x = ad.read_h5ad(H5[cohort]); genes = sorted({g for v in GENESETS.values() for g in v}); gi = x.var_names.get_indexer(genes); assert (gi >= 0).all()
    C = sp.csr_matrix(x.layers["counts"]); o = x.obs[["sample", "call", "annotation", "x_centroid", "y_centroid"]].copy()
    return {"obs": o, "genes": genes, "G": np.asarray(C[:, gi].todense(), dtype=np.float64), "N": np.asarray(C.sum(1)).ravel().astype(np.float64)}

def load_core(spot, X):
    """per-core inputs that do not depend on the tiles: Xenium cells, Xenium tissue raster, IMC 2 x 2 um superpixels, IMC nuclei"""
    o = X["obs"]; m = (o["sample"].astype(str) == spot).values; c0 = SC.loc[spot, ["x_center", "y_center"]].values.astype(float)
    allxy = np.column_stack((o.x_centroid.values[m] - c0[0], o.y_centroid.values[m] - c0[1]))           # all cells (incl. QC) for the tissue footprint
    keep = (o.call.astype(str).values[m] != "Low-RNA (QC)")
    G = X["G"][m][keep]; cell = {"xy": allxy[keep], "N": X["N"][m][keep], "vascular": (o.annotation.astype(str).values[m][keep] == "vascular").astype(float)}
    for k, gs in GENESETS.items(): cell[k] = G[:, [X["genes"].index(g) for g in gs]].sum(1)
    # Xenium tissue raster: 5 um cells containing a cell centroid, dilated by 20 um
    lo = allxy.min(0) - 300; hi = allxy.max(0) + 300; nx, ny = (np.ceil((hi - lo) / RASTER)).astype(int)
    occ = np.zeros((ny, nx), bool); ij = ((allxy - lo) / RASTER).astype(int); occ[ij[:, 1], ij[:, 0]] = True
    r = int(round(XEN_DIL / RASTER)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; occ = ndimage.binary_dilation(occ, structure=(xx ** 2 + yy ** 2) <= r * r)
    gy, gx = np.mgrid[0:ny, 0:nx]; rxy = np.column_stack((lo[0] + (gx.ravel() + 0.5) * RASTER, lo[1] + (gy.ravel() + 0.5) * RASTER))
    # IMC
    d = np.load(NPZ / f"{spot}.npz"); tis = d["tissue"]; H, W = tis.shape
    t = json.load(open(TRF / f"{spot}_transforms.json")); mm = t["imc_methods"][t["imc_best_method"]]; L, Tr = np.asarray(mm["linear"], float), np.asarray(mm["translation"], float)
    nuc = d["nuclei_rc"]; ki = d["nuclei_ki67"].astype(float); kpos = ki >= KI67_NUC
    disc = np.zeros_like(tis); rr, cc = np.mgrid[-DISC_R:DISC_R + 1, -DISC_R:DISC_R + 1]; ds = (rr ** 2 + cc ** 2) <= DISC_R ** 2
    for (a, b) in nuc[kpos]:
        r0, r1, c0_, c1 = max(a - DISC_R, 0), min(a + DISC_R + 1, H), max(b - DISC_R, 0), min(b + DISC_R + 1, W)
        disc[r0:r1, c0_:c1] |= ds[r0 - a + DISC_R:r1 - a + DISC_R, c0_ - b + DISC_R:c1 - b + DISC_R]
    H2, W2 = H // 2 * 2, W // 2 * 2
    blk = lambda img: img[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).sum((1, 3)).ravel().astype(np.float64)
    pos = {mk: blk(((d[mk].astype(np.float32) >= THR[mk]) & tis)) for mk in MARKERS}
    for mk in DISC_MARKERS: pos[mk] = blk((d[mk].astype(np.float32) >= THR[mk]) & tis & ~disc)
    spx = {"tis": blk(tis), "tis_nodisc": blk(tis & ~disc), **{f"pos_{k}": v for k, v in pos.items()}}
    by, bx = np.mgrid[0:H2 // 2, 0:W2 // 2]; pxy = np.column_stack(((bx.ravel() * 2 + 1.0), (by.ravel() * 2 + 1.0)))   # block centre (x = col, y = row), px
    keep_sp = spx["tis"] > 0; spx = {k: v[keep_sp] for k, v in spx.items()}; sp_xy = pxy[keep_sp] @ L.T + Tr
    nuc_xy = nuc[:, ::-1].astype(float) @ L.T + Tr
    return {"spot": spot, "cell": cell, "raster_xy": rxy, "raster_xen": occ.ravel(), "imc_tis": tis, "L": L, "Tr": Tr, "sp": spx, "sp_xy": sp_xy,
            "nuc_xy": nuc_xy, "nuc_kpos": kpos.astype(float)}

def rigid(theta_deg, tx, ty):
    a = np.radians(theta_deg); Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return Rm, np.array([tx, ty], float)

def tiles(core, scale, origin, R=None):
    """tile readouts at one scale / grid origin under the extra rigid transform R (None = identity); only valid tiles"""
    Rm, tv = R if R is not None else (np.eye(2), np.zeros(2))
    fwd = lambda xy: xy @ Rm.T + tv
    def tid(xy):
        ij = np.floor((xy - origin) / scale).astype(np.int64); return ij[:, 0] * 100000 + ij[:, 1]
    # coverage on the 5 um raster: Xenium tissue and (inverse-mapped) IMC tissue at the same location
    rxy = core["raster_xy"]; back = ((rxy - tv) @ Rm - core["Tr"]) @ np.linalg.inv(core["L"]).T            # Xenium um -> IMC px (x, y)
    H, W = core["imc_tis"].shape; c, r = np.round(back[:, 0]).astype(int), np.round(back[:, 1]).astype(int); ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    imc_t = np.zeros(len(rxy), bool); imc_t[ok] = core["imc_tis"][r[ok], c[ok]]
    rt = tid(rxy); both = core["raster_xen"] & imc_t
    cov = pd.DataFrame({"t": rt, "both": both, "n": 1.0}).groupby("t").agg(both=("both", "sum"), n=("n", "sum"))
    full = (scale / RASTER) ** 2; cov["cov_both"] = cov.both / full; cov["xen_area_mm2"] = pd.DataFrame({"t": rt, "x": core["raster_xen"]}).groupby("t").x.sum() * RASTER ** 2 / 1e6
    # Xenium side
    ce = core["cell"]; ct = tid(ce["xy"]); D = pd.DataFrame({"t": ct, "n_cells": 1.0, "N": ce["N"], "vascular": ce["vascular"], **{k: ce[k] for k in GENESETS}})
    xs = D.groupby("t").sum()
    # IMC side
    st = tid(fwd(core["sp_xy"])); S = pd.DataFrame({"t": st, **core["sp"]}).groupby("t").sum()
    nt = tid(fwd(core["nuc_xy"])); Nn = pd.DataFrame({"t": nt, "nuc": 1.0, "kpos": core["nuc_kpos"]}).groupby("t").sum()
    T = cov.join(xs, how="inner").join(S, how="inner").join(Nn, how="inner")
    T = T[(T.cov_both >= COV) & (T.n_cells >= MIN_X[scale]) & (T.nuc >= MIN_N[scale]) & (T.N > 0) & (T.tis > 0)]
    out = pd.DataFrame(index=T.index)
    out["xen_log_density"] = np.log(T.n_cells / T.xen_area_mm2); out["imc_log_density"] = np.log(T.nuc / (T.tis / 1e6))
    for k in GENESETS: out[f"xen_{k}"] = T[k] / T.N * 1000
    out["xen_vascular_share"] = T.vascular / T.n_cells; out["imc_ki67_frac"] = T.kpos / T.nuc
    for mk in MARKERS: out[f"imc_{mk}"] = T[f"pos_{mk}"] / T.tis
    for mk in DISC_MARKERS: out[f"imc_{mk}"] = np.where(T.tis_nodisc > 0, T[f"pos_{mk}"] / T.tis_nodisc.where(T.tis_nodisc > 0), np.nan)
    out["n_cells"], out["nuc"], out["cov_both"] = T.n_cells, T.nuc, T.cov_both
    return out

def _resid(rv, Z):
    A = np.column_stack([np.ones(len(rv)), Z]); return rv - A @ np.linalg.lstsq(A, rv, rcond=None)[0]

def core_corr(T):
    """within-core Spearman (raw) and partial Spearman controlling log Xenium cell density and log IMC nuclear density (ranks residualised);
    needs >= MIN_TILES valid tiles and non-constant readouts"""
    rows = []
    Zr = np.column_stack([stats.rankdata(T.xen_log_density), stats.rankdata(T.imc_log_density)]) if len(T) else None
    for pid, xc, yc, role in PAIRS:
        d = T[[xc, yc]].dropna(); n = len(d)
        if n < MIN_TILES or d[xc].nunique() < 2 or d[yc].nunique() < 2:
            rows.append({"pair": pid, "n_tiles": n, "rho": np.nan, "rho_partial": np.nan}); continue
        rho = stats.spearmanr(d[xc], d[yc])[0]
        if pid == "R0": rp = np.nan
        else:
            idx = T.index.get_indexer(d.index); Z = Zr[idx]
            rx, ry = _resid(stats.rankdata(d[xc]), Z), _resid(stats.rankdata(d[yc]), Z)
            rp = float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else np.nan
        rows.append({"pair": pid, "n_tiles": n, "rho": float(rho), "rho_partial": rp})
    return rows
