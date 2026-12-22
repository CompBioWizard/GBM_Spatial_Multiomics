"""Three-modality grid analysis: IMC Ki67+ density, Xenium proliferating tumour density and MSI intensity on a common registered grid (GBM).

Cores: the 17 GBM cores with both registrations (GBM2_Edge has no Xenium section and is not registered).
Common frame: Xenium-local um = centroid - core centre (xenium_40core_spot_centers.tsv), as in imc_xenium_proliferation/09 and 12.
  IMC -> Xenium: per-ROI affine of IMC_HE_Alignment (outputs/full_reproduction_tight_he/transforms, best method).
  MSI -> Xenium: slide-level similarity + per-core scale/shift (imc_xenium_proliferation/output/msi_v2_register); block positions from
     msi_v1_prep (xy_local), values from the latest decode (multimodal_integration/00_prepare), same blocks in the same order (checked:
     block_px == floor(block_yx_px / 4) for all 17 cores).
  Xenium: the common frame itself, no registration needed.
Grid: square cells of B um (main 100 um; 200 um reported alongside) laid over each core.  A cell is used if >= 60 % of it is IMC tissue
  (registered IMC tissue mask), it holds >= 3 interior MSI blocks (>= 60 um from the MSI tissue edge, as for the core means) and >= 60 % of
  it is Xenium tissue (10-um lattice points within 15 um of any non-QC Xenium cell centroid).
Readouts per cell:
  IMC Ki67+ density = Ki67+ nuclei (00_prepare: nuclear Ki67 >= 0.5) in the cell / IMC tissue area of the cell (per mm2).
  Xenium proliferating tumour cell density = frozen v1 malignant cells with >= 1 MKI67 transcript (layers['counts']) per mm2 of Xenium
    tissue in the cell.
  MSI, per peak: mean of the interior blocks in the cell with a finite value for that peak; missing if fewer than 3 such blocks remain.
    Undecoded blocks (NaN = colour mismatch or < 4 decodable pixels, see 00_prepare/02_msi_decode.py) are thus excluded from both the sum
    and the count.
Correlation: for each of the 430 reliable peaks, Spearman over all used cells pooled across the 17 cores, using the cells with a finite MSI
  value for that peak (n per peak is written out).  Pooled cells carry both between-core and within-core variation.
  rho_IMC (Ki67+ density) and rho_Xen (proliferating tumour density); three-modality score = min(rho_IMC, rho_Xen), i.e. a peak ranks high
  only if it tracks BOTH proliferation readouts.  Also the grid-level agreement of the two proliferation readouts (rho IMC vs Xenium).
Comparison: rank of each peak; overlap of the top 7 / 20 with the 7-peak shortlist, and membership of the 35-peak consensus list
  (output/per_metabolite_v1/candidates.tsv).  Descriptive.
Output: output/three_modality_v2/ (ranking_B100.tsv, ranking_B200.tsv, cells_B100.tsv.gz, cells_B200.tsv.gz, summary.json, run_log.txt)
"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.stats import rankdata, spearmanr
from scipy.spatial import cKDTree
import anndata as ad, scipy.sparse as sp

ROOT = Path(os.environ["GBM_ROOT"]); HERE = Path(__file__).resolve().parent
OUT = HERE / "output/three_modality_v2"; OUT.mkdir(parents=True, exist_ok=False)
TRF = ROOT / "IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms"
REG = json.loads((ROOT / "imc_xenium_proliferation/output/msi_v2_register/transforms.json").read_text())["transforms"]
V1 = ROOT / "imc_xenium_proliferation/output/msi_v1_prep"; MSD = ROOT / "multimodal_integration/00_prepare/output/msi/metabolite"
IMC = ROOT / "multimodal_integration/00_prepare/output/imc/roi"
A = pd.read_csv(ROOT / "multimodal_integration/00_prepare/output/msi/metabolite_annotation.tsv", sep="\t"); rel = A[A.reliable.astype(bool)].reset_index(drop=True)
CAND = pd.read_csv(HERE / "output/per_metabolite_v1/candidates.tsv", sep="\t")
SHORT = [306.0767, 102.0208, 145.0620, 124.0081, 136.0077, 221.0670, 146.0467]
CORES = sorted(REG); assert len(CORES) == 17
XA = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad")
XO = XA.obs[["spot_id", "x_centroid", "y_centroid", "call"]].astype({"spot_id": str, "call": str}).copy()
XO["mki67"] = np.asarray(sp.csr_matrix(XA.layers["counts"])[:, XA.var_names.get_loc("MKI67")].todense()).ravel(); del XA
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
XO["xl"] = XO.x_centroid - XO.spot_id.map(SC.x_center); XO["yl"] = XO.y_centroid - XO.spot_id.map(SC.y_center)
XO = XO[XO.call != "Low-RNA (QC)"]
log = open(OUT / "run_log.txt", "w")
def say(*a):
    print(*a, flush=True); print(*a, file=log, flush=True)


def core_cells(spot, B):
    t = json.loads((TRF / f"{spot}_transforms.json").read_text()); m = t["imc_methods"][t["imc_best_method"]]
    L, Tr = np.asarray(m["linear"], float), np.asarray(m["translation"], float)
    d = np.load(IMC / f"{spot}.npz"); tis = d["tissue"]
    rc = d["nuclei_rc"].astype(float); kpos = np.asarray(d["nuclei_ki67"], float) >= 0.5
    nxy = rc[:, ::-1] @ L.T + Tr                                                   # IMC px (x = col, y = row) -> Xenium-local um
    z1 = np.load(V1 / f"{spot}.npz"); z = np.load(MSD / f"{spot}.npz")
    assert np.array_equal(z1["block_px"].astype(int), np.floor(z["block_yx_px"][:, ::-1] / 4).astype(int))
    r = REG[spot]; c = np.asarray(r["centre_um"]); assert r["rotation_deg"] == 0
    mxy = (z1["xy_local"].astype(float) - c) * r["scale"] + c + np.asarray(r["shift_um"])
    interior = z["edge_um"].astype(float) >= 60.0
    mz_idx = [int(np.argmin(np.abs(z["mz"] - m_))) for m_ in rel.mz.values]
    vals = z["vals"][:, mz_idx].astype(float)
    # grid over the union bounding box
    allxy = np.vstack([nxy, mxy]); lo = np.floor(allxy.min(0) / B) * B; hi = np.ceil(allxy.max(0) / B) * B
    nx, ny = int((hi[0] - lo[0]) / B), int((hi[1] - lo[1]) / B)
    # IMC tissue fraction per cell: sample the IMC tissue mask on a 10-um lattice inside each cell
    sub = 10.0; gx = lo[0] + (np.arange(int(nx * B / sub)) + .5) * sub; gy = lo[1] + (np.arange(int(ny * B / sub)) + .5) * sub
    GX, GY = np.meshgrid(gx, gy); P = np.column_stack([GX.ravel(), GY.ravel()])
    src = (P - Tr) @ np.linalg.inv(L).T                                            # Xenium um -> IMC px (x, y)
    inside = ndimage.map_coordinates(tis.astype(float), (src[:, 1], src[:, 0]), order=0, cval=0.0) > .5
    k = int(B / sub); frac = inside.reshape(ny, k, nx, k).mean((1, 3))
    area_mm2 = frac * (B / 1000) ** 2
    def cell_of(xy):
        ij = np.floor((xy - lo) / B).astype(int); ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny); return ij, ok
    ij, ok = cell_of(nxy[kpos]); kcount = np.zeros((ny, nx)); np.add.at(kcount, (ij[ok, 1], ij[ok, 0]), 1)
    ij, ok = cell_of(nxy); ncount = np.zeros((ny, nx)); np.add.at(ncount, (ij[ok, 1], ij[ok, 0]), 1)
    ij, ok = cell_of(mxy); ok &= interior; nb = np.zeros((ny, nx)); np.add.at(nb, (ij[ok, 1], ij[ok, 0]), 1)
    msum = np.zeros((ny, nx, vals.shape[1])); np.add.at(msum, (ij[ok, 1], ij[ok, 0]), np.nan_to_num(vals[ok]))   # NaN adds 0 to the sum ...
    nval = np.zeros((ny, nx, vals.shape[1])); np.add.at(nval, (ij[ok, 1], ij[ok, 0]), np.isfinite(vals[ok]))   # ... and is not counted
    xc = XO[XO.spot_id == spot]; xxy = xc[["xl", "yl"]].to_numpy(float)
    dist, _ = cKDTree(xxy).query(P); xfrac = (dist <= 15.0).reshape(ny, k, nx, k).mean((1, 3)); xarea = xfrac * (B / 1000) ** 2
    pt = xxy[((xc.call == "malignant") & (xc.mki67 >= 1)).values]
    ij, ok = cell_of(pt); xprol = np.zeros((ny, nx)); np.add.at(xprol, (ij[ok, 1], ij[ok, 0]), 1)
    ij, ok = cell_of(xxy[(xc.call == "malignant").values]); xmal = np.zeros((ny, nx)); np.add.at(xmal, (ij[ok, 1], ij[ok, 0]), 1)
    ij, ok = cell_of(mxy); ok &= interior
    use = (frac >= .6) & (nb >= 3) & (xfrac >= .6)
    yy, xx = np.where(use)
    return pd.DataFrame({"spot": spot, "cell_y": yy, "cell_x": xx, "imc_tissue_frac": frac[use], "ki67_pos": kcount[use], "nuclei": ncount[use],
                         "ki67_density_mm2": kcount[use] / area_mm2[use], "ki67_fraction": kcount[use] / np.maximum(ncount[use], 1),
                         "msi_blocks": nb[use], "xen_prolif_tumour_density_mm2": xprol[use] / xarea[use],
                         "xen_malignant_density_mm2": xmal[use] / xarea[use], "xen_tissue_frac": xfrac[use]}), \
        np.where(nval[use] >= 3, msum[use] / np.maximum(nval[use], 1), np.nan)   # mean of the finite blocks; missing if < 3 per peak


def spearman_cols(v, M):   # per peak, over the cells with a finite MSI value; returns rho and n
    rho, n = np.full(M.shape[1], np.nan), np.zeros(M.shape[1], int)
    for j in range(M.shape[1]):
        f = np.isfinite(M[:, j]); n[j] = int(f.sum())
        if n[j] >= 3: rho[j] = spearmanr(v[f], M[f, j])[0]
    return rho, n


summary = {}
for B in (100.0, 200.0):
    cells, mats = [], []
    for sp_ in CORES:
        c_, m_ = core_cells(sp_, B); cells.append(c_); mats.append(m_)
    Cc = pd.concat(cells, ignore_index=True); Mx = np.vstack(mats)
    agree = spearmanr(Cc.ki67_density_mm2, Cc.xen_prolif_tumour_density_mm2)[0]
    (r_imc, n_imc), (r_xen, n_xen) = spearman_cols(Cc.ki67_density_mm2.values, Mx), spearman_cols(Cc.xen_prolif_tumour_density_mm2.values, Mx)
    assert np.array_equal(n_imc, n_xen)
    R = pd.DataFrame({"mz": rel.mz.values, "name": rel.name.astype(str).values, "rho_IMC_Ki67": r_imc, "rho_Xenium_prolif_tumour": r_xen, "n_cells_valid": n_imc})
    R["score_min"] = R[["rho_IMC_Ki67", "rho_Xenium_prolif_tumour"]].min(1)
    R["rank_IMC"] = R.rho_IMC_Ki67.rank(ascending=False).astype(int); R["rank_Xen"] = R.rho_Xenium_prolif_tumour.rank(ascending=False).astype(int)
    R = R.sort_values("score_min", ascending=False).reset_index(drop=True); R["rank_3mod"] = np.arange(1, len(R) + 1)
    def near(m_, pool): return any(abs(m_ - p) < 0.002 for p in pool)
    R["in_shortlist7"] = [near(m_, SHORT) for m_ in R.mz]; R["in_consensus35"] = [near(m_, CAND.mz.values) for m_ in R.mz]
    tag = f"B{int(B)}"
    R.to_csv(OUT / f"ranking_{tag}.tsv", sep="\t", index=False, float_format="%.4f"); Cc.to_csv(OUT / f"cells_{tag}.tsv.gz", sep="\t", index=False, float_format="%.4f")
    sh = R[R.in_shortlist7].sort_values("rank_3mod")
    summary[tag] = dict(cells=len(Cc), n_cells_valid_min=int(n_imc.min()), peaks_with_fewer_cells=int((n_imc < len(Cc)).sum()), rho_IMC_vs_Xenium_grid=agree, top7_in_short7=int(R.head(7).in_shortlist7.sum()),
                        top20_in_short7=int(R.head(20).in_shortlist7.sum()), short7=sh[["mz", "name", "rank_3mod", "rank_IMC", "rank_Xen"]].values.tolist())
    say(f"\n== cell {int(B)} um: {len(Cc)} cells, 17 cores; grid-level agreement IMC Ki67+ density vs Xenium proliferating-tumour density: rho {agree:.2f}")
    say(R.head(20)[["rank_3mod", "mz", "name", "rho_IMC_Ki67", "rho_Xenium_prolif_tumour", "rank_IMC", "rank_Xen", "in_shortlist7", "in_consensus35"]].round(3).to_string(index=False))
    say("shortlist-7:"); say(sh[["mz", "name", "rank_3mod", "rank_IMC", "rank_Xen", "rho_IMC_Ki67", "rho_Xenium_prolif_tumour"]].round(3).to_string(index=False))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str)); log.close()
