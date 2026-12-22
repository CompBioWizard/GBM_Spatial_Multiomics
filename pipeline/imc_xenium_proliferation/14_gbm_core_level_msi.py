"""Core-level (between-core) comparison of proliferation and MSI metabolites, IMC-centred (GBM only).

Cores: the 18 GBM cores with IMC and MSI (9 patients x Core/Edge; GBM8 removed).  Xenium exists for 17 (no GBM2_Edge).
Proliferation per core
  IMC (main): Ki67+ nuclei / all nuclei over the whole IMC tissue (DNA peaks as in 04; tissue = DNA, 10 um smoothing,
    > 0.1 x P99; Ki67+ = nuclear Ki67 >= 0.5).  No cross-section alignment is needed at core level, so the whole IMC
    tissue is used (not only the IMC-Xenium support of 04).
  Xenium (check): MKI67+ (>= 1 transcript) fraction of malignant cells of the core (frozen identity v1).
Covariates: Xenium malignant fraction of all cells; IMC nuclear density (nuclei per mm2 of IMC tissue).
MSI per core: mean decoded value (output/msi_v1_prep; relative within one m/z image, comparable across cores) over the
  core interior (blocks >= 60 um from the tissue edge; MALDI rims are bright for many m/z).
  Between-core reliability: split-half by a 5 x 5-block (~100 um) checkerboard, Spearman of the two halves' core means over
  the 18 cores; metabolites with reliability >= 0.8 are tested.
Statistics per metabolite (tested set): Spearman rho with IMC Ki67 over 18 cores; p by patient-block permutation (whole
  patients shuffled, Core stays with Core, Edge with Edge; 10,000 permutations, two-sided, seed 0); BH-FDR over the tested set.
  Also: Spearman with Xenium MKI67 (17 cores); partial Spearman with IMC Ki67 given the two covariates (17 cores);
  within-patient: Spearman of Core - Edge differences (IMC Ki67 vs metabolite) over the 9 patients.
Output: output/msi_v4_core_level/."""
import os, re, json, hashlib, datetime
import numpy as np, pandas as pd, anndata as ad
from scipy import ndimage
from scipy.stats import spearmanr, rankdata
from skimage.feature import peak_local_max
from readimc import MCDFile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.environ["GBM_ROOT"]; P = f"{ROOT}/imc_xenium_proliferation/output"; IN = f"{P}/msi_v1_prep"; OUT = f"{P}/msi_v4_core_level"
assert not os.path.exists(OUT)
MCD = f"{ROOT}/Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd"
KI67, IR = 25, (30, 31); THR = 0.5; EDGE_UM = 60.0; BLOCK_UM = 4 * 5.196; REL_MIN = 0.8; NPERM = 10000; rng = np.random.default_rng(0)
CORES = sorted(json.load(open(f"{IN}/manifest.json"))["gbm_cores"]); meta = pd.read_csv(f"{IN}/metabolites.tsv", sep="\t"); NM = len(meta)
assert len(CORES) == 18
pat = pd.Series({c: c.split("_")[0] for c in CORES}); side = pd.Series({c: c.split("_")[1] for c in CORES})

# ---- IMC per core ----
imc = {}
with MCDFile(MCD) as mcd:
    acqs = {re.sub(r"\s+", "", str(a.description).strip().replace("–", "-")).replace("-", "_"): a for s in mcd.slides for a in s.acquisitions}
    for c in CORES:
        img = mcd.read_acquisition(acqs[c]); ki = ndimage.gaussian_filter(np.arcsinh(np.maximum(img[KI67], 0) / 5.0), 1)
        raw = np.arcsinh(np.maximum(img[IR[0]] + img[IR[1]], 0) / 10.0); dna = ndimage.gaussian_filter(raw, 1)
        tis = ndimage.gaussian_filter(raw, 10); tis = tis > 0.1 * np.percentile(tis, 99)
        pk = peak_local_max(dna, min_distance=4, threshold_abs=float(np.median(dna))); pk = pk[tis[pk[:, 0], pk[:, 1]]]
        pos = ki[pk[:, 0], pk[:, 1]] >= THR
        imc[c] = {"imc_nuclei": len(pk), "imc_ki67pos_pct": 100 * pos.mean(), "imc_nuclei_per_mm2": len(pk) / (tis.sum() * 1e-6)}   # IMC pixel = 1 um
        print(c, {k: round(v, 1) for k, v in imc[c].items()}, flush=True)
C = pd.DataFrame(imc).T

# ---- Xenium per core ----
cu = pd.read_csv(f"{ROOT}/gbm/pipeline/review/frozen/v1/cell_units.tsv.gz", sep="\t", dtype=str, keep_default_na=False).set_index("cell_id")
x = ad.read_h5ad(f"{ROOT}/gbm/pipeline/qc_cluster/gbm_qc_clustered.h5ad"); vn = list(x.var_names)
mk = pd.Series(np.asarray(x.layers["counts"][:, vn.index("MKI67")].todense()).ravel(), index=x.obs_names); del x
cu["mki67"] = mk.reindex(cu.index).values
for c in CORES:
    d = cu[cu.roi == c]; m = d[d.call == "malignant"]
    C.loc[c, "xen_cells"] = len(d); C.loc[c, "xen_malignant_pct"] = 100 * (d.call == "malignant").mean() if len(d) else np.nan
    C.loc[c, "xen_mki67pos_malignant_pct"] = 100 * (m.mki67 >= 1).mean() if len(m) else np.nan

# ---- MSI per core: interior mean, split-half halves ----
M = np.full((len(CORES), NM), np.nan); H1 = M.copy(); H2 = M.copy(); NB = []
for i, c in enumerate(CORES):
    z = np.load(f"{IN}/{c}.npz"); bp = z["block_px"].astype(int); v = z["vals"].astype(float)
    bx, by = bp[:, 0] - bp[:, 0].min() + 2, bp[:, 1] - bp[:, 1].min() + 2
    mask = np.zeros((by.max() + 3, bx.max() + 3), bool); mask[by, bx] = True
    dist = ndimage.distance_transform_edt(mask) * BLOCK_UM; inner = dist[by, bx] >= EDGE_UM
    chk = ((bx // 5 + by // 5) % 2 == 0)
    M[i] = np.nanmean(v[inner], 0); H1[i] = np.nanmean(v[inner & chk], 0); H2[i] = np.nanmean(v[inner & ~chk], 0); NB.append(int(inner.sum()))
C["msi_interior_blocks"] = NB
rel = np.array([spearmanr(H1[:, j], H2[:, j]).statistic for j in range(NM)])
meta["between_core_reliability"] = rel; tested = np.where(rel >= REL_MIN)[0]

# ---- statistics ----
k = C.imc_ki67pos_pct.values.astype(float); xk = C.xen_mki67pos_malignant_pct.values.astype(float)
okx = np.isfinite(xk)
pats = sorted(pat.unique()); core_idx = {p: CORES.index(f"{p}_Core") for p in pats}; edge_idx = {p: CORES.index(f"{p}_Edge") for p in pats}
def perm_k():
    sh = rng.permutation(pats); kk = np.empty_like(k)
    for a, b in zip(pats, sh): kk[core_idx[a]] = k[core_idx[b]]; kk[edge_idx[a]] = k[edge_idx[b]]
    return kk
PK = np.array([perm_k() for _ in range(NPERM)]); PKr = np.apply_along_axis(rankdata, 1, PK)
def rho_rows(vec_r, mat_r):                                                   # Spearman via Pearson of ranks
    a = vec_r - vec_r.mean(); b = mat_r - mat_r.mean(1, keepdims=True); return (b @ a) / (np.sqrt((b ** 2).sum(1)) * np.sqrt((a ** 2).sum()))
cov = np.column_stack((rankdata(C.xen_malignant_pct.values[okx]), rankdata(C.imc_nuclei_per_mm2.values[okx]), np.ones(okx.sum())))
def resid(y): b, *_ = np.linalg.lstsq(cov, y, rcond=None); return y - cov @ b
dk = np.array([k[core_idx[p]] - k[edge_idx[p]] for p in pats])
rows = []
for j in range(NM):
    m = M[:, j]
    if not np.isfinite(m).all(): continue
    mr = rankdata(m); r = spearmanr(k, m).statistic
    pnull = rho_rows(mr, PKr) if j in tested else None
    rows.append({"j": j, "rho_imc_ki67": r, "perm_p": (1 + np.sum(np.abs(pnull) >= abs(r))) / (NPERM + 1) if pnull is not None else np.nan,
                 "rho_xenium_mki67": spearmanr(xk[okx], m[okx]).statistic,
                 "partial_rho_imc_ki67": spearmanr(resid(rankdata(k[okx])), resid(rankdata(m[okx]))).statistic,
                 "rho_core_minus_edge": spearmanr(dk, [m[core_idx[p]] - m[edge_idx[p]] for p in pats]).statistic,
                 "rho_malignant_pct": spearmanr(C.xen_malignant_pct.values[okx], m[okx]).statistic,
                 "rho_nuclear_density": spearmanr(C.imc_nuclei_per_mm2.values, m).statistic})
S = pd.DataFrame(rows).set_index("j"); S = meta.set_index("j")[["mz", "name", "formula", "between_core_reliability"]].join(S, how="inner")
S["tested"] = S.between_core_reliability >= REL_MIN
t = S[S.tested].perm_p.values; o = np.argsort(t); q = np.empty_like(t); n = len(t)
q[o] = np.minimum.accumulate((t[o] * n / np.arange(1, n + 1))[::-1])[::-1]; S.loc[S.tested, "fdr"] = np.minimum(q, 1)
os.makedirs(f"{OUT}/figures")
C.to_csv(f"{OUT}/cores.tsv", sep="\t"); S.to_csv(f"{OUT}/metabolites_core_level.tsv", sep="\t")
pd.DataFrame(M, index=CORES, columns=meta.mz.round(4)).to_csv(f"{OUT}/msi_core_means.tsv.gz", sep="\t", compression="gzip")
json.dump({"step": "core-level IMC Ki67 vs MSI", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "cores": CORES, "edge_exclusion_um": EDGE_UM,
           "reliability_min": REL_MIN, "n_tested": int(S.tested.sum()), "n_perm": NPERM,
           "imc_vs_xenium_spearman": float(spearmanr(k[okx], xk[okx]).statistic)}, open(f"{OUT}/manifest.json", "w"), indent=1)

# ---- figures ----
plt.rcParams.update({"font.size": 16})
T = S[S.tested].sort_values("perm_p"); top = T.head(6)
fig, ax = plt.subplots(2, 3, figsize=(21, 13))
for a, (j, rr) in zip(ax.ravel(), top.iterrows()):
    m = M[:, j]
    for i, c in enumerate(CORES):
        a.scatter(k[i], m[i], s=110, color="tab:red" if side[c] == "Core" else "tab:blue", zorder=3)
        a.annotate(c.replace("_Core", "C").replace("_Edge", "E"), (k[i], m[i]), fontsize=12, xytext=(4, 3), textcoords="offset points")
    for p in pats: a.plot([k[core_idx[p]], k[edge_idx[p]]], [m[core_idx[p]], m[edge_idx[p]]], color="grey", lw=0.8, zorder=1)
    nm = rr["name"] if isinstance(rr["name"], str) and rr["name"] != "None" else ""
    a.set_title(f"m/z {rr.mz:.4f} {nm}\nrho {rr.rho_imc_ki67:.2f}, perm p {rr.perm_p:.3f}, FDR {rr.fdr:.2f}", fontsize=15)
    a.set_xlabel("IMC Ki67+ nuclei (%)"); a.set_ylabel("MSI interior mean (relative)")
fig.suptitle("Core level: IMC Ki67 vs metabolite (red = Core, blue = Edge; lines join a patient's two cores)", fontsize=18)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/top_metabolites.png", dpi=80, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(T.rho_imc_ki67, -np.log10(T.perm_p), s=40, color="grey")
sig = T[T.fdr < 0.1]; ax.scatter(sig.rho_imc_ki67, -np.log10(sig.perm_p), s=70, color="red", label="FDR < 0.1")
ax.axhline(-np.log10(0.05), color="black", ls="--", lw=1); ax.set_xlabel("Spearman rho with IMC Ki67 (18 cores)"); ax.set_ylabel("-log10 permutation p")
ax.set_title(f"{len(T)} metabolites with reliable core means"); ax.legend()
fig.savefig(f"{OUT}/figures/volcano.png", dpi=90, bbox_inches="tight"); plt.close(fig)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(C.round(1).to_string()); print("IMC vs Xenium across cores rho", round(float(spearmanr(k[okx], xk[okx]).statistic), 2))
print("tested metabolites", int(S.tested.sum()), "of", len(S), "; FDR<0.1:", int((S.fdr < 0.1).sum()), "; perm p<0.05:", int((S.perm_p < 0.05).sum()))
print(T.head(15)[["mz", "name", "between_core_reliability", "rho_imc_ki67", "perm_p", "fdr", "rho_xenium_mki67", "partial_rho_imc_ki67", "rho_core_minus_edge", "rho_malignant_pct", "rho_nuclear_density"]].round(3).to_string())
print(S.loc[(S.mz - 143.0711).abs().idxmin(), ["mz", "name", "between_core_reliability", "rho_imc_ki67", "perm_p", "rho_xenium_mki67"]])
