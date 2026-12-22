"""Total-exposure model: the four-source model of 16_four_source.py with the four sources summed into one exposure.
Same macrophages (6,119), outcome ln(1 + CP10k), per patient OLS gene ~ total TGFB2 exposure (10^3 transcripts / mm2) + log(total counts) [+ ROI].
Output: output/v1/6_4c_total_exposure/"""
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
from common import PIPE, OUT, STATES, REF, outdir, manifest
M4, CU, MAN, H5Q = OUT / "6_4_source_split/macrophages.tsv.gz", PIPE / "tgfb/output/v1/cells.tsv.gz", PIPE / "tgfb/output/v1/manifest.json", PIPE / "qc_cluster/gbm_qc_clustered.h5ad"
PRIMARY = ["TGFBI", "TREM2", "APOE"]; GENES = PRIMARY + REF; AREA = np.pi * 50 ** 2 * 1e-6
m = pd.read_csv(M4, sep="\t", index_col=0); assert len(m) == 6119
cu = pd.read_csv(CU, sep="\t", index_col=0, usecols=["cell_id", "exp_TGFB2_malignant_r50", "tot"], keep_default_na=False).loc[m.index]
m["e_total"] = m[[f"n_{s}" for s in STATES]].sum(1) / AREA / 1e3
assert np.allclose(m.e_total * 1e3, cu.exp_TGFB2_malignant_r50, rtol=1e-6, atol=1e-6), "total does not equal the Fig 6 exposure"
x = ad.read_h5ad(H5Q); vn = list(x.var_names); pos = x.obs_names.get_indexer(m.index); assert (pos >= 0).all()
Cm = sp.csr_matrix(x.layers["counts"])[pos]; tot = np.asarray(Cm.sum(1)).ravel(); assert np.allclose(tot, m.tot.values)
Y = pd.DataFrame({g: np.log1p(np.asarray(Cm[:, vn.index(g)].todense()).ravel() / tot * 1e4) for g in GENES}, index=m.index); del x, Cm
m["log_tot"] = np.log(m.tot); rows, diag = [], []
for pat, q in m.groupby("patient"):
    X = q[["e_total", "log_tot"]].copy()
    for r in sorted(q.roi.unique())[1:]: X["roi_" + r] = (q.roi == r).astype(float)
    X.insert(0, "const", 1.0); Xa = X.to_numpy(float); assert np.linalg.matrix_rank(Xa) == Xa.shape[1], pat
    B, *_ = np.linalg.lstsq(Xa, Y.loc[q.index].to_numpy(float), rcond=None); res = Y.loc[q.index].to_numpy(float) - Xa @ B
    se = np.sqrt(np.diag(np.linalg.pinv(Xa.T @ Xa))[1] * (res ** 2).sum(0) / (len(q) - Xa.shape[1]))
    cov = float((q.e_total > 0).mean()); rep = cov >= .2; diag.append(dict(patient=pat, n_macrophages=len(q), rois=q.roi.nunique(), coverage=cov, reported=rep,
                                                                           median_exposure=q.e_total.median()))
    if rep:
        for gi, g in enumerate(GENES): rows.append(dict(patient=pat, gene=g, beta=B[1, gi], se=se[gi]))
DG = pd.DataFrame(diag); C = pd.DataFrame(rows); S = []
for g, q in C.groupby("gene", sort=False):
    S.append(dict(gene=g, set="primary" if g in PRIMARY else "reference", patients=len(q), positive=int((q.beta > 0).sum()), mean_beta=q.beta.mean(),
                  p_t=ttest_1samp(q.beta, 0).pvalue, patient_values="; ".join(f"{p}:{v:+.3f}" for p, v in zip(q.patient, q.beta))))
S = pd.DataFrame(S); k = S.set == "primary"; S.loc[k, "bh_q"] = multipletests(S.loc[k, "p_t"], method="fdr_bh")[1]
D = outdir("6_4c_total_exposure"); DG.to_csv(D / "diagnostics.tsv", sep="\t", index=False, float_format="%.4g")
C.to_csv(D / "patient_betas.tsv", sep="\t", index=False, float_format="%.5g"); S.to_csv(D / "summary.tsv", sep="\t", index=False, float_format="%.5g")
manifest(D, [M4, CU, MAN, H5Q], __file__, {"unit": "ln(1 + CP10k) per 10^3 TGFB2 transcripts per mm2", "gate": "coverage >= 0.2"})
pd.set_option("display.width", 250); print(DG.round(3).to_string(index=False)); print(S.drop(columns="patient_values").round(3).to_string(index=False))
print(C[C.gene.isin(PRIMARY)].pivot(index="patient", columns="gene", values="beta").round(3).to_string())
