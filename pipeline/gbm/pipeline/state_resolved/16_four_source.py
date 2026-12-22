"""Four-source model of macrophage gene expression vs TGFB2 exposure (analysis rules fixed before running).
Recipients and exposures as 03_source_split_exposure.py (6,119 macrophages, 10 ROIs);
exposure = TGFB2 transcripts of AC / MES / OPC / NPC malignant cells within 50 um, 10^3 per mm2 (counts from output/v1/6_4_source_split).
Outcome ln(1 + CP10k), whole-cell counts.  Per patient OLS: gene ~ all four exposures + log(total counts) [+ ROI]; a source is reported where
>= 20% of the patient's macrophages have >= 1 transcript from it and its VIF < 10.  One-sample t where >= 5 patients; BH over tested
source x gene combinations; source differences only where both sources are reportable (descriptive).  Output: output/v1/6_4b_four_source/"""
from itertools import combinations
import json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
from common import PIPE, OUT, STATES, REF, outdir, manifest
M4, CU, MAN, H5Q = OUT / "6_4_source_split/macrophages.tsv.gz", PIPE / "tgfb/output/v1/cells.tsv.gz", PIPE / "tgfb/output/v1/manifest.json", PIPE / "qc_cluster/gbm_qc_clustered.h5ad"
PRIMARY = ["TGFBI", "TREM2", "APOE"]; GENES = PRIMARY + REF; SH = [s.split("-")[0] for s in STATES]; AREA = np.pi * 50 ** 2 * 1e-6
m = pd.read_csv(M4, sep="\t", index_col=0); assert len(m) == 6119
cu = pd.read_csv(CU, sep="\t", index_col=0, usecols=["cell_id", "exp_TGFB2_malignant_r50", "tot"], keep_default_na=False).loc[m.index]
assert np.allclose(m[[f"n_{s}" for s in STATES]].sum(1) / AREA, cu.exp_TGFB2_malignant_r50, rtol=1e-6, atol=1e-6), "four sources do not sum to the Fig 6 exposure"
for s, f in zip(SH, STATES): m["e_" + s] = m["n_" + f] / AREA / 1e3
x = ad.read_h5ad(H5Q); vn = list(x.var_names); pos = x.obs_names.get_indexer(m.index); assert (pos >= 0).all()
Cm = sp.csr_matrix(x.layers["counts"])[pos]; tot = np.asarray(Cm.sum(1)).ravel(); assert np.allclose(tot, m.tot.values)
Y = pd.DataFrame({g: np.log1p(np.asarray(Cm[:, vn.index(g)].todense()).ravel() / tot * 1e4) for g in GENES}, index=m.index); del x, Cm
m["log_tot"] = np.log(m.tot)
rows, pairs, diag = [], [], []
for pat, q in m.groupby("patient"):
    inmodel = [s for s in SH if q["e_" + s].std() > 0]
    X = q[["e_" + s for s in inmodel] + ["log_tot"]].copy()
    for r in sorted(q.roi.unique())[1:]: X["roi_" + r] = (q.roi == r).astype(float)
    X.insert(0, "const", 1.0); Xa = X.to_numpy(float); assert np.linalg.matrix_rank(Xa) == Xa.shape[1], pat
    cols = list(X.columns); B = np.linalg.lstsq(Xa, Y.loc[q.index].to_numpy(float), rcond=None)[0]
    for s in SH:
        cov = float((q["n_" + STATES[SH.index(s)]] > 0).mean()); vif = np.nan
        if s in inmodel:
            j = cols.index("e_" + s); others = np.delete(Xa, j, axis=1); xj = Xa[:, j]
            res = xj - others @ np.linalg.lstsq(others, xj, rcond=None)[0]; vif = float(((xj - xj.mean()) ** 2).sum() / (res ** 2).sum())
        rep = bool(s in inmodel and cov >= .2 and vif < 10)
        diag.append(dict(patient=pat, source=s, in_model=s in inmodel, coverage=cov, vif=vif, reported=rep))
        if rep:
            for gi, g in enumerate(GENES): rows.append(dict(patient=pat, source=s, gene=g, beta=B[cols.index("e_" + s), gi]))
DG = pd.DataFrame(diag); C = pd.DataFrame(rows)
rep = DG[DG.reported].groupby("patient").source.apply(list).to_dict()
for pat, srcs in rep.items():
    q = C[C.patient == pat].set_index(["source", "gene"]).beta
    for a, b in combinations(SH, 2):
        if a in srcs and b in srcs:
            for g in GENES: pairs.append(dict(patient=pat, pair=f"{a}-{b}", gene=g, diff=q[(a, g)] - q[(b, g)]))
PR = pd.DataFrame(pairs); S = []
for (s, g), q in C.groupby(["source", "gene"], sort=False):
    S.append(dict(source=s, gene=g, set="primary" if g in PRIMARY else "reference", patients=len(q), positive=int((q.beta > 0).sum()), mean_beta=q.beta.mean(),
                  p_t=ttest_1samp(q.beta, 0).pvalue if len(q) >= 5 else np.nan, patient_values="; ".join(f"{p}:{v:+.3f}" for p, v in zip(q.patient, q.beta))))
S = pd.DataFrame(S); k = (S.set == "primary") & S.p_t.notna(); S.loc[k, "bh_q"] = multipletests(S.loc[k, "p_t"], method="fdr_bh")[1]
PS = PR.groupby(["pair", "gene"], sort=False).agg(patients=("diff", "size"), positive=("diff", lambda v: int((v > 0).sum())), mean_diff=("diff", "mean")).reset_index()
D = outdir("6_4b_four_source"); DG.to_csv(D / "diagnostics.tsv", sep="\t", index=False, float_format="%.4g"); C.to_csv(D / "patient_betas.tsv", sep="\t", index=False, float_format="%.5g")
S.to_csv(D / "summary.tsv", sep="\t", index=False, float_format="%.5g"); PR.to_csv(D / "pairs_patient.tsv", sep="\t", index=False, float_format="%.5g")
PS.to_csv(D / "pairs_summary.tsv", sep="\t", index=False, float_format="%.5g")
manifest(D, [M4, CU, MAN, H5Q], __file__, {"unit": "ln(1 + CP10k) per 10^3 TGFB2 transcripts per mm2", "gates": "coverage >= 0.2 and VIF < 10"})
pd.set_option("display.width", 250); print(DG.pivot(index="patient", columns="source", values=["coverage", "vif", "reported"]).round(2).to_string())
print(S[S.set == "primary"].drop(columns="set").round(3).to_string(index=False)); print(PS[PS.gene.isin(PRIMARY)].round(3).to_string(index=False))
