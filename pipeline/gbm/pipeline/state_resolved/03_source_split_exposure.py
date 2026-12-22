"""Macrophage TGFBI / TREM2 / APOE vs TGFB2 exposure split by the source tumour state, plus a descriptive summary of exposure by source
state (analysis rules fixed before this script was run).
Recipients: macrophage-like cells in the 10 ROIs of Fig 6d (tgfb manifest rois_C).  Exposure = QV >= 20 TGFB2 transcripts assigned to other
labelled malignant cells within 50 um of the recipient centroid, per mm2 (tgfb/01 section B), split into MES-like and other malignant sources;
the sum must equal exp_TGFB2_malignant_r50.  Both in 10^3 transcripts / mm2, untransformed.
Per patient OLS: gene ~ exp_MES + exp_nonMES + log(total counts) [+ ROI intercepts]; sensitivity adds fmal_r50 + dens_r50.
Evaluable (decided before outcomes): >= 20% of the patient's macrophages with >= 1 MES-source and >= 20% with >= 1 non-MES-source transcript,
and |Pearson r| of the ROI-centred exposures < 0.8.  Contrast beta_MES - beta_nonMES; positive count; paired t across evaluable patients;
BH over TGFBI / TREM2 / APOE.  10 reference genes descriptive.  Outcome: ln(1 + CP10k), whole-cell counts of qc_cluster/gbm_qc_clustered.h5ad.
Output: output/v1/6_4_source_split/"""
import json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, pyarrow.dataset as ds
from scipy.spatial import cKDTree
from scipy.stats import ttest_1samp, pearsonr
from statsmodels.stats.multitest import multipletests
from common import ROOT, PIPE, STATES, REF, outdir, manifest
CU, MAN = PIPE / "tgfb/output/v1/cells.tsv.gz", PIPE / "tgfb/output/v1/manifest.json"
H5Q, H5A, TX = PIPE / "qc_cluster/gbm_qc_clustered.h5ad", PIPE / "annotate/output/v1/gbm_annotated.h5ad", ROOT / "Xenium Dataset/transcripts.parquet"
PRIMARY = ["TGFBI", "TREM2", "APOE"]; GENES = PRIMARY + REF; R = 50.0; AREA = np.pi * R ** 2 * 1e-6
c = pd.read_csv(CU, sep="\t", index_col=0, keep_default_na=False); ROIS = json.load(open(MAN))["rois_C"]
m = c[(c.group == "macrophage-like") & c.roi.isin(ROIS)].copy(); assert len(m) == 6119 and m.patient.nunique() == 7
mal = c[c.call == "malignant"]
obs = ad.read_h5ad(H5A, backed="r").obs[["x_centroid", "y_centroid"]]; xy = obs.loc[m.index]
tx = ds.dataset(TX).to_table(columns=["cell_id", "x_location", "y_location", "qv", "feature_name"],
                             filter=(ds.field("feature_name") == "TGFB2") & (ds.field("qv") >= 20)).to_pandas()
tx = tx[tx.cell_id.isin(mal.index)].copy(); tx["roi"] = tx.cell_id.map(mal.roi); tx["state"] = tx.cell_id.map(mal.group)
for roi, q in m.groupby("roi"):
    z = tx[tx.roi == roi]; p = xy.loc[q.index].to_numpy()
    for s in STATES:
        src = z[z.state == s]
        n = cKDTree(src[["x_location", "y_location"]].to_numpy()).query_ball_point(p, R, return_length=True) if len(src) else np.zeros(len(q))
        m.loc[q.index, "n_" + s] = n
m["n_MES"] = m["n_MES-like"]; m["n_nonMES"] = m[["n_AC-like", "n_OPC-like", "n_NPC-like"]].sum(1)
assert np.allclose((m.n_MES + m.n_nonMES) / AREA, m.exp_TGFB2_malignant_r50, rtol=1e-6, atol=1e-6), "split does not reproduce the Fig 6 exposure"
m["eMES"], m["eNon"] = m.n_MES / AREA / 1e3, m.n_nonMES / AREA / 1e3
for s in STATES: m["e_" + s] = m["n_" + s] / AREA / 1e3
x = ad.read_h5ad(H5Q); vn = list(x.var_names); pos = x.obs_names.get_indexer(m.index); assert (pos >= 0).all()
Cm = sp.csr_matrix(x.layers["counts"])[pos]; tot = np.asarray(Cm.sum(1)).ravel(); assert np.allclose(tot, m.tot.values)
Y = pd.DataFrame({g: np.log1p(np.asarray(Cm[:, vn.index(g)].todense()).ravel() / tot * 1e4) for g in GENES}, index=m.index); del x, Cm
m["log_tot"] = np.log(m.tot)
# evaluability (no outcome used)
EV = []
for pat, q in m.groupby("patient"):
    cm = q[["eMES", "eNon"]] - q.groupby("roi")[["eMES", "eNon"]].transform("mean")
    r = pearsonr(cm.eMES, cm.eNon)[0]; fm, fn = (q.n_MES > 0).mean(), (q.n_nonMES > 0).mean()
    EV.append(dict(patient=pat, macrophages=len(q), rois=q.roi.nunique(), frac_with_MES_source=fm, frac_with_nonMES_source=fn, r_centred=r,
                   evaluable=bool(fm >= .2 and fn >= .2 and abs(r) < .8)))
EV = pd.DataFrame(EV).set_index("patient"); ok = EV.index[EV.evaluable]
rows = []
for model, cov in [("main", ["log_tot"]), ("sensitivity", ["log_tot", "fmal_r50", "dens_r50"])]:
    for pat in ok:
        q = m[m.patient == pat]; X = q[["eMES", "eNon"] + cov].copy()
        for r_ in sorted(q.roi.unique())[1:]: X["roi_" + r_] = (q.roi == r_).astype(float)
        X.insert(0, "const", 1.0); B = np.linalg.lstsq(X.to_numpy(float), Y.loc[q.index, GENES].to_numpy(float), rcond=None)[0]; cols = list(X.columns)
        for gi, g in enumerate(GENES):
            rows.append(dict(model=model, patient=pat, gene=g, b_MES=B[cols.index("eMES"), gi], b_nonMES=B[cols.index("eNon"), gi]))
C = pd.DataFrame(rows); C["contrast"] = C.b_MES - C.b_nonMES
S = []
for (model, g), q in C.groupby(["model", "gene"], sort=False):
    S.append(dict(model=model, gene=g, set="primary" if g in PRIMARY else "reference", patients=len(q), contrast_positive=int((q.contrast > 0).sum()),
                  mean_contrast=q.contrast.mean(), p_paired_t=ttest_1samp(q.contrast, 0).pvalue, b_MES_positive=int((q.b_MES > 0).sum()), mean_b_MES=q.b_MES.mean(),
                  b_nonMES_positive=int((q.b_nonMES > 0).sum()), mean_b_nonMES=q.b_nonMES.mean()))
S = pd.DataFrame(S)
for model in ["main", "sensitivity"]:
    k = (S.model == model) & (S.set == "primary"); S.loc[k, "bh_q"] = multipletests(S.loc[k, "p_paired_t"], method="fdr_bh")[1]
# descriptive: exposure by source state, per patient and region (all 7 patients)
X6 = m.groupby(["patient", "side"])[["e_" + s for s in STATES]].mean(); X6["total"] = X6.sum(1)
for s in STATES: X6["share_" + s] = X6["e_" + s] / X6.total
D = outdir("6_4_source_split")
m[["patient", "roi", "side", "tot", "n_MES", "n_nonMES"] + ["n_" + s for s in STATES] + ["eMES", "eNon", "fmal_r50", "dens_r50"]].to_csv(D / "macrophages.tsv.gz", sep="\t", float_format="%.5g")
EV.to_csv(D / "evaluability.tsv", sep="\t", float_format="%.4f"); C.to_csv(D / "patient_coefficients.tsv", sep="\t", index=False, float_format="%.5g")
S.to_csv(D / "summary.tsv", sep="\t", index=False, float_format="%.5g"); X6.to_csv(D / "exposure_by_source_state.tsv", sep="\t", float_format="%.5g")
manifest(D, [CU, MAN, H5Q, H5A, TX], __file__, {"radius_um": R, "unit": "10^3 transcripts per mm2", "outcome": "ln(1 + CP10k)", "evaluable_patients": list(ok)})
pd.set_option("display.width", 250)
print(EV.round(3).to_string()); print(C[C.gene.isin(PRIMARY)].round(4).to_string(index=False)); print(S[S.set == "primary"].round(4).to_string(index=False))
print(S[(S.set == "reference") & (S.model == "main")][["gene", "contrast_positive", "mean_contrast"]].round(3).to_string(index=False))
print(X6.round(3).to_string())
