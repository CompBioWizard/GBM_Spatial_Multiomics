#!/usr/bin/env python3
"""C covariate-adjusted per-patient betas (high vs low; MG and tumour-RNA scores, depth, ROI), E H&E morphology, F link-back of macrophage
genes to MES / AC candidate exposures (as in the tgfbi_neighbour_de candidate models, plus source RNA totals).
E: per ROI median of each feature, high minus low, averaged per patient; Wilcoxon where >= 5 patients.  F: per patient OLS with ROI terms;
a source is reportable if >= 20% of the patient's macrophages have a neighbour of that state and VIF < 10; one-sample t where >= 5 patients,
BH over the family.  Output: output/v1/cell_models/."""
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp
from scipy import stats
B = Path(__file__).resolve().parent; PIPE = B.parent; P = B / "output/v1/prepared"; OUT = B / "output/v1/cell_models"; OUT.mkdir(exist_ok=False)
a = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad", backed="r"); genes = list(a.var_names); tg = genes.index("TGFBI")
C = pd.read_csv(P / "cells.tsv.gz", sep="\t"); Xm = sp.load_npz(P / "cell_counts.npz").tocsc()
# ---------------- C
def ols(Xd, y):
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None); return b
beta, amean = {}, {}
for pat, q in C.groupby("patient"):
    ix = q.index.to_numpy(); lib = q.lib_ex_tgfbi.to_numpy(float)
    D = np.column_stack([(q.group_matched == "high").astype(float), q.mg_score, q.tumour_score, np.log(q.depth_ex_tgfbi.clip(lower=1)),
                         pd.get_dummies(q["sample"]).astype(float).to_numpy()])
    Y = np.log1p(Xm[ix].toarray() / lib[:, None] * 1e4)
    Bm = np.linalg.lstsq(D, Y, rcond=None)[0]; beta[pat] = Bm[0]; amean[pat] = Y.mean(axis=0)
Bt = pd.DataFrame(beta, index=genes).drop(index="TGFBI"); Bt.to_csv(OUT / "C_patient_betas.tsv", sep="\t")
pd.DataFrame(amean, index=genes).drop(index="TGFBI").mean(axis=1).rename("Amean").to_csv(OUT / "C_amean.tsv", sep="\t")
# ---------------- E
F = ["area_um2", "circularity", "eccentricity", "solidity", "hema_mean"]; Cm = C.dropna(subset=["area_um2"]).copy(); Cm["area_um2"] = np.log(Cm.area_um2)
cov = C.assign(has=C.area_um2.notna()).groupby(["patient", "group_matched"]).has.mean().unstack()
roi = Cm.groupby(["patient", "sample", "group_matched"])[F].median().unstack("group_matched")
dr = pd.concat({f: roi[f]["high"] - roi[f]["low"] for f in F}, axis=1); dp = dr.groupby("patient").mean()
E = pd.DataFrame({"feature": F, "mean_diff_high_minus_low": dp.mean().values, "n_pos": (dp > 0).sum().values, "n_patients": dp.notna().sum().values,
                  "wilcoxon_p": [stats.wilcoxon(dp[f].dropna()).pvalue if dp[f].notna().sum() >= 5 else np.nan for f in F]})
E.loc[E.feature == "area_um2", "feature"] = "log_area"; E.to_csv(OUT / "E_morphology.tsv", sep="\t", index=False); dp.to_csv(OUT / "E_patient.tsv", sep="\t")
cov.to_csv(OUT / "E_coverage.tsv", sep="\t")
# ---------------- F
NB = PIPE / "tgfbi_neighbour_de/output/v1/prepared"; M = pd.read_csv(NB / "macrophages.tsv.gz", sep="\t"); Z = np.load(NB / "exposures.npz", allow_pickle=True)
assert list(Z["genes"]) == genes
pos = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str)); Xa = a.to_memory().layers["counts"].tocsr()[pos.loc[M.cell_id].to_numpy()]
totM = np.asarray(Xa.sum(axis=1)).ravel()
CAND = ["THBS1", "POSTN", "VCAM1", "ANXA1"]; OUTC = ["CD163", "GPNMB", "THBS1", "FCER1G", "ITGB2", "HLA-DQA1", "HLA-DMB", "CTSS", "CD86", "TREM2", "APOE", "TGFBI"]
OUTC = [g for g in OUTC if g in genes]
def vif(Xd, j):
    o = np.delete(Xd, j, axis=1); r = Xd[:, j] - o @ np.linalg.lstsq(o, Xd[:, j], rcond=None)[0]; tss = ((Xd[:, j] - Xd[:, j].mean()) ** 2).sum()
    return np.inf if tss == 0 else 1 / max((r ** 2).sum() / tss, 1e-12)
rows = []
for pat, q in M.groupby("patient"):
    ix = q.index.to_numpy(); covg = {s: (q[f"n_{s}_primary"] > 0).mean() for s in ["MES-like", "AC-like"]}
    Ymat = np.log1p(Xa[ix].toarray() / totM[ix][:, None] * 1e4)
    for c in CAND:
        T = {}
        for s in ["MES-like", "AC-like"]:
            Ez = Z[f"primary__{s}"][ix]; T[f"E_{s}_c"] = Ez[:, genes.index(c)]; T[f"E_{s}_TGFB2"] = Ez[:, genes.index("TGFB2")]; T[f"tot_{s}"] = Ez.sum(axis=1)
        T = pd.DataFrame(T); T = ((T - T.mean()) / T.std(ddof=0)).dropna(axis=1)
        for s in ["MES-like", "AC-like", "OPC-like", "NPC-like"]: T[f"n_{s}"] = q[f"n_{s}_primary"].to_numpy()
        T["logdepth"] = np.log(q.depth_ex_tgfbi.clip(lower=1)).to_numpy()
        R = pd.get_dummies(q["sample"]).astype(float).to_numpy(); cols = list(T.columns); Xd = np.hstack([T.to_numpy(float), R])
        for g in OUTC:
            b = np.linalg.lstsq(Xd, Ymat[:, genes.index(g)], rcond=None)[0]
            for s in ["MES-like", "AC-like"]:
                name = f"E_{s}_c"
                if name not in cols:
                    rows.append(dict(candidate=c, outcome=g, source=s, patient=pat, reportable=False, reason="no variance")); continue
                j = cols.index(name); v = vif(Xd, j); rep = covg[s] >= .2 and v < 10
                rows.append(dict(candidate=c, outcome=g, source=s, patient=pat, beta=b[j], vif=v, coverage=covg[s], reportable=rep,
                                 reason="" if rep else ("coverage<20%" if covg[s] < .2 else "VIF>=10")))
L = pd.DataFrame(rows); L.to_csv(OUT / "F_patient_betas.tsv", sep="\t", index=False)
S = []
for (c, g, s), d in L[L.reportable].groupby(["candidate", "outcome", "source"]):
    x = d.beta.to_numpy(); S.append(dict(candidate=c, outcome=g, source=s, n_patients=len(x), n_pos=int((x > 0).sum()), mean_beta=x.mean(),
                                         p_t=stats.ttest_1samp(x, 0).pvalue if len(x) >= 5 else np.nan))
S = pd.DataFrame(S); u = S.p_t.notna(); S["q_family"] = np.nan; S.loc[u, "q_family"] = stats.false_discovery_control(S.loc[u, "p_t"])
S["note"] = np.where((S.candidate == "THBS1") & (S.outcome == "THBS1"), "same gene as exposure: mixing-prone", "")
S.to_csv(OUT / "F_summary.tsv", sep="\t", index=False)
print(E.round(3).to_string()); print(cov.round(2).to_string())
print(S[S.source == "MES-like"].pivot(index="outcome", columns="candidate", values="n_pos").to_string())
