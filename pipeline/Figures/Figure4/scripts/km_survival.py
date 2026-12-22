"""Figure 4 survival as Kaplan-Meier curves, high vs low expression of one gene per glioma type.  Rules fixed before drawing:
Same cohorts, patients and filters as the forest plot (panel_b_survival.py):
  RGS16    Glioblastoma IDH-wt: TCGA U133A + CGGA 693 + CGGA 325 (gbm/pipeline/survival/meta_lib.cohorts)
  SERPINA3 Oligodendroglioma IDH-mut 1p/19q-codel: TCGA LGG (IDHmut-codel) + CGGA 693 / 325 (idhm_de 05 / 07 definitions)
  SFRP2    Astrocytoma IDH-mut non-codel (exploratory): TCGA LGG (IDHmut-non-codel) + CGGA 693 / 325 (A / AA, non-codel)
Groups: high vs low = above vs at-or-below the median expression WITHIN each cohort (platforms differ), then cohorts pooled for the curve.
Time in years (CGGA OS days / 365.25; TCGA months / 12).  Text: high-vs-low HR from a Cox model stratified by cohort with age and sex
(descriptive, dichotomised); the pre-specified result stays the continuous pooled HR per SD (forest plot, FDR) and is quoted under it.
Output: drafts/km_survival.{png,pdf} (183 x 44 mm) and data/km_groups.tsv"""
import os
import io, sys
import numpy as np, pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.environ["GBM_ROOT"]; FIG = f"{ROOT}/Figures/Figure4"
sys.path.insert(0, f"{ROOT}/gbm/pipeline/survival"); import meta_lib
CG = f"{ROOT}/refs/external_datasets/cgga"; TCX = f"{ROOT}/refs/external_datasets/tcga_lgg/xena_20261008/HiSeqV2.gz"; TC = f"{ROOT}/refs/external_datasets/tcga_gbm/cbioportal_20261005"
CC = {"GBM": "#333333", "AA": "#d4a017", "Oligo": "#2a9d8f"}; NAME = {"GBM": "Glioblastoma", "AA": "Astrocytoma", "Oligo": "Oligodendroglioma"}
def gbm(gene):
    out = []
    for name, X, cl in meta_lib.cohorts():
        v = X.loc[gene].astype(float).values; T = cl["T"].values / (12 if name.startswith("TCGA") else 365.25)
        out.append(pd.DataFrame({"cohort": name, "T": T, "E": cl["E"].values, "age10": cl.age.values / 10, "male": cl.male.values, "x": v}))
    return pd.concat(out)
def idhm(gene, cohort):
    out = []
    for ds in ["693", "325"]:
        t = open(f"{CG}/CGGA.mRNAseq_{ds}_clinical.20200506.txt", encoding="latin-1").read().replace("\r\n", "\n").replace("\r", "\n")
        c = pd.read_csv(io.StringIO(t), sep="\t").set_index("CGGA_ID"); c = c[(c.PRS_type == "Primary") & (c.IDH_mutation_status == "Mutant")]
        c = c[c.Histology.isin(["A", "AA"]) & (c["1p19q_codeletion_status"] == "Non-codel")] if cohort == "aa" else c[c["1p19q_codeletion_status"] == "Codel"]
        c = c.dropna(subset=["OS", "Censor (alive=0; dead=1)", "Age", "Gender", "Grade"]); c = c[c.OS > 0]
        E = pd.read_csv(f"{CG}/CGGA.mRNAseq_{ds}.RSEM-genes.20200506.txt", sep="\t", index_col=0); ids = [i for i in c.index if i in E.columns]; c = c.loc[ids]
        out.append(pd.DataFrame({"cohort": f"CGGA_{ds}", "T": c.OS.values / 365.25, "E": c["Censor (alive=0; dead=1)"].astype(int).values, "age10": c.Age.values / 10,
                                 "male": c.Gender.astype(str).str.strip().str.lower().map({"male": 1, "female": 0}).values, "x": np.log2(E.loc[gene, ids].astype(float).values + 1)}))
    X = pd.read_csv(TCX, sep="\t", index_col=0); X = X.loc[:, X.columns.str[13:15] == "01"]; X.columns = X.columns.str[:12]; X = X.loc[:, ~X.columns.duplicated()]
    pt = pd.read_csv(f"{TC}/clinical_lgggbm_tcga_pub_patient.tsv", sep="\t").set_index("patientId")
    sm = pd.read_csv(f"{TC}/clinical_lgggbm_tcga_pub_sample.tsv", sep="\t"); sm = sm[sm.sampleId.str.endswith("-01")].drop_duplicates("patientId").set_index("patientId")
    cl = pd.DataFrame({"T": pt.OS_MONTHS, "E": pt.OS_STATUS.astype(str).str.startswith("1").astype(int), "age10": pt.AGE / 10, "male": (pt.SEX.astype(str).str.lower() == "male").astype(int),
                       "study": pt.STUDY, "subtype": sm.IDH_CODEL_SUBTYPE.reindex(pt.index)})
    cl = cl[(cl.study == "Brain Lower Grade Glioma") & (cl["T"] > 0)].dropna(subset=["T", "age10", "male"])
    c = cl[cl.subtype == {"aa": "IDHmut-non-codel", "oligo": "IDHmut-codel"}[cohort]]; ids = [i for i in c.index if i in X.columns]; c = c.loc[ids]
    out.append(pd.DataFrame({"cohort": "TCGA_LGG", "T": c["T"].values / 12, "E": c["E"].values, "age10": c.age10.values, "male": c.male.values, "x": X.loc[gene, ids].astype(float).values}))
    return pd.concat(out)
def pre():
    P = {"RGS16": pd.read_csv(f"{ROOT}/gbm/pipeline/survival/output/v2_deseq2_main/survival.tsv", sep="\t").set_index("gene").loc["RGS16"]}
    for g, d in [("SERPINA3", "oligo"), ("SFRP2", "aa")]:
        M = pd.read_csv(f"{ROOT}/idhm_de/output/{d}/survival_with_tcga.tsv", sep="\t"); P[g] = M[(M.model == "age_sex") & (M.gene == g)].iloc[0]
    return P
if __name__ == "__main__":
    PANELS = [("RGS16", "GBM", gbm("RGS16"), 5), ("SERPINA3", "Oligo", idhm("SERPINA3", "oligo"), 15), ("SFRP2", "AA", idhm("SFRP2", "aa"), 12)]
    PRE = {"RGS16": pd.read_csv(f"{ROOT}/gbm/pipeline/survival/output/v2_deseq2_main/survival.tsv", sep="\t").set_index("gene").loc["RGS16"]}
    for g, d in [("SERPINA3", "oligo"), ("SFRP2", "aa")]:
        M = pd.read_csv(f"{ROOT}/idhm_de/output/{d}/survival_with_tcga.tsv", sep="\t"); PRE[g] = M[(M.model == "age_sex") & (M.gene == g)].iloc[0]
    plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
    WMM, HMM = 183, 44; fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4)); rows = []
    for k, (gene, c, D, tmax) in enumerate(PANELS):
        D = D.dropna(subset=["T", "E", "x", "age10", "male"]).copy(); D["high"] = D.groupby("cohort").x.transform(lambda v: (v > v.median()).astype(int))
        cox = CoxPHFitter().fit(D[["T", "E", "high", "age10", "male", "cohort"]], "T", "E", strata=["cohort"]).summary.loc["high"]
        ax = fig.add_axes([(12 + k * 60) / WMM, 8 / HMM, 44 / WMM, 30 / HMM])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for hi, col, ls, lab in ((0, "0.6", "-", "Low"), (1, CC[c], "-", "High")):
            q = D[D.high == hi]; km = KaplanMeierFitter().fit(q["T"], q["E"]); sf = km.survival_function_
            ax.step(sf.index, sf.iloc[:, 0], where="post", color=col, lw=1.0, ls=ls, label=f"{lab} {gene} (n = {len(q)})")
            cens = q[(q.E == 0) & (q["T"] <= tmax)]["T"]; ax.scatter(cens, km.predict(cens), marker="|", s=6, color=col, lw=.5)
        ax.set_xlim(0, tmax); ax.set_ylim(0, 1.02); ax.tick_params(labelsize=5.5, length=1.5, pad=1); ax.set_xlabel("Years", fontsize=6, labelpad=1)
        if k == 0: ax.set_ylabel("Overall survival", fontsize=6, labelpad=1)
        ax.legend(loc="upper right", fontsize=5.2, frameon=False, handlelength=1.2, borderaxespad=0)
        P = PRE[gene]
        ax.text(.03, .04, f"High vs low HR {np.exp(cox['coef']):.2f}, P = {cox['p']:.2g}\nPer SD HR {P.HR:.2f}, FDR {P.FDR:.3f}", transform=ax.transAxes, fontsize=5.2, va="bottom")
        fig.text((12 + k * 60) / WMM, (HMM - 3) / HMM, NAME[c] + ("  " if c != "AA" else "  "), fontsize=6.5, fontweight="bold", color=CC[c], va="center")
        fig.text((12 + k * 60 + {"GBM": 17.5, "Oligo": 23.5, "AA": 16.5}[c]) / WMM, (HMM - 3) / HMM, gene + (" (exploratory)" if c == "AA" else ""), fontsize=6.5, fontweight="bold", style="italic", color=CC[c], va="center")
        rows.append(dict(gene=gene, cancer=c, n=len(D), events=int(D.E.sum()), n_high=int(D.high.sum()), cohorts=D.cohort.nunique(), HR_high_vs_low=np.exp(cox["coef"]), P=cox["p"]))
    for ext in ("png", "pdf"): fig.savefig(f"{FIG}/drafts/km_survival.{ext}", dpi=600)
    R = pd.DataFrame(rows); R.to_csv(f"{FIG}/data/km_groups.tsv", sep="\t", index=False, float_format="%.4g"); print(R.round(3).to_string(index=False))
