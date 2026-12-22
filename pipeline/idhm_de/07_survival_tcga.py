"""Step 7: add TCGA-LGG to the survival analysis of the AA / Oligo DE genes.

Analysis rules were fixed before the analysis was run; the CGGA-only outputs of 05_survival.py are not modified.
TCGA-LGG: expression = Xena HiSeqV2 (log2(RSEM norm + 1); downloaded by 06_download_tcga_lgg.py), primary tumour samples (-01), one per patient.
  Old gene symbols in that file are mapped (HILPDA=C7orf68, LAMP5=C20orf103, TESPA1=KIAA0748, MYRF=C11orf9, CEMIP=KIAA1199, CEMIP2=TMEM2,
  BRINP3=FAM5C, TENM1=ODZ1, NWD2=KIAA1239, PTCHD4=C6orf138, TBXT=T); TMIGD3 is not mapped (ADORA3 locus, ambiguous).
  Clinical = Ceccarelli 2016 table stored locally (lgggbm_tcga_pub): STUDY 'Brain Lower Grade Glioma', OS_MONTHS > 0, OS_STATUS, AGE, SEX, GRADE.
  aa = IDH_CODEL_SUBTYPE 'IDHmut-non-codel'; oligo = 'IDHmut-codel' (molecular definition; CGGA uses the definition of 05_survival.py).
Model (as in 05_survival.py and the GBM analysis): Cox OS ~ z(expression) + age (per 10 years) + male; sensitivity model adds grade (G3 vs G2).
Meta-analysis: inverse-variance fixed effect over TCGA_LGG + CGGA_693 + CGGA_325 (per-cohort CGGA rows read from survival_per_cohort.tsv
written by 05_survival.py); BH over the genes of that cohort; associated = meta FDR < 0.05.  The TCGA-only result per gene is also reported.
Additional analyses (specified before the final run):
  (a) TCGA-only BH FDR within the genes of the cohort (column FDR_TCGA_within_family);
  (b) proportional-hazards check (lifelines rank-time Schoenfeld test of the expression term) per dataset for genes with meta FDR < 0.05;
  (c) purity sensitivity, TCGA only: the same Cox model + ABSOLUTE purity (PURITY_ABSOLUTE, Ceccarelli table), and Spearman correlation of
      expression with ABSOLUTE purity.  Descriptive only; it does not change the main rule.
Outputs: output/<cohort>/survival_tcga_lgg_per_gene.tsv, survival_with_tcga.tsv, survival_tcga_sets.txt, survival_ph_check.tsv,
         survival_tcga_purity.tsv"""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
from common import HERE, ROOT
ALIAS = {"HILPDA": "C7orf68", "LAMP5": "C20orf103", "TESPA1": "KIAA0748", "MYRF": "C11orf9", "CEMIP": "KIAA1199", "CEMIP2": "TMEM2",
         "BRINP3": "FAM5C", "TENM1": "ODZ1", "NWD2": "KIAA1239", "PTCHD4": "C6orf138", "TBXT": "T"}
SUB = {"aa": "IDHmut-non-codel", "oligo": "IDHmut-codel"}
TC = ROOT / "refs/external_datasets/tcga_gbm/cbioportal_20261005"
X = pd.read_csv(ROOT / "refs/external_datasets/tcga_lgg/xena_20261008/HiSeqV2.gz", sep="\t", index_col=0)
X = X.loc[:, X.columns.str[13:15] == "01"]; X.columns = X.columns.str[:12]; X = X.loc[:, ~X.columns.duplicated()]
pt = pd.read_csv(TC / "clinical_lgggbm_tcga_pub_patient.tsv", sep="\t").set_index("patientId")
sm = pd.read_csv(TC / "clinical_lgggbm_tcga_pub_sample.tsv", sep="\t"); sm = sm[sm.sampleId.str.endswith("-01")].drop_duplicates("patientId").set_index("patientId")
cl = pd.DataFrame({"T": pt.OS_MONTHS, "E": pt.OS_STATUS.astype(str).str.startswith("1").astype(int), "age10": pt.AGE / 10,
                   "male": (pt.SEX.astype(str).str.lower() == "male").astype(int), "study": pt.STUDY,
                   "subtype": sm.IDH_CODEL_SUBTYPE.reindex(pt.index), "purity": sm.PURITY_ABSOLUTE.reindex(pt.index), "grade3": (sm.GRADE.reindex(pt.index) == "G3").astype(float).where(sm.GRADE.reindex(pt.index).isin(["G2", "G3"]))})
cl = cl[(cl.study == "Brain Lower Grade Glioma") & (cl["T"] > 0)].dropna(subset=["T", "age10", "male"])
def meta(P):
    M = []
    for g, q in P.groupby("gene"):
        w = 1 / q.SE ** 2; b = (w * q.logHR).sum() / w.sum(); se = 1 / np.sqrt(w.sum()); Q = (w * (q.logHR - b) ** 2).sum(); dfq = len(q) - 1
        M.append({"gene": g, "cohorts": len(q), "events": int(q.events.sum()), "HR": np.exp(b), "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
                  "P": 2 * norm.sf(abs(b / se)), "I2": max(0.0, (Q - dfq) / Q) if (Q > 0 and dfq > 0) else 0.0,
                  "same_direction_all": bool((np.sign(q.logHR) == np.sign(b)).all()), **{f"HR_{r.cohort}": r.HR for r in q.itertuples()}, **{f"P_{r.cohort}": r.P for r in q.itertuples()}})
    M = pd.DataFrame(M); M["FDR"] = multipletests(M.P, method="fdr_bh")[1]; M["associated"] = M.FDR < 0.05; return M
pd.set_option("display.width", 250)
for cohort in ["aa", "oligo"]:
    O = HERE / "output" / cohort; D = pd.read_csv(O / "de_genes.tsv", sep="\t"); genes = sorted(D.gene.unique())
    c = cl[cl.subtype == SUB[cohort]]; ids = [i for i in c.index if i in X.columns]; c = c.loc[ids]
    info = f"TCGA_LGG {SUB[cohort]}: n {len(c)}, events {int(c.E.sum())}, G3 {int((c.grade3 == 1).sum())}, G2 {int((c.grade3 == 0).sum())}"
    rows = []
    for g in genes:
        s = ALIAS.get(g, g)
        if s not in X.index or X.loc[s, ids].std() == 0: continue
        v = X.loc[s, ids].astype(float); z = ((v - v.mean()) / v.std()).values
        for model, cov in [("age_sex", ["age10", "male"]), ("age_sex_grade", ["age10", "male", "grade3"])]:
            d = pd.DataFrame({"T": c["T"].values, "E": c["E"].values, "z": z, **{k: c[k].values for k in cov}}).dropna()
            r = CoxPHFitter().fit(d, "T", "E").summary.loc["z"]
            rows.append({"model": model, "gene": g, "cohort": "TCGA_LGG", "n": len(d), "events": int(d.E.sum()), "logHR": r["coef"], "SE": r["se(coef)"], "P": r["p"]})
    T = pd.DataFrame(rows); T["HR"] = np.exp(T.logHR)
    T["FDR_TCGA_within_family"] = T.groupby("model").P.transform(lambda p: multipletests(p, method="fdr_bh")[1]); T.to_csv(O / "survival_tcga_lgg_per_gene.tsv", sep="\t", index=False, float_format="%.4g")
    C = pd.read_csv(O / "survival_per_cohort.tsv", sep="\t"); P = pd.concat([C, T], ignore_index=True)
    ann = D.groupby("gene").agg(groups=("group", lambda s: "; ".join(sorted(set(s)))), variants=("variant", lambda s: ",".join(sorted(set(s)))),
                                direction=("direction", lambda s: ",".join(sorted(set(s)))), possible_spillover=("possible_spillover", "any")).reset_index()
    M = pd.concat([meta(P[P.model == m]).assign(model=m) for m in ["age_sex", "age_sex_grade"]]).merge(ann, on="gene", how="left")
    M.to_csv(O / "survival_with_tcga.tsv", sep="\t", index=False, float_format="%.4g"); open(O / "survival_tcga_sets.txt", "w").write(info + "\n")
    # (b) PH check for meta-significant genes; (c) TCGA purity sensitivity
    from lifelines.statistics import proportional_hazard_test
    from scipy.stats import spearmanr
    sig = sorted(M[(M.model == "age_sex") & (M.FDR < 0.05)].gene)
    import io as _io
    CG = ROOT / "refs/external_datasets/cgga"; ph = []; pur = []
    def cg_sets():
        for ds in ["693", "325"]:
            t = open(CG / f"CGGA.mRNAseq_{ds}_clinical.20200506.txt", encoding="latin-1").read().replace("\r\n", "\n").replace("\r", "\n")
            cc = pd.read_csv(_io.StringIO(t), sep="\t").set_index("CGGA_ID"); cc = cc[(cc.PRS_type == "Primary") & (cc.IDH_mutation_status == "Mutant")]
            cc = cc[cc.Histology.isin(["A", "AA"]) & (cc["1p19q_codeletion_status"] == "Non-codel")] if cohort == "aa" else cc[cc["1p19q_codeletion_status"] == "Codel"]
            cc = cc.dropna(subset=["OS", "Censor (alive=0; dead=1)", "Age", "Gender", "Grade"]); cc = cc[cc.OS > 0]
            E = pd.read_csv(CG / f"CGGA.mRNAseq_{ds}.RSEM-genes.20200506.txt", sep="\t", index_col=0); i2 = [i for i in cc.index if i in E.columns]; cc = cc.loc[i2]
            yield f"CGGA_{ds}", np.log2(E.loc[:, i2] + 1), pd.DataFrame({"T": cc.OS, "E": cc["Censor (alive=0; dead=1)"].astype(int), "age10": cc.Age / 10,
                  "male": cc.Gender.astype(str).str.strip().str.lower().map({"male": 1, "female": 0})})
    sets = list(cg_sets()) + [("TCGA_LGG", X.rename(index={v: k for k, v in ALIAS.items()}), c[["T", "E", "age10", "male"]])]
    for name, XX, cc in sets:
        for g in sig:
            if g not in XX.index: continue
            ii = [i for i in cc.index if i in XX.columns]; v = XX.loc[g, ii].astype(float)
            d = pd.DataFrame({"T": cc.loc[ii, "T"].values, "E": cc.loc[ii, "E"].values, "z": ((v - v.mean()) / v.std()).values, "age10": cc.loc[ii, "age10"].values, "male": cc.loc[ii, "male"].values}).dropna()
            f = CoxPHFitter().fit(d, "T", "E"); r = proportional_hazard_test(f, d, time_transform="rank")
            ph.append({"gene": g, "dataset": name, "HR": float(np.exp(f.params_["z"])), "PH_test_P_expression": float(r.summary.loc["z", "p"])})
    cp = c.dropna(subset=["purity"])
    for g in genes:
        sg = ALIAS.get(g, g)
        if sg not in X.index: continue
        ii = list(cp.index); v = X.loc[sg, ii].astype(float); z = ((v - v.mean()) / v.std()).values
        d = pd.DataFrame({"T": cp["T"].values, "E": cp["E"].values, "z": z, "age10": cp.age10.values, "male": cp.male.values, "purity": cp.purity.values})
        f0 = CoxPHFitter().fit(d.drop(columns="purity"), "T", "E"); f1 = CoxPHFitter().fit(d, "T", "E")
        pur.append({"gene": g, "n_with_purity": len(d), "events": int(d.E.sum()), "rho_expression_purity": spearmanr(v, cp.purity)[0],
                    "HR_same_patients": float(np.exp(f0.params_["z"])), "P_same_patients": float(f0.summary.loc["z", "p"]),
                    "HR_plus_purity": float(np.exp(f1.params_["z"])), "P_plus_purity": float(f1.summary.loc["z", "p"])})
    PH = pd.DataFrame(ph); PH.to_csv(O / "survival_ph_check.tsv", sep="\t", index=False, float_format="%.4g")
    PU = pd.DataFrame(pur).merge(ann[["gene", "direction", "possible_spillover"]], on="gene"); PU.to_csv(O / "survival_tcga_purity.tsv", sep="\t", index=False, float_format="%.4g")
    print(f"[{cohort}] {info}")
    print("TCGA-only (FDR within family):\n" + T[T.gene.isin(sig + ["SERPINA3", "SFRP2"])][["model", "gene", "HR", "P", "FDR_TCGA_within_family"]].round(4).to_string(index=False))
    print("PH check:\n" + PH.round(4).to_string(index=False))
    print("TCGA purity:\n" + PU.sort_values("P_same_patients").round(3).to_string(index=False))
    cols = ["model", "gene", "direction", "possible_spillover", "variants", "HR", "CI_low", "CI_high", "P", "FDR", "I2", "same_direction_all", "HR_TCGA_LGG", "P_TCGA_LGG", "HR_CGGA_693", "HR_CGGA_325"]
    print(M.sort_values(["model", "P"])[[k for k in cols if k in M.columns]].round(4).to_string(index=False), "\n")
