"""Step 5: survival of the AA / Oligo DE genes (de_genes.tsv of each cohort, main and relaxed variants together, variant recorded).
External cohorts (CGGA only; TCGA-LGG is added in 07_survival_tcga.py): CGGA mRNAseq 693 and 325, primary tumours,
  aa:    IDH mutant, 1p/19q non-codeleted, histology A or AA (IDH-mutant astrocytoma, grade 2-3)
  oligo: IDH mutant, 1p/19q codeleted (any histology; IDH-mutant 1p/19q-codeleted oligodendroglioma)
Model as the GBM rule (gbm/pipeline/survival/meta_lib.py): Cox OS ~ z(log2(RSEM + 1)) + age (per 10 y) + male, per gene and cohort;
inverse-variance fixed-effect meta; BH over the genes of that cohort; associated = meta FDR < 0.05.
CGGA Gender values have trailing spaces ("Male "); they are stripped before coding male / female, unknown -> missing.
Sensitivity analysis (specified before the run): the same model + WHO grade (3 vs 2; grade 4 rows, if any, as 3).
Outputs: output/<cohort>/survival.tsv, survival_per_cohort.tsv, survival_sets.txt"""
import os
import io, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
from common import HERE
CG = os.environ["GBM_ROOT"] + "/refs/external_datasets/cgga"
def cgga(cohort):
    for ds in ["693", "325"]:
        t = open(f"{CG}/CGGA.mRNAseq_{ds}_clinical.20200506.txt", encoding="latin-1").read().replace("\r\n", "\n").replace("\r", "\n")
        c = pd.read_csv(io.StringIO(t), sep="\t").set_index("CGGA_ID"); c = c[(c.PRS_type == "Primary") & (c.IDH_mutation_status == "Mutant")]
        c = c[c.Histology.isin(["A", "AA"]) & (c["1p19q_codeletion_status"] == "Non-codel")] if cohort == "aa" else c[c["1p19q_codeletion_status"] == "Codel"]
        c = c.dropna(subset=["OS", "Censor (alive=0; dead=1)", "Age", "Gender", "Grade"]); c = c[c.OS > 0]
        E = pd.read_csv(f"{CG}/CGGA.mRNAseq_{ds}.RSEM-genes.20200506.txt", sep="\t", index_col=0); ids = [i for i in c.index if i in E.columns]; c = c.loc[ids]
        cl = pd.DataFrame({"T": c.OS, "E": c["Censor (alive=0; dead=1)"].astype(int), "age10": c.Age / 10, "male": c.Gender.astype(str).str.strip().str.lower().map({"male": 1, "female": 0}),
                           "grade3": c.Grade.astype(str).str.contains("III|IV").astype(int)})
        yield f"CGGA_{ds}", np.log2(E.loc[:, ids] + 1), cl, c.Histology.value_counts().to_dict()
def meta(P):
    M = []
    for g, q in P.groupby("gene"):
        w = 1 / q.SE ** 2; b = (w * q.logHR).sum() / w.sum(); se = 1 / np.sqrt(w.sum()); Q = (w * (q.logHR - b) ** 2).sum(); dfq = len(q) - 1
        M.append({"gene": g, "cohorts": len(q), "events": int(q.events.sum()), "HR": np.exp(b), "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
                  "P": 2 * norm.sf(abs(b / se)), "I2": max(0.0, (Q - dfq) / Q) if (Q > 0 and dfq > 0) else 0.0,
                  "same_direction_all": bool((np.sign(q.logHR) == np.sign(b)).all()), **{f"HR_{r.cohort}": r.HR for r in q.itertuples()}})
    M = pd.DataFrame(M); M["FDR"] = multipletests(M.P, method="fdr_bh")[1]; M["associated"] = M.FDR < 0.05; return M
pd.set_option("display.width", 250)
for cohort in ["aa", "oligo"]:
    O = HERE / "output" / cohort; D = pd.read_csv(O / "de_genes.tsv", sep="\t"); genes = sorted(D.gene.unique())
    rows = []; info = []
    for name, X, cl, hist in cgga(cohort):
        info.append(f"{name}: n {len(cl)}, events {int(cl.E.sum())}, grade3 {int(cl.grade3.sum())}, histology {hist}")
        for g in genes:
            if g not in X.index or X.loc[g].std() == 0: continue
            v = X.loc[g].astype(float); z = ((v - v.mean()) / v.std()).values
            for model, cov in [("age_sex", ["age10", "male"]), ("age_sex_grade", ["age10", "male", "grade3"])]:
                d = pd.DataFrame({"T": cl["T"].values, "E": cl["E"].values, "z": z, **{k: cl[k].values for k in cov}}).dropna()
                s = CoxPHFitter().fit(d, "T", "E").summary.loc["z"]
                rows.append({"model": model, "gene": g, "cohort": name, "n": len(d), "events": int(d.E.sum()), "logHR": s["coef"], "SE": s["se(coef)"], "P": s["p"]})
    P = pd.DataFrame(rows); P["HR"] = np.exp(P.logHR); P.to_csv(O / "survival_per_cohort.tsv", sep="\t", index=False, float_format="%.4g")
    ann = D.groupby("gene").agg(groups=("group", lambda s: "; ".join(sorted(set(s)))), variants=("variant", lambda s: ",".join(sorted(set(s)))),
                                direction=("direction", lambda s: ",".join(sorted(set(s)))), possible_spillover=("possible_spillover", "any")).reset_index()
    M = pd.concat([meta(P[P.model == m]).assign(model=m) for m in ["age_sex", "age_sex_grade"]]).merge(ann, on="gene", how="left")
    M.to_csv(O / "survival.tsv", sep="\t", index=False, float_format="%.4g"); open(O / "survival_sets.txt", "w").write("\n".join(info) + "\n")
    print(f"[{cohort}] " + " | ".join(info))
    print(M.sort_values(["model", "P"])[["model", "gene", "groups", "variants", "direction", "possible_spillover", "HR", "CI_low", "CI_high", "P", "FDR", "I2"]].round(4).to_string(index=False), "\n")
