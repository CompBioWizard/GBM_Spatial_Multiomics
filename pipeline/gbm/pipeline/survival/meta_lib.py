"""Shared survival helpers (same cohorts and model as 03_cgga_meta.py / 04_sc_de_survival.py): TCGA U133A IDH-wt (01 cohort),
CGGA 693 and 325 primary IDH-wt GBM; Cox OS ~ z(expression) + age (per 10 y) + male per gene and cohort; inverse-variance fixed-effect meta;
BH-FDR over the genes passed in."""
import os  # package edit: GBM_ROOT
import io
import numpy as np, pandas as pd
from scipy.stats import norm
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
ROOT = os.environ["GBM_ROOT"]; CG = f"{ROOT}/refs/external_datasets/cgga"; TC = f"{ROOT}/refs/external_datasets/tcga_gbm/cbioportal_20261005"
SV = f"{ROOT}/gbm/pipeline/survival/output"
def cohorts():
    """Yields (name, expression DataFrame genes x patients on log scale, clinical DataFrame with T, E, age, male)."""
    coh = pd.read_csv(f"{SV}/v1/cohort.tsv", sep="\t"); coh = coh[coh.platform == "U133A"].set_index("patient")
    X = pd.read_csv(f"{TC}/expr_firehose_u133a.tsv", sep="\t", index_col=0); X = X.loc[:, X.columns.str.endswith("-01")]; X.columns = X.columns.str[:12]
    X = X.loc[:, ~X.columns.duplicated()][coh.index]
    yield "TCGA_U133A", X, pd.DataFrame({"T": coh.os_months, "E": coh.event.astype(int), "age": coh.age, "male": (coh.sex.str.lower() == "male").astype(int)})
    for ds in ["693", "325"]:
        t = open(f"{CG}/CGGA.mRNAseq_{ds}_clinical.20200506.txt", encoding="latin-1").read().replace("\r\n", "\n").replace("\r", "\n")
        c = pd.read_csv(io.StringIO(t), sep="\t").set_index("CGGA_ID")
        c = c[(c.PRS_type == "Primary") & (c.Histology == "GBM") & (c.IDH_mutation_status == "Wildtype")].dropna(subset=["OS", "Censor (alive=0; dead=1)", "Age", "Gender"]); c = c[c.OS > 0]
        E = pd.read_csv(f"{CG}/CGGA.mRNAseq_{ds}.RSEM-genes.20200506.txt", sep="\t", index_col=0); ids = [i for i in c.index if i in E.columns]; c = c.loc[ids]
        yield f"CGGA_{ds}", np.log2(E.loc[:, ids] + 1), pd.DataFrame({"T": c.OS, "E": c["Censor (alive=0; dead=1)"].astype(int), "age": c.Age, "male": (c.Gender.str.lower() == "male").astype(int)})
def run(genes):
    rows = []
    for name, X, cl in cohorts():
        for g in genes:
            if g not in X.index or X.loc[g].std() == 0: continue
            v = X.loc[g].astype(float); d = pd.DataFrame({"T": cl["T"].values, "E": cl["E"].values, "z": ((v - v.mean()) / v.std()).values, "age10": cl.age.values / 10, "male": cl.male.values}).dropna()
            s = CoxPHFitter().fit(d, "T", "E").summary.loc["z"]
            rows.append({"gene": g, "cohort": name, "n": len(d), "events": int(d.E.sum()), "logHR": s["coef"], "SE": s["se(coef)"], "P": s["p"]})
    P = pd.DataFrame(rows); P["HR"] = np.exp(P.logHR); M = []
    for g, q in P.groupby("gene"):
        w = 1 / q.SE ** 2; b = (w * q.logHR).sum() / w.sum(); se = 1 / np.sqrt(w.sum()); Q = (w * (q.logHR - b) ** 2).sum(); dfq = len(q) - 1
        M.append({"gene": g, "cohorts": len(q), "events": int(q.events.sum()), "HR": np.exp(b), "CI_low": np.exp(b - 1.96 * se), "CI_high": np.exp(b + 1.96 * se),
                  "P": 2 * norm.sf(abs(b / se)), "I2": max(0.0, (Q - dfq) / Q) if (Q > 0 and dfq > 0) else 0.0, "same_direction_all": bool((np.sign(q.logHR) == np.sign(b)).all()),
                  **{f"HR_{r.cohort}": r.HR for r in q.itertuples()}, **{f"P_{r.cohort}": r.P for r in q.itertuples()}})
    M = pd.DataFrame(M); M["FDR"] = multipletests(M.P, method="fdr_bh")[1]; M["associated"] = M.FDR < 0.05
    return P, M.sort_values("P")
