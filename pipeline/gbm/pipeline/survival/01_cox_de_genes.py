"""Step 1 of the TCGA survival analysis of the Core vs Edge DE genes: one Cox model per DE gene and platform.
Genes: every gene called a DE gene in any group by gbm/pipeline/de (results/de_genes.tsv), with its group(s) and direction.
Cohort, per platform (analysed separately, never merged; many patients are on both):
  U133A (Firehose legacy) and RNA-seq (PanCanAtlas RSEM, batch-normalised)
  primary tumour samples (TCGA sample code 01), one per patient
  IDH-wildtype: Ceccarelli 2016 IDH_STATUS == "WT" and no IDH1 R132 / IDH2 R172 mutation in the PanCanAtlas calls;
    IDH status missing -> excluded
  OS from TCGA-CDR (PanCanAtlas OS_MONTHS / OS_STATUS), OS_MONTHS > 0; age and sex from the Ceccarelli table
Expression: U133A values as given (log2); RNA-seq log2(RSEM + 1); z-scored per gene within the platform cohort.
Model per gene and platform: Cox OS ~ z(gene) + age (per 10 years) + sex; HR per 1 SD; Wald P; BH-FDR over the DE genes
on that platform.  Sensitivity: + ABSOLUTE purity (Ceccarelli PURITY_ABSOLUTE; patients with purity only).  Proportional
hazards: lifelines proportional_hazard_test (rank time) for the gene term.  Continuous expression only (no cut-offs).
Positive control: the age term of every model (age is the strongest known prognostic factor in IDH-wt GBM).
Decision rule (fixed before the results): associated with survival = U133A FDR < 0.05 and RNA-seq HR in the same direction;
genes not on U133A are reported from RNA-seq only.
Output: output/v1/ (cohort.tsv, cox_per_gene.tsv long, summary_per_gene.tsv wide with the decision, manifest.json)."""
import os, json, hashlib, datetime
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from statsmodels.stats.multitest import multipletests
ROOT = os.environ["GBM_ROOT"]; IN = f"{ROOT}/refs/external_datasets/tcga_gbm/cbioportal_20261005"
DE = f"{ROOT}/gbm/pipeline/de/results/de_genes.tsv"; OUT = f"{ROOT}/gbm/pipeline/survival/output/v1"
assert not os.path.exists(OUT), "output exists: bump the version"
rd = lambda f, **k: pd.read_csv(f"{IN}/{f}", sep="\t", **k)
# ---- clinical
pp = rd("clinical_gbm_tcga_pan_can_atlas_2018_patient.tsv").set_index("patientId")
cs = rd("clinical_lgggbm_tcga_pub_sample.tsv"); cp = rd("clinical_lgggbm_tcga_pub_patient.tsv").set_index("patientId")
mut = rd("idh_mutations_pancan.tsv")
hot = mut[((mut.gene == "IDH1") & mut.proteinChange.str.startswith("R132")) | ((mut.gene == "IDH2") & mut.proteinChange.str.startswith("R172"))]
idh_mut_pts = set(hot.patientId)
cs1 = cs[cs.sampleId.str.endswith("-01")].drop_duplicates("patientId").set_index("patientId")
clin = pd.DataFrame({"os_months": pp.OS_MONTHS, "event": pp.OS_STATUS.astype(str).str.startswith("1")})
clin = clin.join(cp[["AGE", "SEX"]]).join(cs1[["IDH_STATUS", "PURITY_ABSOLUTE"]])
clin["idh_hotspot_mutation"] = clin.index.isin(idh_mut_pts)
# ---- expression
E = {"U133A": rd("expr_firehose_u133a.tsv", index_col=0), "RNAseq": np.log2(rd("expr_pancan_rnaseq_rsem.tsv", index_col=0) + 1)}
# ---- DE genes
de = pd.read_csv(DE, sep="\t"); de = de[de.de_gene] if "de_gene" in de else de
G = de.groupby("gene").agg(groups=("group", lambda s: ",".join(s)), direction=("direction", lambda s: ",".join(sorted(set(s)))),
                            logFC=("logFC", lambda s: ",".join(f"{v:.2f}" for v in s)),
                            possible_spillover=("possible_spillover", lambda s: ",".join(map(str, s)))).reset_index()
rows = []; coh = []; funnel = {}
for plat, X in E.items():
    X = X.loc[:, X.columns.str.endswith("-01")]; X.columns = X.columns.str[:12]; X = X.loc[:, ~X.columns.duplicated()]
    c = clin.reindex(X.columns); c["idh_hotspot_mutation"] = c.idh_hotspot_mutation.fillna(False).astype(bool)
    steps = {"samples_primary": len(c), "IDH_WT": (c.IDH_STATUS == "WT"), "no_IDH_hotspot": ~c.idh_hotspot_mutation,
             "OS_gt0": c.os_months > 0, "age_sex": c.AGE.notna() & c.SEX.notna()}
    ok = pd.Series(True, index=c.index)
    for k, v in list(steps.items())[1:]: ok &= v; steps[k] = int(ok.sum())
    print(plat, "cohort funnel", steps); funnel[plat] = steps
    c = c[ok].copy(); X = X[c.index]
    c["age10"] = c.AGE / 10; c["male"] = (c.SEX.str.lower() == "male").astype(int)
    coh.append(pd.DataFrame({"patient": c.index, "platform": plat, "os_months": c.os_months, "event": c.event, "age": c.AGE,
                             "sex": c.SEX, "purity_absolute": c.PURITY_ABSOLUTE}))
    print(plat, "patients", len(c), "events", int(c.event.sum()), "with purity", int(c.PURITY_ABSOLUTE.notna().sum()))
    for g in G.gene:
        if g not in X.index: rows.append({"gene": g, "platform": plat, "on_platform": False}); continue
        v = X.loc[g].astype(float); z = (v - v.mean()) / v.std()
        d = pd.DataFrame({"T": c.os_months, "E": c.event.astype(int), "z": z, "age10": c.age10, "male": c.male})
        m = CoxPHFitter().fit(d, "T", "E"); s = m.summary.loc["z"]
        ph = proportional_hazard_test(m, d, time_transform="rank").summary.loc["z", "p"]
        dp = d.assign(purity=c.PURITY_ABSOLUTE).dropna()
        mp = CoxPHFitter().fit(dp, "T", "E"); sp_ = mp.summary.loc["z"]
        rows.append({"gene": g, "platform": plat, "on_platform": True, "n": len(d), "events": int(d.E.sum()),
                     "median_expr": float(v.median()), "HR_per_SD": s["exp(coef)"], "CI_low": s["exp(coef) lower 95%"],
                     "CI_high": s["exp(coef) upper 95%"], "P": s["p"], "PH_test_P": ph,
                     "HR_age_per_10y": m.summary.loc["age10", "exp(coef)"], "P_age": m.summary.loc["age10", "p"],   # positive control
                     "n_purity": len(dp), "HR_per_SD_purity_adj": sp_["exp(coef)"], "P_purity_adj": sp_["p"]})
R = pd.DataFrame(rows)
for plat in E:
    k = (R.platform == plat) & R.on_platform
    R.loc[k, "FDR"] = multipletests(R.loc[k, "P"], method="fdr_bh")[1]
R = G.merge(R, on="gene")
# decision rule (fixed before the results): associated = U133A FDR < 0.05 and the RNA-seq HR on the same side of 1
W = R.pivot(index="gene", columns="platform", values=["HR_per_SD", "FDR", "P"])
W.columns = [f"{a}_{b}" for a, b in W.columns]; W = G.set_index("gene").join(W)
W["associated"] = (W.FDR_U133A < 0.05) & (np.sign(np.log(W.HR_per_SD_U133A)) == np.sign(np.log(W.HR_per_SD_RNAseq)))
W["note"] = np.where(W.HR_per_SD_U133A.isna(), "not on U133A: RNA-seq only, rule not applicable", "")
os.makedirs(OUT)
pd.concat(coh).to_csv(f"{OUT}/cohort.tsv", sep="\t", index=False); R.to_csv(f"{OUT}/cox_per_gene.tsv", sep="\t", index=False, float_format="%.4g")
W.reset_index().to_csv(f"{OUT}/summary_per_gene.tsv", sep="\t", index=False, float_format="%.4g")
json.dump({"step": "cox per DE gene", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "de_genes_file": DE, "cohort_funnel": funnel,
           "de_genes_sha256": hashlib.sha256(open(DE, "rb").read()).hexdigest(), "download_manifest": f"{IN}/download_manifest.json"},
          open(f"{OUT}/manifest.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(R[["gene", "groups", "direction", "platform", "n", "events", "HR_per_SD", "CI_low", "CI_high", "P", "FDR", "PH_test_P",
         "HR_per_SD_purity_adj", "P_purity_adj", "HR_age_per_10y", "P_age"]].round(3).to_string(index=False))
print(W.drop(columns=["logFC"]).round(3).to_string())
