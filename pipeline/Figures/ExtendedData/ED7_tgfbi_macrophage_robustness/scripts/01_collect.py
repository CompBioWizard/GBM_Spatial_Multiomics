#!/usr/bin/env python3
"""Extended Data 7, step 1: collect the existing, independently checked results behind Fig. 6f (TGFBI-high vs TGFBI-low macrophages) into data/.
No new analysis: every number is read from an existing output table; only sorting, merging and counting are done here.
Inputs (read only; paths relative to GBM_ROOT/gbm/pipeline/):
  tgfbi_receiver/output/v1/deseq2_main/deseq2/results.csv             DESeq2, 8 patients (Fig. 6f), full precision
  tgfbi_receiver/output/v1/deseq2_main/deseq2/per_patient_log2FC.csv  per-patient log2((high + 0.5) / (low + 0.5)), DESeq2-normalised counts
  tgfbi_receiver/output/v1/deseq2_main/all_genes.tsv                  per-gene n_concordant and de_gene (the table behind Fig. 6f)
  tgfbi_receiver/output/v1/deseq2_main/pb/samples.csv                 patient pseudobulk samples (cells per group, ROIs)
  tgfbi_receiver/output/v1/fits/gene_results.tsv                      limma versions A main, B same unit, C adjusted, D nuclear
  tgfbi_receiver/output/v1/prepared/samples.tsv, PREPARED.json        support (ROIs, strata) and the score genes of C
  acmes_env_macrophage_de/audit_rest_20261020/Fig6f/recomputed.csv               independent refit of Fig. 6f (cross-check only)
  acmes_env_macrophage_de/audit_rest_20261020/Fig6f_without_GBM4/recomputed.csv  independent refit without GBM4 (7 patients)
  acmes_env_macrophage_de/audit_rest_20261020/Fig6f_without_GBM4/patient_log2fc.csv
  tgfbi_imc/output/v1/roi_table.tsv, results.tsv                      ROI-level IMC vs Xenium (V2 = macrophage TGFBI vs CD163/Iba1 area)
  tgfbi_imc/audit_20261019/alternative_readout_diagnostics.tsv, leave_patient_out_rho.tsv, region_and_component_diagnostics.tsv (caption numbers)
Outputs (data/): a_effect_overview.tsv, b_deseq2_vs_limma.tsv, c_per_patient.tsv, d_imc_roi.tsv, d_imc_numbers.tsv, key_numbers.json,
collect_record.json (input sha256).  Refuses to overwrite."""
import os
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
PIPE = (Path(os.environ["GBM_ROOT"]) / "gbm/pipeline"); HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "data"
OUTS = ["a_effect_overview.tsv", "b_deseq2_vs_limma.tsv", "c_per_patient.tsv", "d_imc_roi.tsv", "d_imc_numbers.tsv", "key_numbers.json", "collect_record.json"]
assert not any((OUT / f).exists() for f in OUTS), "outputs exist; write a new version instead"
RCV = PIPE / "tgfbi_receiver/output/v1"; AUD = PIPE / "acmes_env_macrophage_de/audit_rest_20261020"; IMC = PIPE / "tgfbi_imc"
IN = dict(ds_res=RCV / "deseq2_main/deseq2/results.csv", ds_pp=RCV / "deseq2_main/deseq2/per_patient_log2FC.csv", ds_all=RCV / "deseq2_main/all_genes.tsv",
          ds_samples=RCV / "deseq2_main/pb/samples.csv", limma=RCV / "fits/gene_results.tsv", prep_samples=RCV / "prepared/samples.tsv",
          prep_json=RCV / "prepared/PREPARED.json", aud_main=AUD / "Fig6f/recomputed.csv", aud_no4=AUD / "Fig6f_without_GBM4/recomputed.csv",
          aud_no4_pp=AUD / "Fig6f_without_GBM4/patient_log2fc.csv", imc_roi=IMC / "output/v1/roi_table.tsv", imc_res=IMC / "output/v1/results.tsv",
          imc_alt=IMC / "audit_20261019/alternative_readout_diagnostics.tsv", imc_lpo=IMC / "audit_20261019/leave_patient_out_rho.tsv",
          imc_reg=IMC / "audit_20261019/region_and_component_diagnostics.tsv")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
K = {}   # every number printed on the figure or in the caption
# ------------------------------------------------------------------ DESeq2, 8 patients (Fig. 6f)
R = pd.read_csv(IN["ds_res"]); R = R[R.tested].set_index("gene")
R["de"] = (R.padj < .05) & (R.log2FC.abs() >= .5)                                      # Fig. 6f rule; padj NA -> False
AG = pd.read_csv(IN["ds_all"], sep="\t").set_index("gene"); AG = AG[AG.tested]
assert len(R) == 206 and int(R.padj.notna().sum()) == 174 and int(R.de.sum()) == 21
assert set(R.index[R.de]) == set(AG.index[AG.de_gene]) and np.allclose(R.log2FC, AG.loc[R.index, "log2FC"], atol=6e-4)
up21 = R[R.de & (R.log2FC > 0)].log2FC.sort_values(ascending=False).index.tolist(); dn21 = R[R.de & (R.log2FC < 0)].log2FC.sort_values().index.tolist()
assert (len(up21), len(dn21)) == (12, 9)
S = pd.read_csv(IN["ds_samples"]); assert S.patient.nunique() == 8 and int(S[S.group == "high"].n_cells.sum()) == 1748 == int(S[S.group == "low"].n_cells.sum())
assert len({r for x in S.rois for r in x.split(";")}) == 12 and int(S.loc[S["sample"] == "GBM4__high", "n_cells"].iloc[0]) == 12
PP = pd.read_csv(IN["ds_pp"]).set_index("gene"); assert PP.shape[1] == 8
same8 = lambda g: int((np.sign(PP.loc[g]) == np.sign(R.loc[g, "log2FC"])).sum())
assert all(same8(g) == int(AG.loc[g, "n_concordant"]) for g in R.index[R.padj.notna()])   # agrees with the Fig. 6f table
# the independent refit reproduces the main fit (cross-check that the without-GBM4 refit used the same pipeline)
AM = pd.read_csv(IN["aud_main"]).set_index("gene").loc[R.index]
assert np.max(np.abs(AM.log2FC - R.log2FC)) < 1e-8 and np.allclose(AM.padj.fillna(-1), R.padj.fillna(-1), atol=1e-10) and (AM.de == R.de).all()
K.update(deseq2_tested=206, deseq2_with_padj=174, deseq2_de=21, deseq2_up=12, deseq2_down=9, patients=8, rois=12, cells_per_group=1748, gbm4_cells_per_group=12)
# ------------------------------------------------------------------ DESeq2 without GBM4 (diagnostic refit, 7 patients)
W = pd.read_csv(IN["aud_no4"]).set_index("gene"); WP = pd.read_csv(IN["aud_no4_pp"]).set_index("gene")
assert "GBM4" not in WP.columns and WP.shape[1] == 7 and len(W) == 214 and int(W.padj.notna().sum()) == 214
assert (W.de == ((W.padj < .05) & (W.log2FC.abs() >= .5))).all() and int(W.de.sum()) == 17
de21 = up21 + dn21; kept = [g for g in de21 if W.loc[g, "de"]]; lost = [g for g in de21 if not W.loc[g, "de"]]
assert len(kept) == 16 and sorted(lost) == sorted(["GPNMB", "CD24", "EGFR", "ITGA7", "RYR3"])
assert all(np.sign(W.loc[g, "log2FC"]) == np.sign(R.loc[g, "log2FC"]) for g in de21)       # all 21 keep their direction
new4 = sorted(set(W.index[W.de]) - set(de21)); assert new4 == ["LYVE1"]
same7 = lambda g: int((np.sign(WP.loc[g]) == np.sign(W.loc[g, "log2FC"])).sum())
K.update(no_gbm4_tested=214, no_gbm4_de=17, no_gbm4_kept=16, no_gbm4_lost=sorted(lost), no_gbm4_same_direction=21, no_gbm4_new=new4,
         cd163_padj_all=float(R.loc["CD163", "padj"]), cd163_padj_no_gbm4=float(W.loc["CD163", "padj"]),
         gpnmb_padj_no_gbm4=float(W.loc["GPNMB", "padj"]), gpnmb_log2fc_no_gbm4=float(W.loc["GPNMB", "log2FC"]))
# ------------------------------------------------------------------ limma versions A-D
LM = pd.read_csv(IN["limma"], sep="\t")
VER = [("A_main", "Main", 8, 191), ("B_same_unit", "Same RNA unit", 7, 116), ("C_adjusted", "Adjusted for scores", 8, 191), ("D_nuclear", "Nuclear counts", 8, 125)]
for an, _, npat, ng in VER:
    q = LM[LM.analysis == an]; assert len(q) == ng and (q.n_patients == npat).all(), an
    assert q.loc[q.gene == "CD163", "q_family"].iloc[0] < .05, an                         # CD163 passes FDR in all four versions
    assert (q.loc[q.q_family < .05, "logFC"].abs() >= .5).all(), an                          # every limma hit also has |effect| >= 0.5
sig = {an: set(LM[(LM.analysis == an) & (LM.q_family < .05)].gene) for an, *_ in VER}
assert sig["A_main"] == {"CD163", "THBS1", "GPNMB", "FCER1G", "ITGB2", "OLIG1", "OLIG2", "BCAN", "SOX11"}
assert sig["B_same_unit"] == {"CD163", "ITGB2"} and sig["C_adjusted"] == {"CD163", "FCER1G"}
assert sig["D_nuclear"] == {"CD14", "CD163", "THBS1", "GPNMB", "FCER1G", "APOE", "BCAN"}
PS = pd.read_csv(IN["prep_samples"], sep="\t"); b = PS[PS.analysis == "B_same_unit"]
assert len(b) == 74 and b.roi.nunique() == 10 and b.patient.nunique() == 7                   # 37 ROI x unit strata, 10 ROIs, 7 patients
PJ = json.loads(Path(IN["prep_json"]).read_text()); SCORE = PJ["mg_genes"] + PJ["tumour_genes"]; assert len(SCORE) == 11
K.update(limma_sig={an: len(sig[an]) for an, *_ in VER}, limma_tested={an: ng for an, _, _, ng in VER}, limma_patients={an: n for an, _, n, _ in VER},
         b_strata=37, b_rois=10, cd163_q={an: float(LM[(LM.analysis == an) & (LM.gene == "CD163")].q_family.iloc[0]) for an, *_ in VER},
         score_genes_mg=PJ["mg_genes"], score_genes_tumour=PJ["tumour_genes"])
# ------------------------------------------------------------------ a: effect overview (genes significant in >= 1 of the six versions)
other = sorted((set().union(*sig.values()) | set(W.index[W.de])) - set(de21)); assert other == ["APOE", "LYVE1"]
cols = [(g, "higher in TGFBI-high (Fig. 6f)") for g in up21] + [(g, "higher in TGFBI-low (Fig. 6f)") for g in dn21] + \
       [(g, "significant in another version only") for g in sorted(other, key=lambda g: -abs(R.loc[g, "log2FC"]))]
rows = []
for k, (g, grp) in enumerate(cols):
    rows.append(dict(order=k, gene=g, block=grp, version="DESeq2_all8", effect=R.loc[g, "log2FC"], effect_unit="log2FC", adj_p=R.loc[g, "padj"],
                     significant=bool(R.loc[g, "de"]), n_patients=8, n_same_direction=same8(g), tested=True))
    rows.append(dict(order=k, gene=g, block=grp, version="DESeq2_without_GBM4", effect=W.loc[g, "log2FC"], effect_unit="log2FC", adj_p=W.loc[g, "padj"],
                     significant=bool(W.loc[g, "de"]), n_patients=7, n_same_direction=same7(g), tested=True))
    for an, _, npat, _ in VER:
        q = LM[(LM.analysis == an) & (LM.gene == g)]
        if q.empty:
            rows.append(dict(order=k, gene=g, block=grp, version=an, effect=np.nan, effect_unit="", adj_p=np.nan, significant=False, n_patients=npat,
                             n_same_direction=np.nan, tested=False)); continue
        r = q.iloc[0]; nsame = int(r.n_pos) if r.logFC > 0 else int(r.n_patients - r.n_pos)
        rows.append(dict(order=k, gene=g, block=grp, version=an, effect=r.logFC, effect_unit="beta ln(1+CP10k)" if an == "C_adjusted" else "log2FC",
                         adj_p=r.q_family, significant=bool(r.q_family < .05), n_patients=int(r.n_patients), n_same_direction=nsame, tested=True))
A = pd.DataFrame(rows); A["score_gene_in_C"] = A.gene.isin(SCORE) & A.version.eq("C_adjusted"); A["frac_same"] = A.n_same_direction / A.n_patients
assert len(cols) == 23 and A[A.version == "DESeq2_all8"].significant.sum() == 21 and A[A.version == "DESeq2_without_GBM4"].significant.sum() == 17
assert (A[A.gene == "CD163"].significant).all()                                             # CD163 significant in all six rows
assert A.loc[(A.version == "DESeq2_without_GBM4") & A.gene.isin(de21), "significant"].sum() == 16
nt = A[~A.tested]; K["a_not_tested"] = {an: sorted(nt[nt.version == an].gene) for an in nt.version.unique()}
A.to_csv(OUT / "a_effect_overview.tsv", sep="\t", index=False, float_format="%.6g")
# ------------------------------------------------------------------ b: DESeq2 vs limma main
LA = LM[LM.analysis == "A_main"].set_index("gene"); common = sorted(set(LA.index) & set(R.index)); assert len(common) == 191 == len(LA)
Bt = pd.DataFrame({"gene": common, "limma_logFC": LA.loc[common, "logFC"].values, "limma_q": LA.loc[common, "q_family"].values,
                   "deseq2_log2FC": R.loc[common, "log2FC"].values, "deseq2_padj": R.loc[common, "padj"].values, "deseq2_de": R.loc[common, "de"].values})
Bt["limma_sig"] = Bt.limma_q < .05
Bt["cls"] = np.where(Bt.limma_sig & Bt.deseq2_de, "both", np.where(Bt.deseq2_de, "deseq2_only", np.where(Bt.limma_sig, "limma_only", "neither")))
r_p = float(np.corrcoef(Bt.limma_logFC, Bt.deseq2_log2FC)[0, 1]); r_s = float(stats.spearmanr(Bt.limma_logFC, Bt.deseq2_log2FC).statistic)
assert round(r_p, 2) == 0.90 and abs(r_p - 0.9047002208997892) < 1e-9 and round(r_s, 2) == 0.90
vc = Bt.cls.value_counts(); assert (vc["both"], vc["deseq2_only"], vc.get("limma_only", 0)) == (9, 11, 0)
assert (np.sign(Bt[Bt.cls == "both"].limma_logFC) == np.sign(Bt[Bt.cls == "both"].deseq2_log2FC)).all()
assert (np.sign(Bt[Bt.cls == "deseq2_only"].limma_logFC) == np.sign(Bt[Bt.cls == "deseq2_only"].deseq2_log2FC)).all()
dq = Bt[Bt.cls == "deseq2_only"].limma_q; assert "IL7R" not in LA.index and "IL7R" in set(de21)   # the 12th DESeq2-only gene: not tested by limma
Bt.to_csv(OUT / "b_deseq2_vs_limma.tsv", sep="\t", index=False, float_format="%.6g")
K.update(b_common=191, b_pearson=r_p, b_spearman=r_s, b_both=9, b_deseq2_only_plotted=11, b_deseq2_only_limma_q_range=[float(dq.min()), float(dq.max())],
         b_il7r_not_in_limma=True)
# ------------------------------------------------------------------ c: per-patient effects of the nine genes significant with both pipelines
G9 = [g for g in up21 if g in sig["A_main"]] + [g for g in dn21 if g in sig["A_main"]]; assert len(G9) == 9 and set(G9) == sig["A_main"]
C = PP.loc[G9].reset_index().melt(id_vars="gene", var_name="patient", value_name="log2FC_patient")
C["deseq2_log2FC"] = C.gene.map(R.log2FC); C["n_same_direction"] = C.gene.map({g: same8(g) for g in G9})
C.to_csv(OUT / "c_per_patient.tsv", sep="\t", index=False, float_format="%.6g")
K["c_same_direction"] = {g: f"{same8(g)}/8" for g in G9}
assert K["c_same_direction"]["GPNMB"] == "7/8" and all(v == "8/8" for g, v in K["c_same_direction"].items() if g != "GPNMB")
# ------------------------------------------------------------------ d: IMC (V2) and caption numbers from the independent diagnostics
T = pd.read_csv(IN["imc_roi"], sep="\t", index_col=0); RS = pd.read_csv(IN["imc_res"], sep="\t").set_index("test")
D = T[["patient", "region", "n_mac", "mac_TGFBI", "CD163_over_Iba1_area", "CD163_area", "Iba1_area"]].dropna(subset=["mac_TGFBI", "CD163_over_Iba1_area"])
rho = float(stats.spearmanr(D.mac_TGFBI, D.CD163_over_Iba1_area).statistic)
assert len(D) == 16 and abs(rho - RS.loc["V2", "spearman_rho"]) < 1e-12 and round(rho, 2) == 0.87 and "GBM2_Edge" not in T.index and "GBM5_Core" not in D.index
w = D.pivot_table(index="patient", columns="region", values=["mac_TGFBI", "CD163_over_Iba1_area"]).dropna()
conc = np.sign(w[("mac_TGFBI", "Core")] - w[("mac_TGFBI", "Edge")]) * np.sign(w[("CD163_over_Iba1_area", "Core")] - w[("CD163_over_Iba1_area", "Edge")])
n_pair, k_conc = int((conc != 0).sum()), int((conc > 0).sum()); p_sign = float(stats.binomtest(k_conc, n_pair, .5).pvalue)
assert (n_pair, k_conc) == (7, 6) == (int(RS.loc["V2", "n_patients_paired"]), int(RS.loc["V2", "n_concordant"])) and abs(p_sign - .125) < 1e-12
D.assign(roi=D.index).to_csv(OUT / "d_imc_roi.tsv", sep="\t", index=False, float_format="%.6g")
AL = pd.read_csv(IN["imc_alt"], sep="\t"); LP = pd.read_csv(IN["imc_lpo"], sep="\t"); RG = pd.read_csv(IN["imc_reg"], sep="\t")
alt = AL[(AL.scope == "whole") & (AL.x == "mac_TGFBI")].set_index("y").rho
lpo = LP[LP.test == "V2"].rho; reg = RG[(RG.x == "mac_TGFBI") & (RG.y == "CD163_over_Iba1_area")].set_index("subset")
assert abs(alt["CD163_ratio"] - rho) < 1e-12
N = pd.DataFrame([dict(item="V2 Spearman rho (16 ROIs)", value=rho), dict(item="Core-Edge same sign (patients)", value=k_conc), dict(item="patients paired", value=n_pair),
                  dict(item="sign test P (two-sided)", value=p_sign), dict(item="rho, CD163+ fraction of Iba1+ area (audit)", value=alt["CD163_overlap"]),
                  dict(item="rho, mean CD163 in Iba1+ area (audit)", value=alt["CD163_mean_Iba1"]),
                  dict(item="rho, leave one patient out: min", value=lpo.min()), dict(item="rho, leave one patient out: max", value=lpo.max()),
                  dict(item="rho, Core ROIs only (8)", value=reg.loc["Core", "rho"]), dict(item="rho, Edge ROIs only (8)", value=reg.loc["Edge", "rho"]),
                  dict(item="CD163/Iba1 area ratio, GBM6_Core", value=T.loc["GBM6_Core", "CD163_over_Iba1_area"])])
assert int(reg.loc["Core", "n"]) == 8 and int(reg.loc["Edge", "n"]) == 8
N.to_csv(OUT / "d_imc_numbers.tsv", sep="\t", index=False, float_format="%.6g")
K.update(d_rho=rho, d_rois=16, d_patients=sorted(D.patient.unique(), key=lambda p: int(p[3:])), d_paired=n_pair, d_concordant=k_conc, d_sign_p=p_sign,
         d_rho_overlap=float(alt["CD163_overlap"]), d_rho_mean_iba1=float(alt["CD163_mean_Iba1"]), d_rho_lpo=[float(lpo.min()), float(lpo.max())],
         d_rho_core=float(reg.loc["Core", "rho"]), d_rho_edge=float(reg.loc["Edge", "rho"]))
for k_, v_ in (("d_rho_overlap", .79), ("d_rho_mean_iba1", .81), ("d_rho_core", .74), ("d_rho_edge", .81)): assert round(K[k_], 2) == v_, k_
assert [round(x, 2) for x in K["d_rho_lpo"]] == [.82, .93]
# ------------------------------------------------------------------ write
(OUT / "key_numbers.json").write_text(json.dumps(K, indent=1, default=float) + "\n")
(OUT / "collect_record.json").write_text(json.dumps(dict(written=pd.Timestamp.now().isoformat(timespec="seconds"), script=str(Path(__file__).resolve()),
                                                         script_sha256=sha(__file__), inputs={k: dict(path=str(p), sha256=sha(p)) for k, p in IN.items()},
                                                         outputs={f: sha(OUT / f) for f in OUTS if f not in ("collect_record.json",)}), indent=1) + "\n")
print(json.dumps(K, indent=1, default=float))
