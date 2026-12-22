"""Step 3: Core vs Edge DE tables per cohort, for both variants (main and relaxed).

Definitions are the same as in gbm/pipeline/de/06_deseq2_main_tables.py:
- DE gene: tested, padj < 0.05 and |log2FC| >= 0.5 (MLE); direction Core-up if log2FC < 0, otherwise Edge-up.
- Per-patient direction: number of pairs whose per-patient log2FC has the sign of the DESeq2 log2FC.
- Spill-over flags as in gbm/pipeline/de/04_intersect.py, with this cohort's own classes: lineage_marker_flag (the gene is a GENE_SET_v1.1
  lineage marker of another lineage) or expression_flag (the highest-expressing class belongs to another lineage and expresses >= 5x this
  group); possible_spillover = either flag.
- Descriptive count per group: tested genes with nominal P < 0.05, reported next to 5% of the tested genes. No binomial test or Storey pi0
  estimate is applied, because both treat correlated genes as independent; a paired Core/Edge label-swap null that preserves gene correlation
  gave a tail P of 0.44 for Oligo Malignant_all, so the count is descriptive only.
Run: python3 idhm_de/03_tables.py --cohort aa|oligo
Outputs: output/<cohort>/{all_genes.tsv, de_genes.tsv, group_summary.tsv, summary.txt}"""
import argparse
import numpy as np, pandas as pd
from common import COHORTS, OWN_SETS, SPILL_FOLD, groups, out_dir
ap = argparse.ArgumentParser(); ap.add_argument("--cohort", required=True, choices=list(COHORTS)); a = ap.parse_args()
LINEAGE = COHORTS[a.cohort]["lineage"]; base = out_dir(a.cohort, "main").parent
EXP = pd.read_csv(base / "celltype_expression.tsv", sep="\t", index_col=0); types = groups(a.cohort)[1:]
LIN = pd.read_csv(base / "lineage_markers.csv").set_index("gene").lineage
rows, summ = [], []
for v in ["main", "relaxed"]:
    O = out_dir(a.cohort, v); ov = pd.read_csv(O / "pb_overview.tsv", sep="\t"); ov = ov[ov.tested]
    for g, f in zip(ov.group, ov.file):
        if not (O / "deseq2" / f"{f}.csv").exists(): summ.append({"variant": v, "group": g, "note": "DESeq2 failed"}); continue
        R = pd.read_csv(O / "deseq2" / f"{f}.csv"); R.insert(0, "group", g); R.insert(0, "variant", v)
        PP = pd.read_csv(O / "deseq2" / f"{f}_per_patient_log2FC.csv").set_index("gene"); R["n_pairs"] = PP.shape[1]
        R["n_pairs_same_direction"] = np.where(R.tested, (np.sign(PP.reindex(R.gene).to_numpy()) == np.sign(R.log2FC.to_numpy())[:, None]).sum(1), np.nan)
        own = OWN_SETS[LINEAGE[g]]; lm = LIN.reindex(R.gene).to_numpy()
        R["lineage_marker"] = lm; R["lineage_marker_flag"] = pd.notna(lm) & ~pd.Series(lm).isin(own).to_numpy()
        E = EXP.loc[R.gene, types]; R["highest_type"] = E.idxmax(1).to_numpy()
        R["fold_highest_vs_group"] = (E.max(1) / (EXP.loc[R.gene, g] + 1e-3)).to_numpy()
        R["expression_flag"] = (R.highest_type.map(LINEAGE) != LINEAGE[g]) & (R.fold_highest_vs_group >= SPILL_FOLD)
        R["possible_spillover"] = R.lineage_marker_flag | R.expression_flag
        R["de_gene"] = R.tested & (R.padj < 0.05) & (R.log2FC.abs() >= 0.5); R["direction"] = np.where(R.log2FC < 0, "Core-up", "Edge-up")
        rows.append(R)
        t = R[R.tested & R.pvalue.notna()]; k = int((t.pvalue < 0.05).sum()); n = len(t)
        summ.append({"variant": v, "group": g, "n_pairs": R.n_pairs.iloc[0], "tested": n, "nominal_P05": k, "five_percent_of_tested": round(0.05 * n, 1),
                     "de": int(R.de_gene.sum()), "de_core_up": int((R.de_gene & (R.log2FC < 0)).sum()), "de_edge_up": int((R.de_gene & (R.log2FC > 0)).sum()),
                     "de_all_pairs_agree": int((R.de_gene & (R.n_pairs_same_direction == R.n_pairs)).sum()), "de_spillover": int((R.de_gene & R.possible_spillover).sum())})
A = pd.concat(rows, ignore_index=True); A.to_csv(base / "all_genes.tsv", sep="\t", index=False, float_format="%.4g")
cols = ["variant", "group", "gene", "direction", "log2FC", "log2FC_shrunk_normal", "padj", "pvalue", "baseMean", "n_pairs_same_direction", "n_pairs",
        "possible_spillover", "highest_type", "fold_highest_vs_group", "lineage_marker"]
D = A[A.de_gene].sort_values(["variant", "group", "direction", "log2FC"]); D[cols].to_csv(base / "de_genes.tsv", sep="\t", index=False, float_format="%.4g")
S = pd.DataFrame(summ); S.to_csv(base / "group_summary.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
txt = f"[{a.cohort}] per group:\n" + S.round(4).to_string(index=False) + "\n\nDE genes:\n" + D[cols].round(4).to_string(index=False)
open(base / "summary.txt", "w").write(txt); print(txt)
