"""Step 4 of the Core vs Edge DE: combine pseudo-bulk and single-cell results, call the DE genes and write
the tables for Figure 4.  Thresholds are in CRIT: PB_FDR = 0.05, PB_ABS_LFC = 0.5, LR_FRAC = 0.9, SPILL_FOLD = 5
(also written to criteria_used.tsv).  Whole-cell counts only.  The LR direction is taken from the patient-adjusted beta;
the spillover expression flag is based on the overall highest-expressing type.
Per group x gene:
  pass_pb            edgeR tested, FDR < PB_FDR and |logFC| >= PB_ABS_LFC                           (Pai et al. pseudo-bulk rule)
  pass_lr            significant (p_val_adj < 0.05) in more than LR_FRAC of the 1,000 iterations     (Pai et al. single-cell rule)
                     counting only iterations with a converged fit, >= MIN_PAIRS effective pairs and the
                     patient-adjusted LR beta in the direction of the pseudo-bulk logFC                 (added in this project)
  tier1              pass_pb and pass_lr                                                             (Pai et al. intersection)
  pass_pairs         every paired patient has the same sign of Edge - Core logCPM as the model logFC  (added in this project)
  de_gene            tier1 and pass_pairs: the DE genes (a single DE-gene definition; the genes shown in Figure 4 are
                     selected from them after inspection of the results)
Columns reported but not used to call DE genes:
  lineage_marker_flag   gene is a lineage marker of another lineage (lineage_markers.csv, common.OWN_MARKERS)
  expression_flag       the highest-expressing of the 13 classes (per-1,000 whole-cell expression) belongs to another
                        lineage than this group and expresses the gene >= SPILL_FOLD times more than this group
  possible_spillover    either flag
  FDR_libsize           edgeR without TMM
  deseq2_agrees         DESeq2 (02b_run_deseq2.R, same samples and genes) has the same sign and padj < PB_FDR
Run protection: before merging, the h5ad must still match inputs_manifest.json, pb/, edger/ and
deseq2/ must carry the stamp of the current manifest, and every group must have lr/<group>_run_info.json with that stamp
and exactly common.N_ITER (1,000) iterations; otherwise the script stops.  Test runs (--out-suffix _test) live in other
folders and are never read.
Inputs: edger/, deseq2/, lr/, pb_overview.tsv, celltype_expression.tsv, lineage_markers.csv
Outputs (results/): all_genes_long.tsv (every group x gene, nothing removed), de_genes.tsv, tier1_genes.tsv, funnel.tsv,
candidates_logFC.tsv / candidates_status.tsv (the DE genes of any group x all tested groups, for choosing the Figure 4 genes;
status 0 = not DE, 1 = Pai intersection but not all pairs agree, 2 = DE gene, NA = not tested), volcano_<group>.tsv,
criteria_used.tsv"""
import json, numpy as np, pandas as pd
from common import HERE, LINEAGE, OWN_MARKERS, TYPE_ORDER, N_ITER, manifest_md5, read_stamp, check_h5ad_unchanged
check_h5ad_unchanged(); CUR = manifest_md5()
for d in ["pb", "edger", "deseq2"]:
    assert read_stamp(HERE / d) == CUR, f"{d}/ was not produced from the current inputs_manifest.json: rerun it"
CRIT = dict(PB_FDR=0.05, PB_ABS_LFC=0.5, LR_FRAC=0.9, SPILL_FOLD=5)
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
ov = pd.read_csv(HERE / "pb_overview.tsv", sep="\t"); ov = ov[ov.tested]
EXP = pd.read_csv(HERE / "celltype_expression.tsv", sep="\t", index_col=0)
LIN = pd.read_csv(HERE / "lineage_markers.csv").set_index("gene").lineage
rows = []
for g, f in zip(ov.group, ov.file):
    W = pd.read_csv(HERE / "edger" / f"{f}.csv").set_index("gene")
    info = json.loads((HERE / "lr" / f"{f}_run_info.json").read_text())
    assert info["inputs_stamp"] == CUR, f"lr/{f}: not produced from the current inputs: rerun 03_lr_subsample.py"
    assert info["iterations"] == N_ITER, f"lr/{f}: {info['iterations']} iterations, {N_ITER} required"
    L = pd.read_csv(HERE / "lr" / f"{f}_summary.csv").set_index("gene")
    assert (L.n_iter == N_ITER).all()
    D = pd.DataFrame(index=W.index); D["group"] = g
    for c in ["tested", "logFC", "logCPM", "PValue", "FDR", "n_pairs", "n_pairs_same_direction", "logFC_libsize", "FDR_libsize"]: D[c] = W[c]
    D["lr_n_iter"] = L.n_iter; D["lr_n_sig_beta_edge_up"] = L.n_sig_beta_edge_up; D["lr_n_sig_beta_core_up"] = L.n_sig_beta_core_up
    D["lr_n_sig_lfc_edge_up"] = L.n_sig_lfc_edge_up; D["lr_n_sig_lfc_core_up"] = L.n_sig_lfc_core_up   # descriptive only
    D["lr_median_beta"] = L.median_beta; D["lr_median_avg_log2FC"] = L.median_avg_log2FC; D["lr_avg_log2FC_all_cells"] = L.avg_log2FC_all_cells
    D["lr_n_nonconverged"] = L.n_nonconverged; D["lr_n_sig_excluded_nonconverged"] = L.n_sig_excluded_nonconverged
    D["lr_n_sig_excluded_few_pairs"] = L.n_sig_excluded_few_pairs
    Q = pd.read_csv(HERE / "deseq2" / f"{f}.csv").set_index("gene").reindex(D.index)
    D["deseq2_log2FC"] = Q.log2FC; D["deseq2_log2FC_shrunk_normal"] = Q.log2FC_shrunk_normal; D["deseq2_padj"] = Q.padj
    D["deseq2_pvalue_na"] = Q.pvalue_na; D["deseq2_indep_filtered"] = Q.indep_filtered
    D["deseq2_agrees"] = (np.sign(Q.log2FC) == np.sign(W.logFC)) & (Q.padj < CRIT["PB_FDR"])   # NaN padj -> False
    t = D.tested.astype(bool); up = D.logFC > 0
    D["pass_pb"] = t & (D.FDR < CRIT["PB_FDR"]) & (D.logFC.abs() >= CRIT["PB_ABS_LFC"])
    n_sig_dir = np.where(up, D.lr_n_sig_beta_edge_up, D.lr_n_sig_beta_core_up)     # direction = sign of the adjusted beta
    D["lr_n_sig_in_pb_direction"] = np.where(t, n_sig_dir, np.nan)
    D["pass_lr"] = t & (n_sig_dir > CRIT["LR_FRAC"] * N_ITER)
    D["tier1"] = D.pass_pb & D.pass_lr
    D["pass_pairs"] = t & (D.n_pairs_same_direction == D.n_pairs)
    D["de_gene"] = D.tier1 & D.pass_pairs
    # spillover flags
    own = OWN_MARKERS.get(g, set())
    D["lineage_marker"] = LIN.reindex(D.index)
    D["lineage_marker_flag"] = D.lineage_marker.notna() & ~D.lineage_marker.isin(own)
    E13 = EXP.loc[D.index, TYPE_ORDER]
    D["highest_type"] = E13.idxmax(1); D["highest_type_lineage"] = D.highest_type.map(LINEAGE)
    D["fold_highest_vs_group"] = E13.max(1) / (EXP.loc[D.index, g] + 1e-3)       # Malignant_all: all malignant cells pooled
    D["expression_flag"] = (D.highest_type_lineage != LINEAGE[g]) & (D.fold_highest_vs_group >= CRIT["SPILL_FOLD"])
    D["possible_spillover"] = D.lineage_marker_flag | D.expression_flag
    rows.append(D.reset_index())
A = pd.concat(rows, ignore_index=True)
A["direction"] = np.where(A.logFC > 0, "Edge up", np.where(A.logFC < 0, "Core up", ""))
A.to_csv(OUT / "all_genes_long.tsv", sep="\t", index=False, float_format="%.5g")
cols = ["group", "gene", "direction", "logFC", "FDR", "n_pairs_same_direction", "n_pairs", "lr_n_sig_in_pb_direction", "lr_median_beta",
        "lr_median_avg_log2FC", "pass_pairs", "de_gene", "deseq2_agrees", "possible_spillover", "highest_type", "fold_highest_vs_group"]
A[A.tier1].sort_values(["group", "direction", "logFC"])[cols].to_csv(OUT / "tier1_genes.tsv", sep="\t", index=False, float_format="%.4g")
A[A.de_gene].sort_values(["group", "direction", "logFC"])[cols].to_csv(OUT / "de_genes.tsv", sep="\t", index=False, float_format="%.4g")
def among_de(col, val=True):
    return lambda s: int((s & (A.loc[s.index, col] == val)).sum())
F = A.groupby("group", sort=False).agg(n_pairs=("n_pairs", "max"), genes_tested=("tested", "sum"), pass_pb=("pass_pb", "sum"),
                                       pass_lr=("pass_lr", "sum"), tier1=("tier1", "sum"), de_genes=("de_gene", "sum"),
                                       de_edge_up=("de_gene", lambda s: int((s & (A.loc[s.index, "logFC"] > 0)).sum())),
                                       de_core_up=("de_gene", lambda s: int((s & (A.loc[s.index, "logFC"] < 0)).sum())),
                                       de_spillover_flag=("de_gene", among_de("possible_spillover")),
                                       de_deseq2_agrees=("de_gene", among_de("deseq2_agrees")),
                                       pass_pb_deseq2_agrees=("pass_pb", among_de("deseq2_agrees")))
F.to_csv(OUT / "funnel.tsv", sep="\t"); print(F.to_string())
# candidate tables for choosing the Figure 4 genes: DE genes of any group x all tested groups; volcano per group
genes = sorted(A.loc[A.de_gene, "gene"].unique())
H = A[A.gene.isin(genes)].pivot(index="gene", columns="group", values="logFC").reindex(columns=list(ov.group))
st = A.assign(s=np.where(~A.tested.astype(bool), np.nan, np.where(A.de_gene, 2, np.where(A.tier1, 1, 0))))
S = st[st.gene.isin(genes)].pivot(index="gene", columns="group", values="s").reindex(columns=list(ov.group))
H.to_csv(OUT / "candidates_logFC.tsv", sep="\t", float_format="%.4g"); S.to_csv(OUT / "candidates_status.tsv", sep="\t", float_format="%.0f")
for g, f in zip(ov.group, ov.file):
    A[A.group == g][["gene", "tested", "logFC", "PValue", "FDR", "tier1", "de_gene", "possible_spillover", "deseq2_log2FC", "deseq2_padj"]].to_csv(
        OUT / f"volcano_{f}.tsv", sep="\t", index=False, float_format="%.5g")
pd.Series(CRIT).to_csv(OUT / "criteria_used.tsv", sep="\t", header=False)
