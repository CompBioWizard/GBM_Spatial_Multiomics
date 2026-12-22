"""Checks whether DESeq2 (same pseudobulk samples as the edgeR main analysis) adds Core / Edge genes supported by IVY GAP.
IVY GAP LE - CT (log2(FPKM + 1) ~ structure + random intercept per tumour, CT and LE samples) for every panel gene that the DE
tested; concordance (sign of LE - CT matches sign of our Edge - Core logFC) for: edgeR-significant, DESeq2-significant, DESeq2-only, and the
background of all tested gene x group; also among genes with IVY GAP P < 0.05.  Significant = FDR / padj < 0.05 and |logFC| >= 0.5.
Output: output/v2_deseq2_check/ (ivy_all_genes.tsv, concordance.tsv)"""
import os
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import binomtest
warnings.filterwarnings("ignore")
ROOT = os.environ["GBM_ROOT"]; IV = f"{ROOT}/refs/external_datasets/ivygap"; P = f"{ROOT}/gbm/pipeline"; OUT = f"{P}/ivygap/output/v2_deseq2_check"
S = pd.read_csv(f"{IV}/rna_seq_samples_details.csv"); S = S[S.study_name == "Anatomic Structures RNA Seq"].copy(); S["structure"] = S.structure_acronym.str.replace("-reference-histology", "", regex=False)
G = pd.read_csv(f"{IV}/rows-genes.csv"); F = pd.read_csv(f"{IV}/fpkm_table.csv", index_col=0); F.columns = F.columns.astype(int)
F.index = F.index.map(dict(zip(G.gene_id, G.gene_symbol))); F = F.groupby(level=0).mean()
X = np.log2(F[S.sample_id.values] + 1); meta = S.set_index("sample_id")[["tumor_name", "structure"]]
A = pd.read_csv(f"{P}/de/results/all_genes_long.tsv", sep="\t"); A = A[A.tested].copy()
genes = sorted(set(A.gene) & set(X.index)); rows = []
for g in genes:
    d = meta.assign(y=X.loc[g].values); d = d[d.structure.isin(["CT", "LE"])]; d["LE"] = (d.structure == "LE").astype(int)
    try: r = smf.mixedlm("y ~ LE", d, groups=d.tumor_name).fit(reml=False); rows.append({"gene": g, "LE_minus_CT": r.params["LE"], "P": r.pvalues["LE"]})
    except Exception: rows.append({"gene": g, "LE_minus_CT": np.nan, "P": np.nan})
I = pd.DataFrame(rows); I.to_csv(f"{OUT}/ivy_all_genes.tsv", sep="\t", index=False)
A = A.merge(I, on="gene"); A["edger_sig"] = (A.FDR < 0.05) & (A.logFC.abs() >= 0.5); A["deseq_sig"] = (A.deseq2_padj < 0.05) & (A.deseq2_log2FC.abs() >= 0.5)
A["agree"] = np.sign(A.LE_minus_CT) == np.sign(A.deseq2_log2FC)
out = []
for name, m in [("all tested gene x group (background)", A.tested), ("background with |logFC| >= 0.5", A.logFC.abs() >= 0.5), ("edgeR significant", A.edger_sig),
                ("DESeq2 significant", A.deseq_sig), ("DESeq2 only (not edgeR)", A.deseq_sig & ~A.edger_sig),
                ("DESeq2 only, Malignant_all", A.deseq_sig & ~A.edger_sig & (A.group == "Malignant_all")),
                ("DESeq2 only, OPC-like", A.deseq_sig & ~A.edger_sig & (A.group == "OPC-like")),
                ("DESeq2 only, macrophage-like", A.deseq_sig & ~A.edger_sig & (A.group == "macrophage-like"))]:
    for sub, mm in [("all", m), ("IVY P < 0.05", m & (A.P < 0.05))]:
        d = A[mm & A.LE_minus_CT.notna()]; k, n = int(d.agree.sum()), len(d)
        out.append({"set": name, "subset": sub, "n": n, "agree": k, "share": k / n if n else np.nan, "binom_P": binomtest(k, n).pvalue if n else np.nan})
C = pd.DataFrame(out); C.to_csv(f"{OUT}/concordance.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(C.round(4).to_string(index=False))
