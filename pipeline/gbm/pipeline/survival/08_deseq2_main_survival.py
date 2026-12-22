"""Survival and IVY GAP check for the DESeq2-main DE genes (de/results_deseq2_main/de_genes.tsv; DESeq2 own filtering).  Same rules as all earlier
methods: meta_lib.run on the union of DE genes (TCGA U133A + CGGA 693 + CGGA 325 IDH-wt; Cox OS ~ z(expression) + age + sex; fixed-effect meta;
BH over these genes; associated = meta FDR < 0.05).  IVY GAP: LE - CT per gene from ivygap/output/v2_deseq2_check/ivy_all_genes.tsv (all panel
genes, mixed model with tumour random intercept); concordance = sign(LE - CT) equals sign(our Edge - Core log2FC), per DE gene x group, against the
background of all tested gene x group.  Output: survival/output/v2_deseq2_main/ (survival.tsv, ivy_concordance.tsv)"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import meta_lib
P = os.environ["GBM_ROOT"] + "/gbm/pipeline"; OUT = f"{P}/survival/output/v2_deseq2_main"; os.makedirs(OUT, exist_ok=True)
A = pd.read_csv(f"{P}/de/results_deseq2_main/all_genes.tsv", sep="\t"); D = A[A.de_gene].copy()
I = pd.read_csv(f"{P}/ivygap/output/v2_deseq2_check/ivy_all_genes.tsv", sep="\t").set_index("gene")
A["ivy"] = A.gene.map(I.LE_minus_CT); A["agree"] = np.sign(A.ivy) == np.sign(A.log2FC); A["spill"] = A.possible_spillover.fillna(False).astype(bool)
rows = []
for name, m in [("background: all tested gene x group", A.tested), ("background: |log2FC| >= 0.5", A.tested & (A.log2FC.abs() >= 0.5)), ("DE genes", A.de_gene),
                ("DE genes, not flagged spill-over", A.de_gene & ~A.spill), ("DE genes, flagged spill-over", A.de_gene & A.spill)]:
    d = A[m & A.ivy.notna()]; k, n = int(d.agree.sum()), len(d); rows.append({"set": name, "n": n, "agree": k, "share": k / n if n else np.nan, "binom_P": binomtest(k, n).pvalue if n else np.nan})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/ivy_concordance.tsv", sep="\t", index=False)
genes = sorted(D.gene.unique()); _, M = meta_lib.run(genes)
ann = D.groupby("gene").agg(groups=("group", lambda s: ",".join(sorted(s))), direction=("direction", lambda s: ",".join(sorted(set(s)))),
                            possible_spillover=("possible_spillover", lambda s: bool(s.fillna(False).astype(bool).any())))
M = M.merge(ann.reset_index(), on="gene", how="left"); M["ivy_LE_minus_CT"] = M.gene.map(I.LE_minus_CT); M.to_csv(f"{OUT}/survival.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 230)
print("IVY GAP concordance:\n" + C.round(4).to_string(index=False))
print(f"\nsurvival: {len(genes)} DE genes, tested {len(M)}, meta FDR < 0.05: {int(M.associated.sum())}")
cols = [c for c in ["gene", "groups", "direction", "possible_spillover", "HR", "lo", "hi", "P", "FDR", "I2", "associated", "ivy_LE_minus_CT"] if c in M.columns]
print(M.sort_values("P")[cols].head(12).round(4).to_string(index=False))
