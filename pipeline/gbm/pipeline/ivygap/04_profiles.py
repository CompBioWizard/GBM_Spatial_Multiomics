"""Fig 4 c: Ivy GAP structure profiles of three gene groups taken from Fig 4a (analysis rules fixed before the run).
Groups (from the Fig 4a DE calls, figure4_v10.py rows): tumour Core program = Core-up rows DE (no spill flag) in a Glioblastoma malignant column;
macrophage-only Core-up = S100A4, VCAN, RNASET2 (S100A4 malignant DE is spill-flagged); Edge-up = KCNJ16, APOE, MS4A6A.  Score = mean over the group's genes of the per-gene z score of
log2(FPKM + 1) across the 122 reference-histology samples; tumour x structure = sample mean.
Tests: PAN vs CT and Edge-like (LE, IT) vs Core-like (CT, MVP, PAN), paired Wilcoxon over tumours, BH over the three groups.
With --idhwt the IDH-mutant tumour W31 is dropped and z scores are recomputed on the remaining samples -> output/v4_profiles_idhwt/.
Outputs: output/v4_profiles/{scores_tumour_structure.tsv, tests.tsv, groups.json}"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
ap = argparse.ArgumentParser(); ap.add_argument("--idhwt", action="store_true", help="drop W31-1-1 (IDH-mutant; Alvarez-Torres et al. BMC Cancer 2022, PMC8734263)"); ARGS = ap.parse_args()
IDH_MUT = {"W31-1-1"}
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; IV = ROOT / "refs/external_datasets/ivygap"; OUT = HERE / ("output/v4_profiles_idhwt" if ARGS.idhwt else "output/v4_profiles")
assert not OUT.exists(), f"{OUT} exists"
# Fig 4a calls (same tables as figure4_v10.py)
T = pd.read_csv(ROOT / "gbm/pipeline/de/results_deseq2_main/all_genes.tsv", sep="\t")
T = T[T.group.isin(["Malignant_all", "MES-like", "AC-like", "OPC-like", "NPC-like"])]
tum_de = set(T[T.de_gene.fillna(False).astype(bool) & ~T.possible_spillover.fillna(False).astype(bool)].gene)
CORE_UP = ["HILPDA", "LOX", "CAV1", "IGFBP5", "VIM", "IGFBP3", "ANXA1", "CNTNAP3B", "CD44", "NRP1", "RGS16", "S100A4", "VCAN", "RNASET2"]
GROUPS = {"Tumour Core program": [g for g in CORE_UP if g in tum_de], "Macrophage-only Core": [g for g in CORE_UP if g not in tum_de],
          "Edge": ["KCNJ16", "APOE", "MS4A6A"]}
assert len(GROUPS["Tumour Core program"]) == 11 and GROUPS["Macrophage-only Core"] == ["S100A4", "VCAN", "RNASET2"], GROUPS   # S100A4: malignant DE is spill-flagged
sums = dict(l.split()[::-1] for l in (IV / "SHA256SUMS").read_text().splitlines() if l.strip())
for f in ["fpkm_table.csv", "columns-samples.csv", "rows-genes.csv"]: assert hashlib.sha256((IV / f).read_bytes()).hexdigest() == sums[f], f
S = pd.read_csv(IV / "columns-samples.csv"); S = S[S.structure_name.str.endswith("sampled by reference histology")].copy()
S["structure"] = S.structure_abbreviation.str.split("-").str[0].map({"LE": "LE", "IT": "IT", "CT": "CT", "CTmvp": "MVP", "CTpan": "PAN"})
if ARGS.idhwt: S = S[~S.tumor_name.isin(IDH_MUT)].copy(); assert S.tumor_name.nunique() == 9   # z scores then use the remaining samples only
G = pd.read_csv(IV / "rows-genes.csv"); X = pd.read_csv(IV / "fpkm_table.csv", index_col=0)
allg = sum(GROUPS.values(), []); G = G[G.gene_symbol.isin(allg)]; assert len(G) == len(allg)
E = np.log2(X.loc[G.gene_id, S.rna_well_id.astype(str)].astype(float) + 1); E.index = G.gene_symbol.values
Z = E.sub(E.mean(1), axis=0).div(E.std(1, ddof=0), axis=0)
sc = pd.DataFrame({k: Z.loc[v].mean(0).values for k, v in GROUPS.items()}, index=E.columns).assign(tumour=S.tumor_name.values, structure=S.structure.values)
TS = sc.groupby(["tumour", "structure"]).mean()
def gm(structs): q = TS[TS.index.get_level_values("structure").isin(structs)]; return q.groupby("tumour").mean()
rows = []
for name, (a, b) in {"PAN vs CT": (gm(["CT"]), gm(["PAN"])), "Edge-like vs Core-like": (gm(["CT", "MVP", "PAN"]), gm(["LE", "IT"]))}.items():
    tum = sorted(set(a.index) & set(b.index))
    for k in GROUPS:
        d = b.loc[tum, k] - a.loc[tum, k]
        rows.append({"contrast": name, "group": k, "mean_diff_z": d.mean(), "n_tumours": len(tum), "n_positive": int((d > 0).sum()), "pvalue": wilcoxon(d).pvalue})
R = pd.DataFrame(rows); R["padj"] = R.groupby("contrast").pvalue.transform(lambda p: multipletests(p, method="fdr_bh")[1])
OUT.mkdir(parents=True); TS.to_csv(OUT / "scores_tumour_structure.tsv", sep="\t", float_format="%.4g"); R.to_csv(OUT / "tests.tsv", sep="\t", index=False, float_format="%.4g")
(OUT / "groups.json").write_text(json.dumps(GROUPS, indent=1))
print(GROUPS); print(R.round(3).to_string(index=False)); print(TS.groupby("structure").mean().loc[["LE", "IT", "CT", "MVP", "PAN"]].round(2))
