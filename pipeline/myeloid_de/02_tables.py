"""Step 2 tables (rules in common.py; written before looking).
Within: DE = tested & padj < 0.05 & |log2FC| >= 0.5; per-patient direction; spill flags (lineage marker of a non-myeloid lineage, or the
  highest-expressing class of another lineage >= 5x this group).  Check: GBM macrophage-like must equal gbm/pipeline/de/deseq2_main.
  Composition: per patient and region, share of macrophage-like among Myeloid_all cells (the Myeloid_all comparison mixes this in).
Between (from idhm_de/09 run on output/cross): same DE rule; relaxed folders only for contrasts that involve the cancers added by relaxing.
Interaction: Core vs Edge change compared between cancers (z of the log2FC difference, lfcSE of each paired fit), genes tested in both, BH per
  comparison x group.
Outputs: output/within_all.tsv, within_de.tsv, within_summary.tsv, composition.tsv, cross_all.tsv, cross_de.tsv, cross_summary.tsv,
         cross_both_regions.tsv, interaction.tsv, interaction_summary.tsv"""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from common import HERE, ROOT, GENE_SET, H5, MYELOID, lineage, load
O = HERE / "output"; G = json.load(open(GENE_SET))["identity_admixture_check_not_in_state_signatures"]; LIN = {g: k for k, v in G.items() for g in v}
rows, summ = [], []
for c in H5:
    E = pd.read_csv(O / "within" / c / "celltype_expression.tsv", sep="\t", index_col=0); types = [t for t in E.columns if t != "Myeloid_all"]
    for v in ["main", "relaxed"]:
        W = O / "within" / c / v; ov = pd.read_csv(W / "pb_overview.tsv", sep="\t"); ov = ov[ov.tested]
        for g, f in zip(ov.group, ov.file):
            if not (W / "deseq2" / f"{f}.csv").exists(): continue
            R = pd.read_csv(W / "deseq2" / f"{f}.csv"); PP = pd.read_csv(W / "deseq2" / f"{f}_per_patient_log2FC.csv").set_index("gene")
            R.insert(0, "group", g); R.insert(0, "variant", v); R.insert(0, "cancer", c); R["n_pairs"] = PP.shape[1]
            R["n_pairs_same_direction"] = np.where(R.tested, (np.sign(PP.reindex(R.gene).to_numpy()) == np.sign(R.log2FC.to_numpy())[:, None]).sum(1), np.nan)
            R["lineage_marker"] = R.gene.map(LIN); R["lineage_marker_flag"] = R.lineage_marker.notna() & (R.lineage_marker != "myeloid")
            Ee = E.loc[R.gene, types]; R["highest_type"] = Ee.idxmax(1).to_numpy(); R["fold_highest_vs_group"] = (Ee.max(1) / (E.loc[R.gene, g] + 1e-3)).to_numpy()
            R["expression_flag"] = (R.highest_type.map(lineage) != "myeloid") & (R.fold_highest_vs_group >= 5); R["possible_spillover"] = R.lineage_marker_flag | R.expression_flag
            R["de_gene"] = R.tested & (R.padj < 0.05) & (R.log2FC.abs() >= 0.5); R["direction"] = np.where(R.log2FC < 0, "Core-up", "Edge-up"); rows.append(R)
            summ.append({"cancer": c, "variant": v, "group": g, "n_pairs": R.n_pairs.iloc[0], "tested": int(R.tested.sum()), "nominal_P05": int((R.pvalue < 0.05).sum()),
                         "de": int(R.de_gene.sum()), "core_up": int((R.de_gene & (R.log2FC < 0)).sum()), "edge_up": int((R.de_gene & (R.log2FC > 0)).sum()),
                         "de_spillover": int((R.de_gene & R.possible_spillover).sum())})
A = pd.concat(rows, ignore_index=True); A.to_csv(O / "within_all.tsv", sep="\t", index=False, float_format="%.4g")
cols = ["cancer", "variant", "group", "gene", "direction", "log2FC", "padj", "n_pairs_same_direction", "n_pairs", "possible_spillover", "highest_type"]
D = A[A.de_gene].sort_values(["cancer", "group", "direction", "log2FC"]); D[cols].to_csv(O / "within_de.tsv", sep="\t", index=False, float_format="%.4g")
S = pd.DataFrame(summ); S.to_csv(O / "within_summary.tsv", sep="\t", index=False)
ref = pd.read_csv(ROOT / "gbm/pipeline/de/deseq2_main/macrophage-like.csv"); mine = A[(A.cancer == "GBM") & (A.group == "macrophage-like")]
m = ref.merge(mine, on="gene", suffixes=("_ref", "")); assert np.allclose(m.log2FC_ref.fillna(0), m.log2FC.fillna(0)) and (m.padj_ref.isna() == m.padj.isna()).all()
print("check passed: GBM macrophage-like equals gbm/pipeline/de/deseq2_main")
comp = []
for c in H5:
    cells, _, _ = load(c); q = cells[cells.type.isin(MYELOID)]
    t = pd.crosstab([q.patient, q.region], q.type); t["share_macrophage"] = t.get("macrophage-like", 0) / t.sum(1); t.insert(0, "cancer", c); comp.append(t.reset_index())
CP = pd.concat(comp, ignore_index=True).fillna(0); CP.to_csv(O / "composition.tsv", sep="\t", index=False, float_format="%.3g")
# between cancers
rows = []
for d in sorted((O / "cross").glob("*/*/deseq2.csv")):
    v, tag = d.parent.parent.name, d.parent.name; reg, grp = tag.split("_", 1); R = pd.read_csv(d)
    if v == "relaxed":
        new = pd.read_csv(O / "cross/overview.tsv", sep="\t").query("variant == 'relaxed' and region == @reg").set_index("group").new_vs_main
        add = [x for x in str(new.get(grp.replace("_", " "), new.get(grp, ""))).split(",") if x and x != "nan"]
        R = R[R.contrast.apply(lambda s: any(a in s.split(" vs ") for a in add))]
    R.insert(0, "group", grp); R.insert(0, "region", reg); R.insert(0, "variant", v); rows.append(R)
X = pd.concat(rows, ignore_index=True); X["de"] = X.padj.notna() & (X.padj < 0.05) & (X.log2FC.abs() >= 0.5); X["lineage_marker"] = X.gene.map(LIN)
X["higher_in"] = np.where(X.log2FC > 0, X.contrast.str.split(" vs ").str[0], X.contrast.str.split(" vs ").str[1]); X.to_csv(O / "cross_all.tsv", sep="\t", index=False, float_format="%.4g")
XD = X[X.de]; XD.to_csv(O / "cross_de.tsv", sep="\t", index=False, float_format="%.4g")
XS = X.groupby(["variant", "contrast", "group", "region"]).agg(tested=("padj", lambda s: int(s.notna().sum())), de=("de", "sum"),
        higher_first=("de", lambda s: int((s & (X.loc[s.index, "log2FC"] > 0)).sum())), higher_second=("de", lambda s: int((s & (X.loc[s.index, "log2FC"] < 0)).sum()))).reset_index()
XS.to_csv(O / "cross_summary.tsv", sep="\t", index=False)
c_, e_ = XD[XD.region == "Core"], XD[XD.region == "Edge"]
BR = c_.merge(e_, on=["contrast", "group", "gene"], suffixes=("_core", "_edge")); BR = BR[np.sign(BR.log2FC_core) == np.sign(BR.log2FC_edge)]
BR.to_csv(O / "cross_both_regions.tsv", sep="\t", index=False, float_format="%.4g")
# interaction
I = []
for c1, c2 in [("GBM", "Oligo"), ("GBM", "AA"), ("Oligo", "AA")]:
    for g in ["Myeloid_all", "macrophage-like", "microglia-like"]:
        a = A[(A.cancer == c1) & (A.group == g) & A.tested]; b = A[(A.cancer == c2) & (A.group == g) & A.tested]
        if a.empty or b.empty: continue
        m = a[["gene", "log2FC", "lfcSE", "variant"]].merge(b[["gene", "log2FC", "lfcSE", "variant"]], on="gene", suffixes=("_1", "_2"))
        m["diff"] = m.log2FC_1 - m.log2FC_2; m["z"] = m["diff"] / np.sqrt(m.lfcSE_1 ** 2 + m.lfcSE_2 ** 2); m["P"] = 2 * norm.sf(m.z.abs())
        m["FDR"] = multipletests(m.P, method="fdr_bh")[1]; m.insert(0, "group", g); m.insert(0, "comparison", f"{c1} vs {c2}"); I.append(m)
I = pd.concat(I, ignore_index=True); I["lineage_marker"] = I.gene.map(LIN); I.to_csv(O / "interaction.tsv", sep="\t", index=False, float_format="%.4g")
IS = I.groupby(["comparison", "group"]).agg(variants=("variant_1", lambda s: ",".join(sorted(set(s) | set(I.loc[s.index, "variant_2"])))), genes=("gene", "size"),
                                           fdr05=("FDR", lambda s: int((s < 0.05).sum()))).reset_index(); IS.to_csv(O / "interaction_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print("WITHIN summary:\n" + S.to_string(index=False)); print("\nWITHIN DE:\n" + D[cols].round(3).to_string(index=False))
print("\nmacrophage share of myeloid (median over patients):\n" + CP.groupby(["cancer", "region"]).share_macrophage.median().round(2).to_string())
print("\nBETWEEN summary:\n" + XS.to_string(index=False))
for (cn, g), q in BR.groupby(["contrast", "group"]):
    for h, qq in q.groupby("higher_in_core"):
        qq = qq.reindex(qq.log2FC_core.abs().sort_values(ascending=False).index)
        print(f"  both regions | {cn} | {g} | higher in {h} ({len(qq)}): " + ", ".join(f"{r.gene}{'†' if isinstance(r.lineage_marker_core, str) and r.lineage_marker_core != 'myeloid' else ''}" for r in qq.head(25).itertuples()))
print("\nINTERACTION summary:\n" + IS.to_string(index=False))
print(I[I.FDR < 0.05].sort_values(["comparison", "group", "P"])[["comparison", "group", "gene", "log2FC_1", "log2FC_2", "FDR", "lineage_marker"]].round(4).to_string(index=False))
