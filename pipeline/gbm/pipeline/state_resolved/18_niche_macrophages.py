"""Macrophage TGFBI / APOE / TREM2 across niches within the same ROI (analysis rules fixed before running).  Macrophages
assigned to state_composition grid squares (ok50 & primary_adequate; floor(x / 25 + 0.5)); niche counted in a ROI with >= 20 macrophages,
ROI needs >= 2 counted niches.  Per ROI OLS: ln(1 + CP10k) ~ niche (cell means) + centred log(total counts) -> depth-adjusted niche means;
pair differences where both niches are counted; patient value = mean of its ROIs; descriptive unless >= 5 patients.
Output: output/v1/6_5c_niche_macrophages/"""
from itertools import combinations
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import ttest_1samp
from common import PIPE, REF, outdir, manifest
GRID, H5A, H5Q = PIPE / "niche_redo/output/v1/resolution_checks/state_composition/grid_niches.parquet", PIPE / "annotate/output/v1/gbm_annotated.h5ad", PIPE / "qc_cluster/gbm_qc_clustered.h5ad"
PRIMARY = ["TGFBI", "APOE", "TREM2"]; GENES = PRIMARY + REF; MIN = 20; N = [f"S{i}" for i in range(1, 6)]
g = pd.read_parquet(GRID); g = g[g.ok50 & g.primary_adequate].copy(); g["niche"] = "S" + g.niche.astype(int).astype(str); look = g.set_index(["roi", "gx", "gy"]).niche
o = ad.read_h5ad(H5A, backed="r").obs[["sample", "annotation", "x_centroid", "y_centroid"]].copy(); o["roi"] = o["sample"].astype(str)
m = o[o.annotation == "macrophage-like"].copy(); m["gx"] = np.floor(m.x_centroid / 25 + .5).astype(int); m["gy"] = np.floor(m.y_centroid / 25 + .5).astype(int)
m["niche"] = look.reindex(pd.MultiIndex.from_frame(m[["roi", "gx", "gy"]])).to_numpy(); m = m[m.niche.notna()].copy()
cnt = m.groupby(["roi", "niche"]).size(); keep = cnt[cnt >= MIN]; nroi = keep.groupby(level=0).size(); rois = nroi.index[nroi >= 2]
m = m[m.roi.isin(rois) & pd.MultiIndex.from_frame(m[["roi", "niche"]]).isin(keep.index)].copy(); m["patient"] = m.roi.str.split("_").str[0]
x = ad.read_h5ad(H5Q); vn = list(x.var_names); pos = x.obs_names.get_indexer(m.index); assert (pos >= 0).all()
Cm = sp.csr_matrix(x.layers["counts"])[pos]; m["tot"] = np.asarray(Cm.sum(1)).ravel()
for gname in GENES: m[gname] = np.log1p(np.asarray(Cm[:, vn.index(gname)].todense()).ravel() / m.tot * 1e4)
del x, Cm
rows = []
for roi, q in m.groupby("roi"):
    ns = sorted(q.niche.unique()); X = pd.get_dummies(q.niche).reindex(columns=ns).astype(float); X["lt"] = np.log(q.tot) - np.log(q.tot).mean()
    B = np.linalg.lstsq(X.to_numpy(float), q[GENES].to_numpy(float), rcond=None)[0]
    for i, n in enumerate(ns):
        for gi, gname in enumerate(GENES): rows.append(dict(roi=roi, patient=roi.split("_")[0], niche=n, macrophages=int((q.niche == n).sum()), gene=gname, adj_mean=B[i, gi]))
A = pd.DataFrame(rows); pairs = []
for (roi, gname), q in A.groupby(["roi", "gene"]):
    q = q.set_index("niche")
    for a, b in combinations(N, 2):
        if a in q.index and b in q.index: pairs.append(dict(roi=roi, patient=q.patient.iloc[0], gene=gname, pair=f"{a}-{b}", diff=q.loc[a, "adj_mean"] - q.loc[b, "adj_mean"]))
PR = pd.DataFrame(pairs); PP = PR.groupby(["gene", "pair", "patient"])["diff"].mean().reset_index()
PS = PP.groupby(["gene", "pair"])["diff"].agg(patients="size", first_higher=lambda v: int((v > 0).sum()), mean="mean").reset_index()
PS["p_t"] = [ttest_1samp(PP[(PP.gene == r.gene) & (PP.pair == r.pair)]["diff"], 0).pvalue if r.patients >= 5 else np.nan for r in PS.itertuples()]
D = outdir("6_5c_niche_macrophages"); m[["roi", "niche", "tot"] + GENES].to_csv(D / "macrophages.tsv.gz", sep="\t", float_format="%.5g")
A.to_csv(D / "roi_niche_adjusted_means.tsv", sep="\t", index=False, float_format="%.5g"); PP.to_csv(D / "pairs_patient.tsv", sep="\t", index=False, float_format="%.5g")
PS.to_csv(D / "pairs_summary.tsv", sep="\t", index=False, float_format="%.5g")
manifest(D, [GRID, H5A, H5Q], __file__, {"min_macrophages_per_niche": MIN, "rois": list(rois), "outcome": "ln(1 + CP10k), depth-adjusted niche means"})
pd.set_option("display.width", 220); print(cnt.loc[list(rois)].unstack(fill_value=0).to_string())
print(PS[PS.gene.isin(PRIMARY)].round(3).to_string(index=False))
print(PR[(PR.gene == "TGFBI") & PR.pair.isin(["S2-S4", "S1-S4", "S1-S2"])].round(3).to_string(index=False))
