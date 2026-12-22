"""Figure 5B: share of each niche S1-S5 per ROI, Core vs Edge.  Descriptive only, no statistical test.
Input: gbm/pipeline/niche_redo/output/v1/resolution_checks/state_composition/ROI_niche_shares.tsv (checked against grid_niches.parquet).
ROIs: primary_adequate (15 ROIs, 9 patients).  Share = niche grids / ok50 grids in the ROI.  Paired patients: those with an adequate
Core and an adequate Edge ROI.
Output: output/v1/B_niche_shares/{roi_shares.tsv, summary.tsv, manifest.json}"""
import numpy as np, pandas as pd
from common import ROOT, outdir, manifest
SC = ROOT / "gbm/pipeline/niche_redo/output/v1/resolution_checks/state_composition"
SH, GR, DEF = SC / "ROI_niche_shares.tsv", SC / "grid_niches.parquet", SC / "niche_definitions.tsv"
NAMES = {1: "S1 OPC-rich", 2: "S2 AC-rich", 3: "S3 NPC / microglia", 4: "S4 MES / macrophage / stroma", 5: "S5 Brain / vascular"}
s = pd.read_csv(SH, sep="\t"); s = s[s.primary_adequate.astype(bool)].copy()
assert s.roi.nunique() == 15 and s.patient.nunique() == 9 and len(s) == 75, (s.roi.nunique(), s.patient.nunique(), len(s))
g = pd.read_parquet(GR); g = g[g.ok50 & g.primary_adequate]
chk = g.groupby("roi").niche.value_counts(normalize=True).rename("share_chk").reset_index()
m = s.merge(chk, on=["roi", "niche"], how="left").fillna({"share_chk": 0.0})
assert np.allclose(m.share, m.share_chk, atol=1e-12), "shares differ from grid_niches.parquet"
s["niche_name"] = s.niche.map(NAMES)
rows = []
for n, q in s.groupby("niche"):
    w = q.pivot_table(index="patient", columns="region", values="share", aggfunc="mean")
    pair = w.dropna(subset=["Core", "Edge"]) if {"Core", "Edge"} <= set(w.columns) else w.iloc[:0]
    rows.append(dict(niche=n, niche_name=NAMES[n], core_rois=int((q.region == "Core").sum()), edge_rois=int((q.region == "Edge").sum()),
                     core_median=float(q[q.region == "Core"].share.median()), edge_median=float(q[q.region == "Edge"].share.median()),
                     paired_patients=len(pair), edge_gt_core=int((pair.Edge > pair.Core).sum()), core_gt_edge=int((pair.Core > pair.Edge).sum()),
                     median_paired_diff_edge_minus_core=float((pair.Edge - pair.Core).median()) if len(pair) else np.nan, paired_list=",".join(pair.index)))
S = pd.DataFrame(rows)
D = outdir("B_niche_shares")
s[["roi", "patient", "region", "niche", "niche_name", "n_centers", "n_eligible", "share", "substantial"]].to_csv(D / "roi_shares.tsv", sep="\t", index=False, float_format="%.6g")
S.to_csv(D / "summary.tsv", sep="\t", index=False, float_format="%.4g")
manifest(D, [SH, GR, DEF], __file__, {"rois": "primary_adequate", "share": "niche grids / ok50 grids in the ROI", "test": "none (descriptive)"})
pd.set_option("display.width", 220); print(S.round(3).to_string(index=False)); print("check passed: shares equal grid_niches.parquet")
