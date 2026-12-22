"""Figure 5: distance of MES-like vs AC-like cells to the nearest RNA-annotated vascular cell in the same ROI, shown for Core ROIs.
Input: gbm/pipeline/state_environment/output/B_local_environment_v1/cell_features_r30.tsv.gz (per cell) and the audited per-ROI
table B1_r30_min20_roi_differences.tsv (feature dist_vascular), which the recomputed means must reproduce.
Primary: per Core ROI with >= 20 AC and >= 20 MES, mean(MES) - mean(AC).  Sensitivity (table only): median(MES) - median(AC).
Output: output/v1/C_vessel_distance/{roi_all.tsv, roi_core.tsv, summary.tsv, manifest.json}"""
import numpy as np, pandas as pd
from common import ROOT, outdir, manifest
B = ROOT / "gbm/pipeline/state_environment/output/B_local_environment_v1"
CF, RD = B / "cell_features_r30.tsv.gz", B / "B1_r30_min20_roi_differences.tsv"
c = pd.read_csv(CF, sep="\t", usecols=["cell_id", "patient", "roi", "region", "state", "dist_vascular"])
c = c[c.state.isin(["AC-like", "MES-like"]) & np.isfinite(c.dist_vascular)]
rows = []
for (roi, pat, reg), q in c.groupby(["roi", "patient", "region"]):
    a, m = q[q.state == "AC-like"].dist_vascular, q[q.state == "MES-like"].dist_vascular
    if len(a) < 20 or len(m) < 20: continue
    rows.append(dict(roi=roi, patient=pat, region=reg, n_ac=len(a), n_mes=len(m), mean_ac=a.mean(), mean_mes=m.mean(), diff_mean=m.mean() - a.mean(),
                     median_ac=a.median(), median_mes=m.median(), diff_median=m.median() - a.median()))
R = pd.DataFrame(rows)
ref = pd.read_csv(RD, sep="\t"); ref = ref[ref.feature == "dist_vascular"]
k = R.merge(ref[["roi", "mean_a", "mean_b", "diff_cell_weighted"]], on="roi", how="outer", indicator=True)
assert (k._merge == "both").all(), "ROI set differs from the audited table"
tol = dict(atol=6e-5, rtol=0)   # the audited table is rounded to 4 decimals
assert np.allclose(k.mean_ac, k.mean_a, **tol) and np.allclose(k.mean_mes, k.mean_b, **tol) and np.allclose(k.diff_mean, k.diff_cell_weighted, **tol), "means differ from the audited table"
core = R[R.region == "Core"].sort_values("patient")
S = pd.DataFrame([dict(rois=len(core), patients=core.patient.nunique(), mes_farther_mean=int((core.diff_mean > 0).sum()), median_diff_mean=core.diff_mean.median(),
                       mes_farther_median=int((core.diff_median > 0).sum()), median_diff_median=core.diff_median.median(),
                       edge_rois=int((R.region == "Edge").sum()), edge_mes_farther_mean=int((R[R.region == "Edge"].diff_mean > 0).sum()))])
D = outdir("C_vessel_distance")
R.to_csv(D / "roi_all.tsv", sep="\t", index=False, float_format="%.4f"); core.to_csv(D / "roi_core.tsv", sep="\t", index=False, float_format="%.4f")
S.to_csv(D / "summary.tsv", sep="\t", index=False, float_format="%.4f")
manifest(D, [CF, RD], __file__, {"distance": "nearest RNA-annotated vascular cell in the same ROI (state_environment B)", "min_cells": 20, "region_shown": "Core"})
pd.set_option("display.width", 220); print(R.round(2).to_string(index=False)); print(S.round(2).to_string(index=False)); print("check passed: means equal the audited B1 table")
