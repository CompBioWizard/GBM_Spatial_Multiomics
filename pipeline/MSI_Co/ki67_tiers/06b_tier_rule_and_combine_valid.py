"""Apply the tier rule to all 430 reliable MSI peaks and combine it with the three-modality grid ranks of 05b (output/three_modality_v2).

Step 1, tier rule (does not involve the grid): AUC high vs rest >= 0.8, median high / median rest >= 1.3, and >= 2 of the 6 high ROIs above
  every other ROI; core means on the raw scale, 18 GBM ROIs, Ki67 tiers from METHODS_LOCK.json of msi_v13_six_vs_six_20261008.  The tier-rule
  thresholds were set after inspection of the data.
Step 2, combination: passes the tier rule AND three-modality rank <= N at both 100 and 200 um (N = 10, 15, 20, 30); the ranks come from 05b,
  in which missing MSI values are excluded per peak.
Output: output/selection_v2/tier_rule_all430.tsv, combined.tsv
"""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["GBM_ROOT"]); HERE = Path(__file__).resolve().parent
OUT = HERE / "output/selection_v2"; OUT.mkdir(parents=True, exist_ok=False)
M = pd.read_csv(ROOT / "multimodal_integration/00_prepare/output/msi/metabolite_core_means.tsv", sep="\t").set_index("spot")
A = pd.read_csv(ROOT / "multimodal_integration/00_prepare/output/msi/metabolite_annotation.tsv", sep="\t"); rel = A[A.reliable.astype(bool)].reset_index(drop=True)
K = pd.read_csv(ROOT / "imc_xenium_proliferation/output/msi_v12_patient_holdout/legacy_roi_metadata.tsv", sep="\t", index_col=0).imc_ki67pos_pct
LK = json.loads((ROOT / "imc_xenium_proliferation/output/msi_v13_six_vs_six_20261008/METHODS_LOCK.json").read_text())
HI = LK["high"]; ROIS = HI + LK["middle_retained_in_original_analysis"] + LK["low"]; REST = [r for r in ROIS if r not in HI]
assert len(set(ROIS)) == 18 and set(ROIS) == set(K.index)
mz_all = np.array([float(c) for c in M.columns])
rows = []
for m_, nm in zip(rel.mz.values, rel.name.astype(str).values):
    col = M.columns[np.argmin(np.abs(mz_all - m_))]; x = M.loc[ROIS, col].astype(float); h, r = x[HI].values, x[REST].values
    auc = float(((h[:, None] > r[None, :]) + .5 * (h[:, None] == r[None, :])).mean())
    rows.append(dict(mz=m_, name=nm, auc_high_vs_rest=auc, fold_median=float(np.median(h) / np.median(r)), above_max=int((h > r.max()).sum())))
T = pd.DataFrame(rows); T["tier_rule"] = (T.auc_high_vs_rest >= .8) & (T.fold_median >= 1.3) & (T.above_max >= 2)
G = {}
for b in (100, 200):
    R = pd.read_csv(HERE / f"output/three_modality_v2/ranking_B{b}.tsv", sep="\t")[["mz", "rank_3mod", "rho_IMC_Ki67", "rho_Xenium_prolif_tumour"]]
    R.columns = ["mz", f"rank_{b}", f"rhoIMC_{b}", f"rhoXen_{b}"]; G[b] = R
T = T.merge(G[100], on="mz").merge(G[200], on="mz"); assert len(T) == 430
T.to_csv(OUT / "tier_rule_all430.tsv", sep="\t", index=False, float_format="%.4f")
print("tier rule passes:", int(T.tier_rule.sum()))
print(T[T.tier_rule].sort_values("rank_100")[["mz", "name", "auc_high_vs_rest", "fold_median", "above_max", "rank_100", "rank_200"]].round(3).to_string(index=False))
comb = []
for N in (10, 15, 20, 30):
    s = T[T.tier_rule & (T.rank_100 <= N) & (T.rank_200 <= N)].sort_values("rank_100")
    comb.append(dict(N=N, n=len(s), peaks="; ".join(f"{m:.4f} {n if n != 'nan' else ''}".strip() for m, n in zip(s.mz, s.name))))
    print(f"N={N}: {len(s)} -> {comb[-1]['peaks']}")
pd.DataFrame(comb).to_csv(OUT / "combined.tsv", sep="\t", index=False)
