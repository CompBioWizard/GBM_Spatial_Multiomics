#!/usr/bin/env python3
"""Re-check the earlier IMC nucleus densities and Ki67 indices of imc_xenium_proliferation/14 against the readouts of 04.

The earlier values (output/msi_v4_core_level/cores.tsv) used the whole-canvas DNA median as the peak threshold; 04 here uses the median
inside tissue.  Same 18 GBM cores, same tissue rule, same Ki67 rule (>= 0.5); only the threshold differs.  The criteria below were fixed
before the run.
Reported per core: old vs new nuclei / mm2 and Ki67+ %, relative difference; across cores Spearman and the largest change.
Pre-set criteria, two separate verdicts:
  rank stability   - Spearman >= 0.90 for density and for Ki67+ % (conclusions that use only the ordering of cores can stand);
  absolute values  - density: median |relative change| <= 10 % and every core <= 25 %; Ki67+ %: every core within 2 percentage points
                     (if passed, the old numbers themselves remain valid).  Spearman alone would pass a uniform doubling of all densities.
Scope: this re-checks only the 18 whole-ROI values of imc_xenium_proliferation/14 (cores.tsv).  It does NOT validate the
  support-restricted counts and local 40-um indices of imc_xenium_proliferation/04, nor 12, 18, 20, 21, which also used the whole-canvas
  DNA median; those remain 'not re-checked'.  Figures/figure_MSI_Proliferating panel a defines high-Ki67 areas from Ki67-image peaks (spot
  density), not from DNA nuclei, so it is not affected by this threshold and is not flagged.
Output: output/imc/recheck_old_values.tsv"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; ROOT = Path(os.environ["GBM_ROOT"])
old = pd.read_csv(ROOT / "imc_xenium_proliferation/output/msi_v4_core_level/cores.tsv", sep="\t", index_col=0)
new = pd.read_csv(HERE / "output/imc/readouts.tsv", sep="\t").set_index("spot_id").loc[old.index]
T = pd.DataFrame({"old_nuclei_per_mm2": old.imc_nuclei_per_mm2, "new_nuclei_per_mm2": new.nuclei_per_mm2,
                  "old_ki67_pct": old.imc_ki67pos_pct, "new_ki67_pct": 100 * new.ki67_pos_nuclei_frac})
T["density_rel_change"] = T.new_nuclei_per_mm2 / T.old_nuclei_per_mm2 - 1; T["ki67_pp_change"] = T.new_ki67_pct - T.old_ki67_pct
r_d, r_k = spearmanr(T.old_nuclei_per_mm2, T.new_nuclei_per_mm2).statistic, spearmanr(T.old_ki67_pct, T.new_ki67_pct).statistic
rank_ok = r_d >= 0.90 and r_k >= 0.90
abs_ok = T.density_rel_change.abs().median() <= 0.10 and T.density_rel_change.abs().max() <= 0.25 and T.ki67_pp_change.abs().max() <= 2.0
T.to_csv(HERE / "output/imc/recheck_old_values.tsv", sep="\t", float_format="%.4g")
print(T.round(3).to_string()); print("Spearman density", round(r_d, 3), "| Ki67 %", round(r_k, 3), "| density |rel change| median / max", round(T.density_rel_change.abs().median(), 3),
      round(T.density_rel_change.abs().max(), 3), "| max |Ki67 change| pp", round(T.ki67_pp_change.abs().max(), 2))
print("RANK STABILITY:", "PASSED" if rank_ok else "FAILED", "| ABSOLUTE VALUES:", "PASSED" if abs_ok else "FAILED")
print("not re-checked by this script: imc_xenium_proliferation 04 (support / local indices), 12, 18, 20, 21")
