#!/usr/bin/env python3
"""Summary table of the Core vs Edge compositional comparison.

Combines the sccomp effects of the main run (output/sccomp_v1) and of the run without outlier removal (output/sccomp_nooutlier_v1) with the
per-patient fractions (output/counts_v1/fractions.tsv), per cohort, level and category:
  significant  c_FDR < 0.05 and the interval [c_lower, c_upper] excludes 0;
  robust       significant in both runs, with the same sign of c_effect in both runs and the same sign as the mean paired difference (Edge - Core);
  n_dir        patients in the direction of the sccomp effect = sum((Edge - Core) * sign(c_effect) > 0); n_zero = patients with no change.
Output: output/summary_v2.tsv.  Rows whose n_dir or robust call differ from output/summary_v1.tsv (which counted n - n_up patients for negative
effects, so that zero changes were counted as decreases) are printed."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parents[1] / "output"
A = pd.read_csv(H / "sccomp_v1/effects.csv"); B = pd.read_csv(H / "sccomp_nooutlier_v1/effects.csv"); F = pd.read_csv(H / "counts_v1/fractions.tsv", sep="\t")
P = F.pivot_table(index=["cohort", "level", "category", "patient"], columns="region", values="fraction").reset_index(); P["d"] = P.Edge - P.Core
M = A.merge(B, on=["cohort", "level", "category"], suffixes=("", "_noout"))
sig = lambda lo, hi, q: (q < 0.05) & ((lo > 0) | (hi < 0))
rows = []
for r in M.itertuples():
    d = P[(P.cohort == r.cohort) & (P.level == r.level) & (P.category == r.category)].d.values
    rows.append(dict(mean_pp=100 * d.mean(), n=len(d), n_dir=int(((d * np.sign(r.c_effect)) > 0).sum()), n_zero=int((d == 0).sum())))
M = pd.concat([M, pd.DataFrame(rows)], axis=1)
M["main"] = sig(M.c_lower, M.c_upper, M.c_FDR); M["noout"] = sig(M.c_lower_noout, M.c_upper_noout, M.c_FDR_noout)
M["same_sign"] = (M.c_effect * M.c_effect_noout > 0) & (M.c_effect * M.mean_pp > 0); M["robust"] = M.main & M.noout & M.same_sign
M.to_csv(H / "summary_v2.tsv", sep="\t", index=False, float_format="%.4f")
old = pd.read_csv(H / "summary_v1.tsv", sep="\t").set_index(["cohort", "level", "category"]); new = M.set_index(["cohort", "level", "category"])
diff = new[(new.n_dir != old.n_dir.reindex(new.index)) | (new.robust != old.robust.reindex(new.index))]
print("rows changed vs v1:"); print(diff[["n_dir", "n_zero", "n", "robust"]].join(old[["n_dir", "robust"]], rsuffix="_v1").to_string())
