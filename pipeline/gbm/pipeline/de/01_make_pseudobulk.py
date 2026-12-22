"""Step 1 of the Core vs Edge DE: pseudo-bulk samples and per-cell-type reference tables.
Pseudo-bulk: per group, sum of whole-cell counts (layers["counts"]) over the cells of each patient x region; only paired
patients (>= MIN_CELLS cells in both regions, common.paired_patients) are used.  Groups with < MIN_PAIRS pairs are written
to pb_overview.tsv as not tested.
Reference tables for the spillover flags in 04_intersect.py (cells of all 13 classes, whole data, not only paired patients):
  celltype_expression.tsv  per type (and Malignant_all pooled), transcripts of the gene per 1,000 transcripts of that type
  lineage_markers.csv      lineage marker genes (GENE_SET_v1.1.json identity_admixture_check_not_in_state_signatures)
All cells carry their frozen labels (identity v1 + state v1 of this pipeline): one label set is used, with no subset
variants such as support-clear-only or low-confidence-excluded.  Each sample row records,
for description only, how many of its cells come from units whose state is support clear / program weak / ambiguous and
of low malignancy confidence; support_balance.tsv sums these by group and region.
Also writes inputs_manifest.json and pb/inputs_stamp.txt (its md5); every later step checks or carries this stamp.
Run (from GBM/): python3 gbm/pipeline/de/01_make_pseudobulk.py
Outputs: pb/<group>_{samples,counts}.csv, pb_overview.tsv, support_balance.tsv, the two tables above"""
import json, numpy as np, pandas as pd
from common import (HERE, GENE_SET, MIN_CELLS, MIN_PAIRS, GROUPS, STATES, TYPE_ORDER, fname, load_cells, group_mask, paired_patients,
                    write_stamp)
cells, genes, Cw = load_cells(write_manifest=True)
print(f"cells {len(cells)}, genes {len(genes)}")
import shutil; shutil.rmtree(HERE / "pb", ignore_errors=True); (HERE / "pb").mkdir()   # no stale samples from an earlier run
rows = []; bal = []
for g in GROUPS:
    m = group_mask(cells, g); pts = paired_patients(cells, m)
    rows.append({"group": g, "file": fname(g), "n_cells_total": int(m.sum()), "n_pairs": len(pts), "patients": ",".join(pts),
                 "tested": len(pts) >= MIN_PAIRS})
    if not pts: rows[-1]["cells_in_kept_samples"] = 0; continue
    S = []; Mw = []
    for p in pts:
        for r in ["Core", "Edge"]:
            idx = np.where(m & (cells.patient.values == p) & (cells.region.values == r))[0]
            sup = cells.state_support.values[idx]
            S.append({"patient": p, "region": r, "n_cells": len(idx), "sample": f"{p}_{r}",
                      "n_support_clear": int((sup == "support clear").sum()), "n_program_weak": int((sup == "program weak").sum()),
                      "n_ambiguous": int((sup == "primary not supported / ambiguous").sum()),
                      "n_low_malignancy_confidence": int((cells.malignant.values[idx] & (cells.malignancy_confidence.values[idx] == "low")).sum())})
            Mw.append(np.asarray(Cw[idx].sum(0)).ravel())
    S = pd.DataFrame(S); rows[-1]["cells_in_kept_samples"] = int(S.n_cells.sum())
    if g in ["Malignant_all"] + STATES:
        for r, q in S.groupby("region"):
            n = q.n_cells.sum()
            bal.append({"group": g, "region": r, "n_pairs": len(pts), "cells": int(n),
                        **{f"pct_{k}": round(100 * q[f"n_{k}"].sum() / n, 1) for k in ["support_clear", "program_weak", "ambiguous", "low_malignancy_confidence"]}})
    S.to_csv(HERE / "pb" / f"{fname(g)}_samples.csv", index=False)
    pd.DataFrame(np.array(Mw, dtype=np.int64).T, index=genes, columns=S["sample"]).to_csv(HERE / "pb" / f"{fname(g)}_counts.csv")
O = pd.DataFrame(rows); O.to_csv(HERE / "pb_overview.tsv", sep="\t", index=False); print(O.to_string(index=False))
write_stamp(HERE / "pb")   # ties pb/ and pb_overview.tsv to this inputs_manifest.json
B = pd.DataFrame(bal); B.to_csv(HERE / "support_balance.tsv", sep="\t", index=False); print(B.to_string(index=False))
# reference tables for the spillover flags
tw = {t: np.asarray(Cw[cells.type.values == t].sum(0)).ravel() for t in TYPE_ORDER}
EXP = pd.DataFrame({t: tw[t] / tw[t].sum() * 1000 for t in TYPE_ORDER}, index=genes)
mw = np.asarray(Cw[cells.malignant.values].sum(0)).ravel(); EXP["Malignant_all"] = mw / mw.sum() * 1000   # all malignant cells pooled
EXP.to_csv(HERE / "celltype_expression.tsv", sep="\t", float_format="%.5g")
G = json.load(open(GENE_SET))["identity_admixture_check_not_in_state_signatures"]
pd.DataFrame([{"gene": g, "lineage": k} for k, v in G.items() for g in v]).to_csv(HERE / "lineage_markers.csv", index=False)
