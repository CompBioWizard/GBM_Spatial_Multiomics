"""Step 1: pseudo-bulk samples per cohort and variant (common.py).  Same construction as gbm/pipeline/de/01_make_pseudobulk.py: per group,
sum of whole-cell counts over the cells of each paired patient x region.  The relaxed variant only builds groups not tested under main.
Also writes, per cohort, the reference tables for the spill-over flags (all cells, not only paired patients):
  celltype_expression.tsv (transcripts of the gene per 1,000 transcripts of each class, plus Malignant_all pooled) and lineage_markers.csv.
Run: python3 idhm_de/01_pseudobulk.py --cohort aa|oligo
Outputs: output/<cohort>/{main,relaxed}/pb/, pb_overview.tsv, inputs_manifest.json; output/<cohort>/celltype_expression.tsv, lineage_markers.csv"""
import argparse, json, shutil
import numpy as np, pandas as pd
from common import COHORTS, GENE_SET, STATES, VARIANTS, fname, groups, group_mask, load, out_dir, paired_patients
ap = argparse.ArgumentParser(); ap.add_argument("--cohort", required=True, choices=list(COHORTS)); a = ap.parse_args()
cells, genes, Cw, man = load(a.cohort); print(a.cohort, "cells", len(cells), "genes", len(genes))
tested_main = set()
for v, par in VARIANTS.items():
    O = out_dir(a.cohort, v); shutil.rmtree(O, ignore_errors=True); (O / "pb").mkdir(parents=True)
    (O / "inputs_manifest.json").write_text(json.dumps({**man, **par, "variant": v}, indent=1))
    rows = []
    for g in groups(a.cohort):
        if v == "relaxed" and g in tested_main: continue
        m = group_mask(cells, g); pts = paired_patients(cells, m, par["min_cells"]); ok = len(pts) >= par["min_pairs"]
        if v == "main" and ok: tested_main.add(g)
        S, Mw = [], []
        for p in pts:
            for r in ["Core", "Edge"]:
                idx = np.where(m & (cells.patient.values == p) & (cells.region.values == r))[0]
                S.append({"patient": p, "region": r, "n_cells": len(idx), "sample": f"{p}_{r}"}); Mw.append(np.asarray(Cw[idx].sum(0)).ravel())
        rows.append({"group": g, "file": fname(g), "n_cells_total": int(m.sum()), "n_pairs": len(pts), "patients": ",".join(pts), "tested": ok,
                     "cells_in_kept_samples": int(sum(s["n_cells"] for s in S))})
        if ok:
            pd.DataFrame(S).to_csv(O / "pb" / f"{fname(g)}_samples.csv", index=False)
            pd.DataFrame(np.array(Mw, dtype=np.int64).T, index=genes, columns=[s["sample"] for s in S]).to_csv(O / "pb" / f"{fname(g)}_counts.csv")
    P = pd.DataFrame(rows); P.to_csv(O / "pb_overview.tsv", sep="\t", index=False); print(f"\n[{v}]\n" + P.to_string(index=False))
types = groups(a.cohort)[1:]
tw = {t: np.asarray(Cw[cells.type.values == t].sum(0)).ravel() for t in types}
E = pd.DataFrame({t: tw[t] / tw[t].sum() * 1000 for t in types}, index=genes)
mw = np.asarray(Cw[cells.malignant.values].sum(0)).ravel(); E["Malignant_all"] = mw / mw.sum() * 1000
E.to_csv(out_dir(a.cohort, "main").parent / "celltype_expression.tsv", sep="\t", float_format="%.5g")
G = json.load(open(GENE_SET))["identity_admixture_check_not_in_state_signatures"]
pd.DataFrame([{"gene": g, "lineage": k} for k, v in G.items() for g in v]).to_csv(out_dir(a.cohort, "main").parent / "lineage_markers.csv", index=False)
