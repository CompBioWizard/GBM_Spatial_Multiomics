#!/usr/bin/env python3
"""Core vs Edge cell-type differences for Figure 3, step 1: cell counts per sample for the paired compositional comparison.

Counts per patient and region come from the frozen annotated h5ads (Low-RNA cells excluded), at two levels:
  celltypes   all labelled cells; categories = Tumour (all malignant cells, states merged) + the non-tumour display categories of Figure 2
              (display_mapping.tsv): Macrophage, Microglia, Other myeloid, T cell, Vascular, Fibroblast, Oligodendrocyte, Astrocyte, OPC, Neuron
  states      malignant cells only; MES-like / AC-like / OPC-like / NPC-like
Paired patients only (both Core and Edge): GBM 8, Astrocytoma 3, Oligodendroglioma 6.  Zero counts are completed so that every patient x
region has every category of its cohort and level.  Per-patient fractions are also written (for paired-line plots).
Output: output/counts_v1/{counts_celltypes,counts_states,fractions}.tsv"""
import os
from pathlib import Path
import anndata as ad, pandas as pd, numpy as np
ROOT = Path(os.environ["GBM_ROOT"]); OUT = Path(__file__).resolve().parents[1] / "output/counts_v1"; OUT.mkdir(parents=True, exist_ok=False)
GP = ROOT / "Figures/Glioma_Proportions/data"; MAP = pd.read_csv(GP / "display_mapping.tsv", sep="\t")
H5 = {"GBM": "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", "AA": "aa/pipeline/annotate/output/v1/aa_annotated.h5ad", "Oligo": "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
NAME = {"GBM": "Glioblastoma", "AA": "Astrocytoma", "Oligo": "Oligodendroglioma"}
DISP = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "T-like": "T cell", "OPC (non-malignant)": "OPC", "Astrocyte-lineage": "Astrocyte", "Fibroblast/stromal": "Fibroblast"}
STATES = ["MES-like", "AC-like", "OPC-like", "NPC-like"]
rows = []
for c, f in H5.items():
    o = ad.read_h5ad(ROOT / f, backed="r").obs[["sample", "patient", "region", "annotation", "call"]].astype(str); o = o[o.annotation != "Low-RNA (QC)"]
    m = dict(zip(MAP[MAP.cohort == c].original_lineage, MAP[MAP.cohort == c].display_category))
    mal = o.call == "malignant"; assert set(o.annotation[mal]) <= set(STATES), set(o.annotation[mal]) - set(STATES)
    o["celltype"] = np.where(mal, "Tumour", o.annotation.map(m).map(lambda k: DISP.get(k, k))); assert o.celltype.notna().all() and (o.celltype != "nan").all()
    o["state"] = np.where(mal, o.annotation, "")
    paired = [p for p, g in o.groupby("patient") if set(g.region) == {"Core", "Edge"}]
    o = o[o.patient.isin(paired)]
    for (p, r), g in o.groupby(["patient", "region"]):
        for k, n in g.celltype.value_counts().items(): rows.append((NAME[c], p, r, "celltypes", k, n, len(g)))
        gm = g[g.state != ""]
        for k, n in gm.state.value_counts().items(): rows.append((NAME[c], p, r, "states", k, n, len(gm)))
    print(NAME[c], "paired patients", len(paired), "cells", len(o))
C = pd.DataFrame(rows, columns=["cohort", "patient", "region", "level", "category", "count", "total"])
# complete zeros so every patient x region has every category of its cohort and level
full = []
for (co, lv), g in C.groupby(["cohort", "level"]):
    idx = pd.MultiIndex.from_product([sorted(g.patient.unique()), ["Core", "Edge"], sorted(g.category.unique())], names=["patient", "region", "category"])
    gg = g.set_index(["patient", "region", "category"])["count"].reindex(idx, fill_value=0).reset_index(); gg["cohort"] = co; gg["level"] = lv
    gg["total"] = gg.groupby(["patient", "region"])["count"].transform("sum"); full.append(gg)
C = pd.concat(full, ignore_index=True); C["fraction"] = C["count"] / C["total"]; C["sample"] = C.patient + "_" + C.region
for lv in ("celltypes", "states"): C[C.level == lv].to_csv(OUT / f"counts_{lv}.tsv", sep="\t", index=False)
C.to_csv(OUT / "fractions.tsv", sep="\t", index=False, float_format="%.6f")
print(C.groupby(["cohort", "level"]).agg(patients=("patient", "nunique"), categories=("category", "nunique")).to_string())
