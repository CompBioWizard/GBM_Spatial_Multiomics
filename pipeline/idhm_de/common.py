"""Shared settings and helpers for Core vs Edge DE in the AA and Oligo cohorts, with the same design as the GBM DESeq2-main DE.

The design follows gbm/pipeline/de/05_deseq2_main.R; GBM files are only read, never changed.
Cells: the final annotated h5ad of each pipeline (aa/pipeline/annotate/output/v1, oligo/pipeline/annotate/output/v1; the single frozen label
set), Low-RNA (QC) cells removed.  Groups: Malignant_all (call == 'malignant') plus every class of obs['annotation'].  Whole-cell layers['counts'].
Pairing rule (main, as for GBM): a patient enters a group when it has >= 20 cells of the group in both Core and Edge; a group is tested with
>= 3 pairs.
Relaxed supplement (specified before the run, to cover small subsets): groups NOT tested under the main rule are run again with >= 10 cells per
region and >= 2 pairs; these results are exploratory and are written to a separate folder."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
GENE_SET = ROOT / "State/GENE_SET_v1.1.json"
QC_LABEL = "Low-RNA (QC)"
STATES = ["MES-like", "OPC-like", "NPC-like", "AC-like"]
VARIANTS = {"main": {"min_cells": 20, "min_pairs": 3}, "relaxed": {"min_cells": 10, "min_pairs": 2}}
COHORTS = {
    "aa": {"h5ad": ROOT / "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
           "lineage": {"macrophage-like": "myeloid", "microglia-like": "myeloid", "myeloid (subtype by patient / undetermined)": "myeloid",
                       "T-like": "T cell", "vascular": "vascular", "fibroblast-like": "vascular", "normal astrocyte": "astrocyte",
                       "astrocyte (reactive-like / astrocyte-like)": "astrocyte", "oligodendrocyte": "oligodendrocyte", "neuron": "neuron"}},
    "oligo": {"h5ad": ROOT / "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad",
              "lineage": {"macrophage-like": "myeloid", "microglia-like": "myeloid", "T-like": "T cell", "vascular": "vascular",
                          "fibroblast-like / perivascular stromal": "vascular", "astrocyte-like (normality undetermined)": "astrocyte",
                          "oligodendrocyte": "oligodendrocyte", "neuron": "neuron"}}}
for c in COHORTS.values(): c["lineage"].update({s: "malignant" for s in STATES + ["Malignant_all"]})
# GENE_SET_v1.1 lineage-marker sets that belong to the group's own lineage (not spill-over)
OWN_SETS = {"myeloid": {"myeloid"}, "T cell": {"T_cell"}, "vascular": {"vascular", "fibroblast"}, "astrocyte": {"normal_astrocyte"},
            "oligodendrocyte": {"mature_oligodendrocyte"}, "neuron": {"neuron"}, "malignant": set()}
SPILL_FOLD = 5
def fname(g): return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in g)
def out_dir(cohort, variant): return HERE / "output" / cohort / variant
def groups(cohort):
    t = [k for k in COHORTS[cohort]["lineage"] if k not in STATES + ["Malignant_all"]]
    return ["Malignant_all"] + STATES + t
def load(cohort):
    f = COHORTS[cohort]["h5ad"]; x = ad.read_h5ad(f)
    x = x[x.obs["annotation"].astype(str).values != QC_LABEL].copy(); genes = list(x.var_names)
    Cw = sp.csr_matrix(x.layers["counts"]); assert np.allclose(Cw.data, np.round(Cw.data)); Cw = Cw.astype(np.int64)
    o = x.obs; t = o["annotation"].astype(str).values; mal = o["call"].astype(str).values == "malignant"
    assert set(t) == set(groups(cohort)[1:]), set(t) ^ set(groups(cohort)[1:])
    assert (mal == np.isin(t, STATES)).all()
    cells = pd.DataFrame({"patient": o["patient"].astype(str).values, "region": o["region"].astype(str).values, "type": t, "malignant": mal}, index=x.obs_names)
    assert set(cells.region) == {"Core", "Edge"}
    st = f.stat(); man = {"h5ad": str(f), "bytes": st.st_size, "mtime": int(st.st_mtime), "n_cells": int(x.n_obs),
                          "cell_ids_sha256": hashlib.sha256("\n".join(x.obs_names).encode()).hexdigest(),
                          "genes_sha256": hashlib.sha256("\n".join(genes).encode()).hexdigest()}
    return cells, genes, Cw, man
def group_mask(cells, g): return cells.malignant.values if g == "Malignant_all" else (cells.type.values == g)
def paired_patients(cells, mask, min_cells):
    c = pd.crosstab(cells.patient[mask], cells.region[mask]).reindex(columns=["Core", "Edge"], fill_value=0)
    return sorted(c.index[(c.Core >= min_cells) & (c.Edge >= min_cells)])
