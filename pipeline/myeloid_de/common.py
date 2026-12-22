"""Shared settings and helpers for myeloid Core vs Edge DE within each cancer type and between cancer types (GBM, AA, Oligo).

The rules are the same as for the malignant analyses (gbm/pipeline/de/05_deseq2_main.R; idhm_de/) and were fixed before the analysis was run.
Cells: frozen annotated h5ad of each pipeline, Low-RNA (QC) removed; whole-cell counts.  AA4 belongs to Oligo.
Groups: macrophage-like, microglia-like, AA's 'myeloid (subtype by patient / undetermined)', and Myeloid_all = all myeloid classes of the cohort
pooled (avoids differences in how each pipeline split macrophage vs microglia; mixes in macrophage/microglia composition).
Within cancer (paired, ~ patient + region): main >= 20 cells per region and >= 3 pairs; relaxed (>= 10, >= 2) only for groups not tested under main.
Between cancers (per region, ~ cancer, unpaired): main >= 20 cells and >= 3 patients per cancer; relaxed (>= 10, >= 2) only for missing combinations.
Spill-over flag as in the malignant analyses: GENE_SET_v1.1 lineage marker of a non-myeloid lineage, or highest-expressing class of another lineage >= 5x this group."""
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
H5 = {"GBM": ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", "AA": ROOT / "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
      "Oligo": ROOT / "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
GENE_SET = ROOT / "State/GENE_SET_v1.1.json"
MYELOID = {"macrophage-like", "microglia-like", "myeloid (subtype by patient / undetermined)"}
GROUPS = ["Myeloid_all", "macrophage-like", "microglia-like", "myeloid (subtype by patient / undetermined)"]
VARIANTS = {"main": (20, 3), "relaxed": (10, 2)}
def lineage(t):
    if t in MYELOID: return "myeloid"
    if t.endswith("-like") and t.split("-")[0] in {"MES", "OPC", "NPC", "AC"}: return "malignant"
    for k, v in {"T-like": "T cell", "vascular": "vascular", "fibroblast": "vascular", "astrocyte": "astrocyte", "oligodendrocyte": "oligodendrocyte",
                 "normal OPC": "oligodendrocyte", "neuron": "neuron"}.items():
        if t.startswith(k) or k in t: return v
    raise ValueError(t)
OWN_SETS = {"myeloid"}
def fname(g): return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in g)
def load(c):
    x = ad.read_h5ad(H5[c]); x = x[x.obs.annotation.astype(str).values != "Low-RNA (QC)"].copy()
    C = sp.csr_matrix(x.layers["counts"]); assert np.allclose(C.data, np.round(C.data)); C = C.astype(np.int64); o = x.obs
    cells = pd.DataFrame({"patient": o.patient.astype(str).values, "region": o.region.astype(str).values, "type": o.annotation.astype(str).values})
    assert set(cells.region) == {"Core", "Edge"}
    return cells, list(x.var_names), C
def mask(cells, g): return cells.type.isin(MYELOID).values if g == "Myeloid_all" else (cells.type.values == g)
