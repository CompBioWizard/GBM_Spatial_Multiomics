"""Shared definitions for the Core vs Edge DE of the GBM pipeline (Figure 4).  Imported by 01_make_pseudobulk.py
and 03_lr_subsample.py so that both analyses use exactly the same cells, groups and paired patients.
Cells: the final annotated GBM h5ad of this pipeline (annotate/output/v1/gbm_annotated.h5ad; 9 patients, GBM8 excluded,
GBM2_Edge excluded), Low-RNA (QC) cells removed; frozen identity v1 + state v1, the one label set used by every analysis
(no subsets such as support-clear-only).  Cell types: the 13 classes of obs['annotation'], plus Malignant_all (call ==
'malignant').  Counts: whole-cell layers["counts"] only."""
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
H5AD = ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad"
GENE_SET = ROOT / "State/GENE_SET_v1.1.json"
MANIFEST = HERE / "inputs_manifest.json"
MIN_CELLS = 20   # cells per patient x region for a pseudo-bulk sample
MIN_PAIRS = 3    # groups with fewer paired patients are not tested
N_ITER = 1000    # single-cell LR iterations; 04_intersect.py accepts only runs with exactly this number
STAMP = "inputs_stamp.txt"   # md5 of inputs_manifest.json, written next to every step's outputs and checked by 04
QC_LABEL = "Low-RNA (QC)"
STATES = ["MES-like", "OPC-like", "NPC-like", "AC-like"]
TYPE_ORDER = STATES + ["macrophage-like", "microglia-like", "T-like", "vascular", "fibroblast-like", "normal astrocyte",
                       "normal OPC", "oligodendrocyte", "neuron"]
GROUPS = ["Malignant_all"] + TYPE_ORDER
# lineage of each group, used for the expression-based spillover flag
LINEAGE = {**{s: "malignant" for s in STATES}, "Malignant_all": "malignant", "macrophage-like": "myeloid", "microglia-like": "myeloid",
           "T-like": "T cell", "vascular": "vascular", "fibroblast-like": "vascular", "normal astrocyte": "astrocyte",
           "normal OPC": "oligodendrocyte", "oligodendrocyte": "oligodendrocyte", "neuron": "neuron"}
# lineage-marker sets (GENE_SET_v1.1.json identity_admixture_check) that belong to the group itself, so are not spillover
OWN_MARKERS = {"macrophage-like": {"myeloid"}, "microglia-like": {"myeloid"}, "T-like": {"T_cell"}, "vascular": {"vascular", "fibroblast"},
               "fibroblast-like": {"vascular", "fibroblast"}, "normal astrocyte": {"normal_astrocyte"}, "normal OPC": {"mature_oligodendrocyte"},
               "oligodendrocyte": {"mature_oligodendrocyte"}, "neuron": {"neuron"}}
def fname(g): return g.replace(" / ", "_").replace(" ", "_")
def _file_id(path):
    st = Path(path).stat(); return {"path": str(path), "bytes": st.st_size, "mtime": int(st.st_mtime)}
def _sha(values):
    import hashlib; return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()
def manifest_md5():
    import hashlib; return hashlib.md5(MANIFEST.read_bytes()).hexdigest()
def write_stamp(folder):
    (Path(folder) / STAMP).write_text(manifest_md5() + "\n")
def read_stamp(folder):
    f = Path(folder) / STAMP; return f.read_text().strip() if f.exists() else None
def check_h5ad_unchanged():
    """Cheap check (no loading) that the h5ad is the one recorded by 01_make_pseudobulk.py."""
    import json; assert json.loads(MANIFEST.read_text())["h5ad"] == _file_id(H5AD), "h5ad changed since 01_make_pseudobulk.py: rerun all steps"
def load_cells(write_manifest=False):
    """Returns cells (DataFrame: patient, region, type, malignant, malignancy_confidence, state_support), genes and the
    whole-cell counts (csr, int).  01_make_pseudobulk.py writes inputs_manifest.json (h5ad size/mtime, cell-ID and gene-order
    hashes; write_manifest=True); every later load must match it."""
    import json
    x = ad.read_h5ad(H5AD)
    x = x[x.obs["annotation"].astype(str).values != QC_LABEL].copy(); genes = list(x.var_names)
    man = {"h5ad": _file_id(H5AD), "n_cells": int(x.n_obs), "cell_ids_sha256": _sha(x.obs_names), "genes_sha256": _sha(genes)}
    if write_manifest: MANIFEST.write_text(json.dumps(man, indent=1))
    else:
        assert MANIFEST.exists(), "run 01_make_pseudobulk.py first (it writes inputs_manifest.json)"
        old = json.loads(MANIFEST.read_text())
        assert old == man, {k: (old.get(k), man[k]) for k in man if old.get(k) != man[k]}   # inputs changed since the pseudo-bulk
    Cw = sp.csr_matrix(x.layers["counts"])
    assert np.allclose(Cw.data, np.round(Cw.data)); Cw = Cw.astype(np.int64)
    o = x.obs; t = o["annotation"].astype(str).values; mal = o["call"].astype(str).values == "malignant"
    assert set(t) == set(TYPE_ORDER), set(t) ^ set(TYPE_ORDER)
    assert (mal == np.isin(t, STATES)).all()                       # malignant cells are exactly the four states
    cells = pd.DataFrame({"patient": o["patient"].astype(str).values, "region": o["region"].astype(str).values,
                          "type": t, "malignant": mal, "malignancy_confidence": o["call_confidence"].astype(str).values,
                          "state_support": o["state_support"].astype(str).values}, index=x.obs_names)
    assert set(cells.region) == {"Core", "Edge"}
    return cells, genes, Cw
def group_mask(cells, g):
    return cells.malignant.values if g == "Malignant_all" else (cells.type.values == g)
def paired_patients(cells, mask):
    """Patients with >= MIN_CELLS cells of the group in both Core and Edge (sorted by patient number)."""
    c = pd.crosstab(cells.patient[mask], cells.region[mask]).reindex(columns=["Core", "Edge"], fill_value=0)
    return sorted(c.index[(c.Core >= MIN_CELLS) & (c.Edge >= MIN_CELLS)], key=lambda s: int(s[3:]))
