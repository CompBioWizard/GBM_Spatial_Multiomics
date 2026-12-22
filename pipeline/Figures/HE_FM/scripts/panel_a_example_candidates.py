#!/usr/bin/env python3
"""Candidate example nuclei for HE_FM panel a, selected from all GBM ROIs.
Rule (fixed before the candidates were inspected): all GBM ROIs, frozen labels; lineages Tumour (call malignant, any state - AC / OPC / MES share one nucleus, so one
  tumour class), Microglia-like, Macrophage-like, Vascular, Oligodendrocyte, Neuron.
  Prototype per lineage = patient-equal mean of the L2-normalised nucleus-only UNI2-h embeddings (raw, not ROI-centred), over patients with
  >= 20 cells of the lineage.
  Score of a cell = cos(own prototype) - max cos(other prototypes)  ("the nuclei the model itself is most sure about").
  Eligible: the cell's unit is dominated by the same lineage (unit mode), clipped_fraction == 0, dilated mask not touching the border, and no
  other nucleus centre inside the 16-um window (H&E pool other_nuclei_centers_in_window == 0); at most one cell per ROI per lineage.
  Top 5 per lineage are written as a review sheet (raw 16-um window and nucleus-only tile); the examples are confirmed by visual review before
  the panel uses them (default = rank 1).  The figure legend must say the examples are the embedding's most confident nuclei, not random cells.
Output: Figures/HE_FM/data/panel_a_example_candidates.tsv, Figures/HE_FM/panels/review_example_candidates.png"""
import os
import glob, json, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/HE_FM"
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "gbm/pipeline/he_nucleus_embed/output/UNI2-h_nucleus_tissue/chunks/*/*/emb.parquet")))]).set_index("cell_id")
Q = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "gbm/pipeline/he_nucleus_embed/output/UNI2-h_nucleus_tissue/chunks/*/*/qc.parquet")))]).set_index("cell_id")
o = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", backed="r").obs.loc[E.index, ["sample", "patient", "unit", "annotation", "call"]].astype(str)
LIN = {"microglia-like": "Microglia", "macrophage-like": "Macrophage", "vascular": "Vascular", "oligodendrocyte": "Oligodendrocyte", "neuron": "Neuron"}
o["lin"] = np.where(o.call == "malignant", "Tumour", o.annotation.map(LIN).fillna("other")); o["unit_lin"] = o.groupby("unit").lin.transform(lambda s: s.mode().iloc[0])
X = E[[c for c in E.columns if c.startswith("e")]].to_numpy(np.float64); X /= np.linalg.norm(X, axis=1, keepdims=True)
CL = ["Tumour", "Microglia", "Macrophage", "Vascular", "Oligodendrocyte", "Neuron"]
P = np.stack([np.mean([X[(o.lin.values == c) & (o.patient.values == p)].mean(0) for p in o.patient.unique() if ((o.lin.values == c) & (o.patient.values == p)).sum() >= 20], 0) for c in CL])
P /= np.linalg.norm(P, axis=1, keepdims=True); S = X @ P.T
pool = pd.read_parquet(ROOT / "embeddings/cell_pool_16um.parquet").set_index("cell_id").reindex(E.index)
rows = []
for k, c in enumerate(CL):
    m = (o.lin.values == c) & (o.unit_lin.values == c) & (Q.loc[E.index, "clipped_fraction"].values == 0) & (~Q.loc[E.index, "mask_touches_border"].astype(bool).values) & (pool.other_nuclei_centers_in_window.values == 0)
    sc = S[:, k] - np.delete(S, k, axis=1).max(1); d = pd.DataFrame({"cell_id": E.index[m], "roi": o["sample"].values[m], "score": sc[m], "lineage": c}).sort_values("score", ascending=False)
    d = d.drop_duplicates("roi").head(5); d["rank"] = range(1, len(d) + 1); rows.append(d)
C = pd.concat(rows); C.to_csv(FIG / "data/panel_a_example_candidates.tsv", sep="\t", index=False, float_format="%.4f")
spec = importlib.util.spec_from_file_location("core", ROOT / "idhm_he_nucleus_embed/scripts/gbm_extract_core.py"); core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
cvc, imc = {}, {}
fig, ax = plt.subplots(len(CL) * 2, 5, figsize=(7.5, 18))
for i, c in enumerate(CL):
    for j, r in enumerate(C[C.lineage == c].itertuples()):
        if r.roi not in imc:
            imc[r.roi] = tifffile.imread(ROOT / f"HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff/{r.roi}_HE_tight_level0_0p25um.ome.tif")[..., :3]
            cvc[r.roi] = json.loads(Path(glob.glob(str(ROOT / f"HE_Xenium_Dissections/Xenium_HE_alignment/cellvit_runs/per_core_20260729_215113/outputs/{r.roi}/*/cells.json"))[0]).read_text())["cells"]
        q = pool.loc[r.cell_id]; cx, cy = int(round(q.cellvit_x_local_px)), int(round(q.cellvit_y_local_px)); img = imc[r.roi]
        ax[2 * i, j].imshow(img[cy - 32:cy + 32, cx - 32:cx + 32]); ax[2 * i + 1, j].imshow(core.nucleus_tile(img, cvc[r.roi][int(q.matched_cellvit_detection_id.split("_")[-1])], q.cellvit_x_local_px, q.cellvit_y_local_px)[0])
        ax[2 * i, j].set_title(f"{c} #{r.rank}\n{r.roi} {r.score:.3f}", fontsize=7)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(FIG / "panels/review_example_candidates.png", dpi=150)
print(C.to_string(index=False))
