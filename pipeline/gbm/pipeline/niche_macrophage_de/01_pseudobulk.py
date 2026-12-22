#!/usr/bin/env python3
"""Per-patient pseudobulk of macrophages in niche S4 vs S1 + S2 of the same ROI (analysis rules fixed before running).
Macrophages with niche labels from state_resolved/output/v1/6_5c_niche_macrophages; Low-RNA (QC) cells removed.  A ROI is used if it has >= 20
macrophages in S4 and >= 20 in S1 + S2; at least 3 patients.  Also writes the mean CP10k per annotation class (for the spill-over flag).
Output: output/v1/pb/{counts.csv, samples.csv, roi_support.tsv}, output/v1/celltype_expression.tsv, output/v1/PREPARED.json."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
B = Path(__file__).resolve().parent; PIPE = B.parent; OUT = B / "output/v1"; (OUT / "pb").mkdir(parents=True, exist_ok=False)
H5 = PIPE / "annotate/output/v1/gbm_annotated.h5ad"; MAC = PIPE / "state_resolved/output/v1/6_5c_niche_macrophages/macrophages.tsv.gz"
M = pd.read_csv(MAC, sep="\t", index_col=0); M["grp"] = np.where(M.niche == "S4", "S4", np.where(M.niche.isin(["S1", "S2"]), "S1S2", "other"))
x = ad.read_h5ad(H5); x = x[x.obs.annotation.astype(str).values != "Low-RNA (QC)"].copy(); genes = list(x.var_names)
C = sp.csr_matrix(x.layers["counts"]); assert np.allclose(C.data, np.round(C.data)); C = C.astype(np.int64); pos = pd.Series(np.arange(x.n_obs), index=x.obs_names.astype(str))
assert set(M.index) <= set(pos.index) and (x.obs.loc[M.index, "annotation"].astype(str) == "macrophage-like").all()
M["patient"] = x.obs.loc[M.index, "patient"].astype(str).values
sup = M[M.grp != "other"].groupby(["patient", "roi", "grp"]).size().unstack(fill_value=0); sup["eligible"] = (sup.get("S4", 0) >= 20) & (sup.get("S1S2", 0) >= 20)
sup.to_csv(OUT / "pb/roi_support.tsv", sep="\t")
el = sup[sup.eligible].reset_index()[["patient", "roi"]]
cols, samples = [], []
for p, d in el.groupby("patient"):
    for g in ["S1S2", "S4"]:
        cells = M[(M.patient == p) & M.roi.isin(d.roi) & (M.grp == g)].index
        cols.append(np.asarray(C[pos.loc[cells].to_numpy()].sum(axis=0)).ravel())
        samples.append(dict(sample=f"{p}__{g}", patient=p, niche=g, n_cells=len(cells), rois=";".join(sorted(d.roi))))
S = pd.DataFrame(samples); assert S.patient.nunique() >= 3
pd.DataFrame(np.column_stack(cols), index=genes, columns=S["sample"]).to_csv(OUT / "pb/counts.csv"); S.to_csv(OUT / "pb/samples.csv", index=False)
# mean CP10k per annotation class in GBM (for the spill-over flag, as myeloid_de)
lib = np.asarray(C.sum(axis=1)).ravel(); N = sp.diags(1e4 / np.maximum(lib, 1)) @ C; ann = x.obs.annotation.astype(str).values
E = pd.DataFrame({t: np.asarray(N[ann == t].mean(axis=0)).ravel() for t in sorted(set(ann))}, index=genes); E.to_csv(OUT / "celltype_expression.tsv", sep="\t")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
json.dump({"inputs": {str(H5): sha(H5), str(MAC): sha(MAC), str(Path(__file__)): sha(__file__)}}, open(OUT / "PREPARED.json", "w"), indent=1)
print(sup.to_string()); print(S.to_string(index=False))
