#!/usr/bin/env python3
"""Per-patient pseudobulk of macrophages in AC/MES-dominated vs OPC/NPC-dominated malignant environments of the same ROI.
Environment of each macrophage-like cell = labelled malignant cells (AC-, MES-, OPC-, NPC-like) within 50 um of its centroid; macrophages with
fewer than 3 malignant neighbours are not assigned.  Low-RNA (QC) cells are removed.
Contrasts: merged (AC + MES > 50% vs OPC + NPC > 50%, >= 20 macrophages per group per ROI), merged_min10 (sensitivity, >= 10), MES (MES > 50%)
and AC (AC > 50%); the MES and AC contrasts use >= 20 and relax to >= 10 if fewer than 3 patients qualify.  Each contrast needs >= 3 patients.
Output: output/v1/ (macrophages.tsv.gz, support.tsv, <contrast>/pb/{counts.csv, samples.csv}, PREPARED.json); refuses to overwrite."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.spatial import cKDTree
B = Path(__file__).resolve().parent; PIPE = B.parent; OUT = B / "output/v1"; OUT.mkdir(parents=True, exist_ok=False)
H5 = PIPE / "annotate/output/v1/gbm_annotated.h5ad"; ST = ["AC-like", "MES-like", "OPC-like", "NPC-like"]; R_UM, MIN_MAL = 50, 3
x = ad.read_h5ad(H5); x = x[x.obs.annotation.astype(str).values != "Low-RNA (QC)"].copy(); genes = list(x.var_names)
o = x.obs[["sample", "patient", "region", "annotation", "x_centroid", "y_centroid"]].copy()
for c in ["sample", "patient", "region", "annotation"]: o[c] = o[c].astype(str)
rows = []
for roi, d in o.groupby("sample"):
    m = d[d.annotation == "macrophage-like"]; t = d[d.annotation.isin(ST)]; lab = t.annotation.to_numpy()
    nb = cKDTree(t[["x_centroid", "y_centroid"]].to_numpy()).query_ball_point(m[["x_centroid", "y_centroid"]].to_numpy(), R_UM)
    for cid, ii in zip(m.index, nb): rows.append(dict(cell_id=cid, roi=roi, patient=d.patient.iloc[0], region=d.region.iloc[0], **{s: int((lab[ii] == s).sum()) for s in ST}))
M = pd.DataFrame(rows).set_index("cell_id"); M["n_malignant"] = M[ST].sum(1); ok = M.n_malignant >= MIN_MAL; f = lambda c: M[c].sum(1) / M.n_malignant.clip(lower=1)
M["env_merged"] = np.where(~ok, "few", np.where(f(["AC-like", "MES-like"]) > .5, "ACMES", np.where(f(["OPC-like", "NPC-like"]) > .5, "OPCNPC", "tie")))
M["env_MES"] = np.where(ok & (f(["MES-like"]) > .5), "MES", np.where(M.env_merged == "OPCNPC", "OPCNPC", "none"))
M["env_AC"] = np.where(ok & (f(["AC-like"]) > .5), "AC", np.where(M.env_merged == "OPCNPC", "OPCNPC", "none"))
M.to_csv(OUT / "macrophages.tsv.gz", sep="\t")
sup = pd.concat({c: M.groupby(["patient", "roi"])[f"env_{c}"].value_counts().unstack(fill_value=0) for c in ["merged", "MES", "AC"]}, axis=1).fillna(0).astype(int)
sup.to_csv(OUT / "support.tsv", sep="\t")
C = sp.csr_matrix(x.layers["counts"]); assert np.allclose(C.data, np.round(C.data)); C = C.astype(np.int64); pos = pd.Series(np.arange(x.n_obs), index=x.obs_names.astype(str))
CON = {"merged": ("merged", "ACMES", 20, False), "merged_min10": ("merged", "ACMES", 10, False), "MES": ("MES", "MES", 20, True), "AC": ("AC", "AC", 20, True)}
log = {}
for name, (col, grp, thr, relax) in CON.items():
    s = sup[col]; el = s[(s.get(grp, 0) >= thr) & (s.get("OPCNPC", 0) >= thr)]
    if relax and el.index.get_level_values("patient").nunique() < 3: thr = 10; el = s[(s.get(grp, 0) >= thr) & (s.get("OPCNPC", 0) >= thr)]
    el = el.reset_index(); assert el.patient.nunique() >= 3, name
    cols, samples = [], []
    for p, d in el.groupby("patient"):
        for g in ["OPCNPC", grp]:
            cells = M[(M.patient == p) & M.roi.isin(d.roi) & (M[f"env_{col}"] == g)].index
            cols.append(np.asarray(C[pos.loc[cells].to_numpy()].sum(axis=0)).ravel())
            samples.append(dict(sample=f"{p}__{g}", patient=p, env="env" if g == grp else "OPCNPC", group=g, n_cells=len(cells), rois=";".join(sorted(d.roi))))
    S = pd.DataFrame(samples); (OUT / name / "pb").mkdir(parents=True)
    pd.DataFrame(np.column_stack(cols), index=genes, columns=S["sample"]).to_csv(OUT / name / "pb/counts.csv"); S.to_csv(OUT / name / "pb/samples.csv", index=False)
    log[name] = dict(min_macrophages=thr, relaxed=thr < 20, patients=sorted(S.patient.unique()), rois=sorted(set(el.roi)))
    print(f"{name}: >= {thr}{' (relaxed)' if thr < 20 else ''}\n{S.to_string(index=False)}")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
json.dump({"contrasts": log, "inputs": {str(H5): sha(H5), str(Path(__file__)): sha(__file__)}}, open(OUT / "PREPARED.json", "w"), indent=1)
