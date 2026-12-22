#!/usr/bin/env python3
"""Macrophages in an AC/MES, MES or AC environment vs all other macrophages of the same ROI, per-patient pseudobulk.
Environments are recomputed from the neighbour counts in output/v1/macrophages.tsv.gz (>= 3 malignant neighbours; share of the state(s) > 50%).
Contrasts: ACMES_vs_rest (+ ACMES_vs_rest_min10 sensitivity), MES_vs_rest, AC_vs_rest; >= 20 macrophages per group per ROI (relaxed to 10 if
fewer than 3 patients qualify).  Also records the composition of the 'rest' group and the cells per ROI.
Output: output/v1/rest/ (refuses to overwrite)."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
B = Path(__file__).resolve().parent; PIPE = B.parent; OUT = B / "output/v1/rest"; OUT.mkdir(parents=True, exist_ok=False)
H5 = PIPE / "annotate/output/v1/gbm_annotated.h5ad"; MT = B / "output/v1/macrophages.tsv.gz"
M = pd.read_csv(MT, sep="\t", index_col=0); ok = M.n_malignant >= 3; fr = lambda c: M[c].sum(1) / M.n_malignant.clip(lower=1)
ENV = {"ACMES": ok & (fr(["AC-like", "MES-like"]) > .5), "MES": ok & (fr(["MES-like"]) > .5), "AC": ok & (fr(["AC-like"]) > .5)}
# description of every macrophage, for the composition of the 'rest' group
M["desc"] = np.select([~ok, fr(["MES-like"]) > .5, fr(["AC-like"]) > .5, fr(["OPC-like", "NPC-like"]) > .5, fr(["AC-like", "MES-like"]) > .5],
                      ["< 3 malignant neighbours", "MES > 50%", "AC > 50%", "OPC + NPC > 50%", "AC + MES > 50%, neither alone"], "no majority (tie)")
x = ad.read_h5ad(H5); x = x[x.obs.annotation.astype(str).values != "Low-RNA (QC)"].copy(); genes = list(x.var_names)
C = sp.csr_matrix(x.layers["counts"]); assert np.allclose(C.data, np.round(C.data)); C = C.astype(np.int64); pos = pd.Series(np.arange(x.n_obs), index=x.obs_names.astype(str))
assert set(M.index) <= set(pos.index) and (x.obs.loc[M.index, "annotation"].astype(str) == "macrophage-like").all()
CON = {"ACMES_vs_rest": ("ACMES", 20, False), "ACMES_vs_rest_min10": ("ACMES", 10, False), "MES_vs_rest": ("MES", 20, True), "AC_vs_rest": ("AC", 20, True)}
log = {}
for name, (env, thr, relax) in CON.items():
    M["grp"] = np.where(ENV[env], "env", "rest")
    t = M.groupby(["patient", "roi"]).grp.value_counts().unstack(fill_value=0).reindex(columns=["env", "rest"], fill_value=0)
    el = t[(t.env >= thr) & (t.rest >= thr)]
    if relax and el.index.get_level_values(0).nunique() < 3: thr = 10; el = t[(t.env >= thr) & (t.rest >= thr)]
    el = el.reset_index(); assert el.patient.nunique() >= 3, name
    d = OUT / name; (d / "pb").mkdir(parents=True)
    cols, rows = [], []
    for p, q in el.groupby("patient"):
        for g in ["rest", "env"]:
            cells = M[(M.patient == p) & M.roi.isin(q.roi) & (M.grp == g)].index
            cols.append(np.asarray(C[pos.loc[cells].to_numpy()].sum(axis=0)).ravel())
            rows.append(dict(sample=f"{p}__{g}", patient=p, env=g, n_cells=len(cells), rois=";".join(sorted(q.roi))))
    S = pd.DataFrame(rows); pd.DataFrame(np.column_stack(cols), index=genes, columns=S["sample"]).to_csv(d / "pb/counts.csv"); S.to_csv(d / "pb/samples.csv", index=False)
    inc = M[M.roi.isin(el.roi)]
    inc.groupby(["patient", "roi", "grp"]).size().unstack(fill_value=0).to_csv(d / "cells_per_roi.tsv", sep="\t")
    comp = inc[inc.grp == "rest"].groupby("patient").desc.value_counts(normalize=True).unstack(fill_value=0).round(3)
    comp.loc["all patients (pooled)"] = inc[inc.grp == "rest"].desc.value_counts(normalize=True).round(3); comp.fillna(0).to_csv(d / "rest_composition.tsv", sep="\t")
    log[name] = dict(min_macrophages=thr, relaxed=thr < 20 and name != "ACMES_vs_rest_min10", patients=sorted(S.patient.unique()), rois=sorted(el.roi))
    print(f"\n{name}: >= {thr}\n{S.to_string(index=False)}\nrest composition (pooled): {comp.loc['all patients (pooled)'].to_dict()}")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
json.dump({"contrasts": log, "inputs": {str(f): sha(f) for f in [H5, MT, Path(__file__)]}}, open(OUT / "PREPARED.json", "w"), indent=1)
