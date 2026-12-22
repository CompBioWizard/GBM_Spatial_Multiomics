#!/usr/bin/env python3
"""Receiver-side inputs for the matched TGFBI-high / -low macrophages of the eligible ROIs (from tgfbi_sender_de): A main pseudobulks
(ROI x group), B same-unit pseudobulks (ROI x unit x group; units with >= 10 macrophages in each group), D nuclear pseudobulks (transcripts
with overlaps_nucleus == 1 and qv >= 20), cell table + counts for C / F (microglia and tumour-RNA scores on depth excluding TGFBI), and
the H&E morphometry join for E.  Whole-cell counts rebuilt from the transcripts with the same filter must equal the h5ad counts.
Output: output/v1/prepared/ (refuses to overwrite)."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad, pyarrow.parquet as pq
import scipy.sparse as sp
B = Path(__file__).resolve().parent; ROOT = B.parents[2]; PIPE = ROOT / "gbm/pipeline"
H5 = PIPE / "annotate/output/v1/gbm_annotated.h5ad"; REC = PIPE / "tgfbi_sender_de/output/v1/prepared/receivers.tsv.gz"
TX = ROOT / "Xenium Dataset/transcripts.parquet"; MOR = PIPE / "he_nucleus_embed/explore/state_morphology_20261006/B_morphometry_cells.tsv.gz"
OUT = B / "output/v1/prepared"; OUT.mkdir(parents=True, exist_ok=False); MIN = 10
a = ad.read_h5ad(H5); genes = np.array(a.var_names); X = a.layers["counts"].tocsr().astype(np.int64)
pos = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str))
rec = pd.read_csv(REC, sep="\t", usecols=["cell_id", "sample", "patient", "unit", "annotation", "group_matched", "eligible_roi", "total", "depth_ex_tgfbi", "tg_expr"])
assert (rec.annotation == "macrophage-like").all()
rec = rec[rec.eligible_roi].copy(); rec["idx"] = pos.loc[rec.cell_id].to_numpy()
mrec = rec[rec.group_matched.isin(["high", "low"])].reset_index(drop=True)
# nuclear counts for the matched macrophages (overlaps_nucleus == 1, qv >= 20); whole-cell rebuilt with the same filter must equal h5ad counts
t = pq.read_table(TX, columns=["cell_id", "feature_name", "overlaps_nucleus", "qv"]).to_pandas()
t = t[(t.qv >= 20) & t.cell_id.isin(set(mrec.cell_id))]; t = t[t.feature_name.isin(set(genes))]
ri = pd.Series(np.arange(len(mrec)), index=mrec.cell_id).loc[t.cell_id].to_numpy(); gi = pd.Index(genes).get_indexer(t.feature_name)
Wm = sp.csr_matrix((np.ones(len(ri), np.int64), (ri, gi)), shape=(len(mrec), len(genes)))
d = abs(Wm - X[mrec.idx.to_numpy()]); n_diff = int(d.nnz); assert n_diff == 0, f"{n_diff} whole-cell entries differ from h5ad"
nm = t.overlaps_nucleus.to_numpy() == 1
Nm = sp.csr_matrix((np.ones(nm.sum(), np.int64), (ri[nm], gi[nm])), shape=(len(mrec), len(genes)))
Xm = X[mrec.idx.to_numpy()]
samples, vecs = [], []
def add(sid, analysis, roi, patient, cond, rows, M, unit=""):
    samples.append(dict(sample_id=sid, analysis=analysis, roi=roi, patient=patient, unit=unit, condition=cond, n_cells=len(rows)))
    vecs.append(np.asarray(M[rows].sum(axis=0)).ravel())
for roi, q in mrec.groupby("sample", sort=True):
    for g in ["high", "low"]:
        rows = q.index[q.group_matched == g].to_numpy()
        add(f"A__{roi}__{g}", "A_main", roi, q.patient.iloc[0], g, rows, Xm)
        add(f"D__{roi}__{g}", "D_nuclear", roi, q.patient.iloc[0], g, rows, Nm)
    for unit, u in q.groupby("unit"):
        n = u.group_matched.value_counts()
        if n.get("high", 0) >= MIN and n.get("low", 0) >= MIN:
            for g in ["high", "low"]:
                add(f"B__{roi}__{unit}__{g}", "B_same_unit", roi, q.patient.iloc[0], g, u.index[u.group_matched == g].to_numpy(), Xm, unit)
S = pd.DataFrame(samples); S.to_csv(OUT / "samples.tsv", sep="\t", index=False)
pd.DataFrame(np.array(vecs).T, index=genes, columns=S.sample_id).to_csv(OUT / "counts.csv")
# cell-level table for C (matched cells), with scores; counts saved sparse
gl = list(genes); tg = gl.index("TGFBI")
lib = np.asarray(Xm.sum(axis=1)).ravel() - Xm[:, tg].toarray().ravel(); assert (lib > 0).all()
MG = [g for g in ["P2RY12", "P2RY13", "CX3CR1"] if g in gl]; TU = [g for g in ["OLIG1", "OLIG2", "SOX2", "SOX11", "BCAN", "PTPRZ1", "GFAP", "EGFR", "NES"] if g in gl]
sc = lambda gs: np.log1p(np.asarray(Xm[:, [gl.index(g) for g in gs]].sum(axis=1)).ravel() / lib * 1e4)
mrec["lib_ex_tgfbi"] = lib; mrec["mg_score"] = sc(MG); mrec["tumour_score"] = sc(TU)
mor = pd.read_csv(MOR, sep="\t", index_col=0, usecols=["cell_id", "area_um2", "circularity", "eccentricity", "solidity", "hema_mean"])
mrec = mrec.join(mor, on="cell_id")
mrec.drop(columns=["idx"]).to_csv(OUT / "cells.tsv.gz", sep="\t", index=False); sp.save_npz(OUT / "cell_counts.npz", Xm.tocsr())
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""): h.update(b)
    return h.hexdigest()
(OUT / "PREPARED.json").write_text(json.dumps(dict(h5ad_sha256=sha(H5), receivers_sha256=sha(REC), transcripts_sha256=sha(TX), morphometry_sha256=sha(MOR),
    script_sha256=sha(__file__), mg_genes=MG, tumour_genes=TU, whole_vs_h5ad_differing_entries=n_diff,
    nuclear_share=float(Nm.sum() / Xm.sum()), n_matched_cells=len(mrec), morphometry_coverage=float(mrec.area_um2.notna().mean())), indent=2))
print(S.groupby("analysis").agg(rois=("roi", "nunique"), patients=("patient", "nunique"), samples=("sample_id", "size"), units=("unit", "nunique")).to_string())
print("MG", MG, "TU", TU, "nuclear share", round(float(Nm.sum() / Xm.sum()), 3), "morph coverage", round(float(mrec.area_um2.notna().mean()), 3))
