#!/usr/bin/env python3
"""Inputs for the neighbour analyses: macrophage-centred neighbour pseudobulks of malignant cells and per-macrophage exposures for the
candidate models.  Receivers: all macrophages of the eligible ROIs (tgfbi_sender_de receivers.tsv.gz, matched TGFBI-high / -low groups).
Neighbours: malignant cells of each state within 50 um of the macrophage ('primary'), or only those tumour cells with no macrophage within
15 um ('far').  Per version x state x ROI x group: pseudobulk = mean per-macrophage neighbour profile scaled to the total counts of the
distinct neighbour cells; it needs >= 10 macrophages with neighbours and >= 10 distinct neighbour cells, and is retained only when both
groups pass.  Output: output/v1/prepared/ (samples.tsv, counts.csv, support.tsv, macrophages.tsv.gz, exposures.npz, PREPARED.json)."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp
from scipy.spatial import cKDTree

B = Path(__file__).resolve().parent; ROOT = B.parents[2]
H5 = ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad"
REC = ROOT / "gbm/pipeline/tgfbi_sender_de/output/v1/prepared/receivers.tsv.gz"
OUT = B / "output/v1/prepared"; OUT.mkdir(parents=True, exist_ok=False)
STATES = ["MES-like", "AC-like", "OPC-like", "NPC-like"]; R_NB, R_NEAR, MIN = 50.0, 15.0, 10
a = ad.read_h5ad(H5); X = a.layers["counts"].tocsr().astype(np.float64); genes = np.array(a.var_names)
o = a.obs; o_sample = o["sample"].astype(str).to_numpy(); o_call = o.call.astype(str).to_numpy(); o_state = o.state.astype(str).to_numpy()
o_ann = o.annotation.astype(str).to_numpy(); xy_all = o[["x_centroid", "y_centroid"]].to_numpy(float)
pos = pd.Series(np.arange(len(o)), index=o.index.astype(str))
rec = pd.read_csv(REC, sep="\t", usecols=["cell_id", "sample", "patient", "group_matched", "eligible_roi", "total", "depth_ex_tgfbi", "tg_expr"])
rec = rec[rec.eligible_roi].copy(); rec["idx"] = pos.loc[rec.cell_id].to_numpy()
assert (o_ann[rec.idx] == "macrophage-like").all()
cell_tot = np.asarray(X.sum(axis=1)).ravel()
samples, vecs, support, mac_rows = [], [], [], []
E = {v: {s: [] for s in ["MES-like", "AC-like"]} for v in ["primary", "far"]}
for roi, m in rec.groupby("sample", sort=True):
    m = m.reset_index(drop=True); mxy = xy_all[m.idx]
    allmac = np.flatnonzero((o_sample == roi) & (o_ann == "macrophage-like"))
    assert set(m.idx) == set(allmac)  # receivers.tsv holds every macrophage of the ROI
    tum = np.flatnonzero((o_sample == roi) & (o_call == "malignant") & np.isin(o_state, STATES))
    dmac = cKDTree(xy_all[allmac]).query(xy_all[tum])[0]; far = dmac > R_NEAR
    nb = cKDTree(xy_all[tum]).query_ball_point(mxy, R_NB)
    rows = np.repeat(np.arange(len(m)), [len(i) for i in nb]); cols = np.concatenate([np.asarray(i, int) for i in nb]) if len(rows) else np.array([], int)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(m), len(tum)))
    rec_row = dict(roi=roi, patient=m.patient.iloc[0])
    mm = m[["cell_id", "sample", "patient", "group_matched", "depth_ex_tgfbi", "tg_expr"]].copy()
    for version, keep in [("primary", np.ones(len(tum), bool)), ("far", far)]:
        for s in STATES:
            col = (o_state[tum] == s) & keep; As = A[:, col]; Xs = X[tum[col]]
            C = As @ Xs  # per-macrophage summed neighbour counts (n_mac x genes)
            nnb = np.asarray(As.sum(axis=1)).ravel(); mm[f"n_{s}_{version}"] = nnb
            if s in E[version]: E[version][s].append(C.toarray())
            for g in ["high", "low"]:
                sel = np.flatnonzero((m.group_matched.to_numpy() == g) & (nnb > 0))
                distinct = np.unique(As[sel].indices) if len(sel) else np.array([], int)
                support.append(dict(rec_row, version=version, state=s, group=g, n_mac_group=int((m.group_matched == g).sum()),
                                    n_mac_with_nb=len(sel), n_distinct=len(distinct), mean_nb_all=float(nnb[m.group_matched.to_numpy() == g].mean()),
                                    mean_nb_with=float(nnb[sel].mean()) if len(sel) else 0.0))
                if len(sel) < MIN or len(distinct) < MIN: continue
                Cs = C[sel].toarray(); P = (Cs / Cs.sum(axis=1, keepdims=True)).mean(axis=0)
                Tdist = cell_tot[tum[col][distinct]].sum()
                samples.append(dict(sample_id=f"{version}__{s}__{roi}__{g}", version=version, state=s, roi=roi, patient=m.patient.iloc[0], condition=g,
                                    n_mac=len(sel), n_distinct=len(distinct), distinct_counts=Tdist))
                vecs.append(P * Tdist)
    mac_rows.append(mm)
S = pd.DataFrame(samples)
# keep ROI x state x version only when both groups passed
ok = S.groupby(["version", "state", "roi"]).condition.transform("nunique") == 2
keep_ids = set(S.sample_id[ok]); S = S[ok].reset_index(drop=True); V = np.array([v for v, sid in zip(vecs, [x["sample_id"] for x in samples]) if sid in keep_ids])
assert len(V) == len(S)
S.to_csv(OUT / "samples.tsv", sep="\t", index=False)
pd.DataFrame(V.T, index=genes, columns=S.sample_id).to_csv(OUT / "counts.csv")
pd.DataFrame(support).to_csv(OUT / "support.tsv", sep="\t", index=False)
M = pd.concat(mac_rows, ignore_index=True); M.to_csv(OUT / "macrophages.tsv.gz", sep="\t", index=False)
np.savez_compressed(OUT / "exposures.npz", genes=genes, **{f"{v}__{s}": np.vstack(E[v][s]) for v in E for s in E[v]})
assert all(np.vstack(E[v][s]).shape[0] == len(M) for v in E for s in E[v])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''): h.update(b)
    return h.hexdigest()
(OUT / "PREPARED.json").write_text(json.dumps(dict(h5ad=str(H5), h5ad_sha256=sha(H5), receivers=str(REC), receivers_sha256=sha(REC),
    script_sha256=sha(__file__), radius_um=R_NB, near_exclusion_um=R_NEAR, min_mac=MIN, min_distinct=MIN,
    n_macrophages=len(M)), indent=2))
print(S.groupby(["version", "state"]).agg(rois=("roi", "nunique"), patients=("patient", "nunique")).to_string())
