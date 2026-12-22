"""Helper for figure6_v25+ panel c: within-patient quartile means of macrophage TGFBI (ln(1 + CP10k)) residualised on log total counts and ROI,
by quartile of total tumour TGFB2 exposure (10^3 transcripts / mm2), using exactly the inputs of gbm/pipeline/state_resolved/20_total_exposure.py
(same 6,119 macrophages; exposure asserted equal to the Fig 6 exposure; patients gated at coverage >= 0.2 as in that script)."""
import os  # package edit: GBM_ROOT
import sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
SR = (Path(os.environ["GBM_ROOT"]) / "gbm/pipeline/state_resolved"); sys.path.insert(0, str(SR))
from common import PIPE, OUT, STATES

def load_total_exposure_quartiles():
    AREA = np.pi * 50 ** 2 * 1e-6
    m = pd.read_csv(OUT / "6_4_source_split/macrophages.tsv.gz", sep="\t", index_col=0); assert len(m) == 6119
    cu = pd.read_csv(PIPE / "tgfb/output/v1/cells.tsv.gz", sep="\t", index_col=0, usecols=["cell_id", "exp_TGFB2_malignant_r50"], keep_default_na=False).loc[m.index]
    m["e"] = m[[f"n_{s}" for s in STATES]].sum(1) / AREA / 1e3
    assert np.allclose(m["e"] * 1e3, cu.exp_TGFB2_malignant_r50, rtol=1e-6, atol=1e-6)
    x = ad.read_h5ad(PIPE / "qc_cluster/gbm_qc_clustered.h5ad"); vn = list(x.var_names); pos = x.obs_names.get_indexer(m.index); assert (pos >= 0).all()
    Cm = sp.csr_matrix(x.layers["counts"])[pos]; tot = np.asarray(Cm.sum(1)).ravel(); assert np.allclose(tot, m["tot"].to_numpy(float))
    m["y"] = np.log1p(np.asarray(Cm[:, vn.index("TGFBI")].todense()).ravel() / tot * 1e4); m["logtot"] = np.log(m["tot"].astype(float))
    rows = {}
    for pat, q in m.groupby("patient"):
        if (q["e"] > 0).mean() < .2: continue
        X = pd.DataFrame({"const": 1.0, "logtot": q["logtot"]}, index=q.index)
        for r in sorted(q.roi.unique())[1:]: X["roi_" + r] = (q.roi == r).astype(float)
        Xa = X.to_numpy(float); yv = q["y"].to_numpy(float); res = yv - Xa @ np.linalg.lstsq(Xa, yv, rcond=None)[0]
        b = pd.qcut(q["e"].rank(method="first"), 4, labels=False).to_numpy()
        rows[pat] = [res[b == k].mean() for k in range(4)]
    return pd.DataFrame(rows, index=["Q1", "Q2", "Q3", "Q4"]).T
