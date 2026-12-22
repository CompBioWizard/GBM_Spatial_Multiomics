"""Shared helpers for gbm/pipeline/state_environment.

Frozen v1 annotations only.  Neighbour rule: same ROI, centre-to-centre radius, all non-QC cells, self excluded.
Unit fragment = cells of one RNA unit inside one ROI.  Tissue outline = alpha shape (alpha 50 um) of all cells in the ROI.
The project root is read from the environment variable GBM_ROOT.
"""
import os
import hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree, Delaunay

ROOT = Path(os.environ["GBM_ROOT"])
BASE = ROOT / "gbm/pipeline/state_environment"
H5 = {"GBM": ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad",
      "Astrocytoma": ROOT / "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
      "Oligodendroglioma": ROOT / "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
STATES = ["AC-like", "MES-like", "NPC-like", "OPC-like"]
# non-malignant classes for environment features
CLASS = {"macrophage-like": "macrophage", "microglia-like": "microglia", "vascular": "vascular", "fibroblast-like": "stromal",
         "T-like": "T", "neuron": "neuron", "oligodendrocyte": "oligodendrocyte", "normal astrocyte": "normal_astrocyte", "normal OPC": "normal_OPC"}
NORMAL_BRAIN = ["neuron", "oligodendrocyte", "normal_astrocyte", "normal_OPC"]
QC_LABEL = "Low-RNA (QC)"


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def new_outdir(name):
    out = BASE / "output" / name
    out.mkdir(parents=True, exist_ok=False)   # never overwrite a published run
    return out


def write_manifest(out, inputs, params, script):
    m = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": str(Path(script).relative_to(ROOT)),
         "script_sha256": sha256(script), "inputs": {str(Path(p).relative_to(ROOT)): sha256(p) for p in inputs}, "params": params,
         "outputs": {f.name: sha256(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != "manifest.json"}}
    (out / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))


def load_obs(cohort):
    import anndata as ad
    o = ad.read_h5ad(H5[cohort], backed="r").obs.copy()
    for c in ("annotation", "state", "patient", "spot_id", "unit", "state_support"):
        if c in o:
            o[c] = o[c].astype(str).replace("nan", np.nan)
    o["region"] = o["core_edge"].astype(str)
    o["roi"] = o["spot_id"]
    o["is_malignant"] = o["state"].isin(STATES)
    o["is_qc"] = o["annotation"].eq(QC_LABEL)
    o["cls"] = np.where(o.is_malignant, "malignant", o["annotation"].map(CLASS).fillna("other"))
    o.loc[o.is_qc, "cls"] = "qc"
    o["fragment"] = o["unit"].astype(str) + "|" + o["roi"].astype(str)
    return o


def alpha_boundary_distance(xy, alpha=50.0, step=2.0):
    """Distance from each point to the boundary of the alpha shape of all points (alpha = max circumradius).
    Points not covered by any retained triangle get distance 0."""
    if len(xy) < 4:
        return np.zeros(len(xy))
    tri = Delaunay(xy)
    P = xy[tri.simplices]
    a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1); b = np.linalg.norm(P[:, 0] - P[:, 2], axis=1); c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    s = (a + b + c) / 2; area = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 0, None))
    R = np.where(area > 0, a * b * c / (4 * np.maximum(area, 1e-12)), np.inf)
    keep = tri.simplices[R < alpha]
    if len(keep) == 0:
        return np.zeros(len(xy))
    e = np.sort(np.vstack([keep[:, [0, 1]], keep[:, [1, 2]], keep[:, [0, 2]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bd = ue[cnt == 1]
    pts = []
    for i, j in bd:
        p, q = xy[i], xy[j]; n = max(int(np.ceil(np.linalg.norm(q - p) / step)), 1)
        t = np.linspace(0, 1, n + 1)[:, None]; pts.append(p + t * (q - p))
    d, _ = cKDTree(np.vstack(pts)).query(xy)
    covered = np.zeros(len(xy), bool); covered[np.unique(keep)] = True
    d[~covered] = 0.0
    return d


def fragment_concentration(sizes):
    """sizes: cell counts per fragment -> (n_fragments, max_share, effective_n = 1/sum w^2)."""
    s = np.asarray(sizes, float); s = s[s > 0]
    if s.size == 0:
        return 0, np.nan, np.nan
    w = s / s.sum()
    return int(s.size), float(w.max()), float(1 / np.sum(w ** 2))


def sign_flip_p(d):
    """Exact two-sided sign-flip p for the mean of paired differences d (patients as units)."""
    import itertools
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    obs = abs(d.mean())
    null = np.array([abs((d * np.array(sg)).mean()) for sg in itertools.product([1, -1], repeat=d.size)])
    return float(np.mean(null >= obs - 1e-12))
