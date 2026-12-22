#!/usr/bin/env python3
"""Hypothesis-free tissue-type check of the MSI orientation; method and decision rule were fixed before the run.

Rationale: the shape-based mapping of 01 ended with status REVIEW (shape margin 1.61 < 2.0).  The two spleen controls sit at different MSI
lattice positions under each of the four orientation candidates (rot1: (1,8),(1,9); rot3: (2,1),(2,0); rot1 reflected: (1,1),(1,0); rot3
reflected: (2,8),(2,9)), and spleen differs from brain across the whole spectrum, so the two most atypical cores identify the orientation
without any metabolite hypothesis.
Method: for each of the 40 metabolite components of 01, the mean decoded signal (same viridis decoding as 02) over interior pixels
  (>= 60 um from the component edge) for ALL 670 m/z; each m/z z-scored across the 40 components; atypicality = Euclidean distance of a
  component's z-profile from the median z-profile of all 40.  The two most atypical components are the predicted spleen cores.
Decision: CONFIRMED if the two are exactly the positions predicted under the chosen orientation (rot1, no reflection: (1,8), (1,9));
  CONTRADICTED if they are the spleen positions of another candidate; otherwise INCONCLUSIVE.  Secondary: the same on the peptide and glycan
  images.  Blindness: only atypicality scores per component are written; no per-m/z value is saved or printed.
Output: output/spleen_check.tsv, output/spleen_check.json"""
import glob, json, os, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
import matplotlib
HERE = Path(__file__).resolve().parent; OUT = HERE / "output"; ROOT = Path(os.environ["GBM_ROOT"]); assert not (OUT / "spleen_check.json").exists()
LOCK = json.loads((OUT / "MAPPING_LOCK.json").read_text()); assert LOCK["status"] == "REVIEW" and LOCK["chosen"] == {"rot90": 1, "reflect": False}
MAP = pd.read_csv(OUT / "msi_mapping.tsv", sep="\t"); UM = LOCK["msi_um_per_jpg_px"]
PRED = {"rot1": {(1, 8), (1, 9)}, "rot3": {(2, 1), (2, 0)}, "rot1_reflected": {(1, 1), (1, 0)}, "rot3_reflected": {(2, 8), (2, 9)}}
vir = (np.asarray(matplotlib.colormaps["viridis"](np.linspace(0, 1, 256)))[:, :3] * 255); q = np.arange(2, 256, 4); QR, QG, QB = np.meshgrid(q, q, q, indexing="ij")
dd, ii = cKDTree(vir).query(np.column_stack((QR.ravel(), QG.ravel(), QB.ravel()))); LUT = np.where(dd <= 40.0, ii / 255.0, np.nan).reshape(64, 64, 64).astype(np.float32)
FOLD = {"metabolite": "met images", "peptide": "peptide images", "glycan": "glycan images"}; res, rows = {}, []
for mod, folder in FOLD.items():
    comp = np.load(OUT / f"msi_components_{mod}.npy"); M = MAP[MAP.modality == mod].set_index("component")
    inner = {k: np.nonzero((comp == k) & (ndimage.distance_transform_edt(comp == k) * UM >= 60.0)) for k in M.index}
    files = sorted(glob.glob(str(ROOT / "TMA repeat results" / folder / "*.jpg"))); V = np.full((len(M.index), len(files)), np.nan)
    for j, f in enumerate(files):
        im = np.asarray(Image.open(f).convert("RGB")); v = LUT[im[..., 0] >> 2, im[..., 1] >> 2, im[..., 2] >> 2]
        for i, k in enumerate(M.index): x = v[inner[k]]; V[i, j] = np.nanmean(x) if np.isfinite(x).any() else np.nan
    Z = (V - np.nanmean(V, 0)) / (np.nanstd(V, 0) + 1e-9); Z = np.nan_to_num(Z); med = np.median(Z, 0); score = np.linalg.norm(Z - med, axis=1)
    order = np.argsort(-score); top2 = {(int(M.loc[M.index[i], "msi_row"]), int(M.loc[M.index[i], "msi_col"])) for i in order[:2]}
    verdict = "CONFIRMED" if top2 == PRED["rot1"] else ("CONTRADICTED (" + [k for k, v in PRED.items() if v == top2][0] + ")" if top2 in PRED.values() else "INCONCLUSIVE")
    res[mod] = {"top2_positions": sorted(top2), "verdict": verdict, "score_2nd": float(score[order[1]]), "score_3rd": float(score[order[2]]), "median_score": float(np.median(score))}
    for i, k in enumerate(M.index):
        rows.append({"modality": mod, "component": k, "msi_row": M.loc[k, "msi_row"], "msi_col": M.loc[k, "msi_col"], "mapped_spot": M.loc[k, "spot_id"], "atypicality": score[i], "rank": int(np.where(order == i)[0][0]) + 1})
    print(mod, res[mod], flush=True)
pd.DataFrame(rows).to_csv(OUT / "spleen_check.tsv", sep="\t", index=False, float_format="%.3f")
(OUT / "spleen_check.json").write_text(json.dumps({"primary": "metabolite", "results": res, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=1) + "\n")
