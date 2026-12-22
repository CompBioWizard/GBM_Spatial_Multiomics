"""Describes what each malignant state (AC / MES / NPC / OPC-like) looks like in the nucleus-only H&E foundation-model embedding and in
nuclear morphometry.  Descriptive; no labels changed.
Units: frozen malignant units with >= 20 embedded cells; state = the unit's annotation (AC / MES / NPC / OPC-like).
A  embedding (nucleus-only, ROI-centred, unit vectors pooled over ROIs):
   A1 mean cosine of each state's units to each confirmed-anchor prototype (all 22 incl. the two neuron anchors; an anchor's prototype never
      includes cells of the unit being compared)
   A2 cross-patient state similarity: mean cosine between units of state i and state j from DIFFERENT patients (diagonal = same state)
B  nuclear morphometry (CellViT contour of the matched nucleus, never its class): area (um2), perimeter, circularity 4*pi*A/P^2,
   eccentricity, solidity, major / minor axis, mean and SD of haematoxylin (skimage rgb2hed) inside the nucleus.  Per patient x state median;
   then within-patient differences between states (only patients with >= 50 cells of both states), and the same for non-malignant types.
C  typical cells: for each state, the 12 malignant cells closest (cosine) to the state's mean centred vector, at most 3 per patient;
   sheet with the 16 um window, the nucleus-only tile and the 64 um context.
Output: A1_state_vs_anchor.tsv, A2_state_similarity.tsv, B_morphometry_cells.tsv.gz, B_state_by_patient.tsv, B_within_patient.tsv,
C_typical_<state>.png (this folder).  The project root is read from the environment variable GBM_ROOT."""
import os
import glob, json
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, tifffile
from PIL import Image, ImageDraw, ImageFont
from skimage.draw import polygon as skpoly
from skimage.measure import regionprops, label
from skimage.color import rgb2hed
from scipy.ndimage import binary_dilation
from skimage.morphology import disk
HERE = Path(__file__).resolve().parent; ROOT = Path(os.environ["GBM_ROOT"]); PIPE = ROOT / "gbm/pipeline"
CV = ROOT / "HE_Xenium_Dissections/Xenium_HE_alignment/cellvit_runs/per_core_20260729_215113/outputs"; HE = ROOT / "HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff"
STATES = ["AC-like", "MES-like", "NPC-like", "OPC-like"]; FILL = np.array([191, 112, 172], np.uint8)
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
En = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(PIPE / "he_nucleus_embed/output/UNI2-h_nucleus_tissue/chunks/*/*/emb.parquet")))]).set_index("cell_id")
ec = [c for c in En.columns if c.startswith("e")]; cells = En.index; roi = En.spot_id.values; X = En[ec].to_numpy(np.float64)
for r in np.unique(roi): X[roi == r] -= X[roi == r].mean(0)
obs = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad", backed="r").obs.loc[cells, ["unit", "annotation", "call", "patient"]].astype(str)
unit, ann, call, pat = obs.unit.values, obs.annotation.values, obs.call.values, obs.patient.values
F = pd.read_csv(PIPE / "review/frozen/v1/units.tsv", sep="\t", keep_default_na=False).set_index("unit")
# ---- anchors
dec = pd.read_csv(PIPE / "review/anchor_decisions.tsv", sep="\t"); cand = pd.read_csv(PIPE / "review/anchor_candidates.tsv", sep="\t").set_index("unit")
anc = pd.Series(index=cells, dtype=object); AID = {}
for a, ident in dec[dec["decision(confirmed/dropped)"] == "confirmed"][["unit", "proposed_identity"]].values:
    r = cand.loc[a]; L = pd.read_csv(PIPE / f"subcluster/local/C{r.parent}/labels.tsv.gz", sep="\t", index_col=0)
    ids = L.index[L[f"main_r{str(r.resolution).replace('.', '_')}"] == r.subcluster]; anc[ids[ids.isin(cells)]] = a; AID[a] = ident.split(" (")[0]
anc = anc.values; AQ = sorted(AID)
# ---- A
mal_units = [u for u in F.index[F.call == "malignant"] if (unit == u).sum() >= 20]
ust = {u: pd.Series(ann[unit == u]).mode().iloc[0] for u in mal_units}; upat = {u: F.loc[u, "main_patient"] for u in mal_units}
UV = {u: nrm(X[unit == u].mean(0)) for u in mal_units}
rows = []
for u in mal_units:
    r = {"unit": u, "state": ust[u], "patient": upat[u]}
    for a in AQ:
        m = (anc == a) & (unit != u)
        r[f"{a} [{AID[a]}]"] = float(UV[u] @ nrm(X[m].mean(0))) if m.sum() >= 20 else np.nan
    rows.append(r)
A1u = pd.DataFrame(rows); A1 = A1u.groupby("state").mean(numeric_only=True).T.round(3); A1["n_units"] = None
A1.to_csv(HERE / "A1_state_vs_anchor.tsv", sep="\t")
A2 = pd.DataFrame(index=STATES, columns=STATES, dtype=float)
for i in STATES:
    for j in STATES:
        v = [float(UV[a] @ UV[b]) for a in mal_units for b in mal_units if a != b and ust[a] == i and ust[b] == j and upat[a] != upat[b]]
        A2.loc[i, j] = np.mean(v) if v else np.nan
A2.to_csv(HERE / "A2_state_similarity.tsv", sep="\t", float_format="%.3f")
pd.set_option("display.width", 220); print("units per state:", pd.Series(ust).value_counts().to_dict())
print("A1 mean cosine, state x anchor:"); print(A1.drop(columns="n_units").round(2).to_string())
print("A2 cross-patient unit cosine, state x state:"); print(A2.round(3).to_string())
# ---- B morphometry
pool = pd.read_parquet(ROOT / "embeddings/cell_pool_16um.parquet").set_index("cell_id").loc[cells]
rows = []
for r in sorted(np.unique(roi)):
    img = tifffile.imread(HE / f"{r}_HE_tight_level0_0p25um.ome.tif"); cc = json.loads(Path(glob.glob(str(CV / r / "*" / "cells.json"))[0]).read_text())["cells"]
    for cid, q in pool[pool.spot_id == r].iterrows():
        ct = np.asarray(cc[int(q.matched_cellvit_detection_id.split("_")[-1])]["contour"], float)
        x0, y0 = int(np.floor(ct[:, 0].min())) - 2, int(np.floor(ct[:, 1].min())) - 2; w, h = int(np.ceil(ct[:, 0].max())) - x0 + 3, int(np.ceil(ct[:, 1].max())) - y0 + 3
        m = np.zeros((h, w), bool); rr, cc_ = skpoly(ct[:, 1] - y0, ct[:, 0] - x0, (h, w)); m[rr, cc_] = True
        if m.sum() < 5 or x0 < 0 or y0 < 0 or y0 + h > img.shape[0] or x0 + w > img.shape[1]: continue
        p = regionprops(m.astype(int))[0]; hed = rgb2hed(img[y0:y0 + h, x0:x0 + w, :3])[..., 0][m]
        rows.append({"cell_id": cid, "area_um2": p.area * 0.0625, "perimeter_um": p.perimeter * 0.25, "circularity": 4 * np.pi * p.area / max(p.perimeter, 1e-6) ** 2,
                     "eccentricity": p.eccentricity, "solidity": p.solidity, "major_um": p.major_axis_length * 0.25, "minor_um": p.minor_axis_length * 0.25,
                     "hema_mean": float(hed.mean()), "hema_sd": float(hed.std())})
    print("morphometry", r, flush=True)
Mo = pd.DataFrame(rows).set_index("cell_id").join(obs); Mo.to_csv(HERE / "B_morphometry_cells.tsv.gz", sep="\t", float_format="%.4f")
feats = ["area_um2", "circularity", "eccentricity", "solidity", "major_um", "minor_um", "hema_mean", "hema_sd"]
Mo["type"] = np.where(Mo.call == "malignant", Mo.annotation, Mo.annotation)
BP = Mo[Mo.annotation != "Low-RNA (QC)"].groupby(["patient", "type"]).agg(cells=("area_um2", "size"), **{f: (f, "median") for f in feats})
BP = BP[BP.cells >= 50]; BP.to_csv(HERE / "B_state_by_patient.tsv", sep="\t", float_format="%.4f")
W = []
types = sorted(BP.index.get_level_values("type").unique())
for i in STATES:
    for j in types:
        if i == j: continue
        pts = [p for p in BP.index.get_level_values("patient").unique() if (p, i) in BP.index and (p, j) in BP.index]
        if len(pts) < 3: continue
        d = pd.DataFrame([BP.loc[(p, i), feats] - BP.loc[(p, j), feats] for p in pts])
        W.append({"state": i, "versus": j, "patients": len(pts), **{f"{f}_median_diff": d[f].median() for f in feats}, **{f"{f}_same_sign": f"{int((np.sign(d[f]) == np.sign(d[f].median())).sum())}/{len(pts)}" for f in feats}})
W = pd.DataFrame(W); W.to_csv(HERE / "B_within_patient.tsv", sep="\t", index=False, float_format="%.4f")
print("B overall medians by type (cells >= 50 per patient x type, median over patients):")
print(BP.groupby("type")[feats].median().round(3).to_string())
print(W[W.versus.isin(STATES)][["state", "versus", "patients"] + [f"{f}_median_diff" for f in ["area_um2", "circularity", "eccentricity", "hema_mean", "hema_sd"]] + [f"{f}_same_sign" for f in ["area_um2", "eccentricity", "hema_mean"]]].round(3).to_string(index=False))
# ---- C typical cells
font = ImageFont.load_default(size=18); hf = ImageFont.load_default(size=26); S_ = 160
for s in STATES:
    m = (call == "malignant") & (ann == s); idx = np.flatnonzero(m); centre = nrm(X[idx].mean(0)); sim = nrm(X[idx]) @ centre
    order = idx[np.argsort(-sim)]; pick, per = [], {}
    for i in order:
        if per.get(pat[i], 0) < 3 and cells[i] in pool.index: pick.append(i); per[pat[i]] = per.get(pat[i], 0) + 1
        if len(pick) == 12: break
    sheet = Image.new("RGB", (4 * (3 * S_ + 30), 3 * (S_ + 40) + 50), "white"); dr = ImageDraw.Draw(sheet)
    dr.text((10, 10), f"{s}: 12 malignant cells closest to the state's mean nucleus-only embedding (<= 3 per patient); 16 um | nucleus only | 64 um", fill="black", font=hf)
    cache = {}
    for k, i in enumerate(pick):
        q = pool.loc[cells[i]]; r = q.spot_id
        if r not in cache: cache = {r: (tifffile.imread(HE / f"{r}_HE_tight_level0_0p25um.ome.tif"), json.loads(Path(glob.glob(str(CV / r / "*" / "cells.json"))[0]).read_text())["cells"])}
        img, cc = cache[r]; cx, cy = int(np.rint(q.cellvit_x_local_px)), int(np.rint(q.cellvit_y_local_px))
        def crop(sz):
            o = np.full((sz, sz, 3), 255, np.uint8); x0, y0 = cx - sz // 2, cy - sz // 2; ix0, ix1, iy0, iy1 = max(x0, 0), min(x0 + sz, img.shape[1]), max(y0, 0), min(y0 + sz, img.shape[0])
            o[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = img[iy0:iy1, ix0:ix1, :3]; return o, x0, y0
        w16, x0, y0 = crop(64); ct = np.asarray(cc[int(q.matched_cellvit_detection_id.split("_")[-1])]["contour"], float)
        mk = np.zeros((64, 64), bool); rr, cc_ = skpoly(ct[:, 1] - y0, ct[:, 0] - x0, (64, 64)); mk[rr, cc_] = True; mk = binary_dilation(mk, structure=disk(2))
        nuc = np.empty_like(w16); nuc[:] = FILL; nuc[mk] = w16[mk]; ctx, _, _ = crop(256)
        x = (k % 4) * (3 * S_ + 30); y = (k // 4) * (S_ + 40) + 50
        for j, t in enumerate([w16, nuc, ctx]): sheet.paste(Image.fromarray(t).resize((S_, S_), Image.LANCZOS), (x + j * (S_ + 4), y + 24))
        dr.text((x, y + 2), f"{pat[i]} {unit[i]}", fill="black", font=font)
    sheet.save(HERE / f"C_typical_{s}.png")
print("done")
