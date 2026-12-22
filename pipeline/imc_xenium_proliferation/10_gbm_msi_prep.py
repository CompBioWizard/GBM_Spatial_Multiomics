"""Decode and place the MSI metabolite maps for the region-level IMC x Xenium x MSI analysis (GBM only).

Source: the full-slide metabolite peak maps `TMA repeat results/met images/*.jpg` (670 m/z, all 40 cores, viridis colour
scale shared by all cores of one image).  The pixel table (MSI Coordinates.xls / parquet) is truncated at 65,536 rows and
covers only part of the slide, so it is used only to validate the image decoding.
Steps
  1 Layout: tissue = non-black pixels of one image; connected components -> 4 x 10 grid -> spot names via maldi_row/col of
    xenium_40core_spot_centers.tsv (the MSI provider's grid-to-spot layout).  Small fragments go to the nearest core.
  2 Global similarity transform (with reflection allowed) JPG pixel -> Xenium global um, least squares over the 40 core
    centroids (MSI tissue centroid vs Xenium spot centre).  Per-core refinement is done in 11.
  3 Decoding: each tissue pixel's RGB -> nearest viridis index (0..1); pixels whose colour is > 40 RGB units from viridis
    (JPEG artefacts) are set missing; values are averaged in 4 x 4 pixel blocks (~21 um, about one MSI pixel).
  4 Validation: pixel-table cores (x, y in um) are mapped to JPG pixels with an affine fitted on the shared cores' centroids;
    for every m/z present in both, Spearman between decoded and table intensity (block level and core-mean level).
Output: output/msi_v1_prep/ (per-core npz with block centres in Xenium-local um and the 670 decoded values; tables)."""
import os, re, glob, json, hashlib, datetime
import numpy as np, pandas as pd, openpyxl
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib

ROOT = os.environ["GBM_ROOT"]; OUT = f"{ROOT}/imc_xenium_proliferation/output/msi_v1_prep"
assert not os.path.exists(OUT)
IMG = f"{ROOT}/TMA repeat results/met images"; XLSX = f"{ROOT}/TMA repeat results/repeat analysis peak statistics with intensities.xlsx"
PARQ = f"{ROOT}/MSI_Corrdinate/msi_pixels_with_core_cluster.parquet"
SC = pd.read_csv(f"{ROOT}/HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t")
BLOCK = 4; MAXDIST = 40.0
files = sorted(glob.glob(f"{IMG}/*.jpg")); MZ = np.array([float(re.match(r"([\d.]+) mz", os.path.basename(f)).group(1)) for f in files])
order = np.argsort(MZ); files = [files[i] for i in order]; MZ = MZ[order]; assert len(files) == 670

# ---- 1 layout ----
im0 = np.asarray(Image.open(files[0])).astype(np.int16); H, W, _ = im0.shape
tis = im0.sum(2) > 60; tis[1750:] = False                                    # bottom strip = scale bar / colour bar
lab, n = ndimage.label(ndimage.binary_closing(tis, iterations=2)); size = ndimage.sum(tis, lab, range(1, n + 1))
big = [i + 1 for i in range(n) if size[i] > 3000]; cm = np.array(ndimage.center_of_mass(tis, lab, big))
assert len(big) == 40, len(big)
ry = np.sort(cm[:, 0]); rows_c = [ry[i * 10:(i + 1) * 10].mean() for i in range(4)]
core_of = {}
for b, (cy, cx) in zip(big, cm):
    r = int(np.argmin([abs(cy - v) for v in rows_c])); core_of[b] = r
grid = {}
for r in range(4):
    bs = sorted([b for b in big if core_of[b] == r], key=lambda b: cm[big.index(b), 1]); assert len(bs) == 10
    for c_, b in enumerate(bs): grid[b] = (r, c_)
name = {(int(a.maldi_row), int(a.maldi_col)): a.spot_id for a in SC.itertuples()}
corelab = np.zeros(lab.shape, np.int16)                                     # 1..40 = index into SC order of spots
spot_ids = []
for b in big: spot_ids.append(name[grid[b]])
cent = cm.copy()
small = [i + 1 for i in range(n) if 50 <= size[i] <= 3000]
for b in big: corelab[lab == b] = spot_ids.index(name[grid[b]]) + 1
for s in small:                                                              # fragments -> nearest core centroid if close
    yx = np.array(ndimage.center_of_mass(tis, lab, s)); d = np.hypot(*(cent - yx).T); k = int(np.argmin(d))
    if d[k] < 220: corelab[lab == s] = k + 1
corelab[~tis] = 0

# ---- 2 global similarity JPG px (x=col, y=row) -> Xenium global um ----
src = cm[:, ::-1]; dst = SC.set_index("spot_id").loc[spot_ids, ["x_center", "y_center"]].values
def umeyama(a, b, reflect):
    ma, mb = a.mean(0), b.mean(0); A, B = a - ma, b - mb; U, S, Vt = np.linalg.svd(B.T @ A / len(a)); D = np.eye(2)
    if (np.linalg.det(U @ Vt) < 0) != reflect: D[1, 1] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / A.var(0).sum(); return s * R, mb - s * R @ ma
fits = {}
for refl in (False, True):
    L, t = umeyama(src, dst, refl); res = np.hypot(*(src @ L.T + t - dst).T); fits[refl] = (L, t, res)
REFL = min(fits, key=lambda k: np.median(fits[k][2])); LG, TG, RES = fits[REFL]
print("global fit reflection", REFL, "scale um/px", round(float(np.sqrt(abs(np.linalg.det(LG)))), 3),
      "centroid residual um median / max", round(float(np.median(RES)), 1), round(float(RES.max()), 1), flush=True)

# ---- 3 decoding ----
vir = (np.asarray(matplotlib.colormaps["viridis"](np.linspace(0, 1, 256)))[:, :3] * 255)
q = np.arange(2, 256, 4); QR, QG, QB = np.meshgrid(q, q, q, indexing="ij")
dd, ii = cKDTree(vir).query(np.column_stack((QR.ravel(), QG.ravel(), QB.ravel())))
LUT = np.where(dd <= MAXDIST, ii / 255.0, np.nan).reshape(64, 64, 64).astype(np.float32)
GBM = [s for s in spot_ids if s.startswith("GBM") and not s.startswith("GBM8")]
blk = {}
for s in GBM:
    k = spot_ids.index(s) + 1; yy, xx = np.nonzero(corelab == k); by, bx = yy // BLOCK, xx // BLOCK
    key = pd.MultiIndex.from_arrays([by, bx]); u, inv = np.unique(by * 10000 + bx, return_inverse=True)
    blk[s] = dict(yy=yy, xx=xx, inv=inv, nb=len(u), by=u // 10000, bx=u % 10000)
vals = {s: np.full((blk[s]["nb"], len(files)), np.nan, np.float32) for s in GBM}
cover = {s: np.zeros(len(files), np.float32) for s in GBM}
for j, f in enumerate(files):
    im = np.asarray(Image.open(f)); v = LUT[im[..., 0] >> 2, im[..., 1] >> 2, im[..., 2] >> 2]
    for s in GBM:
        b = blk[s]; x = v[b["yy"], b["xx"]]; ok = np.isfinite(x)
        sm = np.bincount(b["inv"][ok], x[ok], b["nb"]); ct = np.bincount(b["inv"][ok], minlength=b["nb"])
        vals[s][:, j] = np.where(ct >= 4, sm / np.maximum(ct, 1), np.nan); cover[s][j] = ok.mean()
    if j % 100 == 0: print("decoded", j, flush=True)
os.makedirs(OUT)
for s in GBM:
    b = blk[s]; cxy = np.column_stack(((b["bx"] + 0.5) * BLOCK, (b["by"] + 0.5) * BLOCK)) @ LG.T + TG
    c0 = SC.set_index("spot_id").loc[s, ["x_center", "y_center"]].values.astype(float)
    np.savez_compressed(f"{OUT}/{s}.npz", xy_local=(cxy - c0).astype(np.float32), vals=vals[s], block_px=np.column_stack((b["bx"], b["by"])))
pd.DataFrame({"spot_id": spot_ids, "maldi_row": [grid[b][0] for b in big], "maldi_col": [grid[b][1] for b in big],
              "jpg_cx": cm[:, 1], "jpg_cy": cm[:, 0], "tissue_px": [int((corelab == i + 1).sum()) for i in range(40)],
              "global_fit_residual_um": RES}).to_csv(f"{OUT}/layout.tsv", sep="\t", index=False)
np.save(f"{OUT}/corelab.npy", corelab)

# m/z annotation from the statistics workbook
ws = openpyxl.load_workbook(XLSX, read_only=True)["metabolites"]; rr = list(ws.iter_rows(values_only=True))[1:]
ann = pd.DataFrame({"mz_xlsx": [float(str(r[0]).split()[0]) for r in rr], "name": [r[1] for r in rr], "formula": [r[2] for r in rr], "ion": [r[3] for r in rr]})
k = cKDTree(ann.mz_xlsx.values[:, None]).query(MZ[:, None])[1]
meta = pd.DataFrame({"j": range(len(files)), "mz": MZ, "file": [os.path.basename(f) for f in files], "name": ann.name.values[k], "formula": ann.formula.values[k],
                     "ion": ann.ion.values[k], "mz_xlsx": ann.mz_xlsx.values[k]})
meta["mz_diff_mda"] = 1000 * (meta.mz - meta.mz_xlsx)
meta.to_csv(f"{OUT}/metabolites.tsv", sep="\t", index=False)

# ---- 4 validation against the pixel table ----
T = pd.read_parquet(PARQ); tcols = [c for c in T.columns if c.startswith("m.z.")]
tmz = np.array([float(c[4:]) for c in tcols])
named = {"L.Lactic.acid": None}
tcore = T.groupby("core")[["x", "y"]].mean()
tlabel = T.groupby("core").combined.first()
# table cores are in raster order r0 (10), r1 (10), r2 (first 7, the last partial); match to JPG cores by grid order
# table cores -> grid by position (the table lacks the two controls in row 1 and stops inside row 2): row from the y band
# (y decreases downward in table um), column from x (core pitch ~1915 um)
tab_spot = {i: name[(0 if r.y > 6500 else 1 if r.y > 4000 else 2, int(round((r.x - 650) / 1915)))] for i, r in tcore.iterrows()}
shared = [i for i in tcore.index if i != 24]
A = np.column_stack((tcore.loc[shared].values, np.ones(len(shared)))); Bv = cm[[spot_ids.index(tab_spot[i]) for i in shared]][:, ::-1]
M, *_ = np.linalg.lstsq(A, Bv, rcond=None); resid = np.hypot(*(A @ M - Bv).T)
print("table um -> JPG px affine residual px median / max", round(float(np.median(resid)), 1), round(float(resid.max()), 1), flush=True)
txy = np.column_stack((T.x, T.y, np.ones(len(T)))) @ M
mz_j = cKDTree(MZ[:, None]).query(tmz[:, None]); use = mz_j[0] * 1000 <= 2.0
ims = {}
rows = []
tpx = np.rint(txy).astype(int); okp = (tpx[:, 0] >= 0) & (tpx[:, 0] < W) & (tpx[:, 1] >= 0) & (tpx[:, 1] < H)
for c, j, u in zip(tcols, mz_j[1], use):
    if not u: continue
    im = np.asarray(Image.open(files[j])); v = np.full(len(T), np.nan, np.float32)
    v[okp] = LUT[im[tpx[okp, 1], tpx[okp, 0], 0] >> 2, im[tpx[okp, 1], tpx[okp, 0], 1] >> 2, im[tpx[okp, 1], tpx[okp, 0], 2] >> 2]
    ok = np.isfinite(v) & okp
    r_pix = spearmanr(v[ok], T[c].values[ok]).statistic
    cm_dec = pd.Series(v[ok]).groupby(T.core.values[ok]).mean(); cm_tab = T[c].groupby(T.core).mean().loc[cm_dec.index]
    rows.append({"table_col": c, "mz_table": float(c[4:]), "mz_image": MZ[j], "spearman_pixel": r_pix, "spearman_core_mean": spearmanr(cm_dec, cm_tab).statistic,
                 "spearman_pixel_gbm": spearmanr(v[ok & (T.type.values == "GBM")], T[c].values[ok & (T.type.values == "GBM")]).statistic})
V = pd.DataFrame(rows); V.to_csv(f"{OUT}/validation_vs_pixel_table.tsv", sep="\t", index=False)
print("validation over", len(V), "m/z: median Spearman pixel", round(V.spearman_pixel.median(), 2), "core-mean", round(V.spearman_core_mean.median(), 2),
      "GBM pixels", round(V.spearman_pixel_gbm.median(), 2), flush=True)
json.dump({"step": "MSI image decoding for GBM", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "global_reflection": bool(REFL),
           "global_linear": LG.tolist(), "global_translation": TG.tolist(), "block_px": BLOCK, "max_colour_dist": MAXDIST,
           "table_to_jpg_affine": M.tolist(), "gbm_cores": GBM}, open(f"{OUT}/manifest.json", "w"), indent=1)
