#!/usr/bin/env python3
"""Step 0b: MSI core <-> TMA spot correspondence, determined from tissue SHAPE only and locked before any MSI intensity is looked at.

The procedure was fixed before the run.
Uses only tissue outlines: an MSI pixel is tissue if its JPG RGB sum > 60 (background is black; the darkest viridis colour has sum 153, so
the mask does not depend on the ion signal); H&E tissue from the 1-um previews of the Xenium-section H&E (HE_Dissections/previews; that
section's spot identity is fixed by the validated Xenium-H&E registration, he_row / he_col of xenium_40core_spot_centers.tsv).
1  MSI layout (metabolite images, the first file by m/z): connected components; the 40 largest (> 3,000 px) are cores, smaller pieces
   (50 to 3,000 px) join the nearest core within 220 px; rows and columns of the lattice from the centroids (4 x 10).
2  Pixel size: median nearest-neighbour core spacing, Xenium spot centres (um) / MSI centroids (px) - no correspondence needed.
3  Global candidates: every symmetry of the index grid (4 rotations x reflection) that maps the MSI 4 x 10 lattice onto the H&E lattice
   (rows x cols of he_row / he_col).  Under a candidate, lattice positions pair MSI cores with spots one-to-one.
   Per pair: MSI mask rotated / reflected as the candidate, then best Dice with the H&E mask over scale {0.88, 0.94, 1.00, 1.06} x
   residual rotation {-6, -3, 0, 3, 6} deg x translation (FFT cross-correlation, |shift| <= 300 um), both rasterised at 20 um.
   Candidate score = sum of the 40 pair Dice.  Chosen = the best candidate; it must beat the second best by >= 2.0 (sum of Dice).
4  Diagnostics under the chosen orientation: the full 40 x 40 Dice matrix and its Hungarian assignment (how many cores' free best match
   agrees with the lattice pairing), and the provider layout (maldi_row / maldi_col, the MSI provider's grid-to-spot layout), used only
   for comparison, never to choose.
5  Lock rule (fixed): a core is LOCKED if its lattice-paired Dice >= 0.60; otherwise UNCERTAIN (excluded from every MSI analysis).
   Overall status = LOCKED only if the candidate margin holds AND the chosen candidate agrees with the provider layout at every locked
   core; otherwise REVIEW (02 does not run until the mapping has been reviewed manually).
6  Peptide and glycan images: same layout code; each component is matched to the metabolite component at the same lattice position (Dice
   after translation >= 0.90 required), inheriting its spot; failures are UNCERTAIN for that modality.
Output: output/msi_mapping.tsv, output/MAPPING_LOCK.json (sha256 of the tsv, candidate scores, provider agreement, timestamp),
  output/mapping_dice_matrix.tsv, output/figures/mapping_overlays.png"""
import glob, json, os, re, hashlib, datetime, itertools
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; OUT = HERE / "output"; ROOT = Path(os.environ["GBM_ROOT"]); OUT.mkdir(exist_ok=True)
assert not (OUT / "MAPPING_LOCK.json").exists(), "mapping already locked"
MSI = ROOT / "TMA repeat results"; MOD = {"metabolite": "met images", "peptide": "peptide images", "glycan": "glycan images"}
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t")
PREV = ROOT / "HE_Xenium_Dissections/HE_Dissections/previews"; RES = 20.0; HALF = 2000.0; NG = int(2 * HALF / RES)
def first_image(mod):
    fs = sorted(glob.glob(str(MSI / MOD[mod] / "*.jpg")), key=lambda f: float(re.match(r"([\d.]+) mz", os.path.basename(f)).group(1))); return fs[0]
def layout(mod):
    im = np.asarray(Image.open(first_image(mod))).astype(np.int16); tis = im.sum(2) > 60; tis[1750:] = False          # bottom strip: scale / colour bar
    lab, n = ndimage.label(ndimage.binary_closing(tis, iterations=2)); size = ndimage.sum(tis, lab, range(1, n + 1))
    big = [i + 1 for i in range(n) if size[i] > 3000]; assert len(big) == 40, (mod, len(big))
    cm = np.array(ndimage.center_of_mass(tis, lab, big)); core = np.zeros(lab.shape, np.int16)
    for k, b in enumerate(big): core[lab == b] = k + 1
    for s in [i + 1 for i in range(n) if 50 <= size[i] <= 3000]:
        yx = np.array(ndimage.center_of_mass(tis, lab, s)); d = np.hypot(*(cm - yx).T); k = int(np.argmin(d))
        if d[k] < 220: core[lab == s] = k + 1
    core[~tis] = 0; ry = np.sort(cm[:, 0]); rows_c = [ry[i * 10:(i + 1) * 10].mean() for i in range(4)]
    rc = {}
    for r in range(4):
        ks = sorted([k for k in range(40) if int(np.argmin([abs(cm[k, 0] - v) for v in rows_c])) == r], key=lambda k: cm[k, 1]); assert len(ks) == 10
        for c, k in enumerate(ks): rc[k] = (r, c)
    return core, cm, rc
def nn_spacing(P): d = np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf); return float(np.median(d.min(1)))
def raster(yx_um):
    m = np.zeros((NG, NG), np.float32); ij = np.floor((yx_um + HALF) / RES).astype(int); ok = (ij >= 0).all(1) & (ij < NG).all(1)
    np.add.at(m, (ij[ok, 0], ij[ok, 1]), 1.0); return m
def msi_mask(core, k, um_px, rot90, refl, s, delta):
    yy, xx = np.nonzero(core == k + 1); P = np.column_stack([yy, xx]).astype(float); P -= P.mean(0); P *= um_px * s
    if refl: P[:, 1] = -P[:, 1]
    for _ in range(rot90): P = np.column_stack([P[:, 1], -P[:, 0]])                                                 # 90 deg steps
    t = np.deg2rad(delta); P = P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T
    m = raster(P); return m > 0.5 * (RES / (um_px * s)) ** 2                                                              # >= half a cell covered
HE = {}
for sp in SC.spot_id:
    a = np.asarray(Image.open(PREV / f"{sp}_HE_tight_preview_1um.jpg").convert("RGB")).astype(np.int16)
    t = ndimage.binary_fill_holes(ndimage.binary_closing(a.mean(2) < 220, iterations=5)); lab, n = ndimage.label(t)
    if n: sz = ndimage.sum(t, lab, range(1, n + 1)); t = np.isin(lab, [i + 1 for i in range(n) if sz[i] >= 500])
    yy, xx = np.nonzero(t); P = np.column_stack([yy, xx]).astype(float); P -= P.mean(0); HE[sp] = raster(P) > 0.5 * RES ** 2
def best_dice(A, B):
    """max Dice over translations |shift| <= 300 um (FFT cross-correlation of two binary rasters)"""
    fa, fb = np.fft.rfft2(A.astype(np.float32)), np.fft.rfft2(B.astype(np.float32)); cc = np.fft.fftshift(np.fft.irfft2(fa * np.conj(fb), s=A.shape))
    c = NG // 2; w = int(300 / RES); win = cc[c - w:c + w + 1, c - w:c + w + 1]; return float(2 * win.max() / max(A.sum() + B.sum(), 1))
def pair_dice(core, k, sp, um_px, rot90, refl):
    return max(best_dice(msi_mask(core, k, um_px, rot90, refl, s, d), HE[sp]) for s in (0.88, 0.94, 1.0, 1.06) for d in (-6, -3, 0, 3, 6))
core, cm, rc = layout("metabolite")
um_px = nn_spacing(SC[["x_center", "y_center"]].to_numpy()) / nn_spacing(cm); print("MSI pixel size (um / JPG px):", round(um_px, 3), flush=True)
HR, HC = int(SC.he_row.max()) + 1, int(SC.he_col.max()) + 1; he_at = {(int(r.he_row), int(r.he_col)): r.spot_id for r in SC.itertuples()}
def grid_maps():
    """index maps (r, c) of the 4 x 10 MSI lattice -> H&E lattice, for the 8 grid symmetries; with the matching image rotation"""
    out = []
    for refl in (False, True):
        for rot in range(4):
            def f(r, c, refl=refl, rot=rot):
                R, C = 4, 10
                if refl: c = C - 1 - c
                for _ in range(rot): r, c, R, C = c, R - 1 - r, C, R                                                       # 90 deg clockwise
                return r, c, R, C
            r0, c0, R, C = f(0, 0)
            if (R, C) == (HR, HC): out.append((rot, refl, f))
    return out
cands = []
for rot, refl, f in grid_maps():
    pairs = {k: he_at[f(*rc[k])[:2]] for k in range(40)}; dice = {k: pair_dice(core, k, pairs[k], um_px, rot, refl) for k in range(40)}
    cands.append({"rot90": rot, "reflect": refl, "score": sum(dice.values()), "pairs": pairs, "dice": dice}); print("candidate", rot, refl, round(cands[-1]["score"], 2), flush=True)
cands.sort(key=lambda c: -c["score"]); best = cands[0]; margin = best["score"] - (cands[1]["score"] if len(cands) > 1 else 0.0)
spots = list(SC.spot_id); D = np.array([[pair_dice(core, k, sp, um_px, best["rot90"], best["reflect"]) for sp in spots] for k in range(40)])
ri, ci = linear_sum_assignment(-D); hung = {int(k): spots[j] for k, j in zip(ri, ci)}
prov = {(int(r.maldi_row), int(r.maldi_col)): r.spot_id for r in SC.itertuples()}
rows = []
for k in range(40):
    sp = best["pairs"][k]; d = best["dice"][k]; others = np.delete(D[k], spots.index(sp))
    rows.append({"modality": "metabolite", "component": k + 1, "msi_row": rc[k][0], "msi_col": rc[k][1], "spot_id": sp, "dice": d, "best_other_dice": float(others.max()),
                 "hungarian_spot": hung[k], "provider_spot": prov[rc[k]], "status": "LOCKED" if d >= 0.60 else "UNCERTAIN"})
T = pd.DataFrame(rows)
for mod in ("peptide", "glycan"):
    c2, cm2, rc2 = layout(mod); inv = {v: k for k, v in rc.items()}
    for k2 in range(40):
        k = inv[rc2[k2]]; a = msi_mask(c2, k2, um_px, 0, False, 1.0, 0); b = msi_mask(core, k, um_px, 0, False, 1.0, 0); d = best_dice(a, b)
        r0 = T[T.component == k + 1].iloc[0]
        rows.append({"modality": mod, "component": k2 + 1, "msi_row": rc2[k2][0], "msi_col": rc2[k2][1], "spot_id": r0.spot_id, "dice": d, "best_other_dice": np.nan,
                     "hungarian_spot": "", "provider_spot": r0.provider_spot, "status": "LOCKED" if (d >= 0.90 and r0.status == "LOCKED") else "UNCERTAIN"})
    np.save(OUT / f"msi_components_{mod}.npy", c2)
np.save(OUT / "msi_components_metabolite.npy", core)
T = pd.DataFrame(rows); T.to_csv(OUT / "msi_mapping.tsv", sep="\t", index=False, float_format="%.4f")
pd.DataFrame(D, index=[f"comp{k + 1}" for k in range(40)], columns=spots).to_csv(OUT / "mapping_dice_matrix.tsv", sep="\t", float_format="%.3f")
met = T[T.modality == "metabolite"]; provider_agree = bool((met[met.status == "LOCKED"].spot_id == met[met.status == "LOCKED"].provider_spot).all())
status = "LOCKED" if (margin >= 2.0 and provider_agree) else "REVIEW"
lock = {"status": status, "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "msi_um_per_jpg_px": um_px,
        "candidates": [{"rot90": c["rot90"], "reflect": c["reflect"], "score": c["score"]} for c in cands], "chosen": {"rot90": best["rot90"], "reflect": best["reflect"]},
        "candidate_margin": margin, "provider_agrees_at_locked_cores": provider_agree, "hungarian_agrees": int((met.spot_id == met.hungarian_spot).sum()),
        "locked_cores": {m: int(((T.modality == m) & (T.status == "LOCKED")).sum()) for m in MOD}, "mapping_tsv_sha256": hashlib.sha256((OUT / "msi_mapping.tsv").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "statement": "determined from tissue outlines only; no MSI ion intensity was read or used; not to be changed after any MSI result is seen"}
(OUT / "MAPPING_LOCK.json").write_text(json.dumps(lock, indent=1) + "\n")
fig, axes = plt.subplots(5, 8, figsize=(20, 13))
for ax, (_, r) in zip(axes.ravel(), met.iterrows()):
    k = int(r.component) - 1; a = msi_mask(core, k, um_px, best["rot90"], best["reflect"], 1.0, 0); b = HE[r.spot_id]
    ax.imshow(np.dstack([b, a, np.zeros_like(a)]).astype(float)[NG // 2 - 80:NG // 2 + 80, NG // 2 - 80:NG // 2 + 80]); ax.set_title(f"{r.spot_id} D={r.dice:.2f}", fontsize=11); ax.axis("off")
fig.suptitle("MSI (green) vs H&E (red) tissue outlines, chosen orientation, no shift; yellow = overlap", fontsize=14); fig.tight_layout(); (OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures/mapping_overlays.png", dpi=90)
pd.set_option("display.width", 220); print(T[T.modality == "metabolite"].round(3).to_string(index=False)); print(json.dumps({k: v for k, v in lock.items() if k != "candidates"}, indent=1))
