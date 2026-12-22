"""Per-core registration of the decoded MSI (output/msi_v1_prep, already in the Xenium-local frame by the global 40-core
similarity fit) to the Xenium tissue of the same core.  GBM only.  MSI is on another section, so only tissue outlines are
matched: Xenium tissue = cell centroids rasterised at 20 um, closed and hole-filled; MSI tissue = decoded blocks rasterised
the same way.  Search: scale 0.85..1.06, translation by FFT cross-correlation (<= 300 um);
criterion = Dice.  Rotation is fixed at the global orientation: cores sit in one paraffin block, so two sections differ by
one slide-wide rotation (captured by the global fit); per-core rotation fits on round outlines are poorly constrained.  (An earlier note cited GBM7_Core's crack as evidence;
that came from a vertically flipped contour display and is withdrawn.)  QC: Dice before / after, and Dice of the registered MSI with the IMC DNA tissue inside the IMC field.
Output: output/msi_v2_register/ (transforms.json, qc.tsv, figures/<core>.png)."""
import os, re, json, hashlib, datetime
import numpy as np, pandas as pd, anndata as ad
from scipy import ndimage, signal
from skimage.filters import threshold_otsu
from readimc import MCDFile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.environ["GBM_ROOT"]; P = f"{ROOT}/imc_xenium_proliferation/output"; IN = f"{P}/msi_v1_prep"; OUT = f"{P}/msi_v2_register"
assert not os.path.exists(OUT)
MCD = f"{ROOT}/Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd"; TRF = f"{ROOT}/IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms"
IR = (30, 31); RES = 20.0; HALF = 1600.0; N = int(2 * HALF / RES)
man = json.load(open(f"{IN}/manifest.json")); CORES = [c for c in man["gbm_cores"] if os.path.exists(f"{TRF}/{c}_transforms.json")]   # GBM2_Edge has no IMC/Xenium
SC = pd.read_csv(f"{ROOT}/HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
x = ad.read_h5ad(f"{ROOT}/gbm/pipeline/qc_cluster/gbm_qc_clustered.h5ad", backed="r"); o = x.obs[["x_centroid", "y_centroid"]].copy(); x.file.close()
o = o.join(pd.read_csv(f"{ROOT}/gbm/pipeline/review/frozen/v1/cell_units.tsv.gz", sep="\t", dtype=str, keep_default_na=False).set_index("cell_id")[["roi"]])   # all cells (incl. QC units)
def raster(xy):
    m = np.zeros((N, N), bool); ij = np.floor((xy + HALF) / RES).astype(int); ok = (ij >= 0).all(1) & (ij < N).all(1); m[ij[ok, 1], ij[ok, 0]] = True; return m
def tissue(m): return ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.binary_dilation(m, iterations=1), iterations=2))
def dice(a, b): return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
def tf(xy, th, s, c): R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return (xy - c) @ (s * R).T + c
rows, T = [], {}
acq_names = None
os.makedirs(f"{OUT}/figures")
with MCDFile(MCD) as mcd:
    acqs = {re.sub(r"\s+", "", str(a.description).strip().replace("–", "-")).replace("-", "_"): a for s in mcd.slides for a in s.acquisitions}
    for spot in CORES:
        z = np.load(f"{IN}/{spot}.npz"); mxy = z["xy_local"].astype(float)
        c0 = SC.loc[spot, ["x_center", "y_center"]].values.astype(float)
        cx = o[o.roi == spot]; xxy = np.column_stack((cx.x_centroid - c0[0], cx.y_centroid - c0[1]))
        X = tissue(raster(xxy)); M0 = tissue(raster(mxy)); d0 = dice(X, M0)
        cm = mxy.mean(0); best = (d0, 0.0, 1.0, np.zeros(2)); best0 = (d0, 0.0, 1.0, np.zeros(2))
        for th in (0.0,):
            for s in (0.85, 0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06):
                Mr = tissue(raster(tf(mxy, th, s, cm))).astype(float)
                cc = signal.fftconvolve(X.astype(float), Mr[::-1, ::-1], mode="same")
                iy, ix = np.unravel_index(np.argmax(cc), cc.shape); sh = np.array([ix - N // 2, iy - N // 2]) * RES
                if np.hypot(*sh) > 300: continue
                dd = dice(X, tissue(raster(tf(mxy, th, s, cm) + sh)))
                if dd > best[0]: best = (dd, th, s, sh)
                if th == 0 and dd > best0[0]: best0 = (dd, th, s, sh)
        rot_gain = best[0] - best0[0]
        d1, th, s, sh = best if rot_gain >= 0.02 else best0; reg = tf(mxy, th, s, cm) + sh
        T[spot] = {"rotation_deg": float(np.rad2deg(th)), "scale": s, "shift_um": sh.tolist(), "centre_um": cm.tolist(), "dice_gain_from_rotation": float(rot_gain)}
        # IMC DNA tissue in the Xenium-local frame (inside the IMC field)
        img = mcd.read_acquisition(acqs[spot]); dna = ndimage.gaussian_filter(np.arcsinh(np.maximum(img[IR[0]] + img[IR[1]], 0) / 10.0), 10)
        t = json.load(open(f"{TRF}/{spot}_transforms.json")); m_ = t["imc_methods"][t["imc_best_method"]]
        L, Tr = np.asarray(m_["linear"], float), np.asarray(m_["translation"], float)
        yy, xx = np.indices((N, N)); pts = np.column_stack(((xx.ravel() + 0.5) * RES - HALF, (yy.ravel() + 0.5) * RES - HALF))
        srcp = (pts - Tr) @ np.linalg.inv(L).T; dv = ndimage.map_coordinates(dna, (srcp[:, 1], srcp[:, 0]), order=1, cval=np.nan).reshape(N, N)
        fov = np.isfinite(dv); I = fov & (np.nan_to_num(dv) > 0.1 * np.nanpercentile(dv, 99))   # IMC tissue: DNA (10 um smoothing) > 0.1 x P99
        Mreg = tissue(raster(reg))
        r = {"roi": spot, "dice_xenium_global": d0, "dice_xenium_registered": d1, "dice_imc_in_fov_global": dice(I, M0 & fov),
             "dice_imc_in_fov_registered": dice(I, Mreg & fov), "dice_imc_vs_xenium_in_fov": dice(I, X & fov), **T[spot]}
        rows.append(r); print(spot, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "roi"}, flush=True)
        fig, ax = plt.subplots(1, 2, figsize=(16, 8))
        for a, mm, ttl in ((ax[0], M0, f"global fit (Dice {d0:.2f})"), (ax[1], Mreg, f"registered (Dice {d1:.2f})")):
            a.imshow(X, cmap="Greys", alpha=0.5, extent=(-HALF, HALF, HALF, -HALF)); a.contour(mm.astype(float), levels=[0.5], colors="magenta", linewidths=2, extent=(-HALF, HALF, HALF, -HALF), origin="upper")
            a.contour(I.astype(float), levels=[0.5], colors="cyan", linewidths=1.2, extent=(-HALF, HALF, HALF, -HALF), origin="upper")
            q = X | mm; ys, xs = np.nonzero(q); a.set_xlim(xs.min() * RES - HALF - 60, xs.max() * RES - HALF + 60); a.set_ylim(ys.max() * RES - HALF + 60, ys.min() * RES - HALF - 60)
            a.set_title(ttl, fontsize=16); a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{spot}: grey = Xenium tissue, magenta = MSI tissue, cyan = IMC DNA tissue", fontsize=16)
        fig.savefig(f"{OUT}/figures/{spot}.png", dpi=70, bbox_inches="tight"); plt.close(fig)
Q = pd.DataFrame(rows); Q.to_csv(f"{OUT}/qc.tsv", sep="\t", index=False)
json.dump({"step": "MSI per-core registration", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "transforms": T, "raster_um": RES}, open(f"{OUT}/transforms.json", "w"), indent=1)
print(Q.round(3).to_string(index=False))
