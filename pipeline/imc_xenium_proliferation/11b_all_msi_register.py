"""Register MSI to Xenium per ROI for every analysed ROI with MSI, Xenium and IMC data (Figure 1), extending the GBM registration of 11.

11_gbm_msi_register.py itself is not modified.
Inputs
  MSI blocks: multimodal_integration/00_prepare/output/msi/metabolite/<roi>.npz (block_yx_px = block centres in JPG px, all 40 positions);
    placed in the Xenium-local frame by the same global 40-core similarity as 10_gbm_msi_prep.py (output/msi_v1_prep/manifest.json:
    global_linear, global_translation): xy_local = block_yx_px[:, ::-1] @ L.T + t - spot centre.  Checked: identical to msi_v1_prep for GBM.
  Xenium tissue: all cells of the frozen annotation (gbm / aa / oligo annotate/output/v1; includes Low-RNA cells; GBM = the 84,467 cells used in 11).
  IMC tissue: as 11 (Ir191 + Ir193, asinh(/10), 10-px smoothing, > 0.1 x P99, mapped with the per-ROI best IMC affine), inside the IMC field.
Search and metrics exactly as 11: 20-um raster, closed + hole-filled masks; scale 0.85..1.06 about the MSI centroid, FFT shift <= 300 um,
rotation fixed (global orientation); Dice MSI-Xenium (fit objective), Dice MSI-IMC inside the IMC field (IMC not used in the MSI fit; both
transforms share the Xenium reference), Dice IMC-Xenium inside the IMC field.  Also the IMC-Xenium multiscale density NCC of the selected IMC
method (alignment_method_metrics.tsv).
ROIs: the 35 analysed ROIs minus Oligo2_Edge = 34 (Oligo2_Edge: its MSI position is unconfirmed - component 10 is 'UNCERTAIN' in
  multimodal_integration/00_prepare/output/msi_mapping.tsv and saved as uncertain_10; excluded by the pre-specified mapping rule).  GBM2_Edge is
  not among the 35 analysed ROIs.
Reproduction check: the 17 GBM ROIs must give the transforms and Dice of output/msi_v2_register (asserted).
Output: output/msi_v3_register_all/ (qc.tsv, transforms.json, figures/<roi>.png).  Descriptive."""
import os, re, json, hashlib, datetime
import numpy as np, pandas as pd, anndata as ad
from scipy import ndimage, signal
from readimc import MCDFile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = os.environ["GBM_ROOT"]; P = f"{ROOT}/imc_xenium_proliferation/output"; OUT = f"{P}/msi_v3_register_all"
assert not os.path.exists(OUT)
MSD = f"{ROOT}/multimodal_integration/00_prepare/output/msi/metabolite"
MCD = f"{ROOT}/Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd"; TRF = f"{ROOT}/IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms"
TB = f"{ROOT}/IMC_HE_Alignment/outputs/full_reproduction_tight_he/tables"
IR = (30, 31); RES = 20.0; HALF = 1600.0; N = int(2 * HALF / RES)
man = json.load(open(f"{P}/msi_v1_prep/manifest.json")); LG, TG = np.asarray(man["global_linear"]), np.asarray(man["global_translation"])
SC = pd.read_csv(f"{ROOT}/HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
H5 = {"Glioblastoma": f"{ROOT}/gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", "Astrocytoma": f"{ROOT}/aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
      "Oligodendroglioma": f"{ROOT}/oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
obs = []
for coh, f in H5.items():
    o = ad.read_h5ad(f, backed="r").obs[["sample", "x_centroid", "y_centroid"]].copy(); o["sample"] = o["sample"].astype(str); o["cohort"] = coh; obs.append(o)
obs = pd.concat(obs)
ROIS = sorted(set(obs["sample"]) & {f[:-4] for f in os.listdir(MSD)} & {f.split("_transforms")[0] for f in os.listdir(TRF)})
assert len(ROIS) == 34 and "Oligo2_Edge" not in ROIS and "GBM2_Edge" not in ROIS, ROIS
mm = pd.read_csv(f"{TB}/alignment_method_metrics.tsv", sep="\t"); mm = mm[mm.modality_pair == "IMC_Xenium"]
best_m = pd.read_csv(f"{TB}/core_alignment_qc.tsv", sep="\t").set_index("spot_id").imc_best_method
V2 = pd.read_csv(f"{P}/msi_v2_register/qc.tsv", sep="\t").set_index("roi"); V2T = json.load(open(f"{P}/msi_v2_register/transforms.json"))["transforms"]
def raster(xy):
    m = np.zeros((N, N), bool); ij = np.floor((xy + HALF) / RES).astype(int); ok = (ij >= 0).all(1) & (ij < N).all(1); m[ij[ok, 1], ij[ok, 0]] = True; return m
def tissue(m): return ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.binary_dilation(m, iterations=1), iterations=2))
def dice(a, b): return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
def tf(xy, s, c): return (xy - c) * s + c
rows, T = [], {}
os.makedirs(f"{OUT}/figures")
with MCDFile(MCD) as mcd:
    acqs = {re.sub(r"\s+", "", str(a.description).strip().replace("–", "-")).replace("-", "_"): a for s in mcd.slides for a in s.acquisitions}
    for spot in ROIS:
        c0 = SC.loc[spot, ["x_center", "y_center"]].values.astype(float)
        z = np.load(f"{MSD}/{spot}.npz"); mxy = z["block_yx_px"][:, ::-1].astype(float) @ LG.T + TG - c0
        if spot in V2.index:                                                        # same blocks / positions as msi_v1_prep
            v1 = np.load(f"{P}/msi_v1_prep/{spot}.npz")["xy_local"].astype(float); assert v1.shape == mxy.shape and np.abs(v1 - mxy).max() < 0.01, spot
        cx = obs[obs["sample"] == spot]; xxy = np.column_stack((cx.x_centroid - c0[0], cx.y_centroid - c0[1]))
        X = tissue(raster(xxy)); M0 = tissue(raster(mxy)); d0 = dice(X, M0)
        cm = mxy.mean(0); best = (d0, 1.0, np.zeros(2))
        for s in (0.85, 0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06):
            Mr = tissue(raster(tf(mxy, s, cm))).astype(float)
            cc = signal.fftconvolve(X.astype(float), Mr[::-1, ::-1], mode="same")
            iy, ix = np.unravel_index(np.argmax(cc), cc.shape); sh = np.array([ix - N // 2, iy - N // 2]) * RES
            if np.hypot(*sh) > 300: continue
            dd = dice(X, tissue(raster(tf(mxy, s, cm) + sh)))
            if dd > best[0]: best = (dd, s, sh)
        d1, s, sh = best; reg = tf(mxy, s, cm) + sh
        T[spot] = {"rotation_deg": 0.0, "scale": s, "shift_um": sh.tolist(), "centre_um": cm.tolist()}
        img = mcd.read_acquisition(acqs[spot]); dna = ndimage.gaussian_filter(np.arcsinh(np.maximum(img[IR[0]] + img[IR[1]], 0) / 10.0), 10)
        t = json.load(open(f"{TRF}/{spot}_transforms.json")); m_ = t["imc_methods"][t["imc_best_method"]]
        L, Tr = np.asarray(m_["linear"], float), np.asarray(m_["translation"], float)
        yy, xx = np.indices((N, N)); pts = np.column_stack(((xx.ravel() + 0.5) * RES - HALF, (yy.ravel() + 0.5) * RES - HALF))
        srcp = (pts - Tr) @ np.linalg.inv(L).T; dv = ndimage.map_coordinates(dna, (srcp[:, 1], srcp[:, 0]), order=1, cval=np.nan).reshape(N, N)
        fov = np.isfinite(dv); I = fov & (np.nan_to_num(dv) > 0.1 * np.nanpercentile(dv, 99))
        Mreg = tissue(raster(reg))
        r = {"roi": spot, "cohort": cx.cohort.iloc[0], "n_xenium_cells": len(cx), "n_msi_blocks": len(mxy), "imc_method": best_m[spot],
             "imc_density_r": float(mm[(mm.spot_id == spot) & (mm.method == best_m[spot])].density_multiscale_ncc.iloc[0]),
             "dice_msi_xenium_global": d0, "dice_msi_xenium": d1, "dice_msi_imc_in_fov": dice(I, Mreg & fov), "dice_imc_xenium_in_fov": dice(I, X & fov),
             "scale": s, "shift_um": float(np.hypot(*sh))}
        if spot in V2.index:                                                        # reproduction of 11 for GBM
            assert abs(d1 - V2.loc[spot, "dice_xenium_registered"]) < 1e-6 and abs(r["dice_msi_imc_in_fov"] - float(V2.loc[spot, "dice_imc_in_fov_registered"])) < 1e-6, spot
            assert abs(s - V2T[spot]["scale"]) < 1e-9 and np.allclose(sh, V2T[spot]["shift_um"]), spot
        rows.append(r); print(spot, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "roi"}, flush=True)
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        for a, mm_, ttl in ((ax[0], M0, f"global placement (Dice {d0:.2f})"), (ax[1], Mreg, f"registered (Dice {d1:.2f})")):
            a.imshow(X, cmap="Greys", alpha=0.5, extent=(-HALF, HALF, HALF, -HALF)); a.contour(mm_.astype(float), levels=[0.5], colors="magenta", linewidths=2, extent=(-HALF, HALF, HALF, -HALF), origin="upper")
            a.contour(I.astype(float), levels=[0.5], colors="cyan", linewidths=1.2, extent=(-HALF, HALF, HALF, -HALF), origin="upper")
            q = X | mm_; ys, xs = np.nonzero(q); a.set_xlim(xs.min() * RES - HALF - 60, xs.max() * RES - HALF + 60); a.set_ylim(ys.max() * RES - HALF + 60, ys.min() * RES - HALF - 60)
            a.set_title(ttl, fontsize=12); a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{spot}: grey = Xenium, magenta = MSI, cyan = IMC DNA tissue", fontsize=12); fig.savefig(f"{OUT}/figures/{spot}.png", dpi=60, bbox_inches="tight"); plt.close(fig)
Q = pd.DataFrame(rows); Q.to_csv(f"{OUT}/qc.tsv", sep="\t", index=False, float_format="%.4f")
json.dump({"step": "MSI per-ROI registration, all cohorts", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "transforms": T, "raster_um": RES}, open(f"{OUT}/transforms.json", "w"), indent=1)
cols = ["imc_density_r", "dice_msi_xenium", "dice_msi_imc_in_fov", "dice_imc_xenium_in_fov", "dice_msi_xenium_global"]
print("\nmedian (IQR) by cohort"); print(Q.groupby("cohort")[cols].median().round(3).to_string())
print(Q.groupby("cohort")[cols].quantile(0.25).round(3).to_string()); print(Q.groupby("cohort")[cols].min().round(3).to_string())
print("all:", Q[cols].median().round(3).to_dict(), "n =", len(Q))
