#!/usr/bin/env python3
"""Step 0e: per-ROI IMC readouts for all 40 acquisitions (incl. GBM8 and the two SPLEEN controls), with fixed processing.

The processing was fixed before the run and reuses that of imc_xenium_proliferation/04 and 14 (readimc; DNA = asinh((Ir191 + Ir193) / 10);
tissue = DNA smoothed 10 px > 0.1 x the ROI's P99; nuclei = local maxima of DNA smoothed 1 px, min distance 4 px, above the DNA median
WITHIN TISSUE, inside tissue (the median of the whole canvas would make the threshold depend on the blank area around the core);
marker = asinh(max(raw, 0) / 5) smoothed 1 px; IMC pixel = 1 um).
Channels by label, names stripped (one label has a trailing space); GFAP is not used (saturated in brain IMC).
Fixed thresholds: per marker, the 95th percentile of tissue pixels pooled over the 38 brain ROIs (spleen excluded), 20,000 random tissue
  pixels per ROI (seed 20261006), so every ROI uses the same threshold (no adaptive thresholds).
Ki67 (168Er) spill-over into CD34 (167Er) and CD3 (170Er): Ki67+ nuclei (nuclear Ki67 >= 0.5, as 04) get a disc of radius 3 px; the CD34
  vessel MASK and the CD34 / CD3 area readouts exclude these discs (primary), so spill-over cannot create vessel pixels; raw versions given.
  Sensitivity ('empirical subtraction', NOT a calibrated spill-over compensation): raw CD34 - b * raw Ki67, b = median over brain ROIs of the
  within-ROI Theil-Sen slope of raw CD34 on raw Ki67 at Ki67+ nuclei whose 4-8 px annulus CD34 is below the ROI's tissue median (away from
  vessels); ROIs with >= 30 such nuclei (at most 3,000 sampled per ROI, seed 20261006); per-ROI slopes saved.  The subtraction is done only
  if the median slope is > 0 (a negative slope would ADD CD34 signal); otherwise this sensitivity is reported as unavailable.  Slopes are
  estimated within ROIs because pooling ROIs lets baseline differences between ROIs flip the slope (a two-ROI example gave -0.859 when
  pooled, from within-ROI slopes of 0.05).  The median marker / Ki67 ratios of imc_xenium_proliferation/21, 0.050 and 0.033, are NOT used
  as coefficients: far channels show similar ratios, CD45 0.048, Iba1 0.068, CD68 0.100, so they cannot serve as spill-over coefficients;
  this does not mean there is no spill-over - imc_xenium_proliferation/21 showed CD34 scaling with Ki67 at Ki67+ nuclei, rho 0.39 vs ~0.07
  for far channels.
Per ROI: tissue area (mm2), nuclei and nuclei / mm2; for every marker the positive-area fraction of tissue and the mean signal in tissue;
  myeloid area ratios CD163 / Iba1, CD68 / Iba1, P2Y12 / Iba1, CX3CR1 / Iba1 (NA if Iba1 area < 0.5 % of tissue) - IMC area ratios, not MSI;
  vessels from CD34 (discs excluded, opening 1 px, components >= 20 um2): count / mm2, area fraction, mean component area;
  vascular nuclei: ONE criterion for every nucleus, separate from the mask cleaning - the cleaned vessel mask (discs excluded, opened,
  components >= 20 um2) covers >= 3 pixels of the 4-5 px annulus around the nucleus centre (in a synthetic test, a nucleus qualifies up to
  ~3 px from the vessel edge, identically for Ki67+ and Ki67- nuclei).  The annulus lies outside a nucleus's own 3-px disc, so Ki67+ nuclei
  can qualify (a distance criterion of <= 2 px from the cleaned mask could never be met by a Ki67+ nucleus centre once its own 3-px disc is
  removed); 'vascular' = vessel-associated, not proven endothelial identity;
  sensitivities: Ki67+ nuclei excluded; raw mask without disc exclusion; empirical subtraction;
  crowding = mean number of other vascular nuclei within 15 um (interpretation: crowding of nuclei adjacent to CD34 structures);
  homotypic share = vascular nuclei among all nuclei within 15 um;
  nucleus shape (descriptive, coarse at 1 um / px): watershed of DNA from the nuclei peaks inside (DNA > tissue median) & tissue, regions of
  10-150 px; median area, eccentricity, solidity.  Contour sheets for 8 ROIs (output/imc/qc_contours.png) must be inspected before any use
  as morphology evidence; until then descriptive only, not a validation of 'Oligo nuclei are rounder'.
Saved per ROI for later spatial analyses (float16): tissue, DNA and the marker images; nuclei positions with nuclear Ki67.
Output: output/imc/readouts.tsv, output/imc/thresholds.tsv, output/imc/spillover_slopes_per_roi.tsv, output/imc/roi/<spot>.npz,
  output/imc/qc_contours.png, output/imc/manifest.json"""
import os
import json, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops
from readimc import MCDFile
HERE = Path(__file__).resolve().parent; OUT = HERE / "output/imc"; ROOT = Path(os.environ["GBM_ROOT"]); assert not OUT.exists()
MCD = ROOT / "Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd"; SEED = 20261006
MARKERS = ["Vimentin", "EGFR", "NeuN", "CD163", "MAP2", "O4", "CD45", "CD4", "E-Cad", "CD68", "CD8a", "CX3CR1", "CCK", "Arginase-1", "CD34", "Ki67", "lba1", "CD3", "B7-H3", "P2Y12"]
RENAME = {"lba1": "Iba1"}
def spot_name(desc):
    s = str(desc).strip().replace("–", "-"); s = re.sub(r"\s+", "", s); s = s.replace("Control", "Control_") if s.startswith("Control") and "_" not in s else s
    return s.replace("-", "_")
with MCDFile(MCD) as mcd:
    acqs = [a for s in mcd.slides for a in s.acquisitions]
    lab = [str(l).strip() for l in acqs[0].channel_labels]; idx = {}
    for m in MARKERS + ["191Ir", "193Ir"]:
        hit = [i for i, l in enumerate(lab) if l == m or l.endswith("_" + m)]; assert len(hit) == 1, (m, hit); idx[RENAME.get(m, m)] = hit[0]
    for a in acqs: assert [str(l).strip() for l in a.channel_labels] == lab, "channel order differs between acquisitions"
    names = {spot_name(a.description): a for a in acqs}; assert len(names) == 40, sorted(names)
    def process(a, keep_raw=False):
        img = mcd.read_acquisition(a).astype(np.float32); raw = np.arcsinh(np.maximum(img[idx["191Ir"]] + img[idx["193Ir"]], 0) / 10.0)
        tis = ndimage.gaussian_filter(raw, 10); tis = tis > 0.1 * np.percentile(tis, 99); dna = ndimage.gaussian_filter(raw, 1)
        ch = {m: ndimage.gaussian_filter(np.arcsinh(np.maximum(img[i], 0) / 5.0), 1).astype(np.float32) for m, i in idx.items() if m not in ("191Ir", "193Ir")}
        return (tis, dna, ch, img) if keep_raw else (tis, dna, ch)
    rng = np.random.default_rng(SEED); pooled = {m: [] for m in idx if m not in ("191Ir", "193Ir")}; spill = []
    ann = (np.hypot(*np.mgrid[-8:9, -8:9]) <= 8) & (np.hypot(*np.mgrid[-8:9, -8:9]) >= 4)
    for sp, a in sorted(names.items()):                                     # pass 1: pooled thresholds and spill-over slope (brain ROIs only)
        if sp.startswith("Control"): continue
        tis, dna, ch, img = process(a, keep_raw=True); ty, tx = np.nonzero(tis); k = rng.choice(len(ty), min(20000, len(ty)), replace=False)
        for m in pooled: pooled[m].append(ch[m][ty[k], tx[k]])
        pk = peak_local_max(dna, min_distance=4, threshold_abs=float(np.median(dna[tis]))); pk = pk[tis[pk[:, 0], pk[:, 1]]]
        kp = pk[ch["Ki67"][pk[:, 0], pk[:, 1]] >= 0.5]
        if len(kp):
            sm = {m: ndimage.gaussian_filter(np.maximum(img[idx[m]], 0), 1) for m in ("Ki67", "CD34", "CD3")}
            ring = ndimage.convolve(sm["CD34"], ann.astype(np.float32) / ann.sum(), mode="constant")[kp[:, 0], kp[:, 1]]; away = ring < np.median(sm["CD34"][tis])
            spill.append(pd.DataFrame({"roi": sp, "ki67": sm["Ki67"][kp[away, 0], kp[away, 1]], "CD34": sm["CD34"][kp[away, 0], kp[away, 1]], "CD3": sm["CD3"][kp[away, 0], kp[away, 1]]}))
        print("pass 1", sp, flush=True)
    THR = {m: float(np.percentile(np.concatenate(v), 95)) for m, v in pooled.items()}
    from scipy.stats import theilslopes
    SP = pd.concat(spill, ignore_index=True); per_roi = []
    for roi, d in SP.groupby("roi"):
        if len(d) < 30: continue
        d = d.sample(min(3000, len(d)), random_state=SEED); per_roi.append({"roi": roi, "n": len(d), **{m: float(theilslopes(d[m].values, d.ki67.values)[0]) for m in ("CD34", "CD3")}})
    PR = pd.DataFrame(per_roi); SLOPE = {m: float(PR[m].median()) for m in ("CD34", "CD3")}
    print("within-ROI slopes: median", SLOPE, "over", len(PR), "ROIs", flush=True)
    OUT.mkdir(parents=True); (OUT / "roi").mkdir(); pd.Series(THR, name="p95_pooled_brain").to_csv(OUT / "thresholds.tsv", sep="\t")
    RING = ((np.hypot(*np.mgrid[-5:6, -5:6]) >= 4) & (np.hypot(*np.mgrid[-5:6, -5:6]) <= 5)).astype(np.float32)
    PR.to_csv(OUT / "spillover_slopes_per_roi.tsv", sep="\t", index=False, float_format="%.5g")
    rows = []; QC_ROIS = ["GBM10_Core", "GBM7_Edge", "AA1_Core", "AA3_Edge", "Oligo1_Core", "Oligo4_Edge", "GBM8_Core", "Control_1"]; qc_imgs = {}
    for sp, a in sorted(names.items()):                                      # pass 2: readouts
        tis, dna, ch, img = process(a, keep_raw=True); dmed = float(np.median(dna[tis]))
        pk = peak_local_max(dna, min_distance=4, threshold_abs=dmed); pk = pk[tis[pk[:, 0], pk[:, 1]]]
        ki = ch["Ki67"][pk[:, 0], pk[:, 1]]; kpos = ki >= 0.5; area_mm2 = tis.sum() / 1e6
        disc = np.zeros_like(tis); disc[pk[kpos, 0], pk[kpos, 1]] = True; disc = ndimage.binary_dilation(disc, structure=np.hypot(*np.mgrid[-3:4, -3:4]) <= 3)
        r = {"spot_id": sp, "tissue_mm2": area_mm2, "nuclei": len(pk), "nuclei_per_mm2": len(pk) / max(area_mm2, 1e-9), "ki67_pos_nuclei_frac": float(kpos.mean()) if len(pk) else np.nan}
        pos = {}
        for m, im in ch.items():
            p = (im >= THR[m]) & tis; pos[m] = p; r[f"{m}_area"] = p.sum() / max(tis.sum(), 1); r[f"{m}_mean"] = float(im[tis].mean())
        for m in ("CD34", "CD3"):
            p = pos[m] & ~disc; r[f"{m}_area_excl_ki67"] = p.sum() / max((tis & ~disc).sum(), 1); pos[m + "_excl"] = p
        for m in ("CD163", "CD68", "P2Y12", "CX3CR1"):
            r[f"{m}_over_Iba1_area"] = r[f"{m}_area"] / r["Iba1_area"] if r["Iba1_area"] >= 0.005 else np.nan
        if SLOPE["CD34"] > 0:                                                                   # only a positive slope is subtracted
            comp = ndimage.gaussian_filter(np.arcsinh(np.maximum(img[idx["CD34"]] - SLOPE["CD34"] * img[idx["Ki67"]], 0) / 5.0), 1)
            r["CD34_area_compensated"] = float(((comp >= THR["CD34"]) & tis).sum() / max(tis.sum(), 1))
        else: comp = None; r["CD34_area_compensated"] = np.nan
        def vessels(maskv, drop_k67, tag):
            v = ndimage.binary_opening(maskv); vl, nv = ndimage.label(v); sz = ndimage.sum(v, vl, range(1, nv + 1)); keepv = np.isin(vl, [i + 1 for i in range(nv) if sz[i] >= 20])
            nvk = int((sz >= 20).sum()); out = {f"vessels_per_mm2{tag}": nvk / max(area_mm2, 1e-9), f"vessel_area_frac{tag}": keepv.sum() / max(tis.sum(), 1),
                                              f"vessel_mean_area_um2{tag}": float(sz[sz >= 20].mean()) if nvk else np.nan}
            cover = ndimage.convolve(keepv.astype(np.float32), RING, mode="constant")[pk[:, 0], pk[:, 1]]
            near = (cover >= 3) & (~kpos if drop_k67 else True); P = pk.astype(float)
            out[f"vascular_nuclei{tag}"] = int(near.sum()); out[f"vascular_ki67pos{tag}"] = int((near & kpos).sum())
            if near.sum() >= 2:
                tv, ta = cKDTree(P[near]), cKDTree(P); q = P[near]
                nvv = np.array([len(x) - 1 for x in tv.query_ball_point(q, 15.0)]); nall = np.array([len(x) - 1 for x in ta.query_ball_point(q, 15.0)])
                out.update({f"vascular_crowding15{tag}": float(nvv.mean()), f"vascular_homotypic_share15{tag}": float(np.mean(nvv / np.maximum(nall, 1)))})
            else: out.update({f"vascular_crowding15{tag}": np.nan, f"vascular_homotypic_share15{tag}": np.nan})
            return out
        r.update(vessels(pos["CD34_excl"], False, ""))                                       # primary: disc-free mask, Ki67+ nuclei included
        r.update(vessels(pos["CD34_excl"], True, "_sens_no_ki67_nuclei"))
        r.update(vessels(pos["CD34"], False, "_sens_raw_mask"))
        if comp is not None: r.update(vessels((comp >= THR["CD34"]) & tis, False, "_sens_compensated"))
        else: r.update({k: np.nan for k in ("vessels_per_mm2_sens_compensated", "vessel_area_frac_sens_compensated", "vascular_crowding15_sens_compensated")})
        fg = (dna > dmed) & tis; markers = np.zeros(dna.shape, np.int32); markers[pk[:, 0], pk[:, 1]] = np.arange(1, len(pk) + 1)
        seg = watershed(-dna, markers, mask=fg); props = [p for p in regionprops(seg) if 10 <= p.area <= 150]
        r.update({"nuc_area_med_um2": float(np.median([p.area for p in props])) if props else np.nan, "nuc_ecc_med": float(np.median([p.eccentricity for p in props])) if props else np.nan,
                  "nuc_solidity_med": float(np.median([p.solidity for p in props])) if props else np.nan, "nuc_segmented": len(props)})
        rows.append(r)
        if sp in QC_ROIS: qc_imgs[sp] = (dna, seg, tis)
        np.savez_compressed(OUT / "roi" / f"{sp}.npz", tissue=tis, dna=dna.astype(np.float16), nuclei_rc=pk.astype(np.int32), nuclei_ki67=ki.astype(np.float16),
                            **{m: im.astype(np.float16) for m, im in ch.items()})
        print("readouts", sp, flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "readouts.tsv", sep="\t", index=False, float_format="%.5g")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, (sp, (dna, seg, tis)) in zip(axes.ravel(), qc_imgs.items()):
    ys, xs = np.nonzero(tis); cy, cx = int(np.median(ys)), int(np.median(xs)); sl = (slice(max(cy - 75, 0), cy + 75), slice(max(cx - 75, 0), cx + 75))
    ax.imshow(dna[sl], cmap="gray"); b = find_boundaries(seg[sl]); ax.imshow(np.ma.masked_where(~b, b), cmap="autumn", alpha=0.9); ax.set_title(sp, fontsize=13); ax.axis("off")
fig.suptitle("IMC DNA nucleus contours, central 150 x 150 um (check before using nucleus shape)", fontsize=14); fig.tight_layout(); fig.savefig(OUT / "qc_contours.png", dpi=100)
json.dump({"step": "0e IMC readouts", "mcd_sha256_skipped": "7 GB; path and size recorded", "mcd": str(MCD), "mcd_bytes": MCD.stat().st_size, "channels": idx, "thresholds": THR, "spillover_slopes": SLOPE,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, open(OUT / "manifest.json", "w"), indent=1)
pd.set_option("display.width", 250); print(R[["spot_id", "tissue_mm2", "nuclei_per_mm2", "Iba1_area", "CD163_over_Iba1_area", "CD34_area_excl_ki67", "vascular_crowding15", "nuc_ecc_med"]].round(3).to_string(index=False))
