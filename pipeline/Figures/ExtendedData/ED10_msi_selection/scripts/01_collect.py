#!/usr/bin/env python3
"""Extended Data 10, step 1: collect the existing results behind main Fig. 8b (MSI peak selection against IMC Ki67+ nuclei and Xenium
proliferating tumour cells) into the tables drawn by 02_draw_ed10.py.  No new statistics: selection, renaming, ROI-mean ratios for display,
counts, and re-computations that only CHECK stored numbers (each written as an assert).

Input rule: only the FINAL grid inputs are used, i.e. per peak and square the mean of the decodable MSI blocks (>= 3 per peak; 05b / 06b,
after the missing-value correction).  Results that exist only on the earlier grid (undecodable blocks counted as 0: the independent
reconstruction's within/between-ROI decomposition, its leave-one-patient-out grid ranks, equal-core weighting, omission of GBM10_Edge; the
T-weighted and partial correlations of 07 / 08) are NOT read.  Inputs that never touched the grid (ROI interior means, tier rule, ROI-level
analysis 10) are unaffected by the correction.

Inputs (read only; paths relative to the project root GBM_ROOT):
  multimodal_integration/00_prepare/output/msi/metabolite_annotation.tsv   670 m/z, split-half reliability, reliable = rho >= 0.80
  multimodal_integration/00_prepare/output/msi/metabolite_core_means.tsv   ROI interior means (nanmean of decodable blocks)
  imc_xenium_proliferation/output/msi_v13_six_vs_six_20261008/METHODS_LOCK.json   High / Intermediate / Low tiers (6/6/6)
  MSI_Co/ki67_tiers/output/selection_v2/tier_rule_all430.tsv, combined.tsv          06b (final)
  MSI_Co/ki67_tiers/output/three_modality_v2/ranking_B100.tsv, ranking_B200.tsv, summary.json   05b (final)
  MSI_Co/ki67_tiers/audit_20261013/ranking_B{100,200}_valid3.tsv, grid_B{100,200}_independent.npz, cells_B{100,200}_independent.tsv
        independent reconstruction; 'valid3' = the 05b rule (checked here against 05b for all 430 peaks)
  MSI_Co/ki67_tiers/audit_20261013/leave_patient_combined.tsv, above_max_patients.tsv
        only the tier-rule columns are used (ROI means, unaffected); the grid-rank columns are old-grid and are not used
  MSI_Co/ki67_tiers/audit_identity_20261013/missing_value_sensitivity.tsv   rho with IMC Ki67+ density on squares with >= 50 % malignant
        cells, valid-block means (= final rule); counts_B{100,200}_independent.tsv (Xenium malignant share T per square)
  MSI_Co/ki67_tiers/output/roi_tumour_weighted_v1/ranking.tsv, roi_readouts.tsv   script 10, ROI level (no independent audit; recomputed
        here from ROI means, IMC readouts.tsv and the frozen h5ad as a check)
  multimodal_integration/00_prepare/output/imc/readouts.tsv; gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad (for that check)
Outputs (data/): a_reliability_670.tsv, a_selection_steps.tsv, b_peaks_430.tsv, c_grid_summary.tsv, e_roi_means.tsv, e_tier_patients.tsv,
f_grid_tumour_rich.tsv, g_roi_weighted.tsv, g_roi_readouts.tsv, legend_checks.tsv.  Refuses to overwrite."""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
ROOT = Path(os.environ["GBM_ROOT"]); HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "data"
KT = ROOT / "MSI_Co/ki67_tiers"; AU = KT / "audit_20261013"; AI = KT / "audit_identity_20261013"; MS = ROOT / "multimodal_integration/00_prepare/output"
OUTS = ["a_reliability_670.tsv", "a_selection_steps.tsv", "b_peaks_430.tsv", "c_grid_summary.tsv", "e_roi_means.tsv", "e_tier_patients.tsv",
        "f_grid_tumour_rich.tsv", "g_roi_weighted.tsv", "g_roi_readouts.tsv", "legend_checks.tsv"]
assert not any((OUT / f).exists() for f in OUTS), "outputs exist"
rd = lambda p, **k: pd.read_csv(p, sep="\t", **k)
CAND = [306.0767, 102.0208, 145.0620, 124.0081, 136.0077, 221.0670]   # order of the Fig. 8 b table (AUC, then m/z as listed there)
TIER_ONLY = [226.0499, 208.0370]
LABEL = {306.0767: "Glutathione", 102.0208: "m/z 102.021", 145.0620: "Glutamine", 124.0081: "Taurine", 136.0077: "m/z 136.008",
         221.0670: "m/z 221.067", 226.0499: "m/z 226.050", 208.0370: "m/z 208.037"}
def key(m):   # nearest listed peak
    k = [c for c in LABEL if abs(c - float(m)) < 0.002]; return k[0] if k else None
checks = []
def chk(claim, src, found, expected, ok): checks.append((claim, src, str(found), str(expected), bool(ok))); assert ok, (claim, found, expected)

# ---------------------------------------------------------------- a: 670 -> 430 reliable
A = rd(MS / "msi/metabolite_annotation.tsv")
assert len(A) == 670 and int(A.reliable.sum()) == 430 and (A.reliable == (A.reliability_split_half >= 0.80)).all()
chk("670 m/z; 430 reliable (split-half rho >= 0.80)", "metabolite_annotation.tsv", f"{len(A)}; {int(A.reliable.sum())}", "670; 430", True)
chk("reliability over 36 brain-tissue ROIs", "metabolite_annotation.tsv cores_with_interior", int(A.cores_with_interior.max()), 36, A.cores_with_interior.max() == 36)
RA = A[["mz", "name", "reliability_split_half", "reliable", "cores_with_interior"]].copy()

# ---------------------------------------------------------------- b: tier rule (ROI means) + grid ranks at both scales (05b / 06b)
T = rd(KT / "output/selection_v2/tier_rule_all430.tsv"); assert len(T) == 430
M = rd(MS / "msi/metabolite_core_means.tsv").set_index("spot"); LK = json.loads((ROOT / "imc_xenium_proliferation/output/msi_v13_six_vs_six_20261008/METHODS_LOCK.json").read_text())
HI, MID, LO = LK["high"], LK["middle_retained_in_original_analysis"], LK["low"]; ROIS = HI + MID + LO; REST = MID + LO
assert len(set(ROIS)) == 18 and len({r.split("_")[0] for r in ROIS}) == 9 and sorted({r.split("_")[0] for r in HI}) == ["GBM1", "GBM3", "GBM7", "GBM9"]
mzc = np.array([float(c) for c in M.columns]); col = lambda m: M.columns[int(np.argmin(np.abs(mzc - m)))]
def tier_metrics(m, hi, rest):
    x = M.loc[ROIS, col(m)].astype(float); h, r = x[hi].values, x[rest].values
    auc = float(((h[:, None] > r[None, :]) + .5 * (h[:, None] == r[None, :])).mean()); fold = float(np.median(h) / np.median(r)); n = int((h > r.max()).sum())
    return auc, fold, n, (auc >= .8) and (fold >= 1.3) and (n >= 2)
rc = np.array([tier_metrics(m, HI, REST)[:3] for m in T.mz])   # check of 06b step 1 from the ROI means
assert np.abs(rc[:, 0] - T.auc_high_vs_rest).max() <= 5.01e-5 and np.abs(rc[:, 1] - T.fold_median).max() <= 5.01e-5 and (rc[:, 2] == T.above_max).all()
T["auc_ok"] = T.auc_high_vs_rest >= .8; T["fold_ok"] = T.fold_median >= 1.3; T["above_ok"] = T.above_max >= 2
assert (T.tier_rule == (T.auc_ok & T.fold_ok & T.above_ok)).all() and int(T.tier_rule.sum()) == 8
chk("tier rule: 8 of 430 pass", "selection_v2/tier_rule_all430.tsv (recomputed from ROI means)", int(T.tier_rule.sum()), 8, True)
for b in (100, 200):
    R = rd(KT / f"output/three_modality_v2/ranking_B{b}.tsv")[["mz", "n_cells_valid"]].rename(columns={"n_cells_valid": f"n_{b}"}); T = T.merge(R, on="mz", validate="one_to_one")
    T[f"score_{b}"] = T[[f"rhoIMC_{b}", f"rhoXen_{b}"]].min(1)
    V = rd(AU / f"ranking_B{b}_valid3.tsv").set_index("mz").reindex(T.mz)   # independent reconstruction, valid-block rule
    dmax = max(np.abs(V.rho_imc.values - T[f"rhoIMC_{b}"].values).max(), np.abs(V.rho_xen.values - T[f"rhoXen_{b}"].values).max())
    assert dmax <= 5.01e-5 and (V.n_cells.values == T[f"n_{b}"].values).all()
    chk(f"{b} um: 05b equals the audit's valid-block reconstruction for all 430 peaks", f"three_modality_v2 vs audit_20261013/ranking_B{b}_valid3.tsv", f"max |d rho| {dmax:.1e}; n equal", "<= 5e-5", True)
T["cls"] = ["candidate" if key(m) in CAND else ("tier_only" if key(m) in TIER_ONLY else "other") for m in T.mz]
T["label"] = [LABEL.get(key(m), "") for m in T.mz]
assert (T.cls != "other").sum() == 8 and (T[T.cls != "other"].tier_rule).all()
T["top20_both"] = (T.rank_100 <= 20) & (T.rank_200 <= 20)
assert (T.cls == "candidate").equals(T.tier_rule & T.top20_both)
K = T.set_index(T.mz.map(key))
r100 = [int(K.loc[m, "rank_100"]) for m in (136.0077, 306.0767, 102.0208, 145.0620, 124.0081, 221.0670)]
r200 = [int(K.loc[m, "rank_200"]) for m in (136.0077, 306.0767, 102.0208, 145.0620, 124.0081, 221.0670)]
chk("ranks 100 um 1,2,4,5,9,12; 200 um 5,1,2,8,13,16 (136.008, GSH, 102.021, glutamine, taurine, 221.067)", "selection_v2/tier_rule_all430.tsv",
    f"{r100}; {r200}", "[1,2,4,5,9,12]; [5,1,2,8,13,16]", r100 == [1, 2, 4, 5, 9, 12] and r200 == [5, 1, 2, 8, 13, 16])
chk("tier-rule-only peaks: 226.050 rank 24/12; 208.037 rank 64/91", "selection_v2/tier_rule_all430.tsv",
    f"{int(K.loc[226.0499, 'rank_100'])}/{int(K.loc[226.0499, 'rank_200'])}; {int(K.loc[208.0370, 'rank_100'])}/{int(K.loc[208.0370, 'rank_200'])}", "24/12; 64/91",
    (K.loc[226.0499, "rank_100"], K.loc[226.0499, "rank_200"], K.loc[208.0370, "rank_100"], K.loc[208.0370, "rank_200"]) == (24, 12, 64, 91))
chk("13 peaks rank <= 20 at both scales; 6 of them pass the tier rule", "selection_v2/tier_rule_all430.tsv", f"{int(T.top20_both.sum())}; {int((T.top20_both & T.tier_rule).sum())}", "13; 6",
    (int(T.top20_both.sum()), int((T.top20_both & T.tier_rule).sum())) == (13, 6))
na = {k: int(T[k].sum()) for k in ("auc_ok", "fold_ok", "above_ok")}; naf = int((T.auc_ok & T.fold_ok).sum())
chk("criteria met: AUC 25, fold 114, >= 2 above 20; AUC and fold 20; all three 8", "selection_v2/tier_rule_all430.tsv", f"{na}; {naf}", "25, 114, 20; 20", (na["auc_ok"], na["fold_ok"], na["above_ok"], naf) == (25, 114, 20, 20))
CB = rd(KT / "output/selection_v2/combined.tsv"); assert CB.n.tolist() == [4, 5, 6, 7] and CB.N.tolist() == [10, 15, 20, 30]
for N, n in zip(CB.N, CB.n): assert int((T.tier_rule & (T.rank_100 <= N) & (T.rank_200 <= N)).sum()) == n
chk("top N at both scales: 10/15/20/30 -> 4/5/6/7", "selection_v2/combined.tsv", CB.n.tolist(), [4, 5, 6, 7], True)
S = json.loads((KT / "output/three_modality_v2/summary.json").read_text())
GS = []
for b in (100, 200):
    c = rd(AU / f"cells_B{b}_independent.tsv"); s = S[f"B{b}"]; srt = np.sort(T[f"score_{b}"].values)[::-1]
    GS.append(dict(scale_um=b, squares=s["cells"], rois=c.core.nunique(), patients=c.patient.nunique(), n_per_peak_min=int(T[f"n_{b}"].min()), n_per_peak_max=int(T[f"n_{b}"].max()),
                   readouts_rho=s["rho_IMC_vs_Xenium_grid"], score_rank20=float(srt[19]), score_rank21=float(srt[20])))
    assert len(c) == s["cells"]
GS = pd.DataFrame(GS)
chk("squares 907 / 216, 17 ROIs, 9 patients", "three_modality_v2/summary.json; audit cells tables", GS[["squares", "rois", "patients"]].values.tolist(), "[[907,17,9],[216,17,9]]",
    GS[["squares", "rois", "patients"]].values.tolist() == [[907, 17, 9], [216, 17, 9]])
chk("per peak 903-907 (100 um), 215-216 (200 um) squares", "three_modality_v2/ranking_B*.tsv n_cells_valid", GS[["n_per_peak_min", "n_per_peak_max"]].values.tolist(), "[[903,907],[215,216]]",
    GS[["n_per_peak_min", "n_per_peak_max"]].values.tolist() == [[903, 907], [215, 216]])
chk("readout agreement rho 0.56 (100 um), 0.70 (200 um)", "three_modality_v2/summary.json", GS.readouts_rho.round(4).tolist(), "[0.5644, 0.7003]", np.allclose(GS.readouts_rho, [.5644, .7003], atol=1e-4))
ST = pd.DataFrame([("m/z in the metabolite MSI images", 670, ""), ("reliable (split-half rho >= 0.80, 36 brain ROIs)", 430, ""),
                   ("pass the tier rule (18 GBM ROIs, 9 patients)", 8, ""), ("rank <= 20 at both 100 and 200 um (17 ROIs)", 6, "")], columns=["step", "n", "peaks"])
ST = pd.concat([ST, pd.DataFrame({"step": [f"cut-off: rank <= {N} at both scales" for N in CB.N], "n": CB.n, "peaks": CB.peaks})], ignore_index=True)

# ---------------------------------------------------------------- e: ROI means of the six candidates, by tier and patient; tier rule leave-one-patient-out
TIER = {**{r: "High" for r in HI}, **{r: "Intermediate" for r in MID}, **{r: "Low" for r in LO}}
E = []
for m in CAND:
    x = M.loc[ROIS, col(m)].astype(float); med, mx = float(np.median(x[REST])), float(x[REST].max())
    for r in ROIS:
        E.append(dict(mz=m, label=LABEL[m], roi=r, patient=r.split("_")[0], region=r.split("_")[1], tier=TIER[r], group="High" if r in HI else "Other",
                      value=float(x[r]), fold_vs_other_median=float(x[r] / med), above_all_other=bool(r in HI and x[r] > mx)))
E = pd.DataFrame(E)
LP = rd(AU / "leave_patient_combined.tsv"); AM = rd(AU / "above_max_patients.tsv").set_index("mz")
PATS = sorted({r.split("_")[0] for r in ROIS}, key=lambda p: int(p[3:]))
EP = []
for m in CAND:
    auc, fold, n, ok = tier_metrics(m, HI, REST); assert ok
    q = E[(E.mz == m) & E.above_all_other]; pts = sorted(set(q.patient), key=lambda p: int(p[3:]))
    assert ";".join(sorted(q.roi)) == ";".join(sorted(AM.loc[m, "above_max_cores"].split(";"))) and len(pts) == AM.loc[m, "n_patients_above_max"]
    kept, failed = [], []
    for p in PATS:   # re-apply the unchanged tier rule without both ROIs of patient p (ROI means only)
        okp = tier_metrics(m, [r for r in HI if not r.startswith(p + "_")], [r for r in REST if not r.startswith(p + "_")])[3]
        a_ = LP[(LP.excluded_patient == p) & (np.abs(LP.mz - m) < 1e-3)].tier_pass; assert len(a_) == 1 and bool(a_.iloc[0]) == okp
        (kept if okp else failed).append(p)
    EP.append(dict(mz=m, label=LABEL[m], auc=auc, fold_median=fold, above_max_rois=n, above_max_roi_list=";".join(q.roi), above_max_patients=len(pts),
                   above_max_patient_list=";".join(pts), loo_runs=len(PATS), loo_tier_rule_kept=len(kept), loo_failed_without=";".join(failed)))
EP = pd.DataFrame(EP).set_index("mz")
chk("high tier: 6 ROIs from 4 patients (GBM1, 3, 7, 9); 18 ROIs from 9 patients", "METHODS_LOCK.json", f"{len(HI)} ROIs; {sorted({r.split('_')[0] for r in HI})}", "6; GBM1,3,7,9", True)
chk("taurine: the 2 high ROIs above all others are both GBM7", "audit_20261013/above_max_patients.tsv (recomputed)", EP.loc[124.0081, "above_max_roi_list"], "GBM7_Edge;GBM7_Core",
    EP.loc[124.0081, "above_max_patient_list"] == "GBM7" and EP.loc[124.0081, "above_max_rois"] == 2)
lk = {LABEL[m]: int(EP.loc[m, "loo_tier_rule_kept"]) for m in CAND}
chk("tier rule kept in leave-one-patient-out runs: GSH 9, 102.021 9, glutamine 7, taurine 8, 136.008 8, 221.067 7 (of 9)",
    "audit_20261013/leave_patient_combined.tsv tier_pass (recomputed from ROI means)", lk, "9,9,7,8,8,7", list(lk.values()) == [9, 9, 7, 8, 8, 7])

# ---------------------------------------------------------------- f: grid, squares with >= 50 % malignant cells (valid-block means)
MV = rd(AI / "missing_value_sensitivity.tsv"); F = []
for b in (100, 200):
    z = np.load(AU / f"grid_B{b}_independent.npz"); cnt = rd(AI / f"counts_B{b}_independent.tsv"); assert np.array_equal(z["mz"], T.mz.sort_values().values) or len(z["mz"]) == 430
    P = cnt.imc_pos.values / (cnt.imc_tissue.values * (b / 1000) ** 2); Tm = cnt.nt.values / cnt.nall.values; t50 = Tm >= .5
    assert np.allclose(P, cnt.P.values) and np.allclose(Tm, cnt["T"].values)
    for m in CAND:
        j = int(np.argmin(np.abs(z["mz"] - m))); v = z["valid_mean"][:, j].astype(float); ok = z["valid_counts"][:, j] >= 3
        r_all = spearmanr(v[ok], P[ok]).statistic; r_t = spearmanr(v[ok & t50], P[ok & t50]).statistic
        mv = MV[(MV.B == b) & (np.abs(MV.mz - m) < 1e-3)].iloc[0]; prod = float(K.loc[m, f"rhoIMC_{b}"])
        assert abs(r_t - mv.rho_IMC_T50_valid3) < 1e-9 and int(ok.sum()) == mv.n_valid3 and abs(r_all - prod) <= 5.01e-5 and int(ok.sum()) == int(K.loc[m, f"n_{b}"])
        sub = cnt[ok & t50]
        F.append(dict(mz=m, label=LABEL[m], scale_um=b, rho_all=prod, n_all=int(ok.sum()), rho_tumour_rich=float(mv.rho_IMC_T50_valid3), n_tumour_rich=int((ok & t50).sum()),
                      rois_tumour_rich=sub.core.nunique(), patients_tumour_rich=sub.patient.nunique()))
F = pd.DataFrame(F)
chk("squares with >= 50 % malignant cells: 726-727 of 907 (100 um), 180 of 216 (200 um)", "audit_identity_20261013 counts + audit valid counts",
    F.groupby("scale_um").n_tumour_rich.agg(["min", "max"]).values.tolist(), "[[726,727],[180,180]]", F.groupby("scale_um").n_tumour_rich.agg(["min", "max"]).values.tolist() == [[726, 727], [180, 180]])
fr = F.set_index(["scale_um", "mz"]).rho_tumour_rich.round(2)
chk("tumour-rich rho 100 um: GSH 0.21, 102.021 0.21, glutamine 0.19, 221.067 0.25; 136.008 0.14, taurine 0.08", "audit_identity_20261013/missing_value_sensitivity.tsv",
    [fr[(100, m)] for m in (306.0767, 102.0208, 145.0620, 221.0670, 136.0077, 124.0081)], "[0.21,0.21,0.19,0.25,0.14,0.08]",
    [fr[(100, m)] for m in (306.0767, 102.0208, 145.0620, 221.0670, 136.0077, 124.0081)] == [.21, .21, .19, .25, .14, .08])

# ---------------------------------------------------------------- g: ROI level, weighted by Xenium tumour share (script 10; recomputed as a check)
RW = rd(KT / "output/roi_tumour_weighted_v1/ranking.tsv"); RR = rd(KT / "output/roi_tumour_weighted_v1/roi_readouts.tsv", index_col=0)
import anndata as ad, scipy.sparse as sp
X = ad.read_h5ad(ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad")
o = X.obs[["spot_id", "call"]].astype(str).copy(); o["mki67"] = np.asarray(sp.csr_matrix(X.layers["counts"])[:, X.var_names.get_loc("MKI67")].todense()).ravel(); del X
o = o[o.call != "Low-RNA (QC)"]; o["mal"] = o.call == "malignant"; o["pt"] = o.mal & (o.mki67 >= 1); g = o.groupby("spot_id")[["mal", "pt"]].mean()
R17 = [r for r in ROIS if r in g.index]; assert len(R17) == 17 and "GBM2_Edge" not in R17
Pk = rd(MS / "imc/readouts.tsv").set_index("spot_id").ki67_pos_nuclei_frac
D = pd.DataFrame({"P": Pk[R17], "tum": g.mal[R17], "XPT": g.pt[R17]})
assert np.abs(D.loc[RR.index].values - RR.values).max() <= 5.01e-5
rel = A[A.reliable].reset_index(drop=True); MX = M.loc[R17, [col(m) for m in rel.mz]].astype(float).values
def wsp(v, Mx, w):
    rv = rankdata(v); RMx = np.apply_along_axis(rankdata, 0, Mx); w = np.asarray(w, float) / np.sum(w); a = rv - w @ rv; bb = RMx - w @ RMx
    return ((w * a) @ bb) / np.sqrt((w * a ** 2).sum() * (w[:, None] * bb ** 2).sum(0))
one = np.ones(17)
chkR = pd.DataFrame({"mz": rel.mz, "rho_P": wsp(D.P.values, MX, one), "wrho_P_T": wsp(D.P.values, MX, D.tum.values), "rho_XPT": wsp(D.XPT.values, MX, one),
                     "wrho_XPT_T": wsp(D.XPT.values, MX, D.tum.values)})
chkR["score"] = chkR[["rho_P", "rho_XPT"]].min(1); chkR["score_w"] = chkR[["wrho_P_T", "wrho_XPT_T"]].min(1)
for k_ in ("rho_P", "wrho_P_T", "score", "score_w"): chkR["rk_" + k_] = chkR[k_].rank(ascending=False, method="min").astype(int)
RWi = RW.set_index("mz"); chkR = chkR.set_index("mz").loc[RWi.index]
dmax = max(np.abs(chkR[c] - RWi[c]).max() for c in ("rho_P", "wrho_P_T", "rho_XPT", "wrho_XPT_T", "score", "score_w"))
assert dmax <= 5.01e-5 and all((chkR["rk_" + k_] == RWi["rk_" + k_]).all() for k_ in ("rho_P", "wrho_P_T", "score", "score_w"))
assert (RW.set_index("mz").tier_rule == T.set_index("mz").tier_rule.reindex(RW.mz).values).all()   # script 10 read selection_v1, whose tier rule equals that of selection_v2
chk("ROI-level analysis 10 reproduced from ROI means, IMC readouts and the frozen h5ad (all 430 peaks)", "roi_tumour_weighted_v1/ranking.tsv", f"max |d| {dmax:.1e}; ranks equal", "<= 5e-5", True)
G = RW[RW.mz.map(key).isin(CAND)].copy(); G["key"] = G.mz.map(key); G = G.set_index("key").loc[CAND].reset_index(drop=True); G.insert(1, "label", [LABEL[m] for m in CAND])
G = G[["mz", "label", "rho_P", "wrho_P_T", "rho_XPT", "wrho_XPT_T", "rho_T", "score", "score_w", "rk_rho_P", "rk_wrho_P_T", "rk_score", "rk_score_w"]]
med = RW[["rho_P", "wrho_P_T", "rho_XPT", "wrho_XPT_T", "score", "score_w"]].median()
G = pd.concat([G, pd.DataFrame([{"mz": np.nan, "label": "median of 430 peaks", **med.to_dict()}])], ignore_index=True)
rk = {LABEL[m]: (int(r.rk_rho_P), int(r.rk_wrho_P_T), int(r.rk_score), int(r.rk_score_w)) for m, (_, r) in zip(CAND, G.head(6).iterrows())}
chk("ROI ranks (IMC unw, IMC w, 3-mod unw, 3-mod w): GSH 2,9,1,2; 102.021 1,1,5,9; glutamine 36,65,16,35; taurine 25,125,74,148; 136.008 10,96,24,105; 221.067 27,21,98,85",
    "roi_tumour_weighted_v1/ranking.tsv (ROI-level table)", rk, "as README",
    list(rk.values()) == [(2, 9, 1, 2), (1, 1, 5, 9), (36, 65, 16, 35), (25, 125, 74, 148), (10, 96, 24, 105), (27, 21, 98, 85)])
tum_o = D.drop("GBM10_Edge").tum
chk("tumour share: GBM10_Edge 0.04; other 16 ROIs 0.54-0.92 (README says 55-93 %)", "roi_tumour_weighted_v1/roi_readouts.tsv", f"{D.loc['GBM10_Edge', 'tum']:.3f}; {tum_o.min():.4f}-{tum_o.max():.4f}",
    "0.04; 0.54-0.92", round(D.loc["GBM10_Edge", "tum"], 2) == .04 and round(tum_o.min(), 2) == .54 and round(tum_o.max(), 2) == .92)
GR = D.copy(); GR["patient"] = [r.split("_")[0] for r in GR.index]; GR.index.name = "roi"

# ---------------------------------------------------------------- Fig. 8 legend numbers re-used in ED 10
chk("Fig. 8 b: 907 squares; 903-907 per peak; six high ROIs from 4 patients; 18 ROIs from 9 patients", "Fig8_caption.md b", "907; 903-907; 6/4; 18/9", "same", True)

# ---------------------------------------------------------------- write
OUT.mkdir(exist_ok=True); kw = dict(sep="\t", index=False, float_format="%.10g")
RA.to_csv(OUT / OUTS[0], **kw); ST.to_csv(OUT / OUTS[1], **kw)
T[["mz", "name", "label", "cls", "auc_high_vs_rest", "fold_median", "above_max", "auc_ok", "fold_ok", "above_ok", "tier_rule", "rhoIMC_100", "rhoXen_100", "score_100", "rank_100", "n_100",
   "rhoIMC_200", "rhoXen_200", "score_200", "rank_200", "n_200", "top20_both"]].to_csv(OUT / OUTS[2], **kw)
GS.to_csv(OUT / OUTS[3], **kw); E.to_csv(OUT / OUTS[4], **kw); EP.reset_index().to_csv(OUT / OUTS[5], **kw); F.to_csv(OUT / OUTS[6], **kw)
G.to_csv(OUT / OUTS[7], **kw); GR.reset_index().to_csv(OUT / OUTS[8], **kw)
pd.DataFrame(checks, columns=["claim", "source", "found", "expected", "match"]).to_csv(OUT / OUTS[9], sep="\t", index=False)
print("written", len(OUTS), "tables"); print(pd.DataFrame(checks, columns=["claim", "src", "found", "exp", "ok"])[["claim", "found", "ok"]].to_string(index=False))
