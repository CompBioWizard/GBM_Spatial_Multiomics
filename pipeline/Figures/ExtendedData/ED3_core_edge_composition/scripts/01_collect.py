#!/usr/bin/env python3
"""Extended Data 3, step 1: collect the existing, independently checked Core -> Edge composition results behind main Fig. 3d for all three
glioma types into the tables drawn by 02_draw_ed3.py.  No new statistics: patient-equal means and per-patient differences are recomputed from the
stored counts only to check them against the summary table; everything else is selection, renaming and formatting.

Inputs (read only; under GBM_ROOT/Figures/Glioma_Landscape/ unless a full path from GBM_ROOT is given):
  core_edge_diff/output/counts_v1/counts_celltypes.tsv, counts_states.tsv   per paired patient x region x category counts (01_counts.py;
       frozen annotated h5ads, Low-RNA (QC) cells excluded; Glioblastoma 8, Astrocytoma 3, Oligodendroglioma 6 paired patients)
  core_edge_diff/output/counts_v1/fractions.tsv                             the 6-decimal fractions the summary was built from
  core_edge_diff/output/summary_v2.tsv                                      41 rows: sccomp main + no-outlier runs, patient means, robust flags
  core_edge_diff/output/sccomp_v1/effects.csv, outliers.csv                 sccomp 1.6.0 main run (check_outliers = TRUE), flagged observations
  core_edge_diff/output/sccomp_nooutlier_v1/effects.csv                     same model, check_outliers = FALSE
  audit_v7_20261013/summary_independent.tsv                                 independent rebuild of all 41 rows (cross-checked here)
  audit_v16_20261024/seven_displayed_rows.tsv                               independent check of the seven Fig. 3d rows (cross-checked here)
  gbm/pipeline/state_environment/output/A_sccomp_v1/region_effects.csv      a second fit of the same tumour-state model to the same counts
       (same sccomp 1.6.0 call, seed 42), with its input A_region_shares_v1/shares_by_patient_region.tsv (script, output and log checked
       independently; model not refitted)
  Figures/Figure5_Niche/scripts/figure5_v13.py                              patient colours PCOL (Glioblastoma), parsed, not imported
  Figures/Glioma_Proportions/data/palette.tsv                               state / cell-type colours
Outputs (data/): a_core_edge_summary.tsv, b_patient_core_edge.tsv, c_sccomp_two_runs.tsv, outliers_flagged.tsv, patient_colours.tsv,
legend_checks.tsv, category_colours.tsv, c_states_second_fit.tsv.  Refuses to overwrite."""
import os
import ast, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ["GBM_ROOT"]); LS = ROOT / "Figures/Glioma_Landscape"; CED = LS / "core_edge_diff/output"
HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "data"
OUTS = ["a_core_edge_summary.tsv", "b_patient_core_edge.tsv", "c_sccomp_two_runs.tsv", "outliers_flagged.tsv", "patient_colours.tsv", "legend_checks.tsv",
        "category_colours.tsv", "c_states_second_fit.tsv"]
assert not any((OUT / f).exists() for f in OUTS), "outputs exist"
rd = lambda p, **k: pd.read_csv(p, sep="\t", **k)
checks = []
def chk(claim, src, found, expected, ok): checks.append((claim, src, found, expected, bool(ok)))

COH = ["Glioblastoma", "Astrocytoma", "Oligodendroglioma"]; NPAIR = {"Glioblastoma": 8, "Astrocytoma": 3, "Oligodendroglioma": 6}
# rows of a and c (every category of every type; '-' where a type has no such category).  'OPC' = non-malignant OPC, shown as 'Normal OPC' (Fig. 3)
ROWS = [("celltypes", c) for c in ["Tumour", "Neuron", "Astrocyte", "Oligodendrocyte", "OPC", "Vascular", "Fibroblast",
                                   "Macrophage", "Microglia", "Other myeloid", "T cell"]] + [("states", s) for s in ["MES-like", "AC-like", "OPC-like", "NPC-like"]]
LABEL = {"OPC": "Normal OPC"}
IMMUNE = {"Macrophage", "Microglia", "Other myeloid", "T cell"}
# b shows the categories robust in Glioblastoma or Oligodendroglioma (Astrocytoma is descriptive only)
def pdisp(p): return "6*" if p == "AA4" else "".join(ch for ch in p if ch.isdigit())

# ---------------------------------------------------------------- counts -> per-patient percentages (patients are the unit)
C = pd.concat([rd(CED / f"counts_v1/counts_{lv}.tsv") for lv in ("celltypes", "states")], ignore_index=True)
F6 = rd(CED / "counts_v1/fractions.tsv")
assert len(C) == len(F6) == 464
m6 = C.merge(F6, on=["cohort", "patient", "region", "level", "category"], suffixes=("", "_6"), validate="one_to_one")
assert (m6["count"] == m6.count_6).all() and (m6.total == m6.total_6).all() and np.allclose(m6["count"] / m6.total, m6.fraction_6, atol=5.1e-7)
for co in COH:
    pats = sorted(C[C.cohort == co].patient.unique()); assert len(pats) == NPAIR[co], (co, pats)
    assert C[C.cohort == co].groupby("patient").region.apply(lambda s: set(s) == {"Core", "Edge"}).all()
tot = C.groupby(["cohort", "level", "patient", "region"]).agg(n=("count", "sum"), t=("total", "first")); assert (tot.n == tot.t).all()   # fractions sum to 1
NCELL = C.groupby(["cohort", "level"])["count"].sum().to_dict()   # cells entering the paired comparison (= sccomp run_log.txt)
assert NCELL == {("Glioblastoma", "celltypes"): 76942, ("Astrocytoma", "celltypes"): 14128, ("Oligodendroglioma", "celltypes"): 49803,
                 ("Glioblastoma", "states"): 57952, ("Astrocytoma", "states"): 6024, ("Oligodendroglioma", "states"): 33193}, NCELL
chk("cells in the paired comparison: all labelled 76,942 / 14,128 / 49,803; tumour 57,952 / 6,024 / 33,193 (GBM / Astro / Oligo)",
    "counts_v1/counts_*.tsv; sccomp_v1/run_log.txt", "as stated", "run_log.txt", True)
C["pct"] = 100 * C["count"] / C.total
KP = ["cohort", "level", "category", "patient"]
cc = C[C.region == "Core"][KP + ["count", "total", "pct"]].rename(columns={"count": "core_count", "total": "core_total", "pct": "core_pct"})
ee = C[C.region == "Edge"][KP + ["count", "total", "pct"]].rename(columns={"count": "edge_count", "total": "edge_total", "pct": "edge_pct"})
W = cc.merge(ee, on=KP, validate="one_to_one", how="outer"); assert len(W) == 232 and W.notna().all().all()
W["diff_pp"] = W.edge_pct - W.core_pct; W["patient_display"] = W.patient.map(pdisp)

# ---------------------------------------------------------------- summary table (sccomp runs + robust rule) and the raw sccomp outputs
S = rd(CED / "summary_v2.tsv"); assert len(S) == 41
EA = pd.read_csv(CED / "sccomp_v1/effects.csv"); EB = pd.read_csv(CED / "sccomp_nooutlier_v1/effects.csv"); OL = pd.read_csv(CED / "sccomp_v1/outliers.csv")
K = ["cohort", "level", "category"]
mA = S.merge(EA, on=K, suffixes=("", "_raw"), validate="one_to_one"); mB = S.merge(EB, on=K, suffixes=("", "_raw"), validate="one_to_one")
assert len(mA) == len(mB) == 41
for col in ("c_lower", "c_effect", "c_upper", "c_FDR"):   # summary_v2 stores 4 decimals; effects.csv full precision
    assert np.allclose(mA[col], mA[col + "_raw"].round(4), atol=5.1e-5), col
    assert np.allclose(mB[col + "_noout"], mB[col + "_raw"].round(4), atol=5.1e-5), col
# robust rule (fixed before the results) re-applied from the full-precision runs: both runs FDR < 0.05 and 95% CrI excluding 0,
# same sign in both runs and as the patient-mean difference
E = EA.merge(EB, on=K, suffixes=("", "_noout"), validate="one_to_one")
ok = lambda lo, hi, q: (q < .05) & ((lo > 0) | (hi < 0))
E["main_ok"] = ok(E.c_lower, E.c_upper, E.c_FDR); E["noout_ok"] = ok(E.c_lower_noout, E.c_upper_noout, E.c_FDR_noout)

rows = []
for co in COH:
    for lv, cat in ROWS:
        w = W[(W.cohort == co) & (W.level == lv) & (W.category == cat)]
        base = dict(cohort=co, level=lv, category=cat, label=LABEL.get(cat, cat), group=("states" if lv == "states" else ("immune" if cat in IMMUNE else "non_immune")),
                    n_pairs=NPAIR[co], fdr_reported=co != "Astrocytoma")
        if w.empty: rows.append(base | dict(present=False)); continue
        assert len(w) == NPAIR[co]
        s = S.set_index(K).loc[(co, lv, cat)]; e = E.set_index(K).loc[(co, lv, cat)]
        mean_pp = w.diff_pp.mean(); sg = np.sign(mean_pp)
        assert abs(mean_pp - s.mean_pp) < 2e-4, (co, cat, mean_pp, s.mean_pp)   # fractions.tsv (6 dp) -> summary (4 dp)
        n_same = int(((w.diff_pp * sg) > 0).sum()); n_opp = int(((w.diff_pp * sg) < 0).sum()); n_zero = int((w.diff_pp == 0).sum())
        assert n_same + n_opp + n_zero == NPAIR[co] and n_zero == int(s.n_zero)
        # summary_v2 n_dir counts patients in the direction of the sccomp effect; equals n_same where effect and mean agree in sign
        assert int(s.n_dir) == (n_same if np.sign(e.c_effect) == sg else n_opp), (co, cat)
        same_sign = bool((e.c_effect * e.c_effect_noout > 0) and (e.c_effect * mean_pp > 0))
        robust = bool(e.main_ok and e.noout_ok and same_sign)
        assert robust == bool(s.robust) and bool(e.main_ok) == bool(s.main) and bool(e.noout_ok) == bool(s.noout) and same_sign == bool(s.same_sign)
        rows.append(base | dict(present=True, core_mean_pct=w.core_pct.mean(), edge_mean_pct=w.edge_pct.mean(), mean_pp=mean_pp,
                                n_same_dir_as_mean=n_same, n_opposite=n_opp, n_zero=n_zero,
                                c_effect=e.c_effect, c_lower=e.c_lower, c_upper=e.c_upper, c_FDR=e.c_FDR,
                                c_effect_noout=e.c_effect_noout, c_lower_noout=e.c_lower_noout, c_upper_noout=e.c_upper_noout, c_FDR_noout=e.c_FDR_noout,
                                main_ok=bool(e.main_ok), noout_ok=bool(e.noout_ok), same_sign=same_sign, robust=robust,
                                robust_shown=robust and co != "Astrocytoma"))
A = pd.DataFrame(rows); assert len(A) == 45 and A.present.sum() == 41
absent = sorted((r.cohort, r.category) for r in A[~A.present].itertuples())
assert absent == [("Astrocytoma", "OPC"), ("Glioblastoma", "Other myeloid"), ("Oligodendroglioma", "OPC"), ("Oligodendroglioma", "Other myeloid")], absent
P = A[A.present]
rob = {co: sorted(P[(P.cohort == co) & P.robust].category) for co in COH}
assert rob["Glioblastoma"] == sorted(["Tumour", "Neuron", "Macrophage", "Microglia", "T cell", "MES-like", "OPC-like", "NPC-like"])
assert rob["Oligodendroglioma"] == sorted(["Tumour", "AC-like", "NPC-like"])
assert rob["Astrocytoma"] == sorted(["Astrocyte", "Macrophage", "Neuron", "Oligodendrocyte", "Tumour", "NPC-like", "OPC-like"])   # flags only; descriptive
B_CATS = sorted(set(rob["Glioblastoma"]) | set(rob["Oligodendroglioma"]), key=lambda c: [r[1] for r in ROWS].index(c)); assert len(B_CATS) == 9
# cross-check: independent rebuild of all 41 rows (sccomp values, patient means, robust, corrected n_dir)
AI = rd(LS / "audit_v7_20261013/summary_independent.tsv").set_index(K)
for r in P.itertuples():
    a = AI.loc[(r.cohort, r.level, r.category)]
    assert np.isclose(a.c_effect, r.c_effect, atol=1e-9) and np.isclose(a.c_FDR, r.c_FDR, atol=1e-9) and np.isclose(a.c_effect_noout, r.c_effect_noout, atol=1e-9)
    assert np.isclose(a.core_mean, r.core_mean_pct, atol=1e-9) and np.isclose(a.edge_mean, r.edge_mean_pct, atol=1e-9)   # the independent table is already in %
    assert bool(a.robust) == r.robust and int(a.n_zero) == r.n_zero
    assert int(a.n_up if r.mean_pp > 0 else a.n_down) == r.n_same_dir_as_mean
chk("all 41 rows equal the audit v7 independent rebuild (effects, FDR, means, robust, direction counts)", "audit_v7_20261013/summary_independent.tsv", "41/41", "41/41", True)

# ---------------------------------------------------------------- Fig. 3 d (glioblastoma, seven rows) - legend and independent check
fmt = lambda v: f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= .1 else "<0.1")
ffdr = lambda q: "<0.001" if q < .001 else f"{q:.3f}"
G7 = [("celltypes", "Tumour", "80 → 58", "<0.001", 7), ("celltypes", "Neuron", "<0.1 → 8.3", "0.001", 7), ("celltypes", "Macrophage", "9.3 → 6.7", "<0.001", 5),
      ("celltypes", "Microglia", "0.1 → 7.8", "0.006", 7), ("states", "MES-like", "38 → 1.2", "<0.001", 6), ("states", "OPC-like", "17 → 28", "0.004", 4),
      ("states", "NPC-like", "6.1 → 29", "<0.001", 7)]
A7 = rd(LS / "audit_v16_20261024/seven_displayed_rows.tsv").set_index("category")
for lv, cat, ce, q, k in G7:
    r = P.set_index(["cohort", "level", "category"]).loc[("Glioblastoma", lv, cat)]
    found = (f"{fmt(r.core_mean_pct)} → {fmt(r.edge_mean_pct)}", ffdr(r.c_FDR), int(r.n_same_dir_as_mean))
    assert found == (ce, q, k) and r.robust, (cat, found)
    a7 = A7.loc[cat]; assert np.isclose(a7.core_pct, r.core_mean_pct, atol=1e-4) and np.isclose(a7.delta_pp, r.mean_pp, atol=2e-4) and int(a7.n_dir) == k   # the independent check used the 6-dp fractions
    chk(f"Fig. 3d {cat}: Core -> Edge, FDR, patients in direction", "summary_v2 / counts_v1", f"{found[0]}; {found[1]}; {k}/8", f"{ce}; {q}; {k}/8", True)
# numbers quoted in the caption of the three-cohort supplementary panel
O = P[P.cohort == "Oligodendroglioma"].set_index("category"); Aa = P[P.cohort == "Astrocytoma"].set_index("category")
for cat, txt in (("Tumour", "69 → 57"), ("AC-like", "19 → 40"), ("NPC-like", "38 → 16")):
    f_ = f"{fmt(O.loc[cat, 'core_mean_pct'])} → {fmt(O.loc[cat, 'edge_mean_pct'])}"; assert f_ == txt
    chk(f"three-cohort panel: Oligodendroglioma {cat} {txt}%", "summary_v2 / counts_v1", f_, txt, True)
for cat, k in (("Neuron", 3), ("NPC-like", 3), ("OPC-like", 3)):
    assert int(Aa.loc[cat, "n_same_dir_as_mean"]) == k
chk("three-cohort panel: Astrocytoma neuron 3/3 up, NPC-like 3/3 up, OPC-like 3/3 down", "counts_v1",
    f"{int(Aa.loc['Neuron', 'n_same_dir_as_mean'])}/3, {int(Aa.loc['NPC-like', 'n_same_dir_as_mean'])}/3, {int(Aa.loc['OPC-like', 'n_same_dir_as_mean'])}/3",
    "3/3, 3/3, 3/3", Aa.loc["Neuron", "mean_pp"] > 0 and Aa.loc["NPC-like", "mean_pp"] > 0 and Aa.loc["OPC-like", "mean_pp"] < 0)
# ED 3 caption statements
a3 = sorted(Aa[Aa.n_same_dir_as_mean == 3].index); assert a3 == sorted(["Neuron", "Astrocyte", "NPC-like", "Oligodendrocyte", "Microglia", "OPC-like"]), a3
assert (Aa.loc[["Neuron", "Astrocyte", "NPC-like"], "mean_pp"] > 0).all() and (Aa.loc[["Oligodendrocyte", "Microglia", "OPC-like"], "mean_pp"] < 0).all()
chk("ED3 a: Astrocytoma 3/3 same direction = neuron, astrocyte, NPC-like (up); oligodendrocyte, microglia, OPC-like (down)", "counts_v1", ", ".join(a3), "6 categories", True)
nr = P[(P.c_FDR < .05) & P.robust.eq(False) & (P.cohort != "Astrocytoma")]   # robust is object dtype (NaN rows of absent categories): no ~
assert sorted(zip(nr.cohort, nr.category)) == [("Glioblastoma", "Astrocyte"), ("Glioblastoma", "Fibroblast"), ("Oligodendroglioma", "Astrocyte"),
                                               ("Oligodendroglioma", "Fibroblast"), ("Oligodendroglioma", "Neuron")]
chk("ED3: FDR < 0.05 but not robust = GBM astrocyte, fibroblast; Oligo neuron, astrocyte, fibroblast", "summary / effects", ", ".join(f"{a} {b}" for a, b in zip(nr.cohort, nr.category)), "5 rows", True)
tc = P.set_index(["cohort", "category"]).loc[("Glioblastoma", "T cell")]
chk("three-cohort panel: GBM T cell robust, -0.9 pp, 4/8", "summary_v2", f"{tc.mean_pp:+.2f} pp, {int(tc.n_same_dir_as_mean)}/8, robust {tc.robust}", "-0.9, 4/8", round(tc.mean_pp, 1) == -.9 and tc.n_same_dir_as_mean == 4 and tc.robust)

# ---------------------------------------------------------------- c: both sccomp runs, long format, with the flagged observations
OL["patient"] = OL["sample"].str.rsplit("_", n=1).str[0]; OL["region"] = OL["sample"].str.rsplit("_", n=1).str[1]
OL["roi_display"] = OL.patient.map(pdisp) + OL.region.str[0]
exp_ol = {("Glioblastoma", "Tumour", "GBM10_Edge"), ("Glioblastoma", "Tumour", "GBM9_Core"), ("Glioblastoma", "Vascular", "GBM9_Core"),
          ("Oligodendroglioma", "Astrocyte", "Oligo3_Edge"), ("Oligodendroglioma", "Neuron", "Oligo2_Core"), ("Oligodendroglioma", "Tumour", "Oligo3_Edge")}
assert set(zip(OL.cohort, OL.category, OL["sample"])) == exp_ol and (OL.level == "celltypes").all() and OL.outlier.all()
for r in OL.itertuples():   # flagged counts are the stored counts of that ROI
    assert int(C[(C.cohort == r.cohort) & (C.level == r.level) & (C.category == r.category) & (C.patient == r.patient) & (C.region == r.region)]["count"].iloc[0]) == int(r.count)
# levels without flagged observations give identical runs (Astrocytoma; tumour states of all three types)
for (co, lv), g in E.groupby(["cohort", "level"]):
    flagged = ((OL.cohort == co) & (OL.level == lv)).any()
    same = np.allclose(g[["c_lower", "c_effect", "c_upper", "c_FDR"]].to_numpy(), g[["c_lower_noout", "c_effect_noout", "c_upper_noout", "c_FDR_noout"]].to_numpy(), atol=1e-12)
    assert same == (not flagged), (co, lv, flagged, same)
chk("runs identical where sccomp flagged no outlier (Astrocytoma; states of all three types); differ for GBM and Oligodendroglioma cell types",
    "sccomp_v1 / sccomp_nooutlier_v1 effects.csv", "identical: 4 of 6 cohort x level fits", "as stated", True)
cl = []
for r in P.itertuples():
    fl = OL[(OL.cohort == r.cohort) & (OL.level == r.level) & (OL.category == r.category)]
    flag = ", ".join(sorted(fl.roi_display, key=lambda s: (int(s[:-1].rstrip("*")), s[-1])))
    for run, sfx in (("main", ""), ("no_outlier_removal", "_noout")):
        e = E.set_index(K).loc[(r.cohort, r.level, r.category)]
        cl.append(dict(cohort=r.cohort, level=r.level, category=r.category, label=r.label, run=run, coefficient=e["c_effect" + sfx], lower95=e["c_lower" + sfx],
                       upper95=e["c_upper" + sfx], FDR=e["c_FDR" + sfx], R_k_hat=e["c_R_k_hat" + sfx], n_eff=e["c_n_eff" + sfx],
                       criterion_met=bool(e["main_ok" if sfx == "" else "noout_ok"]), outliers_flagged_main=flag, robust=r.robust))
CL = pd.DataFrame(cl); assert len(CL) == 82
# Oligodendroglioma astrocyte / neuron: robust in the main run only (the three-cohort caption's example)
oa = CL[(CL.cohort == "Oligodendroglioma") & CL.category.isin(["Astrocyte", "Neuron"])].set_index(["category", "run"])
assert oa.loc[("Astrocyte", "main"), "criterion_met"] and not oa.loc[("Astrocyte", "no_outlier_removal"), "criterion_met"]
assert oa.loc[("Neuron", "main"), "criterion_met"] and not oa.loc[("Neuron", "no_outlier_removal"), "criterion_met"]
gv = CL[(CL.cohort == "Glioblastoma") & (CL.category == "Vascular")].set_index("run")
assert gv.loc["main", "coefficient"] > 0 > gv.loc["no_outlier_removal", "coefficient"]   # sign flip between the main and the no-outlier-removal run
chk("GBM vascular: sign flips without outlier removal (+0.13 -> -0.71); Oligo astrocyte and neuron pass only in the main run", "effects.csv (both runs)",
    f"{gv.loc['main', 'coefficient']:+.2f} -> {gv.loc['no_outlier_removal', 'coefficient']:+.2f}", "sccomp summary (both runs)", True)
rk = CL[CL.R_k_hat > 1.01][["cohort", "level", "category", "run", "R_k_hat", "n_eff"]]
chk("sccomp convergence: R-hat > 1.01 rows (reported, not changed)", "effects.csv", "; ".join(f"{r.cohort} {r.category} {r.run} {r.R_k_hat:.3f} (n_eff {r.n_eff:.0f})" for r in rk.itertuples()), "reported for audit; not mentioned in the Fig. 3 legend", True)

# ---------------------------------------------------------------- second fit of the tumour-state model (state_environment), same counts
SE = ROOT / "gbm/pipeline/state_environment/output"
SH = rd(SE / "A_region_shares_v1/shares_by_patient_region.tsv"); SH = SH[SH.cells == "all_labelled"]
CNAME = {"GBM": "Glioblastoma", "Astrocytoma": "Astrocytoma", "Oligodendroglioma": "Oligodendroglioma"}; SNAME = {"AC": "AC-like", "MES": "MES-like", "NPC": "NPC-like", "OPC": "OPC-like"}
n_cmp = 0
for r in SH.itertuples():
    co = CNAME[r.cohort]
    if r.patient not in set(C[C.cohort == co].patient): continue                         # unpaired patients (GBM2) were not in either fit
    for k, st in SNAME.items():
        got = int(C[(C.cohort == co) & (C.level == "states") & (C.patient == r.patient) & (C.region == r.region) & (C.category == st)]["count"].iloc[0])
        assert got == int(getattr(r, f"{k}_n")), (co, r.patient, r.region, st); n_cmp += 1
assert n_cmp == 34 * 4                                                                   # every count of the 34 paired ROIs is identical
RE = pd.read_csv(SE / "A_sccomp_v1/region_effects.csv"); RE["cohort"] = RE.cohort.map(CNAME); RE["category"] = RE.cell_group.map(SNAME)
SF = []
for r in RE.itertuples():
    e = EA[(EA.cohort == r.cohort) & (EA.level == "states") & (EA.category == r.category)].iloc[0]
    for fit, v in (("core_edge_diff (Fig. 3d)", e), ("state_environment (second fit)", r)):
        SF.append(dict(cohort=r.cohort, category=r.category, fit=fit, coefficient=v.c_effect, lower95=v.c_lower, upper95=v.c_upper, FDR=v.c_FDR,
                       R_k_hat=v.c_R_k_hat, n_eff=v.c_n_eff, ci_excludes_0=bool(v.c_lower > 0 or v.c_upper < 0), fdr_below_005=bool(v.c_FDR < .05)))
SF = pd.DataFrame(SF); assert len(SF) == 24
for co in ("Astrocytoma", "Oligodendroglioma"):                                          # the two fits agree exactly outside glioblastoma
    a_ = SF[(SF.cohort == co)].pivot(index="category", columns="fit", values=["coefficient", "lower95", "upper95", "FDR"])
    for v in ("coefficient", "lower95", "upper95", "FDR"): assert np.allclose(a_[v].iloc[:, 0], a_[v].iloc[:, 1], atol=1e-9), (co, v)
g2 = SF[(SF.cohort == "Glioblastoma") & (SF.fit == "state_environment (second fit)")].set_index("category")
g1 = SF[(SF.cohort == "Glioblastoma") & (SF.fit == "core_edge_diff (Fig. 3d)")].set_index("category")
assert not g2.loc["OPC-like", "ci_excludes_0"] and g2.loc["OPC-like", "fdr_below_005"] and g1.loc["OPC-like", "ci_excludes_0"]
assert g2.loc["AC-like", "ci_excludes_0"] and g2.loc["AC-like", "fdr_below_005"] and not g1.loc["AC-like", "ci_excludes_0"]
assert g2.loc[["MES-like", "NPC-like"], "ci_excludes_0"].all() and (g2.loc[["MES-like", "NPC-like"], "FDR"] < .001).all()
assert (g1.loc[["AC-like", "NPC-like"], "R_k_hat"] > 1.02).all() and (g2.R_k_hat < 1.01).all()
chk("second fit of the tumour-state model (same counts, model, seed): Astrocytoma and Oligodendroglioma identical; glioblastoma differs",
    "state_environment/output/A_sccomp_v1/region_effects.csv",
    "; ".join(f"{c} {g2.loc[c, 'coefficient']:+.2f} [{g2.loc[c, 'lower95']:.2f}, {g2.loc[c, 'upper95']:.2f}] FDR {g2.loc[c, 'FDR']:.3f} (Fig. 3d fit {g1.loc[c, 'coefficient']:+.2f} [{g1.loc[c, 'lower95']:.2f}, {g1.loc[c, 'upper95']:.2f}])" for c in ["MES-like", "AC-like", "OPC-like", "NPC-like"]),
    "Fig. 3 legend: OPC-like robust (credible interval excludes 0)", False)

# ---------------------------------------------------------------- patient colours
src5 = (ROOT / "Figures/Figure5_Niche/scripts/figure5_v13.py").read_text()
mt = re.search(r"PCOL = (\{.*?\})", src5, re.S); PCOL = ast.literal_eval(mt.group(1))
assert list(PCOL) == ["GBM1", "GBM2", "GBM3", "GBM4", "GBM5", "GBM6", "GBM7", "GBM9", "GBM10"]
# Astrocytoma and Oligodendroglioma have no patient palette in the project: patient k (display number) borrows the k-th PCOL colour, so the
# same number has the same colour in every type; each type has its own key.  6* (AA4) takes the 6th.
SEQ = list(PCOL.values())
pc = []
for co in COH:
    for p in sorted(W[W.cohort == co].patient.unique(), key=lambda p: int(pdisp(p).rstrip("*"))):
        d = pdisp(p)
        col = PCOL[p] if co == "Glioblastoma" else SEQ[int(d.rstrip("*")) - 1]
        pc.append(dict(cohort=co, patient=p, patient_display=d, colour=col, source="figure5_v13.py PCOL" if co == "Glioblastoma" else f"PCOL colour no. {int(d.rstrip('*'))} (borrowed)"))
PC = pd.DataFrame(pc); assert len(PC) == 17
# category colours (identity chips beside the row labels): Glioma_Proportions palette, Fig. 3 display names; Tumour (all states merged) has none
PAL = rd(ROOT / "Figures/Glioma_Proportions/data/palette.tsv").set_index("category").hex
PKEY = {"Neuron": "Neuron", "Astrocyte": "Astrocyte-lineage", "Oligodendrocyte": "Oligodendrocyte", "OPC": "OPC (non-malignant)", "Vascular": "Vascular",
        "Fibroblast": "Fibroblast/stromal", "Macrophage": "Macrophage-like", "Microglia": "Microglia-like", "Other myeloid": "Other myeloid", "T cell": "T-like",
        "MES-like": "MES-like", "AC-like": "AC-like", "OPC-like": "OPC-like", "NPC-like": "NPC-like"}
CC = pd.DataFrame([dict(category=c, label=LABEL.get(c, c), palette_key=PKEY.get(c, ""), colour=PAL[PKEY[c]] if c in PKEY else "") for _, c in ROWS])
assert len(CC) == 15 and set(PKEY.values()) == set(PAL.index)

# ---------------------------------------------------------------- write
OUT.mkdir(exist_ok=True)
A.to_csv(OUT / OUTS[0], sep="\t", index=False, float_format="%.6g")
Wb = W.copy(); Wb["shown_in_b"] = Wb.category.isin(B_CATS); Wb["label"] = Wb.category.map(lambda c: LABEL.get(c, c))
Wb = Wb.merge(PC[["cohort", "patient", "colour"]], on=["cohort", "patient"], validate="many_to_one")
Wb.to_csv(OUT / OUTS[1], sep="\t", index=False, float_format="%.6g")
CL.to_csv(OUT / OUTS[2], sep="\t", index=False, float_format="%.6g")
OL[["cohort", "level", "category", "sample", "patient", "region", "roi_display", "count"]].to_csv(OUT / OUTS[3], sep="\t", index=False)
PC.to_csv(OUT / OUTS[4], sep="\t", index=False)
pd.DataFrame(checks, columns=["claim", "source", "found", "expected", "match"]).to_csv(OUT / OUTS[5], sep="\t", index=False)
CC.to_csv(OUT / OUTS[6], sep="\t", index=False)
SF.to_csv(OUT / OUTS[7], sep="\t", index=False, float_format="%.6g")
print("written", len(OUTS), "tables; b categories:", B_CATS)
print(pd.DataFrame(checks, columns=["claim", "src", "found", "exp", "ok"])[["claim", "found", "ok"]].to_string(index=False))
