"""Analysis B: local environment of AC-like vs MES-like cells in the same ROI (GBM), plus B2 (AC Core vs Edge).

Per malignant cell: neighbours = same ROI, centre distance <= r (30 um main, 50 um sensitivity), non-QC cells,
self excluded; no neighbours -> fractions missing.  Features: neighbour class fractions, local tumour fraction (malignant / neighbours),
circle-window density NOT corrected for tissue-edge truncation (neighbours / (pi r^2), per mm^2), distance to nearest vascular / macrophage / normal-brain cell in the same ROI
(missing if none), presence within 100 um.  Edge cell = 30-um disc reaches the alpha-shape (alpha 50 um) outline of the ROI.
B1: ROIs with AC >= 20 and MES >= 20 (main; >= 50 sensitivity).  Within ROI: MES minus AC, cell-weighted (main) and fragment-equal
(parallel); fragment concentration; drop-largest-fragment change.  Per patient: mean of its ROI differences; report k/n and median;
exact sign-flip p only as reference (5 patients: minimum two-sided p 0.0625), BH across features.  Exploratory OLS with ROI fixed
effects and fragment-clustered SE.
B2: AC cells, Edge minus Core per patient (AC >= 20 in both regions).
Sensitivities: 50 um; exclude edge cells; state_support == 'support clear'.
Geometry uses labels, not neighbour expression; labels and segmentation still carry uncertainty.
Output: output/B_local_environment_v1/
"""
import importlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, str(Path(__file__).parent)); SC = importlib.import_module("00_spatial_common")

OUT = SC.new_outdir("B_local_environment_v1")
log = open(OUT / "run_log.txt", "w")
def say(*a):
    print(*a, flush=True); print(*a, file=log, flush=True)

o = SC.load_obs("GBM")
NB = ["malignant", "macrophage", "microglia", "vascular", "stromal", "T"] + SC.NORMAL_BRAIN + ["other"]
TARGETS = {"vascular": ["vascular"], "macrophage": ["macrophage"], "normal_brain": SC.NORMAL_BRAIN}


def features(r):
    rows = []
    for roi, g in o.groupby("roi"):
        g = g[~g.is_qc]
        xy = g[["x_centroid", "y_centroid"]].to_numpy(float); cls = g.cls.to_numpy()
        code = pd.Categorical(cls, categories=NB).codes
        src = np.where(g.is_malignant.to_numpy())[0]
        if src.size == 0:
            continue
        tree = cKDTree(xy)
        nb = tree.query_ball_point(xy[src], r)
        cnt = np.zeros((src.size, len(NB)))
        for i, (s, lst) in enumerate(zip(src, nb)):
            lst = np.asarray(lst); lst = lst[lst != s]
            if lst.size:
                np.add.at(cnt[i], code[lst], 1)
        tot = cnt.sum(1)
        f = pd.DataFrame(cnt / np.where(tot > 0, tot, np.nan)[:, None], columns=["frac_" + c for c in NB])
        f["frac_normal_brain"] = f[["frac_" + c for c in SC.NORMAL_BRAIN]].sum(1, min_count=1)
        f["frac_myeloid"] = f.frac_macrophage + f.frac_microglia
        f["n_neighbours"] = tot
        f["density_per_mm2"] = tot / (np.pi * r ** 2) * 1e6
        for t, cl in TARGETS.items():
            m = np.isin(cls, cl)
            if m.sum():
                d, _ = cKDTree(xy[m]).query(xy[src]); f["dist_" + t] = d; f["within100_" + t] = (d <= 100).astype(float)
            else:
                f["dist_" + t] = np.nan; f["within100_" + t] = np.nan
        bd = SC.alpha_boundary_distance(xy, alpha=50.0)
        f["edge_cell"] = bd[src] < 30.0
        meta = g.iloc[src][["patient", "roi", "region", "state", "unit", "fragment", "state_support"]].reset_index()
        rows.append(pd.concat([meta, f], axis=1))
    return pd.concat(rows, ignore_index=True)


FEAT = ["frac_malignant", "frac_macrophage", "frac_microglia", "frac_myeloid", "frac_vascular", "frac_stromal", "frac_T",
        "frac_normal_brain", "frac_neuron", "frac_oligodendrocyte", "frac_normal_astrocyte", "frac_normal_OPC", "density_per_mm2",
        "dist_vascular", "dist_macrophage", "dist_normal_brain", "within100_vascular", "within100_macrophage", "within100_normal_brain"]


def roi_diff(F, a, b, min_n):
    """Within ROI: state b minus state a, cell-weighted, fragment-equal, drop-largest-fragment; concentration per ROI x state."""
    rows, conc = [], []
    for roi, g in F.groupby("roi"):
        ga, gb = g[g.state == a], g[g.state == b]
        if len(ga) < min_n or len(gb) < min_n:
            continue
        for st, gs in ((a, ga), (b, gb)):
            nf, mx, eff = SC.fragment_concentration(gs.fragment.value_counts().values)
            conc.append(dict(roi=roi, patient=g.patient.iat[0], region=g.region.iat[0], state=st, n_cells=len(gs), n_fragments=nf,
                             max_fragment_share=mx, effective_fragments=eff, edge_cells=int(gs.edge_cell.sum()),
                             no_neighbour_cells=int((gs.n_neighbours == 0).sum())))
        def drop_big(gs):
            big = gs.fragment.value_counts().index[0]; return gs[gs.fragment != big]
        da, db = drop_big(ga), drop_big(gb)
        for ft in FEAT:
            cw = gb[ft].mean() - ga[ft].mean()
            fe = gb.groupby("fragment")[ft].mean().mean() - ga.groupby("fragment")[ft].mean().mean()
            dl = (db[ft].mean() - da[ft].mean()) if len(da) and len(db) else np.nan
            rows.append(dict(roi=roi, patient=g.patient.iat[0], region=g.region.iat[0], feature=ft, mean_a=ga[ft].mean(), mean_b=gb[ft].mean(),
                             diff_cell_weighted=cw, diff_fragment_equal=fe, diff_drop_largest_fragment=dl))
    return pd.DataFrame(rows), pd.DataFrame(conc)


def patient_summary(R, col):
    P = R.groupby(["patient", "feature"])[col].mean().reset_index()
    S = []
    for ft, g in P.groupby("feature"):
        x = g[col].dropna().values
        S.append(dict(feature=ft, n_patients=len(x), n_positive=int((x > 0).sum()), n_negative=int((x < 0).sum()),
                      median=np.median(x) if len(x) else np.nan, mean=x.mean() if len(x) else np.nan, signflip_p=SC.sign_flip_p(x)))
    S = pd.DataFrame(S)
    ok = S.signflip_p.notna()
    S.loc[ok, "bh_q"] = multipletests(S.loc[ok, "signflip_p"], method="fdr_bh")[1]
    return P, S


def explore_model(F, a, b, min_n):
    keep = [r for r, g in F.groupby("roi") if (g.state == a).sum() >= min_n and (g.state == b).sum() >= min_n]
    D = F[F.roi.isin(keep) & F.state.isin([a, b])].copy(); D["isB"] = (D.state == b).astype(float)
    rows = []
    for ft in FEAT:
        d = D[["roi", "fragment", "isB", ft]].dropna()
        if d.isB.nunique() < 2:
            continue
        m = smf.ols(f"{ft} ~ isB + C(roi)", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.fragment)[0]})
        rows.append(dict(feature=ft, coef_B_minus_A=m.params["isB"], se_cluster_fragment=m.bse["isB"], p_exploratory=m.pvalues["isB"], n_cells=len(d)))
    return pd.DataFrame(rows)


def run(F, tag):
    out = {}
    for min_n in (20, 50):
        R, Cc = roi_diff(F, "AC-like", "MES-like", min_n)
        P, S = patient_summary(R, "diff_cell_weighted")
        _, S_fe = patient_summary(R, "diff_fragment_equal"); _, S_dl = patient_summary(R, "diff_drop_largest_fragment")
        S = S.merge(S_fe[["feature", "n_positive", "median"]].rename(columns={"n_positive": "fragEq_n_positive", "median": "fragEq_median"}), on="feature")
        S = S.merge(S_dl[["feature", "n_positive", "median"]].rename(columns={"n_positive": "dropBig_n_positive", "median": "dropBig_median"}), on="feature")
        M = explore_model(F, "AC-like", "MES-like", min_n)
        R.to_csv(OUT / f"B1_{tag}_min{min_n}_roi_differences.tsv", sep="\t", index=False, float_format="%.4f")
        Cc.to_csv(OUT / f"B1_{tag}_min{min_n}_concentration.tsv", sep="\t", index=False, float_format="%.4f")
        P.to_csv(OUT / f"B1_{tag}_min{min_n}_patient_differences.tsv", sep="\t", index=False, float_format="%.4f")
        S.to_csv(OUT / f"B1_{tag}_min{min_n}_summary.tsv", sep="\t", index=False, float_format="%.4f")
        M.to_csv(OUT / f"B1_{tag}_min{min_n}_exploratory_model.tsv", sep="\t", index=False, float_format="%.5f")
        out[min_n] = (R, Cc, S, M)
    # B2: AC cells Edge minus Core per patient
    A = F[F.state == "AC-like"]
    rows = []
    for p, g in A.groupby("patient"):
        c, e = g[g.region == "Core"], g[g.region == "Edge"]
        if len(c) < 20 or len(e) < 20:
            continue
        for ft in FEAT:
            rows.append(dict(patient=p, feature=ft, n_core=len(c), n_edge=len(e), core=c[ft].mean(), edge=e[ft].mean(), diff_edge_minus_core=e[ft].mean() - c[ft].mean()))
    B2 = pd.DataFrame(rows)
    _, S2 = patient_summary(B2.rename(columns={"diff_edge_minus_core": "d"}), "d")
    B2.to_csv(OUT / f"B2_{tag}_AC_edge_minus_core.tsv", sep="\t", index=False, float_format="%.4f")
    S2.to_csv(OUT / f"B2_{tag}_summary.tsv", sep="\t", index=False, float_format="%.4f")
    out["B2"] = S2
    return out


pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
F30 = features(30.0); F30.to_csv(OUT / "cell_features_r30.tsv.gz", sep="\t", index=False, float_format="%.4f")
F50 = features(50.0); F50.to_csv(OUT / "cell_features_r50.tsv.gz", sep="\t", index=False, float_format="%.4f")
say("malignant cells", len(F30), "| edge cells (30 um disc reaches outline)", int(F30.edge_cell.sum()), "| no neighbours", int((F30.n_neighbours == 0).sum()))
res = {"r30": run(F30, "r30"), "r50": run(F50, "r50"),
       "r30_noEdgeCells": run(F30[~F30.edge_cell], "r30_noEdgeCells"),
       "r30_supportClear": run(F30[F30.state_support.eq("support clear")], "r30_supportClear")}
cols = ["feature", "n_patients", "n_positive", "n_negative", "median", "signflip_p", "bh_q", "fragEq_n_positive", "fragEq_median", "dropBig_n_positive", "dropBig_median"]
for tag in res:
    for min_n in (20, 50):
        S = res[tag][min_n][2]
        say(f"\n== B1 {tag}, AC >= {min_n} and MES >= {min_n}: per-patient MES minus AC (cell-weighted main; fragment-equal and drop-largest alongside)")
        say(S[cols].round(3).to_string(index=False))
        if tag == "r30" and min_n == 20:
            say("\nconcentration (ROI x state):"); say(res[tag][min_n][1].round(3).to_string(index=False))
            say("\nexploratory OLS, ROI fixed effects, fragment-clustered SE:"); say(res[tag][min_n][3].round(4).to_string(index=False))
    say(f"\n== B2 {tag}: AC cells, Edge minus Core per patient")
    say(res[tag]["B2"].round(3).to_string(index=False))
log.close()
SC.write_manifest(OUT, [SC.H5["GBM"]], {"radius_main_um": 30, "radius_sens_um": 50, "alpha_um": 50, "edge_cell_rule": "boundary distance < 30 um",
                                      "min_cells": [20, 50], "B2_min_cells": 20}, __file__)
