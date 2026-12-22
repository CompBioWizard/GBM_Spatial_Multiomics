"""TGF-β sources, macrophage spatial exposure, and response/proliferation of macrophages vs local TGF-β (GBM).
Analysis rules were fixed before the analysis was run: radius 50 um main, 30 / 100 um sensitivity; secondary phenotype genes
descriptive only.  Output: gbm/pipeline/tgfb/output/v1/.

Inputs: frozen identity v1 with QC cells removed, state v1, whole-cell counts of gbm_qc_clustered.h5ad, and
Xenium Dataset/transcripts.parquet (qv >= 20) for transcript positions and nucleus-only counts (overlaps_nucleus == 1).
A  per patient, share of TGFB1 / TGFB2 transcripts contributed by each cell group; detection and mean log1p CP10k per group;
   nucleus-only share as robustness.
B  exposure of every cell = transcripts of a ligand assigned to OTHER labelled cells within r of the cell centroid, per mm2
   (own transcripts excluded; unassigned and QC-cell transcripts not used).  Ligand sets: TGFB2 from malignant cells, TGFB1
   from all cells, TGFB1 from myeloid cells, TGFB2 from all cells.  Per ROI, group median / ROI median of all cells; Core vs
   Edge of macrophage exposure paired by patient (>= 20 macrophages on both sides), Wilcoxon signed-rank.
C  macrophage-like cells in ROIs with >= 100 of them.  Outcomes: TGFBI >= 1; MKI67 or TOP2A >= 1; TGFBI log1p CP10k.
   Predictor: exposure (malignant TGFB2; separately total TGFB1), z-standardised within ROI.  Covariates: log total counts,
   malignant fraction / MES-like fraction / cell density within r (other cells).  ROI fixed effects.  Pooled and per ROI.
   Sensitivity: nucleus-only outcomes and depth; + local TGFBI density of other cells; radii 30 and 100 um.
   Secondary genes (detection, same model, direction only): CD163 LYVE1 MARCO GPNMB TREM2 APOE HLA-DQA1 CD86 CCL4 IDO1.
D  ROIs with >= 30 macrophage-like and >= 30 microglia-like cells: exposure by lineage; exposure x lineage interaction.
F  per patient median macrophage exposure next to OS (descriptive)."""
import os, json, hashlib, datetime
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
import statsmodels.api as sm
import warnings; warnings.filterwarnings("ignore")

ROOT = os.environ["GBM_ROOT"]; OUT = f"{ROOT}/gbm/pipeline/tgfb/output/v1"
assert not os.path.exists(OUT)
RADII = (50.0, 30.0, 100.0); R0 = 50.0; QV = 20
LIG = ["TGFB1", "TGFB2"]; OUTG = ["TGFBI", "MKI67", "TOP2A"]
SEC = ["CD163", "LYVE1", "MARCO", "GPNMB", "TREM2", "APOE", "HLA-DQA1", "CD86", "CCL4", "IDO1"]
STATES = ["AC-like", "OPC-like", "NPC-like", "MES-like"]
OS = {"GBM2": 3.0, "GBM4": 1.3, "GBM5": 2.4, "GBM6": 1.4, "GBM7": 1.3, "GBM9": 1.3, "GBM10": 1.6}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

# ---------------- cells ----------------
cu = pd.read_csv(f"{ROOT}/gbm/pipeline/review/frozen/v1/cell_units.tsv.gz", sep="\t", dtype=str, keep_default_na=False).set_index("cell_id")
su = pd.read_csv(f"{ROOT}/gbm/pipeline/state/output/v1/state_units.tsv", sep="\t", keep_default_na=False).set_index("unit")
cu = cu[cu.call != "Low-RNA (QC)"].copy()
cu["state"] = np.where(cu.call == "malignant", cu.unit.map(su.main_state), "")
def grp(r):
    if r.call == "malignant": return r.state
    if r.lineage_major in ("macrophage-like", "microglia-like", "vascular", "normal astrocyte"): return r.lineage_major
    return "other non-malignant"
cu["group"] = cu.apply(grp, axis=1); cu["side"] = cu.roi.str.split("_").str[1]
x = ad.read_h5ad(f"{ROOT}/gbm/pipeline/qc_cluster/gbm_qc_clustered.h5ad"); vn = list(x.var_names)
pos = x.obs_names.get_indexer(cu.index); assert (pos >= 0).all()
C = sp.csr_matrix(x.layers["counts"])[pos]; cu["tot"] = np.asarray(C.sum(1)).ravel()
for g in LIG + OUTG + SEC: cu[f"wc_{g}"] = np.asarray(C[:, vn.index(g)].todense()).ravel()
cu = cu.join(x.obs[["x_centroid", "y_centroid"]]); del x, C
print("cells", len(cu), cu.group.value_counts().to_dict(), flush=True)

# ---------------- transcripts ----------------
pf = pq.ParquetFile(f"{ROOT}/Xenium Dataset/transcripts.parquet"); keep_g = set(LIG + OUTG + SEC); parts = []; nuc_tot = {}
for i in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(i, columns=["cell_id", "overlaps_nucleus", "feature_name", "x_location", "y_location", "qv"]).to_pandas()
    t = t[(t.qv >= QV) & t.cell_id.isin(cu.index)]
    n = t[t.overlaps_nucleus == 1].groupby("cell_id").size()
    for k, v in n.items(): nuc_tot[k] = nuc_tot.get(k, 0) + int(v)
    parts.append(t[t.feature_name.isin(keep_g)][["cell_id", "overlaps_nucleus", "feature_name", "x_location", "y_location"]])
T = pd.concat(parts, ignore_index=True); del parts
cu["nuc_tot"] = cu.index.map(nuc_tot).fillna(0).astype(int)
nc = T[T.overlaps_nucleus == 1].groupby(["cell_id", "feature_name"]).size().unstack(fill_value=0)
for g in keep_g: cu[f"nc_{g}"] = nc[g].reindex(cu.index).fillna(0).astype(int).values if g in nc.columns else 0
T["roi"] = T.cell_id.map(cu.roi); T["src_group"] = T.cell_id.map(cu.group); T["src_mal"] = T.cell_id.map(cu.call) == "malignant"
T["src_myeloid"] = T.src_group.isin(["macrophage-like", "microglia-like"])
print("transcripts kept", len(T), T.feature_name.value_counts().to_dict(), flush=True)
os.makedirs(OUT)

# ---------------- A: sources ----------------
rows = []
for g in LIG:
    for p, d in cu.groupby("patient"):
        tot_wc = d[f"wc_{g}"].sum(); tot_nc = d[f"nc_{g}"].sum()
        for G_, e in d.groupby("group"):
            rows.append({"gene": g, "patient": p, "group": G_, "cells": len(e), "share_wholecell": e[f"wc_{g}"].sum() / tot_wc if tot_wc else np.nan,
                         "share_nucleus": e[f"nc_{g}"].sum() / tot_nc if tot_nc else np.nan, "detect_pct": 100 * (e[f"wc_{g}"] >= 1).mean(),
                         "mean_log1p_cp10k": np.log1p(e[f"wc_{g}"] / e.tot * 1e4).mean()})
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/A_sources_per_patient.tsv", sep="\t", index=False)
AS = A.groupby(["gene", "group"]).agg(share_median=("share_wholecell", "median"), share_nucleus_median=("share_nucleus", "median"),
                                       detect_pct_median=("detect_pct", "median"), patients=("patient", "nunique")).reset_index()
AS.to_csv(f"{OUT}/A_sources_summary.tsv", sep="\t", index=False)

# ---------------- B: exposure + neighbourhood covariates ----------------
LIGSETS = {"TGFB2_malignant": ("TGFB2", "src_mal"), "TGFB1_all": ("TGFB1", None), "TGFB1_myeloid": ("TGFB1", "src_myeloid"), "TGFB2_all": ("TGFB2", None),
           "TGFBI_other": ("TGFBI", None)}
for roi, d in cu.groupby("roi"):
    xy = d[["x_centroid", "y_centroid"]].values; idx = d.index; tr = cKDTree(xy)
    mal = (d.call == "malignant").values; mes = (d.state == "MES-like").values
    tr_roi = T[T.roi == roi]
    for r in RADII:
        area = np.pi * r ** 2 * 1e-6
        nb = tr.query_ball_point(xy, r=r); n_other = np.array([len(b) - 1 for b in nb])
        cu.loc[idx, f"dens_r{int(r)}"] = n_other / area
        cu.loc[idx, f"fmal_r{int(r)}"] = [(mal[b].sum() - mal[i]) / max(len(b) - 1, 1) for i, b in enumerate(nb)]
        cu.loc[idx, f"fmes_r{int(r)}"] = [(mes[b].sum() - mes[i]) / max(len(b) - 1, 1) for i, b in enumerate(nb)]
        for name, (gene, flag) in LIGSETS.items():
            tt = tr_roi[tr_roi.feature_name == gene]
            if flag: tt = tt[tt[flag]]
            if len(tt) == 0: cu.loc[idx, f"exp_{name}_r{int(r)}"] = 0.0; continue
            txy = tt[["x_location", "y_location"]].values
            cnt = cKDTree(txy).query_ball_point(xy, r=r, return_length=True).astype(float)
            own_xy = d.loc[tt.cell_id, ["x_centroid", "y_centroid"]].values                     # subtract the cell's own transcripts inside r
            own_in = np.hypot(*(txy - own_xy).T) <= r
            own = pd.Series(own_in.astype(int), index=tt.cell_id.values).groupby(level=0).sum().reindex(idx).fillna(0).values
            cu.loc[idx, f"exp_{name}_r{int(r)}"] = (cnt - own) / area
    print("exposure done", roi, flush=True)
EXPS = [k for k in LIGSETS if k != "TGFBI_other"]
rows = []
for roi, d in cu.groupby("roi"):
    for name in EXPS:
        col = f"exp_{name}_r50"; med_all = d[col].median()
        for G_, e in d.groupby("group"):
            rows.append({"roi": roi, "patient": d.patient.iloc[0], "side": d.side.iloc[0], "exposure": name, "group": G_, "cells": len(e),
                         "median": e[col].median(), "mean": e[col].mean(), "roi_median_all": med_all,
                         "ratio_to_roi_median": e[col].median() / med_all if med_all > 0 else np.nan,
                         "ratio_mean_to_roi_mean": e[col].mean() / d[col].mean() if d[col].mean() > 0 else np.nan})
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/B_exposure_by_group_roi.tsv", sep="\t", index=False)
BS = B[B.cells >= 20].groupby(["exposure", "group"]).agg(rois=("roi", "size"), ratio_mean_median_over_rois=("ratio_mean_to_roi_mean", "median"),
                                                          rois_ratio_mean_gt1=("ratio_mean_to_roi_mean", lambda v: int((v > 1).sum()))).reset_index()
BS.to_csv(f"{OUT}/B_exposure_summary.tsv", sep="\t", index=False)
mac = cu[cu.group == "macrophage-like"]; rows = []
for r in RADII:
    for name in EXPS:
        col = f"exp_{name}_r{int(r)}"; per = mac.groupby(["patient", "side"]).agg(n=(col, "size"), med=(col, "median"), mean=(col, "mean")).reset_index()
        pv = per[per.n >= 20].pivot(index="patient", columns="side", values="mean").dropna()
        w = wilcoxon(pv.Core, pv.Edge) if len(pv) >= 5 else None
        rows.append({"radius": r, "exposure": name, "patients": len(pv), "core_mean_median": pv.Core.median() if len(pv) else np.nan,
                     "edge_mean_median": pv.Edge.median() if len(pv) else np.nan, "patients_core_gt_edge": int((pv.Core > pv.Edge).sum()),
                     "wilcoxon_p": w.pvalue if w else np.nan, "per_patient": json.dumps({k: [round(a, 1), round(b, 1)] for k, a, b in zip(pv.index, pv.Core, pv.Edge)})})
BCE = pd.DataFrame(rows); BCE.to_csv(f"{OUT}/B_macrophage_core_vs_edge.tsv", sep="\t", index=False)

# ---------------- C: macrophage response / proliferation ----------------
ROIS_C = mac.roi.value_counts()[lambda v: v >= 100].index.tolist()
def fit(d, y, pred, r, linear=False, nucleus=False, extra=()):
    d = d.copy(); col = f"exp_{pred}_r{int(r)}"
    d["z"] = d.groupby("roi")[col].transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else 0.0)
    d["logtot"] = np.log1p(d.nuc_tot if nucleus else d.tot)
    cov = ["z", "logtot", f"fmal_r{int(r)}", f"fmes_r{int(r)}", f"dens_r{int(r)}"] + list(extra)
    X = d[cov].astype(float); X = (X - X.mean()) / X.std().replace(0, 1); X["z"] = d["z"]          # z stays in within-ROI SD units
    if d.roi.nunique() > 1: X = X.join(pd.get_dummies(d.roi, prefix="roi", drop_first=True).astype(float))
    X = sm.add_constant(X, has_constant="add")
    try:
        m = (sm.OLS(d[y], X) if linear else sm.Logit(d[y], X)).fit(disp=0, maxiter=200)
        b, se = m.params["z"], m.bse["z"]; return {"est": b if linear else np.exp(b), "lo": b - 1.96 * se if linear else np.exp(b - 1.96 * se),
                                                    "hi": b + 1.96 * se if linear else np.exp(b + 1.96 * se), "p": m.pvalues["z"], "n": len(d), "events": int(d[y].sum()) if not linear else np.nan}
    except Exception as e:
        return {"est": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": len(d), "events": np.nan, "error": str(e)[:80]}
mc = mac[mac.roi.isin(ROIS_C)].copy()
mc["y_tgfbi"] = (mc.wc_TGFBI >= 1).astype(int); mc["y_prolif"] = ((mc.wc_MKI67 >= 1) | (mc.wc_TOP2A >= 1)).astype(int)
mc["y_tgfbi_expr"] = np.log1p(mc.wc_TGFBI / mc.tot * 1e4)
mc["yn_tgfbi"] = (mc.nc_TGFBI >= 1).astype(int); mc["yn_prolif"] = ((mc.nc_MKI67 >= 1) | (mc.nc_TOP2A >= 1)).astype(int)
mc["yn_tgfbi_expr"] = np.log1p(mc.nc_TGFBI / mc.nuc_tot.clip(lower=1) * 1e4)
OUTC = {"TGFBI detected": ("y_tgfbi", False), "proliferating (MKI67|TOP2A)": ("y_prolif", False), "TGFBI log1p CP10k": ("y_tgfbi_expr", True)}
rows = []
for pred in ("TGFB2_malignant", "TGFB1_all"):
    for oname, (y, lin) in OUTC.items():
        for variant, kw, dd in (("main r50", dict(r=50.0), mc), ("r30", dict(r=30.0), mc), ("r100", dict(r=100.0), mc),
                                ("+ local TGFBI of other cells", dict(r=50.0, extra=("exp_TGFBI_other_r50",)), mc),
                                ("nucleus-only outcome", dict(r=50.0, nucleus=True), mc[mc.nuc_tot >= 10])):
            yy = y if variant != "nucleus-only outcome" else "yn" + y[1:]
            rows.append({"predictor": pred, "outcome": oname, "variant": variant, "roi": "pooled", **fit(dd, yy, pred, linear=lin, **kw)})
        for roi in ROIS_C:
            rows.append({"predictor": pred, "outcome": oname, "variant": "main r50", "roi": roi, **fit(mc[mc.roi == roi], y, pred, 50.0, linear=lin)})
CR = pd.DataFrame(rows); CR.to_csv(f"{OUT}/C_macrophage_models.tsv", sep="\t", index=False)
rows = []
for g in SEC:
    mc[f"y_{g}"] = (mc[f"wc_{g}"] >= 1).astype(int)
    for pred in ("TGFB2_malignant", "TGFB1_all"):
        rows.append({"gene": g, "predictor": pred, "detect_pct": 100 * mc[f"y_{g}"].mean(), **fit(mc, f"y_{g}", pred, 50.0)})
CS = pd.DataFrame(rows); CS.to_csv(f"{OUT}/C_secondary_genes_descriptive.tsv", sep="\t", index=False)

# ---------------- D: macrophage vs microglia (limited) ----------------
my = cu[cu.group.isin(["macrophage-like", "microglia-like"])]
cnt = my.groupby(["roi", "group"]).size().unstack(fill_value=0); ROIS_D = cnt.index[(cnt["macrophage-like"] >= 30) & (cnt["microglia-like"] >= 30)].tolist()
rows = []
for roi in ROIS_D:
    d = my[my.roi == roi]
    for name in EXPS:
        col = f"exp_{name}_r50"; a = d[d.group == "macrophage-like"][col]; b = d[d.group == "microglia-like"][col]
        rows.append({"roi": roi, "exposure": name, "n_mac": len(a), "n_mg": len(b), "mean_mac": a.mean(), "mean_mg": b.mean(), "median_mac": a.median(), "median_mg": b.median()})
DE = pd.DataFrame(rows)
dd = my[my.roi.isin(ROIS_D)].copy(); dd["is_mac"] = (dd.group == "macrophage-like").astype(float)
dd["y_tgfbi"] = (dd.wc_TGFBI >= 1).astype(int); dd["y_prolif"] = ((dd.wc_MKI67 >= 1) | (dd.wc_TOP2A >= 1)).astype(int)
rows = []
for pred in ("TGFB2_malignant", "TGFB1_all"):
    col = f"exp_{pred}_r50"; dd["z"] = dd.groupby("roi")[col].transform(lambda v: (v - v.mean()) / v.std() if v.std() > 0 else 0.0)
    for y in ("y_tgfbi", "y_prolif"):
        X = dd[["z", "is_mac"]].copy(); X["z_x_mac"] = X.z * X.is_mac
        cv = dd[["fmal_r50", "fmes_r50", "dens_r50"]].astype(float); cv["logtot"] = np.log1p(dd.tot); X = X.join((cv - cv.mean()) / cv.std())
        X = X.join(pd.get_dummies(dd.roi, prefix="roi", drop_first=True).astype(float)); X = sm.add_constant(X)
        m = sm.Logit(dd[y], X).fit(disp=0, maxiter=200)
        rows.append({"predictor": pred, "outcome": y, "OR_exposure_microglia": np.exp(m.params["z"]), "OR_exposure_macrophage": np.exp(m.params["z"] + m.params["z_x_mac"]),
                     "interaction_OR": np.exp(m.params["z_x_mac"]), "interaction_p": m.pvalues["z_x_mac"], "n": len(dd)})
DI = pd.DataFrame(rows)
DE.to_csv(f"{OUT}/D_exposure_mac_vs_microglia.tsv", sep="\t", index=False); DI.to_csv(f"{OUT}/D_interaction.tsv", sep="\t", index=False)

# ---------------- F: survival (descriptive) ----------------
F = mac.groupby("patient").agg(macrophages=("tot", "size"), exp_TGFB2_malignant_mean=("exp_TGFB2_malignant_r50", "mean"), exp_TGFB1_all_mean=("exp_TGFB1_all_r50", "mean")).reset_index()
F["OS_years"] = F.patient.map(OS); F.to_csv(f"{OUT}/F_patient_exposure_os.tsv", sep="\t", index=False)

keep_cols = ["patient", "roi", "side", "call", "group", "unit", "tot", "nuc_tot"] + [c for c in cu.columns if c.startswith(("wc_", "nc_", "exp_", "fmal_", "fmes_", "dens_"))]
cu[keep_cols].to_csv(f"{OUT}/cells.tsv.gz", sep="\t", compression="gzip")
json.dump({"step": "TGF-beta spatial v1", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": sha(__file__), "radii": RADII, "qv_min": QV, "rois_C": ROIS_C, "rois_D": ROIS_D}, open(f"{OUT}/manifest.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(AS.round(3).to_string(index=False)); print(BS.round(2).to_string(index=False)); print(BCE.drop(columns="per_patient").round(3).to_string(index=False))
print(CR[CR.roi == "pooled"].round(3).to_string(index=False)); print(CS.round(3).to_string(index=False)); print(DE.round(1).to_string(index=False)); print(DI.round(3).to_string(index=False)); print(F.round(2).to_string(index=False))
