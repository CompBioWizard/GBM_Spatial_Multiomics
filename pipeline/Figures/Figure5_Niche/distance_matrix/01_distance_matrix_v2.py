#!/usr/bin/env python3
"""Distance-based tumour-state x non-tumour neighbourhood matrix (rules written before running).

Cells: all non-QC cells of the three cohorts (145,637).  For each tumour cell of the four states, the cells of seven non-tumour target types
within 50 um are counted (the cell itself excluded).
Per patient, log2 ratio of state s vs the other three states together, at two levels: a = ROIs pooled per patient; b = within ROI (Core / Edge),
then averaged per patient and region.  Count metric: log2((mean count_s + 0.05) / (mean count_other + 0.05)); share metric (sensitivity):
share of neighbours, pseudocount 0.001.  A patient value needs >= 20 tumour cells in each group, >= 10 target neighbours in total, and >= 5
distinct target cells within 50 um of the compared tumour cells (state s and the other states together) in its unit (patient for level a,
ROI for level b).
Matrix cell: median log2 ratio across patients; consistent = >= 5 patients with <= 1 in the opposite direction (Astrocytoma: 3 of 3,
descriptive); shown only with >= 3 evaluable patients (Astrocytoma: 3), otherwise white with "NA".  Wilcoxon signed-rank P (>= 5 patients)
with BH correction within each metric, level and cohort is reported in the table.
Output: output/v2/ (refuses to overwrite), including v1_vs_v2.tsv: the matrix cells whose call or patient count differ from the same
analysis without the distinct-target and evaluable-patient rules (output/v1)."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages
B = Path(__file__).resolve().parent; ROOT = B.parents[2]; OUT = B / "output/v2"; OUT.mkdir(parents=True, exist_ok=False)
SOURCES = {"GBM": ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad", "AA": ROOT / "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
           "Oligo": ROOT / "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad"}
MAPF = ROOT / "Figures/Glioma_Proportions/data/display_mapping.tsv"
STATES = ["AC-like", "OPC-like", "NPC-like", "MES-like"]
TARGETS = ["Macrophage-like", "Microglia-like", "Vascular", "Fibroblast/stromal", "Oligodendrocyte", "Astrocyte-lineage", "Neuron"]
R, MIN, MINT, EPS_N, EPS_S, MIN_DISTINCT, MIN_PAT = 50.0, 20, 10, 0.05, 0.001, 5, 3
SUP = {}   # (cohort, roi, target) -> distinct target cells within 50 um of any 4-state tumour cell
mapper = {(r.cohort, r.original_lineage): r.display_category for r in pd.read_csv(MAPF, sep="\t").itertuples()}
cells = []
for coh, path in SOURCES.items():
    o = ad.read_h5ad(path, backed="r").obs[["sample", "patient", "region", "call", "state", "lineage", "x_centroid", "y_centroid"]].copy()
    for c in ["sample", "patient", "region", "call", "state", "lineage"]: o[c] = o[c].astype(str)
    o = o[o.call != "Low-RNA (QC)"].copy(); o["cohort"] = coh
    o["cat"] = ["Tumor" if r.call == "malignant" else mapper[(coh, r.lineage)] for r in o.itertuples()]
    cells.append(o)
O = pd.concat(cells); assert len(O) == 145637, len(O)
CATS = sorted(O.cat.unique()); code = {c: i for i, c in enumerate(CATS)}
rows = []
for (coh, roi), q in O.groupby(["cohort", "sample"]):
    xy = q[["x_centroid", "y_centroid"]].to_numpy(float); cc = q.cat.map(code).to_numpy()
    ti = np.flatnonzero((q.cat == "Tumor").to_numpy() & q.state.isin(STATES).to_numpy())
    if len(ti) == 0: continue
    nb = cKDTree(xy).query_ball_point(xy[ti], R)
    rr = np.repeat(np.arange(len(ti)), [len(x) for x in nb]); cl = np.concatenate([np.asarray(x, int) for x in nb])
    keep = cl != ti[rr]; rr, cl = rr[keep], cl[keep]                                     # drop the cell itself
    for t in TARGETS: SUP[(coh, roi, t)] = int(np.unique(cl[cc[cl] == code[t]]).size)       # distinct target cells near the compared tumour cells
    M = sp.coo_matrix((np.ones(len(rr)), (rr, cc[cl])), shape=(len(ti), len(CATS))).toarray()
    d = pd.DataFrame(M[:, [code[t] for t in TARGETS]], columns=TARGETS); d["n_all"] = M.sum(1)
    d["cohort"] = coh; d["roi"] = roi; d["patient"] = q.patient.iloc[0]; d["region"] = q.region.iloc[0]; d["state"] = q.state.to_numpy()[ti]
    rows.append(d)
C = pd.concat(rows, ignore_index=True); C.to_csv(OUT / "tumour_cell_counts.tsv.gz", sep="\t", index=False)
def lr(d, s, t, metric):
    a, b = d[d.state == s], d[(d.state != s)]
    if len(a) < MIN or len(b) < MIN or (a[t].sum() + b[t].sum()) < MINT: return np.nan
    if sum(SUP[(d.cohort.iloc[0], r, t)] for r in d.roi.unique()) < MIN_DISTINCT: return np.nan
    if metric == "count": return float(np.log2((a[t].mean() + EPS_N) / (b[t].mean() + EPS_N)))
    a, b = a[a.n_all > 0], b[b.n_all > 0]
    return float(np.log2(((a[t] / a.n_all).mean() + EPS_S) / ((b[t] / b.n_all).mean() + EPS_S)))
P = []
for metric in ["count", "share"]:
    for (coh, p), d in C.groupby(["cohort", "patient"]):                     # a: region level
        for s in STATES:
            for t in TARGETS: P.append(dict(metric=metric, level="a_region", cohort=coh, patient=p, region="All", state=s, target=t, log2r=lr(d, s, t, metric)))
    for (coh, p, roi), d in C.groupby(["cohort", "patient", "roi"]):        # b: within ROI
        for s in STATES:
            for t in TARGETS: P.append(dict(metric=metric, level="b_roi", cohort=coh, patient=p, roi=roi, region=d.region.iloc[0], state=s, target=t, log2r=lr(d, s, t, metric)))
P = pd.DataFrame(P); P.to_csv(OUT / "per_patient_or_roi.tsv", sep="\t", index=False)
Pb = P[P.level == "b_roi"].dropna(subset=["log2r"]).groupby(["metric", "level", "cohort", "patient", "region", "state", "target"], as_index=False).log2r.mean()
Pa = P[P.level == "a_region"].dropna(subset=["log2r"])[["metric", "level", "cohort", "patient", "region", "state", "target", "log2r"]]
PP = pd.concat([Pa, Pb]); PP.to_csv(OUT / "per_patient.tsv", sep="\t", index=False)
S = []
for (metric, level, coh, reg, s, t), d in PP.groupby(["metric", "level", "cohort", "region", "state", "target"]):
    x = d.log2r.to_numpy(); n = len(x); med = float(np.median(x)); npos, nneg = int((x > 0).sum()), int((x < 0).sum())
    opp = nneg if med > 0 else npos if med < 0 else n
    cons = (n == 3 and (npos == 3 or nneg == 3)) if coh == "AA" else (n >= 5 and opp <= 1 and med != 0)
    shown = n >= MIN_PAT if coh != "AA" else n == 3   # fewer evaluable patients -> NA
    pw = wilcoxon(x).pvalue if n >= 5 and np.any(x != 0) else np.nan
    S.append(dict(metric=metric, level=level, cohort=coh, region=reg, state=s, target=t, n_patients=n, median_log2r=med, n_pos=npos, n_neg=nneg, consistent=bool(cons), shown=bool(shown),
                  p_wilcoxon=pw, patients=";".join(d.patient)))
S = pd.DataFrame(S); S["q_bh"] = np.nan
for k, g in S.groupby(["metric", "level", "cohort"]):
    u = g.p_wilcoxon.notna()
    if u.any(): S.loc[g.index[u], "q_bh"] = multipletests(g.loc[u, "p_wilcoxon"], method="fdr_bh")[1]
S.to_csv(OUT / "matrix_cells.tsv", sep="\t", index=False)
# ---------------- draft matrices
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42})
COH = {"GBM": ("Glioblastoma", "#333333"), "AA": ("Astrocytoma", "#d4a017"), "Oligo": ("Oligodendroglioma", "#2a9d8f")}
TL = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "Vascular": "Vascular", "Fibroblast/stromal": "Fibroblast", "Oligodendrocyte": "Oligodendrocyte",
      "Astrocyte-lineage": "Astrocyte", "Neuron": "Neuron"}
cmap, norm = plt.cm.PRGn, TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1)
def draw(metric, level, title):
    regs = ["All"] if level == "a_region" else ["Core", "Edge"]; TW = 6.0 if level == "a_region" else 4.0; TH, SG, CG, X0 = 4.0, .6, 3.0, 22.0
    W = max(X0 + 3 * (4 * len(regs) * TW + 3 * SG) + 2 * CG + 4, 150.0); H = 62.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4)); L = fig.add_axes([0, 0, 1, 1]); L.set_xlim(0, W); L.set_ylim(0, H); L.axis("off")
    L.text(1.5, H - 3, title, fontsize=7, weight="bold", va="center"); gtop = H - 18.0; x = X0
    for coh in ["GBM", "AA", "Oligo"]:
        x0 = x
        for s in STATES:
            for reg in regs:
                if reg == regs[0]: L.text(x + TW * len(regs) / 2, gtop + 4.6, s.replace("-like", ""), ha="center", va="bottom", fontsize=6, weight="bold")
                if len(regs) > 1: L.text(x + TW / 2, gtop + .8, reg[0], ha="center", va="bottom", fontsize=6)
                for i, t in enumerate(TARGETS):
                    yy = gtop - (i + 1) * TH; r_ = S[(S.metric == metric) & (S.level == level) & (S.cohort == coh) & (S.region == reg) & (S.state == s) & (S.target == t)]
                    if r_.empty or not bool(r_.iloc[0].shown):
                        L.add_patch(plt.Rectangle((x + .3, yy + .3), TW - .6, TH - .6, facecolor="white", edgecolor="#bdbdbd", lw=.35))
                        L.text(x + TW / 2, yy + TH / 2, "NA", ha="center", va="center", fontsize=6); continue
                    r_ = r_.iloc[0]; fc = np.array(cmap(norm(np.clip(r_.median_log2r, -1, 1)))[:3])
                    if not r_.consistent: fc = fc * .5 + .5
                    L.add_patch(plt.Rectangle((x, yy), TW, TH, facecolor=fc, edgecolor="white", lw=.35))
                    if not r_.consistent: L.scatter([x + TW / 2], [yy + TH / 2], s=1.6, color="black", lw=0)
                x += TW
            x += SG
        x -= SG; L.plot([x0 + .2, x - .2], [gtop + 9.5, gtop + 9.5], color=COH[coh][1], lw=1.0); L.text((x0 + x) / 2, gtop + 10.0, COH[coh][0], ha="center", va="bottom", fontsize=6.5, weight="bold")
        x += CG
    for i, t in enumerate(TARGETS): L.text(X0 - .8, gtop - (i + .5) * TH, TL[t], ha="right", va="center", fontsize=6)
    gb = gtop - len(TARGETS) * TH; cb = fig.add_axes([X0 / W, (gb - 6) / H, 18 / W, 1.6 / H]); cb.imshow(np.linspace(-1, 1, 256)[None, :], aspect="auto", cmap=cmap, norm=norm, extent=[-1, 1, 0, 1])
    cb.set_yticks([]); cb.set_xticks([-1, 0, 1]); cb.set_xticklabels(["≤−1", "0", "≥1"]); cb.tick_params(labelsize=6, length=1, pad=.6)
    L.text(X0 + 20, gb - 5.2, "median log2 ratio, state vs other tumour states (" + ("cells within 50 µm" if metric == "count" else "share of neighbours within 50 µm") + ")", fontsize=6, va="center")
    L.text(X0 + 20, gb - 8.6, "full colour: consistent (≥ 5 patients, ≤ 1 opposite; Astrocytoma 3/3, descriptive)", fontsize=6, va="center")
    L.text(X0 + 20, gb - 11.6, "lighter with dot: not consistent; NA: < 3 evaluable patients (each needs \u2265 5 distinct target cells)", fontsize=6, va="center")
    return fig
with PdfPages(OUT / "matrices_draft.pdf") as pdf:
    for metric, level, title in [("count", "a_region", "a  Region level (ROIs pooled per patient): cell counts within 50 µm"),
                                 ("count", "b_roi", "b  Within ROI (Core / Edge): cell counts within 50 µm"),
                                 ("share", "a_region", "Sensitivity, region level: share of neighbours"), ("share", "b_roi", "Sensitivity, within ROI: share of neighbours")]:
        f = draw(metric, level, title); pdf.savefig(f); f.savefig(OUT / f"matrix_{metric}_{level}.png", dpi=300); plt.close(f)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
json.dump({"inputs": {str(p): sha(p) for p in [*SOURCES.values(), MAPF, Path(__file__)]}, "non_qc_cells": int(len(O))}, open(OUT / "RUN.json", "w"), indent=1)
pd.DataFrame([dict(cohort=k[0], roi=k[1], target=k[2], distinct_targets=v) for k, v in SUP.items()]).to_csv(OUT / "distinct_targets_by_roi.tsv", sep="\t", index=False)
V1 = pd.read_csv(B / "output/v1/matrix_cells.tsv", sep="\t"); kk = ["metric", "level", "cohort", "region", "state", "target"]
VV = V1[kk + ["n_patients", "consistent", "median_log2r"]].merge(S[kk + ["n_patients", "consistent", "shown", "median_log2r"]], on=kk, how="outer", suffixes=("_v1", "_v2"))
VV["consistent_v2"] = VV.consistent_v2.fillna(False).astype(bool); VV["shown"] = VV.shown.fillna(False).astype(bool)
VV[(VV.consistent_v1 != VV.consistent_v2) | (VV.n_patients_v1 != VV.n_patients_v2)].to_csv(OUT / "v1_vs_v2.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print(S[(S.metric == "count") & S.consistent].sort_values(["level", "cohort", "region", "state"])[["level", "cohort", "region", "state", "target", "n_patients", "n_pos", "n_neg", "median_log2r"]].round(2).to_string(index=False))
print(S.groupby(["metric", "level", "cohort"]).agg(consistent=("consistent", "sum"), shown=("shown", "sum"), cells=("shown", "size")).to_string())
c1 = VV[VV.metric == "count"]; print("count metric: consistent v1", int(c1.consistent_v1.sum()), "-> v2", int(c1.consistent_v2.sum()))
