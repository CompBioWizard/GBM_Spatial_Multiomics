"""Tests whether the foundation-model embedding adds anything beyond simple nucleus morphometry.
Labels fixed; same untrained methods as the original findings, only the cell representation changes.  Analysis rules were fixed before the run.
Representations (all 53,194 nucleus-only cells):
  E  UNI2-h nucleus-only embedding, ROI-centred (as the original findings)
  M  morphometry, 9 features from CellViT contours (state_morphology_20261006/B_morphometry_cells.tsv.gz): log area, log perimeter, log major,
     log minor, circularity, eccentricity, solidity, haematoxylin mean and SD; z-scored over all cells, then ROI-centred
  R  E with M linearly regressed out (per embedding dimension, OLS on the 9 ROI-centred z features + intercept, all cells) - what the
     embedding carries beyond linear morphometry
Finding 1 (malignancy, unit level): rule of threshold_stability_20261006 (20 anchors without neurons, prototypes = anchor means, unit vector =
  mean of its cells, cosine, class-normalised log-mean-exp T = 10; cut-offs M0 = midpoint of anchor leave-one-out class medians, M5 = class
  means).  Balanced accuracy on the 115 test units, all / Core-dominant / Edge-dominant (main_region of analysis_v1).  E must reproduce
  86.29 % (M0) and 84.8 % (M5).
Finding 4 (state similarity): malignant units with >= 20 cells; mean cosine between units of state i and j from different patients (as
  state_morphology A2).  Summary: same-state minus different-state mean (AC/MES/OPC only, NPC reported separately).
Linkage: R2 of each morphometry feature from the embedding (OLS on PCA 30 of the ROI-centred embedding; 30 predictors, 53k cells).
Output: this folder, 01_*.tsv.  The project root is read from the environment variable GBM_ROOT."""
import os
import glob, zlib
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from scipy.special import logsumexp
from sklearn.decomposition import PCA
HERE = Path(__file__).resolve().parent; ROOT = Path(os.environ["GBM_ROOT"]); PIPE = ROOT / "gbm/pipeline"
NEUR = {"C11_r0.6_R4", "C11_r0.6_R5"}
LINEAGE = {"C7_r0.8_R0", "C7_r0.8_R4", "C6_r0.8_R3", "C20_r0.8_R4", "C12_r0.8_R4", "C21_r0.8_R0", "C14_r0.8_R3", "C11_r0.6_R3", "C11_r0.6_R6"}
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
En = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(PIPE / "he_nucleus_embed/output/UNI2-h_nucleus_tissue/chunks/*/*/emb.parquet")))]).set_index("cell_id")
ec = [c for c in En.columns if c.startswith("e")]; cells = En.index; roi = En.spot_id.values
def roi_centre(A):
    A = A.copy()
    for r in np.unique(roi): A[roi == r] -= A[roi == r].mean(0)
    return A
E = roi_centre(En[ec].to_numpy(np.float64))
Mo = pd.read_csv(PIPE / "he_nucleus_embed/explore/state_morphology_20261006/B_morphometry_cells.tsv.gz", sep="\t", index_col=0).loc[cells]
MF = pd.DataFrame({"log_area": np.log(Mo.area_um2), "log_perimeter": np.log(Mo.perimeter_um), "log_major": np.log(Mo.major_um), "log_minor": np.log(Mo.minor_um),
                   "circularity": Mo.circularity, "eccentricity": Mo.eccentricity, "solidity": Mo.solidity, "hema_mean": Mo.hema_mean, "hema_sd": Mo.hema_sd}, index=cells)
assert np.isfinite(MF.to_numpy()).all()
Mz = roi_centre(((MF - MF.mean()) / MF.std()).to_numpy())
D = np.column_stack([np.ones(len(Mz)), Mz]); beta = np.linalg.lstsq(D, E, rcond=None)[0]; Rres = E - D @ beta
print("share of embedding variance explained linearly by morphometry:", round(1 - (Rres ** 2).sum() / (E ** 2).sum(), 4), flush=True)
REP = {"E embedding": E, "M morphometry": Mz, "R embedding minus morphometry": Rres}
obs = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad", backed="r").obs.loc[cells, ["unit", "annotation"]].astype(str); unit, ann = obs.unit.values, obs.annotation.values
F = pd.read_csv(PIPE / "review/frozen/v1/units.tsv", sep="\t", keep_default_na=False).set_index("unit")
UL = pd.read_csv(PIPE / "he_nucleus_embed/output/analysis_v1/unit_level_all_anchors.tsv", sep="\t", index_col=0)
train_units = set(UL.index[UL.is_anchor.astype(bool)]); test_units = sorted(set(UL.index) - train_units)
neuron_train = {u for u in train_units if F.loc[u, "lineage_major"] == "neuron"}
dec = pd.read_csv(PIPE / "review/anchor_decisions.tsv", sep="\t"); cand = pd.read_csv(PIPE / "review/anchor_candidates.tsv", sep="\t").set_index("unit")
anc = pd.Series(index=cells, dtype=object)
for a in dec[dec["decision(confirmed/dropped)"] == "confirmed"].unit:
    r = cand.loc[a]; L = pd.read_csv(PIPE / f"subcluster/local/C{r.parent}/labels.tsv.gz", sep="\t", index_col=0)
    ids = L.index[L[f"main_r{str(r.resolution).replace('.', '_')}"] == r.subcluster]; anc[ids[ids.isin(cells)]] = a
anc = anc.values
keep = pd.notna(anc) & np.isin(unit, list(train_units)) & ~np.isin(unit, list(neuron_train)) & ~np.isin(anc, list(NEUR))
A_ALL = sorted(set(anc[keep])); assert len(A_ALL) == 20; ylab = np.array([int(a not in LINEAGE) for a in A_ALL])
Y = np.array([int(F.loc[u, "call"] == "malignant") for u in test_units]); REG = UL.loc[test_units, "main_region"].values
grp = pd.DataFrame({"a": anc[np.flatnonzero(keep)], "u": unit[np.flatnonzero(keep)], "i": np.flatnonzero(keep)})
lme = lambda c, y, T=10.0: (logsumexp(T * c[:, y == 1], axis=1) - np.log((y == 1).sum()) - logsumexp(T * c[:, y == 0], axis=1) + np.log((y == 0).sum())) / T
def ba(pred, y): return 100 * 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())
rows, units_out = [], {}
for name, X in REP.items():
    SUM = {k: (X[g.i.values].sum(0), len(g)) for k, g in grp.groupby(["a", "u"])}
    def proto(a, excl=frozenset()):
        s = [v for (aa, uu), v in SUM.items() if aa == a and uu not in excl]; return nrm(sum(x for x, _ in s) / sum(n for _, n in s)) if s else None
    P = np.array([proto(a) for a in A_ALL]); Q = np.array([nrm(X[unit == u].mean(0)) for u in test_units]); s = lme(Q @ P.T, ylab)
    loo = []
    for k, a in enumerate(A_ALL):
        own = grp[grp.a == a]; tch = frozenset(own.u); idx = [j for j, b in enumerate(A_ALL) if b != a and proto(b, tch) is not None]
        Rp = np.array([proto(A_ALL[j], tch) for j in idx]); loo.append(float(lme(nrm(X[own.i.values].mean(0))[None, :] @ Rp.T, ylab[idx])[0]))
    loo = np.array(loo); cut = {"M0": (np.median(loo[ylab == 1]) + np.median(loo[ylab == 0])) / 2, "M5": (loo[ylab == 1].mean() + loo[ylab == 0].mean()) / 2}
    # rank separation without a cut-off: share of malignant-nonmalignant test pairs ordered correctly (reported only as a secondary number)
    order_ok = (s[Y == 1][:, None] > s[Y == 0][None, :]).mean() * 100
    for m, c in cut.items():
        p = s > c; r = {"representation": name, "cutoff": m, "cut_value": c, "BA_all": ba(p, Y), "pairs_ordered_pct": order_ok,
                        "malignant_correct": f"{int(p[Y == 1].sum())}/{int((Y == 1).sum())}", "nonmalignant_correct": f"{int((~p[Y == 0]).sum())}/{int((Y == 0).sum())}"}
        for g in ("Core-dominant", "Edge-dominant"): r[f"BA_{g}"] = ba(p[REG == g], Y[REG == g])
        rows.append(r)
    units_out[name] = pd.Series(s, index=test_units)
    print(name, "done", flush=True)
T1 = pd.DataFrame(rows); T1.to_csv(HERE / "01_malignancy.tsv", sep="\t", index=False, float_format="%.4f")
U1 = pd.DataFrame(units_out).assign(call=["malignant" if y else "non-malignant" for y in Y], region=REG); U1.to_csv(HERE / "01_malignancy_unit_scores.tsv", sep="\t", float_format="%.4f")
# finding 4
STATES = ["AC-like", "MES-like", "NPC-like", "OPC-like"]
mal_units = [u for u in F.index[F.call == "malignant"] if (unit == u).sum() >= 20]
ust = {u: pd.Series(ann[unit == u]).mode().iloc[0] for u in mal_units}; upat = {u: F.loc[u, "main_patient"] for u in mal_units}
rows = []
for name, X in REP.items():
    UV = {u: nrm(X[unit == u].mean(0)) for u in mal_units}
    for i in STATES:
        for j in STATES:
            v = [float(UV[a] @ UV[b]) for a in mal_units for b in mal_units if a != b and ust[a] == i and ust[b] == j and upat[a] != upat[b]]
            rows.append({"representation": name, "state_i": i, "state_j": j, "mean_cos": np.mean(v)})
A2 = pd.DataFrame(rows); A2.to_csv(HERE / "01_state_similarity.tsv", sep="\t", index=False, float_format="%.4f")
S3 = ["AC-like", "MES-like", "OPC-like"]; summ = []
for name, d in A2.groupby("representation", sort=False):
    m = d.set_index(["state_i", "state_j"]).mean_cos
    same = np.mean([m[(s, s)] for s in S3]); diff = np.mean([m[(a, b)] for a in S3 for b in S3 if a != b])
    summ.append({"representation": name, "same_state_AC_MES_OPC": same, "different_state_AC_MES_OPC": diff, "same_minus_different": diff * 0 + same - diff,
                 "AC_OPC": m[("AC-like", "OPC-like")], "AC_AC": m[("AC-like", "AC-like")], "OPC_OPC": m[("OPC-like", "OPC-like")], "MES_MES": m[("MES-like", "MES-like")],
                 "NPC_NPC": m[("NPC-like", "NPC-like")], "NPC_vs_AC_MES_OPC": np.mean([m[("NPC-like", s)] for s in S3])})
S4 = pd.DataFrame(summ); S4.to_csv(HERE / "01_state_similarity_summary.tsv", sep="\t", index=False, float_format="%.4f")
# linkage
Z = PCA(30, random_state=20261006).fit_transform(E); Dz = np.column_stack([np.ones(len(Z)), Z]); L = {}
for k, col in enumerate(MF.columns):
    y = Mz[:, k]; res = y - Dz @ np.linalg.lstsq(Dz, y, rcond=None)[0]; L[col] = 1 - res.var() / y.var()
L = pd.Series(L, name="R2_from_embedding_PCA30"); L.to_csv(HERE / "01_morphometry_from_embedding.tsv", sep="\t", float_format="%.4f")
pd.set_option("display.width", 250)
print(T1.round(3).to_string(index=False)); print(S4.round(4).to_string(index=False)); print(L.round(3).to_string())
for name in REP: print(name); print(A2[A2.representation == name].pivot(index="state_i", columns="state_j", values="mean_cos").round(3).to_string())
