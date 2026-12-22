#!/usr/bin/env python3
"""Analysis of the full nucleus-only embeddings, following analysis rules fixed before any full result was available.  No training, no selection.
Requires 02_verify.py to have passed (VERIFICATION.json passed = true).
Embedding (main): output/UNI2-h_nucleus_tissue, ROI-centred (minus the mean of all embedded cells of the ROI, Low-RNA included).
Pieces: unit x ROI with >= 20 cells (all cells, no sampling), Low-RNA units excluded; RNA call = the unit's call (mode); lineage type from the
  unit's annotation (mode).  Anchor pieces: confirmed anchor x ROI with >= 20 cells; groups: tumour; vascular (C7_R0, C7_R4, C6_R3); myeloid
  (C20_R4, C12_R4); T (C21_R0); normal brain (C14_R3, C11_R3 / R4 / R5 / R6); group centroid = normalised sum of the normalised anchor-piece
  centroids.
Main readout (pairwise): per region (Core, Edge) and non-tumour lineage L: malignant pieces correct if closer to the tumour group; pieces of
  lineage L correct if closer to the L group; references = anchor pieces of the same region from other patients; balanced = mean of the two.
Second readout (within-ROI ordering), operationalised before the results: per region and L, within each ROI, every (malignant piece, L piece)
  pair; score = cosine to the tumour group - cosine to the L group (same references as the main readout); share of pairs where the malignant
  piece has the higher score.
Sensitivity: S1 anchors of the same region from all patients (the scored unit's own cells removed from each anchor piece, >= 20 left);
  S2 anchors of the same ROI only (same removal; only where both groups exist); S3 original 16 um embedding (raw, not centred), main readout;
  S4 main readout after removing cells with clipped_fraction > 0.1 or dilated_window_fraction > 0.9 from pieces and anchor pieces.
Output: output/analysis_v1/ (pairwise.tsv, ordering.tsv, manifest.json); figure Figures/FM_enhance/drafts/F5_nucleus_pairwise_core_edge.png"""
import glob, json, hashlib, datetime, os
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; PIPE = ROOT / "gbm/pipeline"; EMB = HERE / "output/UNI2-h_nucleus_tissue"
OUT = HERE / "output/analysis_v1"; assert not OUT.exists(), "output exists: bump the version"
assert json.loads((EMB / "VERIFICATION.json").read_text())["passed"], "02_verify.py has not passed"
MIN = 20
FINE_A = {"C7_r0.8_R0": "vascular", "C7_r0.8_R4": "vascular", "C6_r0.8_R3": "fibroblast", "C20_r0.8_R4": "macrophage", "C12_r0.8_R4": "microglia", "C21_r0.8_R0": "T",
          "C14_r0.8_R3": "oligodendrocyte", "C11_r0.6_R3": "astrocyte", "C11_r0.6_R4": "neuron", "C11_r0.6_R5": "neuron", "C11_r0.6_R6": "OPC"}
GROUP = {"vascular": "vascular", "fibroblast": "vascular", "macrophage": "myeloid", "microglia": "myeloid", "T": "T", "oligodendrocyte": "normal brain",
         "astrocyte": "normal brain", "neuron": "normal brain", "OPC": "normal brain", "tumour": "tumour"}
FINE_P = {"macrophage-like": "macrophage", "microglia-like": "microglia", "vascular": "vascular", "fibroblast-like": "fibroblast", "T-like": "T", "oligodendrocyte": "oligodendrocyte",
          "neuron": "neuron", "normal astrocyte": "astrocyte", "normal OPC": "OPC"}
LS = ("vascular", "myeloid", "normal brain", "T")
# ---- data
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(EMB / "chunks/*/*/emb.parquet")))]).set_index("cell_id")
Q = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(EMB / "chunks/*/*/qc.parquet")))]).set_index("cell_id").loc[E.index]
o = ad.read_h5ad(PIPE / "annotate/output/v1/gbm_annotated.h5ad", backed="r").obs.loc[E.index, ["patient", "region", "sample", "unit", "annotation", "call"]].astype(str)
ec = [c for c in E.columns if c.startswith("e")]; XN = E[ec].to_numpy(np.float64); roi = o["sample"].values
for r in np.unique(roi): XN[roi == r] -= XN[roi == r].mean(0)
parts = []
for r in sorted(np.unique(roi)):
    for f in sorted(glob.glob(str(ROOT / f"embeddings/UNI2-h/16um/parts/{r}/*.parquet"))): d = pd.read_parquet(f); parts.append(d[d.cell_id.isin(E.index)])
E0 = pd.concat(parts).set_index("cell_id").loc[E.index, ec].to_numpy(np.float64)
dec = pd.read_csv(PIPE / "review/anchor_decisions.tsv", sep="\t"); cand = pd.read_csv(PIPE / "review/anchor_candidates.tsv", sep="\t").set_index("unit")
anc = dec[dec["decision(confirmed/dropped)"] == "confirmed"]; o["anchor"] = None
for a in anc.unit:
    r = cand.loc[a]; L = pd.read_csv(PIPE / f"subcluster/local/C{r.parent}/labels.tsv.gz", sep="\t", index_col=0)
    ids = L.index[L[f"main_r{str(r.resolution).replace('.', '_')}"] == r.subcluster]; o.loc[ids[ids.isin(o.index)], "anchor"] = a
assert o.anchor.nunique() == 22, o.anchor.nunique()
good = ~((Q.clipped_fraction > 0.1) | (Q.dilated_window_fraction > 0.9)).values
pos = np.arange(len(o)); nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
def build(keep):
    P = []
    for (u, r), g in o[keep & (o.annotation != "Low-RNA (QC)").values].groupby(["unit", "sample"]):
        if len(g) >= MIN:
            P.append({"unit": u, "roi": r, "patient": g.patient.iloc[0], "region": g.region.iloc[0], "call": g.call.mode().iloc[0],
                      "group": GROUP[FINE_P.get(g.annotation.mode().iloc[0], "tumour")], "idx": pos[o.index.get_indexer(g.index)]})
    A = []
    for (a, r), g in o[keep & o.anchor.notna().values].groupby(["anchor", "sample"]):
        if len(g) >= MIN: A.append({"anchor": a, "roi": r, "patient": g.patient.iloc[0], "region": g.region.iloc[0], "group": GROUP[FINE_A.get(a, "tumour")],
                                    "idx": pos[o.index.get_indexer(g.index)]})
    return pd.DataFrame(P), pd.DataFrame(A)
units = o.unit.values
def run(X, P, A, scheme):
    Cp = nrm(np.stack([X[i].mean(0) for i in P.idx]))
    Ca = nrm(np.stack([X[i].mean(0) for i in A.idx])) if scheme == "other patients" else None
    rows, ordr = [], []
    for reg in ("Core", "Edge"):
        for L in LS:
            res = {"t": [], "o": []}; sc = []
            for i in np.flatnonzero((P.region.values == reg) & ((P.call.values == "malignant") | (P.group.values == L))):
                p = P.iloc[i]
                if scheme == "other patients": ok = (A.region.values == reg) & (A.patient.values != p.patient)
                elif scheme == "all patients": ok = A.region.values == reg
                else: ok = A.roi.values == p.roi
                cents = {}
                for side, g in (("t", "tumour"), ("o", L)):
                    ks = np.flatnonzero(ok & (A.group.values == g))
                    if scheme == "other patients": vs = [Ca[k] for k in ks]
                    else:
                        vs = []
                        for k in ks:
                            ii = A.idx.iloc[k]; ii = ii[units[ii] != p.unit]
                            if len(ii) >= MIN: vs.append(nrm(X[ii].mean(0)))
                    if vs: cents[side] = nrm(np.sum(vs, 0))
                if len(cents) < 2: continue
                ct, co = float(Cp[i] @ cents["t"]), float(Cp[i] @ cents["o"]); mal = p.call == "malignant"
                if mal: res["t"].append(ct > co)
                elif p.group == L: res["o"].append(co > ct)
                else: continue
                sc.append((p.roi, mal, ct - co))
            n_t = int(((P.region == reg) & (P.call == "malignant")).sum()); n_o = int(((P.region == reg) & (P.call != "malignant") & (P.group == L)).sum())
            if res["t"] and res["o"]:
                rows.append({"scheme": scheme, "region": reg, "contrast": f"tumour vs {L}", "n_tumour": len(res["t"]), "n_other": len(res["o"]), "n_tumour_all": n_t, "n_other_all": n_o,
                             "tumour_ok": 100 * np.mean(res["t"]), "other_ok": 100 * np.mean(res["o"]), "balanced": 50 * (np.mean(res["t"]) + np.mean(res["o"]))})
            S = pd.DataFrame(sc, columns=["roi", "mal", "s"]); w = []
            for r, g in S.groupby("roi"):
                m, n = g[g.mal].s.values, g[~g.mal].s.values; w += [float(x > y) for x in m for y in n]
            if w: ordr.append({"scheme": scheme, "region": reg, "contrast": f"tumour vs {L}", "pairs": len(w), "malignant_higher_pct": 100 * np.mean(w)})
    return rows, ordr
allk = np.ones(len(o), bool); P, A = build(allk); Pg, Ag = build(good)
R, O_ = [], []
for name, X, PP, AA, scheme in (("main", XN, P, A, "other patients"), ("S1 all patients", XN, P, A, "all patients"), ("S2 same ROI only", XN, P, A, "same ROI only"),
                                ("S3 original 16 um", E0, P, A, "other patients"), ("S4 clipped / abnormal masks removed", XN, Pg, Ag, "other patients")):
    r_, o_ = run(X, PP, AA, scheme); R += [dict(x, analysis=name) for x in r_]; O_ += [dict(x, analysis=name) for x in o_]; print(name, "done", flush=True)
R, O_ = pd.DataFrame(R), pd.DataFrame(O_); OUT.mkdir(parents=True)
R.to_csv(OUT / "pairwise.tsv", sep="\t", index=False, float_format="%.1f"); O_.to_csv(OUT / "ordering.tsv", sep="\t", index=False, float_format="%.1f")
json.dump({"step": "03 pairwise lineage", "written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           "pieces": len(P), "anchor_pieces": len(A), "pieces_S4": len(Pg), "cells_removed_S4": int((~good).sum())}, open(OUT / "manifest.json", "w"), indent=1)
# figure: main vs original 16 um window, two classes per contrast
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 18, "font.family": "Arial"}); fig, ax = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
for a_, reg in zip(ax, ("Core", "Edge")):
    d = R[(R.region == reg) & R.analysis.isin(["main", "S3 original 16 um"])]; cons = [c for c in d.contrast.unique()]; xs = np.arange(len(cons)); w = 0.2
    for k, (an, col, lab) in enumerate((("S3 original 16 um", "#BDC3C7", "16 um window"), ("main", "#2C3E50", "nucleus only"))):
        q = d[d.analysis == an].set_index("contrast").reindex(cons)
        a_.bar(xs + (2 * k - 1.5) * w, q.tumour_ok, w, color=col, alpha=0.6, label=f"{lab}: tumour pieces"); a_.bar(xs + (2 * k - 0.5) * w, q.other_ok, w, color=col, hatch="//", edgecolor="w", label=f"{lab}: other lineage")
    a_.axhline(50, ls="--", c="r"); a_.set_xticks(xs); a_.set_xticklabels([c.replace("tumour vs ", "vs ") for c in cons]); a_.set_title(f"{reg} (anchors from other patients)"); a_.set_ylim(0, 100)
ax[0].set_ylabel("% pieces on the RNA side"); ax[1].legend(frameon=False, fontsize=13, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "Figures/FM_enhance/drafts/F5_nucleus_pairwise_core_edge.png", dpi=150)
pd.set_option("display.width", 250); print(R.round(0).to_string(index=False)); print(O_.round(0).to_string(index=False))
