#!/usr/bin/env python3
"""ROI-level IMC validation of the CD163-high macrophage phenotype against Xenium readouts.
ROIs: GBM ROIs except GBM8 and GBM2_Edge, joined to the IMC readouts (adjacent sections) by ROI.  Xenium readouts per ROI: macrophage CD163 and
TGFBI (mean ln(1 + CP10k); ROIs with >= 20 macrophages), CD163+ macrophages (>= 1 count) as a fraction of non-QC cells, MES-like share of
malignant cells, and the mean MES-like THBS1 exposure of macrophages (transcripts within 50 um, from tgfbi_neighbour_de).
Tests V1a-V5 pair a Xenium readout with an IMC readout (CD163 / Iba1 area, CD163+ area fraction, P2Y12 / Iba1 area) and an expected sign:
Spearman rho across ROIs, and per-patient Core-Edge concordance with a two-sided sign test.
Output: output/v1/ (roi_table.tsv, results.tsv, validation.{png,pdf}, manifest.json); refuses to overwrite."""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, matplotlib
from scipy import stats
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent; PIPE = B.parent; ROOT = PIPE.parents[1]; sys.path.insert(0, str(PIPE / "state_resolved")); from common import PCOL
IMC = ROOT / "multimodal_integration/00_prepare/output/imc/readouts.tsv"; H5 = PIPE / "annotate/output/v1/gbm_annotated.h5ad"
NB = PIPE / "tgfbi_neighbour_de/output/v1/prepared"
OUT = B / "output/v1"; OUT.mkdir(parents=True, exist_ok=False)
a = ad.read_h5ad(H5); o = a.obs; X = a.layers["counts"].tocsr(); tot = np.asarray(X.sum(axis=1)).ravel(); g = list(a.var_names)
ann = o.annotation.astype(str).to_numpy(); smp = o["sample"].astype(str).to_numpy(); call = o.call.astype(str).to_numpy(); st = o.state.astype(str).to_numpy()
lg = lambda gene, m: np.log1p(X[m][:, g.index(gene)].toarray().ravel() / tot[m] * 1e4)
rows = []
for roi in sorted(set(smp)):
    if not roi.startswith("GBM") or roi.startswith("GBM8") or roi == "GBM2_Edge": continue
    mac = (smp == roi) & (ann == "macrophage-like"); nonqc = (smp == roi) & (ann != "Low-RNA (QC)"); mal = (smp == roi) & (call == "malignant")
    r = dict(roi=roi, patient=roi.split("_")[0], region=roi.split("_")[1], n_mac=int(mac.sum()), mes_share=((st == "MES-like") & mal).sum() / max(mal.sum(), 1))
    if mac.sum() >= 20:
        r.update(mac_CD163=lg("CD163", mac).mean(), mac_TGFBI=lg("TGFBI", mac).mean(),
                 cd163pos_mac_frac=(X[mac][:, g.index("CD163")].toarray().ravel() >= 1).sum() / nonqc.sum())
    rows.append(r)
XR = pd.DataFrame(rows).set_index("roi")
M = pd.read_csv(NB / "macrophages.tsv.gz", sep="\t"); Z = np.load(NB / "exposures.npz", allow_pickle=True)
M["E_MES_THBS1"] = Z["primary__MES-like"][:, g.index("THBS1")]; XR["mes_THBS1_exposure"] = M.groupby("sample").E_MES_THBS1.mean()
I = pd.read_csv(IMC, sep="\t").set_index("spot_id")[["CD163_area", "CD163_over_Iba1_area", "P2Y12_over_Iba1_area", "Iba1_area"]]
T = XR.join(I, how="inner"); T.to_csv(OUT / "roi_table.tsv", sep="\t")
TESTS = [("V1a", "mac_CD163", "CD163_over_Iba1_area", 1), ("V1b", "cd163pos_mac_frac", "CD163_area", 1), ("V2", "mac_TGFBI", "CD163_over_Iba1_area", 1),
         ("V3", "mes_share", "CD163_over_Iba1_area", 1), ("V4", "mes_THBS1_exposure", "CD163_over_Iba1_area", 1), ("V5", "mac_TGFBI", "P2Y12_over_Iba1_area", -1)]
res = []
for k, x, y, sgn in TESTS:
    d = T[[x, y, "patient", "region"]].dropna(); rho = stats.spearmanr(d[x], d[y]).statistic if len(d) >= 4 else np.nan
    w = d.pivot_table(index="patient", columns="region", values=[x, y]); w = w.dropna()
    conc = np.sign(w[(x, "Core")] - w[(x, "Edge")]) * np.sign(w[(y, "Core")] - w[(y, "Edge")]) * sgn if len(w) else pd.Series(dtype=float)
    n = int((conc != 0).sum()); kc = int((conc > 0).sum())
    res.append(dict(test=k, xenium=x, imc=y, expected="+" if sgn > 0 else "-", n_rois=len(d), spearman_rho=rho, n_patients_paired=n, n_concordant=kc,
                    sign_test_p=stats.binomtest(kc, n, .5).pvalue if n else np.nan, patients=",".join(w.index)))
R = pd.DataFrame(res); R.to_csv(OUT / "results.tsv", sep="\t", index=False)
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(2, 3, figsize=(180 / 25.4, 110 / 25.4)); fig.subplots_adjust(wspace=.45, hspace=.6, left=.08, right=.98, top=.88, bottom=.1)
lab = {"mac_CD163": "Xenium macrophage CD163\nmean ln(1 + CP10k)", "cd163pos_mac_frac": "Xenium CD163+ macrophages\n(fraction of cells)",
       "mac_TGFBI": "Xenium macrophage TGFBI\nmean ln(1 + CP10k)", "mes_share": "Xenium MES-like share\nof malignant cells",
       "mes_THBS1_exposure": "Xenium MES-THBS1 exposure\n(transcripts within 50 µm)", "CD163_over_Iba1_area": "IMC CD163 / Iba1 area",
       "CD163_area": "IMC CD163+ area fraction", "P2Y12_over_Iba1_area": "IMC P2Y12 / Iba1 area"}
for ax, (k, x, y, sgn), r in zip(axs.ravel(), TESTS, R.itertuples()):
    d = T[[x, y, "patient", "region"]].dropna()
    for p, q in d.groupby("patient"):
        q = q.sort_values("region"); ax.plot(q[x], q[y], color=PCOL[p], lw=.6, zorder=1)
        for rr in q.itertuples(): ax.scatter(getattr(rr, x), getattr(rr, y), s=16, color=PCOL[p], marker="o" if rr.region == "Core" else "^", lw=0, zorder=3)
    if y.endswith("Iba1_area"): ax.set_yscale("symlog", linthresh=.05)
    ax.set_xlabel(lab[x], fontsize=6.5); ax.set_ylabel(lab[y], fontsize=6.5)
    ax.set_title(f"{k}: ρ = {r.spearman_rho:.2f} ({r.n_rois} ROIs)\nCore−Edge concordant {r.n_concordant}/{r.n_patients_paired}", fontsize=6.5)
fig.suptitle("IMC protein vs Xenium RNA, ROI level (adjacent sections; circles Core, triangles Edge; lines join a patient's ROIs)", fontsize=8, weight="bold")
fig.savefig(OUT / "validation.png", dpi=200); fig.savefig(OUT / "validation.pdf")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(2 ** 20), b""): h.update(b)
    return h.hexdigest()
(OUT / "manifest.json").write_text(json.dumps(dict(imc_readouts=str(IMC), imc_sha256=sha(IMC), h5ad_sha256=sha(H5), 
                                                   script_sha256=sha(__file__)), indent=2))
print(T.round(3).to_string()); print(R.round(3).to_string())
