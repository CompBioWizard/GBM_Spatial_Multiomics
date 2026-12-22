"""Figure 6 (183 x 170 mm): tumour TGFB2 and macrophage TGFBI.

a  Mean expression (log1p CP10k) and cells expressing (%) of TGFB1, TGFB2 and TGFBI by cell type (Figures/figure_TGFB/data/panel_a_dotplot.tsv).
b  GBM9_Core: the 300-um windows (>= 90 % tissue, >= 10 macrophages, 50-um grid) with the lowest and the highest mean macrophage exposure to
   malignant TGFB2 within 50 um; tumour TGFB2 transcript density (malignant cells, qv >= 20, Gaussian sigma 25 um on 5-um bins) with
   macrophage cell outlines coloured by TGFBI (log1p CP10k, scale up to the 95th percentile of macrophages).
c  Total-exposure model (state_resolved section 13), drawn as a dose-response plot: within each patient, macrophage TGFBI ln(1 + CP10k)
   residualised on log total counts and ROI, mean residual per within-patient quartile of total tumour TGFB2 exposure; one line per patient
   and the patient mean.  The statistics shown are the model's (per-patient OLS beta on continuous exposure; one-sample t-test).
d  Four-source neighbourhood model schematic (schematics/four_source_v3).
e  Four-source model (state_resolved section 11): per-patient beta of macrophage TGFBI on TGFB2 from AC, MES, OPC and NPC cells.
f  Volcano of the DESeq2 differential expression of TGFBI-high vs -low macrophages (tgfbi_receiver/output/v1/deseq2_main; 8 patients, 206
   genes tested, 21 DE), coloured by direction only; genes without adjusted P are not drawn; labelled: the six DE genes with the smallest
   adjusted P on each side, plus GPNMB and P2RY12.
g  Screen -> conditional model -> result.  g1: screen of the 36 pre-specified signalling / extracellular genes in MES-like cells next to
   TGFBI-high vs TGFBI-low macrophages (tgfbi_sender_de, nearest-macrophage assignment, matched variant); the three with nominal P < 0.05
   (VCAM1, POSTN, THBS1) are the candidates.  g2: diagram of the linear model fitted in each patient.  g3: per-patient beta of the
   pre-specified model F (tgfbi_receiver/02_cell_models.py; MES and AC adjusted, all ROIs) with patients > 0 and nominal P (none passes FDR).
Output: drafts/figure6_v33.{png,pdf} (both saved at 600 dpi)."""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, pyarrow.dataset as ds
from scipy import ndimage, stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from PIL import Image
sys.path.insert(0, os.environ["GBM_ROOT"] + "/gbm/pipeline/acmes_env_macrophage_de")
from volcano_common import draw_updown, repel   # before the rcParams below (the module sets its own defaults)
ROOT = Path(os.environ["GBM_ROOT"]); FIG = ROOT / "Figures/Figure6_Macrophage"; PIPE = ROOT / "gbm/pipeline"; SR = PIPE / "state_resolved"
sys.path.insert(0, str(SR)); from common import PCOL
T1 = PIPE / "tgfb/output/v1"; QC = PIPE / "qc_cluster/gbm_qc_clustered.h5ad"; TX = ROOT / "Xenium Dataset/transcripts.parquet"; CBND = ROOT / "Xenium Dataset/cell_boundaries.parquet"
PALF = ROOT / "Figures/Glioma_Proportions/data/palette.tsv"; PAL = pd.read_csv(PALF, sep="\t").set_index("category").hex.to_dict()
HEAT = ROOT / "Figures/figure_TGFB/data/panel_a_dotplot.tsv"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
WMM, HMM = 183, 170
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6, length=1.5, pad=1)
R1, R2, R3 = HMM - 3.0, 112.0, 55.0
order = sorted(PCOL, key=lambda p: int(p[3:]))
BETA_LAB = "Macrophage TGFBI, \u03b2\n(per 10\u00b3 TGFB2 transcripts / mm\u00b2)"
def dots(ax, x, d, col="beta", s=7, w=.16):
    d = d.set_index("patient").reindex([p for p in order if p in set(d.patient)])
    xs = x + np.linspace(-w, w, len(d)) if len(d) > 1 else np.array([x])
    ax.scatter(xs, d[col], s=s, c=[PCOL[p] for p in d.index], lw=0, zorder=3); ax.hlines(d[col].mean(), x - w - .08, x + w + .08, color="black", lw=1.1, zorder=4)
# ---------------------------------------------------------------- a: TGF-beta genes by cell type (Figures/figure_TGFB/data/panel_a_dotplot.tsv)
head("a", "TGF-β genes by cell type", 1.5, R1)
A = pd.read_csv(HEAT, sep="\t")
ROWS = ["AC-like", "MES-like", "OPC-like", "NPC-like", "macrophage-like", "microglia-like", "T-like"]; LAB = ["AC", "MES", "OPC", "NPC", "Macrophage", "Microglia", "T cell"]
GENES = ["TGFB1", "TGFB2", "TGFBI"]; HY, HH, CW = 124.0, 33.0, 7.5
for k, (col, cmap, vmax, ttl, fmt) in enumerate((("mean_log1p_cp10k", "viridis", 3.4, "Mean expression\n(log1p CP10k)", "{:.1f}"), ("pct_expressing", "YlOrRd", 100, "Cells\nexpressing (%)", "{:.0f}"))):
    M = A.pivot(index="class", columns="gene", values=col).reindex(index=ROWS, columns=GENES).values; x0 = 13.5 + k * 30.0
    ax = ax_mm(x0, HY, CW * 3, HH); ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        rgb = plt.get_cmap(cmap)(v / vmax)[:3]; ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6, color="white" if np.dot(rgb, [.299, .587, .114]) < .55 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(GENES, fontsize=6, rotation=0); ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(LAB if k == 0 else [], fontsize=6)
    ax.tick_params(length=0, pad=1.5); ax.axhline(3.5, color="white", lw=1.2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(ttl, fontsize=6, pad=2, linespacing=1.0)
    cb = ax_mm(x0 + CW * 3 + .8, HY, 1.1, HH); fig.colorbar(ScalarMappable(Normalize(0, vmax), cmap), cax=cb); cb.tick_params(labelsize=6, length=1, pad=.8); [s_.set_linewidth(.3) for s_ in cb.spines.values()]
# ---------------------------------------------------------------- b: GBM9_Core low vs high TGF-beta2 windows, macrophage cell outlines
cc = pd.read_csv(T1 / "cells.tsv.gz", sep="\t", index_col=0, keep_default_na=False)
xx = ad.read_h5ad(QC, backed="r"); cc = cc.join(xx.obs[["x_centroid", "y_centroid"]]); xx.file.close()
cc["tgfbi"] = np.log1p(cc.wc_TGFBI / cc.tot * 1e4); TV = float(np.nanpercentile(cc[cc.group == "macrophage-like"].tgfbi, 95))
ROI, BIN, SIG, W = "GBM9_Core", 5.0, 25.0, 300.0; d = cc[cc.roi == ROI]; mac = d[d.group == "macrophage-like"]
T = ds.dataset(str(TX)).to_table(columns=["x_location", "y_location"], filter=(ds.field("feature_name") == "TGFB2") & (ds.field("qv") >= 20) & ds.field("cell_id").isin(list(d.index[d.call == "malignant"]))).to_pandas()
x0, x1, y0, y1 = d.x_centroid.min(), d.x_centroid.max(), d.y_centroid.min(), d.y_centroid.max(); ex = np.arange(x0 - 40, x1 + 40, BIN); ey = np.arange(y0 - 40, y1 + 40, BIN)
dens = ndimage.gaussian_filter(np.histogram2d(T.y_location, T.x_location, bins=[ey, ex])[0], SIG / BIN) / (BIN * BIN * 1e-6)
occ = ndimage.binary_closing(ndimage.gaussian_filter(np.histogram2d(d.y_centroid, d.x_centroid, bins=[ey, ex])[0], 3) > .01, iterations=3)
img = np.where(occ, dens, np.nan) / 1e3; vmax = float(np.nanpercentile(img, 99)); cand = []
for cx in np.arange(x0 + W / 2, x1 - W / 2, 50.0):
    for cy in np.arange(y0 + W / 2, y1 - W / 2, 50.0):
        ix = (ex >= cx - W / 2) & (ex < cx + W / 2); iy = (ey >= cy - W / 2) & (ey < cy + W / 2)
        if occ[np.ix_(iy, ix)].mean() < .9: continue
        mm = mac[(np.abs(mac.x_centroid - cx) < W / 2) & (np.abs(mac.y_centroid - cy) < W / 2)]
        if len(mm) >= 10: cand.append((cx, cy, mm.exp_TGFB2_malignant_r50.mean()))
cand = pd.DataFrame(cand, columns=["cx", "cy", "exp"]); WIN = [("Low TGFB2", cand.loc[cand.exp.idxmin()], "#6fb7e0"), ("High TGFB2", cand.loc[cand.exp.idxmax()], "#f2b701")]
CB = ds.dataset(str(CBND)).to_table(filter=ds.field("cell_id").isin(list(mac.index))).to_pandas()
mg = LinearSegmentedColormap.from_list("mg", ["#ffffff", "#9ecae1", "#2171b5", "#08306b"]); S = 32.0; AY = 129.5   # window size and bottom (mm)
head("b", "Tumour TGFB2 and macrophage TGFBI", 73.0, R1)
for k, (lab, r, col) in enumerate(WIN):
    a = ax_mm(77.0 + k * (S + 2.5), AY, S, S); a.set_facecolor("#cfcfcf"); a.imshow(img, cmap="magma", vmin=0, vmax=vmax, extent=(ex[0], ex[-1], ey[-1], ey[0]), interpolation="bilinear")   # no-tissue area light grey so white (TGFBI-low) macrophages stand out
    mm = mac[(np.abs(mac.x_centroid - r.cx) < W / 2) & (np.abs(mac.y_centroid - r.cy) < W / 2)]
    cb_ = CB[CB.cell_id.isin(mm.index)]   # Xenium cell outlines, coloured by TGFBI
    polys_ = [g[["vertex_x", "vertex_y"]].to_numpy(float) for _, g in cb_.groupby("cell_id", sort=False)]
    cols_ = [mg(Normalize(0, TV)(mm.loc[cid, "tgfbi"])) for cid, _ in cb_.groupby("cell_id", sort=False)]
    a.add_collection(PolyCollection(polys_, facecolors=cols_, edgecolors="black", linewidths=.3, zorder=3))
    a.set_xlim(r.cx - W / 2, r.cx + W / 2); a.set_ylim(r.cy + W / 2, r.cy - W / 2); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color(col); s_.set_linewidth(1.0)
    a.set_title(lab, fontsize=6.5, pad=1.5, color="black", fontweight="bold")
    a.text(.5, -.03, f"n = {len(mm)}, mean TGFBI {mm.tgfbi.mean():.1f}", transform=a.transAxes, ha="center", va="top", fontsize=6, linespacing=1.0)
    if k == 1: a.plot([r.cx + W / 2 - 115, r.cx + W / 2 - 15], [r.cy + W / 2 - 15] * 2, color="white", lw=1); a.text(r.cx + W / 2 - 65, r.cy + W / 2 - 24, "100 µm", color="white", ha="center", va="bottom", fontsize=6)
for k, (cmap, hi, lab) in enumerate((("magma", vmax, "Tumour TGFB2 (10\u00b3/mm\u00b2)"), (mg, TV, "Macrophage TGFBI (log1p CP10k)"))):
    cb = ax_mm(78.0 + k * (S + 5.0), 120.8, S - 2, 1.1); fig.colorbar(ScalarMappable(Normalize(0, hi), cmap), cax=cb, orientation="horizontal")
    cb.tick_params(labelsize=6, length=1, pad=.6); cb.set_title(lab, fontsize=6, pad=1.2); [s_.set_linewidth(.3) for s_ in cb.spines.values()]

# ---------------------------------------------------------------- c: total-exposure model (state_resolved section 13)
head("c", "TGFBI vs tumour TGFB2", 146.5, R1)
# Dose-response view of the total-exposure model (state_resolved section 13).
# Same 6,119 macrophages and exposure as 20_total_exposure.py; within each patient, TGFBI ln(1 + CP10k) is residualised on log total counts and ROI
# (the model's covariates), macrophages are split into quartiles of exposure (rank, ties broken by order), and the mean residual per quartile is drawn.
# The statistics printed are the model's (per-patient OLS beta on continuous exposure; one-sample t-test), not a test of the binned means.
from state_resolved_common_shim import load_total_exposure_quartiles
TB = pd.read_csv(SR / "output/v1/6_4c_total_exposure/patient_betas.tsv", sep="\t"); TB = TB[TB.gene == "TGFBI"]
TS = pd.read_csv(SR / "output/v1/6_4c_total_exposure/summary.tsv", sep="\t").set_index("gene").loc["TGFBI"]
QT = load_total_exposure_quartiles(); QT.to_csv(FIG / "data/panel_c_quartiles_v29.tsv", sep="\t", float_format="%.5g")
assert set(QT.index) == set(TB.patient)
cx_ = ax_mm(158.5, 123.0, 22.5, 34.0); clean(cx_); cx_.axhline(0, color="0.7", lw=.5, zorder=1)
for pat in [p_ for p_ in order if p_ in QT.index]:
    cx_.plot(range(4), QT.loc[pat].values, color=PCOL[pat], lw=.7, alpha=.9, zorder=2, marker="o", ms=1.8, mew=0)
cx_.plot(range(4), QT.mean().values, color="black", lw=1.6, zorder=4, marker="o", ms=3, mew=0)
cx_.set_xticks(range(4)); cx_.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=6); cx_.set_xlim(-.3, 3.3)
cx_.set_xlabel("Tumour TGFB2 exposure\n(quartile within patient)", fontsize=6, labelpad=1, linespacing=1.0)
cx_.set_ylabel("Adjusted macrophage TGFBI\n(residual)", fontsize=6, labelpad=1, linespacing=1.0); cx_.yaxis.set_major_locator(plt.MaxNLocator(5))
cx_.text(.5, 1.0, f"β > 0 in {int(TS.positive)}/{int(TS.patients)} patients\nP = {TS.p_t:.3f}", transform=cx_.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.05)
# ---------------------------------------------------------------- d: four-source schematic (four_source_v3)
head("d", "Four-source neighbourhood model", 1.5, R2)
img = Image.open(FIG / "schematics/four_source_v3/four_source_neighbourhood_v3.png"); w_, h_ = 112.0, 112.0 * img.height / img.width
dx = ax_mm(1.0, R2 - 4.0 - h_, w_, h_); dx.imshow(img); dx.axis("off")
# ---------------------------------------------------------------- e: four-source model (state_resolved section 11)
head("e", "Source-adjusted TGFB2 associations", 114.5, R2)
FB = pd.read_csv(SR / "output/v1/6_4b_four_source/patient_betas.tsv", sep="\t"); FB = FB[FB.gene == "TGFBI"]
FS = pd.read_csv(SR / "output/v1/6_4b_four_source/summary.tsv", sep="\t"); FS = FS[FS.gene == "TGFBI"].set_index("source")
ex_ = ax_mm(126.5, 68.0, 53.5, 35.5); clean(ex_); ex_.axhline(0, color="0.7", lw=.5, zorder=1)
for i, (s, cat) in enumerate([("AC", "AC-like"), ("MES", "MES-like"), ("OPC", "OPC-like"), ("NPC", "NPC-like")]):
    dots(ex_, i, FB[FB.source == s]); r = FS.loc[s]
    ex_.add_patch(plt.Rectangle((i - .3, -.075), .6, .03, transform=ex_.get_xaxis_transform(), color=PAL[cat], clip_on=False, lw=0))
    ex_.text(i, 1.0, f"{int(r.positive)}/{int(r.patients)}" + (f"\nP = {r.p_t:.3f}" if np.isfinite(r.p_t) else ""), transform=ex_.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, linespacing=1.05)
ex_.set_xticks(range(4)); ex_.set_xticklabels(["AC", "MES", "OPC", "NPC"], fontsize=6); ex_.tick_params(axis="x", pad=8); ex_.set_xlim(-.6, 3.6)
ex_.set_ylabel(BETA_LAB, fontsize=6, labelpad=1, linespacing=1.0); ex_.set_xlabel("TGFB2 source (tumour state)", fontsize=6, labelpad=1)
# ---------------------------------------------------------------- f: volcano, TGFBI-high vs -low macrophages, DESeq2 (tgfbi_receiver/output/v1/deseq2_main)
head("f", "TGFBI-high vs -low macrophages", 1.5, R3)
PE = pd.read_csv(PIPE / "tgfbi_receiver/output/v1/fits/patient_effects.tsv", sep="\t"); PE = PE[PE.analysis == "A_main"]   # only for the shared patient legend (same 8 patients)
DS = pd.read_csv(PIPE / "tgfbi_receiver/output/v1/deseq2_main/all_genes.tsv", sep="\t"); T6 = DS[DS.tested].copy()
assert len(T6) == 206 and int(T6.de_gene.sum()) == 21 and int(T6.padj.isna().sum()) == 32 and sorted(T6.gene) == sorted(set(T6.gene))
fx = ax_mm(11.0, 14.0, 41.0, 29.0)   # ends at 52 mm, labels inside the axes
items, n_na = draw_updown(fx, T6, "log2FC", "padj", "", "log2FC, TGFBI-high vs -low", "higher in TGFBI-high", "higher in TGFBI-low", ylabel="\u2212log10 adjusted P")
assert n_na == 32; fx.set_ylim(0, 5.7); fx.set_xlim(-1.0, 2.0); fx.set_xticks([-1, 0, 1, 2]); fx.tick_params(labelsize=6, length=1.5, pad=1)
fx.set_xlabel("log2FC, TGFBI-high vs -low", fontsize=6, labelpad=1); fx.set_ylabel("\u2212log10 adjusted P", fontsize=6, labelpad=1)
fx.legend(fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(-.02, 1.0), handletextpad=.1, borderaxespad=.2, labelspacing=.3)
# labels by rule: the six DE genes with the smallest adjusted P on each side, plus GPNMB (Fig. 5) and P2RY12 (shared with the environment comparisons);
# one column per side, ordered by point height plus distance from the column so that leaders do not cross
TI = T6.set_index("gene")
for side, X, ha in (("up", 1.32, "left"), ("down", -.40, "left")):   # down labels in the empty upper centre, leaders from their left edge
    d_ = TI[TI.de_gene & ((TI.log2FC > 0) if side == "up" else (TI.log2FC < 0))].sort_values("padj")
    lab = list(d_.index[:6]) + [g_ for g_ in (["GPNMB"] if side == "up" else ["P2RY12"]) if g_ not in d_.index[:6]]
    d_ = d_.loc[lab].copy(); d_["key"] = -np.log10(d_.padj) + 1.5 * (X - d_.log2FC).abs()   # distance from the label column   # higher points, and farther points at similar height, get higher labels
    d_ = d_.sort_values("key", ascending=False)
    for k, (g_, r_) in enumerate(d_.iterrows()):
        fx.annotate(g_, xy=(r_.log2FC, -np.log10(r_.padj)), xytext=(X, 5.3 - .5 * k), fontsize=6, ha=ha, va="center", zorder=6, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=.5, shrinkB=2, relpos=(0 if ha == "left" else 1, .5)))
# ---------------------------------------------------------------- g: screen -> conditional model -> result (MES-derived candidates -> macrophage TGFBI)
head("g", "MES-derived signals and macrophage TGFBI", 56.0, R3)
CANDC, MESC = "#7b3fa0", PAL["MES-like"]
SY = 49.5   # step labels
def step(x, txt): L.text(x, SY, txt, fontsize=6.5, fontweight="bold", va="center", ha="left")
def chevron(x0, x1, y): L.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=.8, color="black", mutation_scale=7))
# g1 screen: tgfbi_sender_de round 1, MES-like, matched variant; pre-specified signalling list (03_summarize.py)
SIG = set("TGFB1 TGFB2 THBS1 APOE ANXA1 ANGPT1 CCL4 CCL5 CXCL14 PDGFD NODAL RSPO2 SLIT3 SEMA5A RELN POSTN GPNMB CD24 CD47 FASLG VCAM1 THY1 CD48 BGN DCN COL1A1 COL3A1 COL4A1 COL12A1 LAMA2 SPON1 SFRP2 WIF1 FRZB HTRA1 IGFBP3 IGFBP4 IGFBP5 SERPINA3 S100A4 LOX NT5E".split())
SD = pd.read_csv(PIPE / "tgfbi_sender_de/output/v1/fits/gene_results.tsv", sep="\t")
SD = SD[(SD.variant == "matched") & (SD.state == "MES-like") & SD.gene.isin(SIG)].copy(); SD["nlp"] = -np.log10(SD["P.Value"])
SEL = SD[(SD["P.Value"] < .05) & (SD.logFC > 0)].sort_values("P.Value")
assert len(SD) == 36 and set(SEL.gene) == {"VCAM1", "POSTN", "THBS1"} and not ((SD["P.Value"] < .05) & (SD.logFC < 0)).any()
step(58.0, "1  Initial screen")
sx = ax_mm(64.0, 14.0, 27.0, 27.0); clean(sx)
oth = SD[~SD.gene.isin(SEL.gene)]
sx.scatter(oth.logFC, oth.nlp, s=5, color="#c7c7c7", edgecolor="#8c8c8c", lw=.25, zorder=2)
sx.scatter(SEL.logFC, SEL.nlp, s=9, color=CANDC, lw=0, zorder=3)
sx.axhline(-np.log10(.05), color="black", lw=.5, ls=(0, (2, 1.5)), zorder=1); sx.axvline(0, color="0.7", lw=.5, zorder=1)
LABXY = {"VCAM1": (-.08, 0, "right"), "POSTN": (-.07, 0, "right"), "THBS1": (.08, 0, "left")}
for r in SEL.itertuples():
    dx_, dy_, ha_ = LABXY[r.gene]; sx.text(r.logFC + dx_, r.nlp + dy_, r.gene, fontsize=6, ha=ha_, va="center", color="black")
sx.text(-1.0, -np.log10(.05) + .05, "P = 0.05", fontsize=6, ha="left", va="bottom")
sx.set_xlim(-1.05, 1.25); sx.set_ylim(0, 2.45)
sx.set_xlabel("MES log2FC, next to\nTGFBI-high − low macrophages", fontsize=6, labelpad=1, linespacing=1.0)
sx.set_ylabel("−log10 P", fontsize=6, labelpad=1)
sx.text(.5, 1.0, f"{len(SD)} signalling genes\nin MES-like cells", transform=sx.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.05)
chevron(92.3, 95.6, 29.0)
# g2 linear model drawn as a regression diagram (same visual language as d): model F of tgfbi_receiver/02_cell_models.py, OLS in each patient,
# y = macrophage TGFBI ln(1+CP10k); x of interest = MES-derived candidate exposure (z-scored); adjusted for AC candidate exposure, MES / AC TGFB2
# exposure, MES / AC RNA totals (all z-scored), neighbour counts of the four states, log depth and ROI dummies.
from matplotlib.patches import FancyBboxPatch
step(97.0, "2  Linear model in each patient")
def box(x, y, w, h, ec, fc, lw=.6, ls="-"):
    L.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", ec=ec, fc=fc, lw=lw, ls=ls, zorder=2))
box(97.0, 34.0, 19.0, 8.5, CANDC, "#efe6f5", lw=.8)
L.text(106.5, 38.25, "MES-derived\ncandidate RNA", ha="center", va="center", fontsize=6, fontweight="bold", linespacing=1.05, zorder=3)
box(122.0, 34.0, 14.0, 8.5, "#e0703a", "#fdeee6", lw=.8)
L.text(129.0, 38.25, "Macrophage\nTGFBI", ha="center", va="center", fontsize=6, fontweight="bold", linespacing=1.05, zorder=3)
L.annotate("", xy=(121.9, 38.25), xytext=(116.1, 38.25), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=CANDC, mutation_scale=6), zorder=4)
L.text(119.0, 39.0, "β", fontsize=7.5, fontweight="bold", ha="center", va="bottom")
box(97.0, 7.0, 39.0, 22.3, "#7a8490", "#f3f4f6", ls=(0, (2, 1.2)))
L.text(98.6, 26.9, "Adjusted for (γ)", ha="left", va="center", fontsize=6, fontweight="bold", zorder=3)
ADJ = ["TGFB2 RNA (MES, AC cells)", "Total RNA (MES, AC cells)", "Same gene from AC cells", "Cell counts, each tumour state", "Depth, ROI"]
for k, t in enumerate(ADJ):
    L.text(99.0, 23.4 - k * 3.3, "•", ha="left", va="center", fontsize=6, zorder=3); L.text(100.6, 23.4 - k * 3.3, t, ha="left", va="center", fontsize=6, zorder=3)
L.annotate("", xy=(129.0, 33.9), xytext=(129.0, 29.4), arrowprops=dict(arrowstyle="-|>", lw=.6, color="#5a6470", ls=(0, (2, 1.2)), mutation_scale=5), zorder=4)
L.text(129.8, 31.6, "γ", fontsize=7, ha="left", va="center")
chevron(136.6, 139.6, 29.0)
# g3 result: model F per-patient betas (tgfbi_receiver/02_cell_models.py; pre-specified)
step(140.5, "3  Result")
LB = pd.read_csv(PIPE / "tgfbi_receiver/output/v1/cell_models/F_patient_betas.tsv", sep="\t"); LB = LB[LB.reportable]   # model F (pre-specified): MES and AC adjusted, all ROIs
SB = pd.read_csv(PIPE / "tgfbi_receiver/output/v1/cell_models/F_summary.tsv", sep="\t")
CAND = [("THBS1", "MES-like", "THBS1"), ("POSTN", "MES-like", "POSTN"), ("VCAM1", "MES-like", "VCAM1")]
gx = ax_mm(152.0, 14.0, 29.0, 27.0); clean(gx); gx.axhline(0, color="0.7", lw=.5, zorder=1)
for i_, (c, s_, lab) in enumerate(CAND):
    dots(gx, i_, LB[(LB.candidate == c) & (LB.source == s_) & (LB.outcome == "TGFBI")], s=7, w=.15)
    r = SB[(SB.candidate == c) & (SB.source == s_) & (SB.outcome == "TGFBI")].iloc[0]
    gx.text(i_, 1.12, f"{int(r.n_pos)}/{int(r.n_patients)}", transform=gx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    gx.text(i_, 1.02, f"{r.p_t:.3f}", transform=gx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
gx.text(-.65, 1.12, "Patients > 0", transform=gx.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)
gx.text(-.65, 1.02, "P", transform=gx.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)
gx.set_xticks(range(len(CAND))); gx.set_xticklabels([c[2] for c in CAND], fontsize=6); gx.set_xlim(-.6, len(CAND) - .4)
gx.set_xlabel("MES-derived candidate", fontsize=6, labelpad=1)
gx.set_ylabel("Macrophage TGFBI, β\n(per 1 SD of exposure)", fontsize=6, labelpad=1, linespacing=1.0)
# ---------------------------------------------------------------- shared patient legend
present = [p for p in order if p in set(TB.patient) | set(FB.patient) | set(PE.patient) | set(LB[LB.candidate.isin([c[0] for c in CAND]) & (LB.source == "MES-like") & (LB.outcome == "TGFBI")].patient)]
for i, p in enumerate(present):
    L.scatter(20 + i * 20, 2.2, s=8, color=PCOL[p], lw=0); L.text(21.6 + i * 20, 2.2, p, fontsize=6, va="center")
fig.savefig(FIG / "drafts/figure6_v33.png", dpi=600); fig.savefig(FIG / "drafts/figure6_v33.pdf", dpi=600)   # dpi=600 for the PDF as well, so the raster panels b and d are not saved at ~100 dpi
print("written; present", present)
