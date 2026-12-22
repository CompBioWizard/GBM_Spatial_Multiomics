"""Figure 6: TGF-beta signalling - tumour TGFB2 exposure and macrophage TGFBI, a four-source neighbourhood model, and protein validation.

  a  TGFB1, TGFB2, TGFBI by cell type: mean expression, ln(1 + CP10k), and cells expressing (%) (panel_a_dotplot.tsv).
  b  GBM9_Core: the 300-um windows of lowest and highest tumour TGFB2 exposure among the candidate windows; smoothed TGFB2 transcript
     density (10^3 transcripts/mm2) with the Xenium outlines of the macrophages coloured by TGFBI; 100-um scale bar.
  c  Total-exposure model: mean adjusted macrophage TGFBI by within-patient quartile of total tumour TGFB2 exposure; the printed
     statistics are those of the model (per-patient OLS beta on continuous exposure; one-sample t-test).
  d  Four-source neighbourhood schematic (four_source_neighbourhood_v4.png).
  e  Four-source model: per-patient beta of macrophage TGFBI for the AC, MES, OPC and NPC TGFB2 sources; mean bars and P only for
     the tested sources (AC, MES); OPC and NPC (< 5 patients) read 'not tested'.
  f  Volcano, TGFBI-high vs TGFBI-low macrophages (DESeq2; 8 patients, 206 genes tested, 21 DE; genes without adjusted P are not
     drawn); labels: the six DE genes with the smallest adjusted P on each side plus GPNMB and P2RY12.
  g  IMC CD163 / Iba1 positive area vs Xenium macrophage TGFBI per ROI (16 ROIs, 9 patients; Spearman rho; Core-Edge direction
     concordant in 6 of 7 paired patients), from the inputs of Extended Data Fig. 7.
  h  MES-derived signals: (1) screen of 36 pre-specified signalling / extracellular genes in MES-like cells next to TGFBI-high vs
     TGFBI-low macrophages (DESeq2); candidates = nominal P < 0.05 and log2FC > 0 (VCAM1, POSTN, THBS1; NT5E, a nominal hit with
     negative log2FC, is shown but is not a candidate); (2) pre-specified linear model F in each patient, outcome macrophage TGFBI
     or CD163, adjusted for TGFB2 RNA and total RNA of MES and AC cells, the same gene from AC cells, cell counts of each tumour
     state and RNA depth of the ROI; (3) per-patient beta with patients > 0 and one-sample t-test P (nominal; none passes FDR).
Inputs: data/figure_inputs/Fig6/ (tables precomputed from the Xenium data), data/figure_inputs/ED7/, data/figure_inputs/_shared/palette.tsv.
Output: figures/Fig6/figure6_v42.{png,pdf} (183 x 214 mm, 600 dpi) and figure6_v42_dbox.json (the panel d image box); refuses to
overwrite. In the vector run
(code/tools/run_vector.py) the panel d image is left out of the PDF and placed afterwards by place_fig6_schematic.py.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage, stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))   # volcano_common.py (volcano helpers) is in this folder
from volcano_common import draw_updown, repel   # before the rcParams below (the module sets its own defaults)
import volcano_common; volcano_common.UPDOWN.update({"up": "#b2182b", "down": "#2166ac"})   # direction colours: the red / blue poles of Fig. 4
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.inputs("Fig6"); OUT = CFG.drafts("Fig6")   # paths from config.py: frozen inputs (data/figure_inputs/Fig6) and output directory (figures/Fig6)
from common import PCOL   # patient colours (common.py in this folder)
PALF = CFG.shared("palette.tsv"); PAL = pd.read_csv(PALF, sep="\t").set_index("category").hex.to_dict()   # cell-state colours shared by several figures
HEAT = D / "panel_a_dotplot.tsv"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
WMM, HMM = 183, 170
EXT = 1050 * 25.4 / 600   # canvas extended downwards by a whole number of pixels (600 dpi)
fig = plt.figure(figsize=(WMM / 25.4, (HMM + EXT) / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(-EXT, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, (y + EXT) / (HMM + EXT), w / WMM, h / (HMM + EXT)])   # y offset by EXT
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6, length=1.5, pad=1)
R1, R2, R3 = HMM - 3.0, 112.0, 55.0
order = sorted(PCOL, key=lambda p: int(p[3:]))
BETA_LAB = "Macrophage TGFBI, \u03b2\n(per 10\u00b3 TGFB2 transcripts/mm\u00b2)"
def dots(ax, x, d, col="beta", s=7, w=.16, bar=True):   # bar=False draws points only
    d = d.set_index("patient").reindex([p for p in order if p in set(d.patient)])
    xs = x + np.linspace(-w, w, len(d)) if len(d) > 1 else np.array([x])
    ax.scatter(xs, d[col], s=s, c=[PCOL[p] for p in d.index], lw=0, zorder=3)
    if bar: ax.hlines(d[col].mean(), x - w - .08, x + w + .08, color="black", lw=1.1, zorder=4)
# ---------------------------------------------------------------- a: TGF-beta genes by cell type (panel_a_dotplot.tsv)
head("a", "TGF-β genes by cell type", 1.5, R1)
A = pd.read_csv(HEAT, sep="\t")
ROWS = ["AC-like", "MES-like", "OPC-like", "NPC-like", "macrophage-like", "microglia-like", "T-like"]; LAB = ["AC", "MES", "OPC", "NPC", "Macrophage", "Microglia", "T cell"]
GENES = ["TGFB1", "TGFB2", "TGFBI"]; HY, HH, CW = 126.0, 31.0, 8.3   # heatmap y position, height and column width (mm)
for k, (col, cmap, vmax, ttl, fmt) in enumerate((("mean_log1p_cp10k", "viridis", 3.4, "Mean expression,\nln(1 + CP10k)", "{:.1f}"), ("pct_expressing", "YlOrRd", 100, "Cells\nexpressing (%)", "{:.0f}"))):
    M = A.pivot(index="class", columns="gene", values=col).reindex(index=ROWS, columns=GENES).values; x0 = 13.5 + k * 31.0
    ax = ax_mm(x0, HY, CW * 3, HH); ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        rgb = plt.get_cmap(cmap)(v / vmax)[:3]; ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6, color="white" if np.dot(rgb, [.299, .587, .114]) < .55 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(GENES, fontsize=6, rotation=0); ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(LAB if k == 0 else [], fontsize=6)
    ax.tick_params(length=0, pad=1.5); ax.axhline(3.5, color="white", lw=1.2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(ttl, fontsize=6, pad=2, linespacing=1.0)
    cb = ax_mm(x0, HY - 6.2, CW * 3, 1.1); fig.colorbar(ScalarMappable(Normalize(0, vmax), cmap), cax=cb, orientation="horizontal"); cb.set_xticks([0, 1, 2, 3] if vmax < 10 else [0, 50, 100]); cb.tick_params(labelsize=6, length=1, pad=.6); [s_.set_linewidth(.3) for s_ in cb.spines.values()]   # horizontal colour bar under the heatmap
# ---------------------------------------------------------------- b: GBM9_Core windows of lowest and highest TGFB2 exposure, macrophage cell outlines
mac = pd.read_csv(D / "panel_b_macrophages.tsv", sep="\t", index_col=0, float_precision="round_trip")   # macrophages of the two drawn windows (cell_id, centroid, TGFBI, exposure), precomputed from the Xenium data
B6 = np.load(D / "panel_b_raster.npz")   # precomputed: TGFB2 density raster img, grid edges ex / ey, vmax, tissue occupancy mask occ, TGFBI colour-scale maximum TV
TV = float(B6["TV"])   # 95th percentile of macrophage TGFBI (colour-scale maximum)
ROI, BIN, SIG, W = "GBM9_Core", 5.0, 25.0, 300.0   # ROI, density grid bin and smoothing parameters, window width (um); the ROI's cells and macrophages are selected upstream
# density raster (precomputed): TGFB2 transcripts (qv >= 20) of the ROI's malignant cells, Gaussian-smoothed on a 5-um grid
ex, ey = B6["ex"], B6["ey"]   # 5-um grid edges
occ = B6["occ"]   # tissue occupancy mask
img = B6["img"]; vmax = float(B6["vmax"])   # density in 10^3 transcripts/mm2, NaN outside tissue; vmax = 99th percentile
cand = pd.read_csv(D / "panel_b_candidate_windows.tsv", sep="\t", float_precision="round_trip")   # every candidate window (centre cx, cy and exposure exp), precomputed
cand = pd.DataFrame(cand, columns=["cx", "cy", "exp"]); WIN = [("Low TGFB2", cand.loc[cand.exp.idxmin()], "black"), ("High TGFB2", cand.loc[cand.exp.idxmax()], "black")]   # windows of lowest and highest exposure, black frames
CB = pd.read_csv(D / "panel_b_macrophage_outlines.tsv", sep="\t", float_precision="round_trip")   # Xenium boundary vertices of the macrophages in the two windows
mg = LinearSegmentedColormap.from_list("mg", ["#ffffff", "#9ecae1", "#2171b5", "#08306b"]); S = 32.0; AY = 129.5   # window size and position (mm)
head("b", "Tumour TGFB2 and macrophage TGFBI", 73.0, R1)
for k, (lab, r, col) in enumerate(WIN):
    a = ax_mm(77.0 + k * (S + 2.5), AY, S, S); a.set_facecolor("#cfcfcf"); a.imshow(img, cmap="magma", vmin=0, vmax=vmax, extent=(ex[0], ex[-1], ey[-1], ey[0]), interpolation="bilinear")   # no-tissue area light grey so white (TGFBI-low) macrophages stand out
    mm = mac[(np.abs(mac.x_centroid - r.cx) < W / 2) & (np.abs(mac.y_centroid - r.cy) < W / 2)]
    cb_ = CB[CB.cell_id.isin(mm.index)]   # Xenium cell outlines coloured by TGFBI
    polys_ = [g[["vertex_x", "vertex_y"]].to_numpy(float) for _, g in cb_.groupby("cell_id", sort=False)]
    cols_ = [mg(Normalize(0, TV)(mm.loc[cid, "tgfbi"])) for cid, _ in cb_.groupby("cell_id", sort=False)]
    a.add_collection(PolyCollection(polys_, facecolors=cols_, edgecolors="black", linewidths=.3, zorder=3))
    a.set_xlim(r.cx - W / 2, r.cx + W / 2); a.set_ylim(r.cy + W / 2, r.cy - W / 2); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color(col); s_.set_linewidth(0.6)   # 0.6 pt black frame
    a.set_title(lab, fontsize=6.5, pad=1.5, color="black", fontweight="bold")
    a.text(.5, -.03, f"n = {len(mm)}, mean TGFBI {mm.tgfbi.mean():.1f}", transform=a.transAxes, ha="center", va="top", fontsize=6, linespacing=1.0)
    if k == 0: a.plot([r.cx + W / 2 - 115, r.cx + W / 2 - 15], [r.cy + W / 2 - 15] * 2, color="white", lw=1); a.text(r.cx + W / 2 - 65, r.cy + W / 2 - 19, "100 µm", ha="center", va="bottom", fontsize=6, color="white")   # 100-um scale bar with its label (low-exposure window)
for k, (cmap, hi, lab) in enumerate((("magma", vmax, "Tumour TGFB2 (10\u00b3 transcripts/mm\u00b2)"), (mg, TV, "Macrophage TGFBI, ln(1 + CP10k)"))):
    cb = ax_mm(78.0 + k * (S + 5.0), 120.8, S - 2, 1.1); fig.colorbar(ScalarMappable(Normalize(0, hi), cmap), cax=cb, orientation="horizontal")
    cb.tick_params(labelsize=6, length=1, pad=.6); cb.set_title(lab, fontsize=6, pad=1.2); [s_.set_linewidth(.3) for s_ in cb.spines.values()]

# ---------------------------------------------------------------- c: total-exposure model (state_resolved section 13)
head("c", "TGFBI vs tumour TGFB2", 146.5, R1)
# Dose-response view of the total-exposure model.
# Same 6,119 macrophages and exposure as 20_total_exposure.py; within each patient, TGFBI ln(1 + CP10k) is residualised on log total counts and ROI
# (the model's covariates), macrophages are split into quartiles of exposure (rank, ties broken by order), and the mean residual per quartile is drawn.
# The statistics printed are the model's (per-patient OLS beta on continuous exposure; one-sample t-test), not a test of the binned means.
# The quartile table is precomputed from gbm_qc_clustered.h5ad (panel_c_quartiles.tsv).
TB = pd.read_csv(D / "6_4c_total_exposure/patient_betas.tsv", sep="\t"); TB = TB[TB.gene == "TGFBI"]
TS = pd.read_csv(D / "6_4c_total_exposure/summary.tsv", sep="\t").set_index("gene").loc["TGFBI"]
QT = pd.read_csv(D / "panel_c_quartiles.tsv", sep="\t", index_col=0, float_precision="round_trip")   # mean residual per patient (rows) and exposure quartile (columns), full precision
assert set(QT.index) == set(TB.patient)
cx_ = ax_mm(158.5, 123.0, 22.5, 34.0); clean(cx_); cx_.axhline(0, color="0.7", lw=.5, zorder=1)
for pat in [p_ for p_ in order if p_ in QT.index]:
    cx_.plot(range(4), QT.loc[pat].values, color=PCOL[pat], lw=.7, alpha=.9, zorder=2, marker="o", ms=1.8, mew=0)
cx_.plot(range(4), QT.mean().values, color="black", lw=1.6, zorder=4, marker="o", ms=3, mew=0)
cx_.set_xticks(range(4)); cx_.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=6); cx_.set_xlim(-.3, 3.3)
cx_.set_xlabel("Tumour TGFB2 exposure\n(quartile within patient)", fontsize=6, labelpad=1, linespacing=1.0)
cx_.set_ylabel("Adjusted macrophage TGFBI\n(residual)", fontsize=6, labelpad=1, linespacing=1.0); cx_.yaxis.set_major_locator(plt.MaxNLocator(5))
cx_.text(.5, 1.0, f"β > 0 in {int(TS.positive)}/{int(TS.patients)} patients\nP = {TS.p_t:.3f}", transform=cx_.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.05)
# ---------------------------------------------------------------- d: four-source schematic
head("d", "Four-source neighbourhood model", 1.5, R2)
img = Image.open(D / "four_source_neighbourhood_v4.png"); w_, h_ = 112.0, 112.0 * img.height / img.width   # schematic PNG (drawn by draw_four_source_neighbourhood_v4.py)
dx = ax_mm(1.0, R2 - 4.0 - h_, w_, h_); d_img = dx.imshow(img); dx.axis("off")   # d_img is hidden in the vector PDF (see end)
# ---------------------------------------------------------------- e: four-source model (state_resolved section 11)
head("e", "Source-adjusted TGFB2 associations", 114.5, R2)
FB = pd.read_csv(D / "6_4b_four_source/patient_betas.tsv", sep="\t"); FB = FB[FB.gene == "TGFBI"]
FS = pd.read_csv(D / "6_4b_four_source/summary.tsv", sep="\t"); FS = FS[FS.gene == "TGFBI"].set_index("source")
ex_ = ax_mm(126.5, 68.0, 53.5, 35.5); clean(ex_); ex_.axhline(0, color="0.7", lw=.5, zorder=1)
for i, (s, cat) in enumerate([("AC", "AC-like"), ("MES", "MES-like"), ("OPC", "OPC-like"), ("NPC", "NPC-like")]):
    r = FS.loc[s]; dots(ex_, i, FB[FB.source == s], bar=bool(np.isfinite(r.p_t)))   # no mean bar for untested sources
    ex_.add_patch(plt.Rectangle((i - .3, -.075), .6, .03, transform=ex_.get_xaxis_transform(), color=PAL[cat], clip_on=False, lw=0))
    ex_.text(i, 1.096, f"{int(r.positive)}/{int(r.patients)}", transform=ex_.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)   # first row: patients with beta > 0; second row: P
    ex_.text(i, 1.02, f"{r.p_t:.3f}" if np.isfinite(r.p_t) else "not tested", transform=ex_.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
ex_.text(-.65, 1.096, "Patients > 0", transform=ex_.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)   # row headers
ex_.text(-.65, 1.02, "P", transform=ex_.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)
ex_.set_xticks(range(4)); ex_.set_xticklabels(["AC", "MES", "OPC", "NPC"], fontsize=6); ex_.tick_params(axis="x", pad=8); ex_.set_xlim(-.6, 3.6)
ex_.set_ylabel(BETA_LAB, fontsize=6, labelpad=1, linespacing=1.0); ex_.set_xlabel("TGFB2 source (tumour state)", fontsize=6, labelpad=1)
# ---------------------------------------------------------------- f: volcano, TGFBI-high vs -low macrophages, DESeq2 (tgfbi_receiver/deseq2_main)
head("f", "TGFBI-high vs -low macrophages", 1.5, R3)
DS = pd.read_csv(D / "tgfbi_receiver/deseq2_main/all_genes.tsv", sep="\t"); T6 = DS[DS.tested].copy()
assert len(T6) == 206 and int(T6.de_gene.sum()) == 21 and int(T6.padj.isna().sum()) == 32 and sorted(T6.gene) == sorted(set(T6.gene))
fx = ax_mm(11.0, 16.0, 72.0, 30.0)
items, n_na = draw_updown(fx, T6, "log2FC", "padj", "", "log2FC, TGFBI-high vs -low", "higher in TGFBI-high", "higher in TGFBI-low", ylabel="\u2212log10 adjusted P")
assert n_na == 32; fx.set_ylim(0, 5.7); fx.set_xlim(-1.0, 1.75); fx.set_xticks([-1, 0, 1]); fx.tick_params(labelsize=6, length=1.5, pad=1)
fx.set_xlabel("log2FC, TGFBI-high vs -low", fontsize=6, labelpad=1); fx.set_ylabel("\u2212log10 adjusted P", fontsize=6, labelpad=1)
fx.legend(fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(-.02, 1.0), handletextpad=.1, borderaxespad=.2, labelspacing=.3)
# labels by rule: the six DE genes with the smallest adjusted P on each side, plus GPNMB (Fig. 5) and P2RY12 (shared with the environment comparisons);
# one column per side, ordered by point height plus distance from the column so that leaders do not cross
TI = T6.set_index("gene")
for side, X, ha in (("up", 1.30, "left"), ("down", -.40, "left")):   # down labels in the empty upper centre, leaders from their left edge
    d_ = TI[TI.de_gene & ((TI.log2FC > 0) if side == "up" else (TI.log2FC < 0))].sort_values("padj")
    lab = list(d_.index[:6]) + [g_ for g_ in (["GPNMB"] if side == "up" else ["P2RY12"]) if g_ not in d_.index[:6]]
    d_ = d_.loc[lab].copy(); d_["key"] = -np.log10(d_.padj) + 1.5 * (X - d_.log2FC).abs()   # sort key: point height plus distance from the label column, so higher points, and farther points at similar height, get higher labels
    d_ = d_.sort_values("key", ascending=False)
    for k, (g_, r_) in enumerate(d_.iterrows()):
        fx.annotate(g_, xy=(r_.log2FC, -np.log10(r_.padj)), xytext=(X, 5.0 - .5 * k), fontsize=6, ha=ha, va="center", zorder=6, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=.5, shrinkB=2, relpos=(0 if ha == "left" else 1, .5)))
# ---------------------------------------------------------------- g: IMC CD163 / Iba1 vs Xenium macrophage TGFBI, per ROI (inputs of Extended Data Fig. 7)
ED7 = CFG.inputs("ED7")   # frozen inputs of Extended Data Fig. 7 (d_imc_roi.tsv, key_numbers.json), read-only
IM = pd.read_csv(ED7 / "d_imc_roi.tsv", sep="\t"); KN = __import__("json").loads((ED7 / "key_numbers.json").read_text())
rho_ = stats.spearmanr(IM.mac_TGFBI, IM.CD163_over_Iba1_area).statistic; assert len(IM) == 16 and IM.patient.nunique() == 9 and np.isclose(rho_, KN["d_rho"])
assert (KN["d_rois"], KN["d_concordant"], KN["d_paired"]) == (16, 6, 7)
head("g", "IMC CD163 vs macrophage TGFBI", 85.0, R3)
ix_ = ax_mm(97.0, 16.0, 82.0, 30.0); clean(ix_)
for p_, q_ in IM.groupby("patient"):
    q_ = q_.sort_values("region")
    if len(q_) == 2: ix_.plot(q_.mac_TGFBI, q_.CD163_over_Iba1_area, color=PCOL[p_], lw=.6, zorder=2)
    for rr in q_.itertuples(): ix_.scatter([rr.mac_TGFBI], [rr.CD163_over_Iba1_area], s=12, color=PCOL[p_], marker="o" if rr.region == "Core" else "^", lw=0, zorder=3)
ix_.set_yscale("log"); ix_.set_ylim(.025, 25); ix_.set_yticks([.1, 1, 10]); ix_.set_yticklabels(["0.1", "1", "10"]); ix_.minorticks_off()
ix_.set_xlim(.8, 5.5); ix_.set_xticks([1, 2, 3, 4, 5])
ix_.set_xlabel("Xenium macrophage TGFBI, mean ln(1 + CP10k)", fontsize=6, labelpad=1)
ix_.set_ylabel("IMC CD163 / Iba1\npositive area", fontsize=6, labelpad=1, linespacing=1.0)
ix_.text(.02, .99, f"ρ = {KN['d_rho']:.2f}, {KN['d_rois']} ROIs\nCore−Edge: {KN['d_concordant']}/{KN['d_paired']} patients", transform=ix_.transAxes, ha="left", va="top", fontsize=6, linespacing=1.1)
ix_.scatter([4.3], [.075], s=12, color="black", marker="o", lw=0); ix_.text(4.42, .075, "Core", fontsize=6, va="center")
ix_.scatter([4.85], [.075], s=12, color="black", marker="^", lw=0); ix_.text(4.97, .075, "Edge", fontsize=6, va="center")
# ---------------------------------------------------------------- h: screen -> one model -> two outcomes (TGFBI, CD163), MES-derived candidates
R4 = 4.5; SY = R4 - 5.0
head("h", "MES-derived signals and macrophage TGFBI and CD163", 1.5, R4)
CANDC, MESC = "#7b3fa0", PAL["MES-like"]
def step(x, txt): L.text(x, SY, txt, fontsize=6.5, fontweight="bold", va="center", ha="left")
def chevron(x0, x1, y): L.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=.8, color="black", mutation_scale=7))
SIG = set("TGFB1 TGFB2 THBS1 APOE ANXA1 ANGPT1 CCL4 CCL5 CXCL14 PDGFD NODAL RSPO2 SLIT3 SEMA5A RELN POSTN GPNMB CD24 CD47 FASLG VCAM1 THY1 CD48 BGN DCN COL1A1 COL3A1 COL4A1 COL12A1 LAMA2 SPON1 SFRP2 WIF1 FRZB HTRA1 IGFBP3 IGFBP4 IGFBP5 SERPINA3 S100A4 LOX NT5E".split())
SD = pd.read_csv(D / "tgfbi_sender_de/deseq2_mes/signalling36.tsv", sep="\t")
SD = SD[SD.gene.isin(SIG)].copy(); SD["nlp"] = -np.log10(SD.pvalue)
SEL = SD[(SD.pvalue < .05) & (SD.log2FC > 0)].sort_values("pvalue"); OTH_HIT = SD[(SD.pvalue < .05) & (SD.log2FC < 0)]
assert len(SD) == 36 and set(SEL.gene) == {"VCAM1", "POSTN", "THBS1"} and list(OTH_HIT.gene) == ["NT5E"]
AY0, AH = -32.0, 23.0
step(3.0, "1  Initial screen")
sx = ax_mm(12.0, AY0, 28.0, AH); clean(sx)
oth = SD[~SD.gene.isin(SEL.gene)]
sx.scatter(oth.log2FC, oth.nlp, s=5, color="#c7c7c7", edgecolor="#8c8c8c", lw=.25, zorder=2)
sx.scatter(SEL.log2FC, SEL.nlp, s=9, color=CANDC, lw=0, zorder=3)
sx.axhline(-np.log10(.05), color="black", lw=.5, ls=(0, (2, 1.5)), zorder=1); sx.axvline(0, color="0.7", lw=.5, zorder=1)
for k, g_ in enumerate(SEL.assign(key=SEL.nlp + 1.5 * (SEL.log2FC - .3)).sort_values("key", ascending=False).gene):
    r_ = SD.set_index("gene").loc[g_]
    sx.annotate(g_, xy=(r_.log2FC, r_.nlp), xytext=(.33, 1.88 - .19 * k), fontsize=6, ha="right", va="center", zorder=6,
                arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=.5, shrinkB=1.5, relpos=(1, .5)))
r_ = OTH_HIT.iloc[0]; sx.text(r_.log2FC, r_.nlp + .07, "NT5E", fontsize=6, ha="center", va="bottom")
sx.text(-.04, -np.log10(.05) - .04, "P = 0.05", fontsize=6, ha="right", va="top")
sx.set_xlim(-.75, .75); sx.set_ylim(0, 2.0)
sx.set_xlabel("MES log2FC, next to\nTGFBI-high − low macrophages", fontsize=6, labelpad=1, linespacing=1.0)
sx.set_ylabel("−log10 P", fontsize=6, labelpad=1)
sx.text(.5, 1.0, f"{len(SD)} signalling genes\nin MES-like cells", transform=sx.transAxes, ha="center", va="bottom", fontsize=6, linespacing=1.05)
chevron(41.5, 44.5, AY0 + AH / 2)
from matplotlib.patches import FancyBboxPatch
step(46.0, "2  Linear model in each patient")
def box(x, y, w, h, ec, fc, lw=.6, ls="-"):
    L.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", ec=ec, fc=fc, lw=lw, ls=ls, zorder=2))
box(46.0, -16.0, 19.0, 8.5, CANDC, "#efe6f5", lw=.8)
L.text(55.5, -11.75, "MES-derived\ncandidate RNA", ha="center", va="center", fontsize=6, fontweight="bold", linespacing=1.05, zorder=3)
box(71.0, -16.0, 19.0, 8.5, "#e0703a", "#fdeee6", lw=.8)
L.text(80.5, -11.75, "Macrophage\nTGFBI or CD163", ha="center", va="center", fontsize=6, fontweight="bold", linespacing=1.05, zorder=3)
L.annotate("", xy=(70.9, -11.75), xytext=(65.1, -11.75), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=CANDC, mutation_scale=6), zorder=4)
L.text(68.0, -11.0, "β", fontsize=7.5, fontweight="bold", ha="center", va="bottom")
box(46.0, -37.5, 44.0, 17.0, "#7a8490", "#f3f4f6", ls=(0, (2, 1.2)))
L.text(47.6, -22.3, "Adjusted for (γ)", ha="left", va="center", fontsize=6, fontweight="bold", zorder=3)
ADJ = ["TGFB2 RNA (MES, AC cells)", "Total RNA (MES, AC cells)", "Same gene from AC cells", "Cell counts, each tumour state", "RNA depth, ROI"]
for k, t in enumerate(ADJ):
    L.text(48.0, -25.0 - k * 2.7, "•", ha="left", va="center", fontsize=6, zorder=3); L.text(49.6, -25.0 - k * 2.7, t, ha="left", va="center", fontsize=6, zorder=3)
L.annotate("", xy=(84.0, -16.1), xytext=(84.0, -20.4), arrowprops=dict(arrowstyle="-|>", lw=.6, color="#5a6470", ls=(0, (2, 1.2)), mutation_scale=5), zorder=4)
L.text(84.8, -18.25, "γ", fontsize=7, ha="left", va="center")
chevron(91.0, 94.0, AY0 + AH / 2)
step(95.0, "3  Results")
LB = pd.read_csv(D / "tgfbi_receiver/cell_models/F_patient_betas.tsv", sep="\t"); LB = LB[LB.reportable]   # model F (pre-specified)
SB = pd.read_csv(D / "tgfbi_receiver/cell_models/F_summary.tsv", sep="\t")
CAND = [("THBS1", "MES-like", "THBS1"), ("POSTN", "MES-like", "POSTN"), ("VCAM1", "MES-like", "VCAM1")]
EXPECT = {("TGFBI", "THBS1"): (6, 6, .0409), ("TGFBI", "POSTN"): (6, 6, .0578), ("TGFBI", "VCAM1"): (6, 6, .104),
          ("CD163", "THBS1"): (6, 6, .0143), ("CD163", "POSTN"): (3, 6, .5762), ("CD163", "VCAM1"): (4, 6, .6042)}
for k_, (out, x0) in enumerate((("TGFBI", 114.0), ("CD163", 153.0))):
    rx = ax_mm(x0, AY0, 28.0, AH); clean(rx); rx.axhline(0, color="0.7", lw=.5, zorder=1)
    for i_, (c, s_, lab) in enumerate(CAND):
        dots(rx, i_, LB[(LB.candidate == c) & (LB.source == s_) & (LB.outcome == out)], s=7, w=.15)
        r = SB[(SB.candidate == c) & (SB.source == s_) & (SB.outcome == out)].iloc[0]
        assert (int(r.n_pos), int(r.n_patients), round(float(r.p_t), 4)) == EXPECT[(out, c)], (out, c)
        rx.text(i_, 1.12, f"{int(r.n_pos)}/{int(r.n_patients)}", transform=rx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
        rx.text(i_, 1.02, f"{r.p_t:.3f}", transform=rx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6)
    if k_ == 0:
        rx.text(-.65, 1.12, "Patients > 0", transform=rx.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)
        rx.text(-.65, 1.02, "P", transform=rx.get_xaxis_transform(), ha="right", va="bottom", fontsize=6)
    rx.set_xticks(range(len(CAND))); rx.set_xticklabels([c[2] for c in CAND], fontsize=6); rx.set_xlim(-.6, len(CAND) - .4)
    rx.set_ylim(-.25, .50); rx.set_yticks([-.2, 0, .2, .4])   # the two outcomes on the same y range, zero lines aligned
    rx.set_xlabel("MES-derived candidate", fontsize=6, labelpad=1)
    rx.set_ylabel(f"Macrophage {out}, β\n(per 1 SD of exposure)", fontsize=6, labelpad=1, linespacing=1.0)
    L.text(x0 + 14.0, SY, f"Outcome {out}", ha="center", va="center", fontsize=6.5, fontweight="bold")
# ---------------------------------------------------------------- shared patient legend (bottom)
KY = -EXT + 2.2
present = [p for p in order if p in set(TB.patient) | set(FB.patient) | set(IM.patient) | set(LB[LB.candidate.isin([c[0] for c in CAND]) & (LB.source == "MES-like") & LB.outcome.isin(["TGFBI", "CD163"])].patient)]
assert present == ["GBM1", "GBM2", "GBM3", "GBM4", "GBM5", "GBM6", "GBM7", "GBM9", "GBM10"], present
for i, p in enumerate(present):
    L.scatter(6 + i * 15.0, KY, s=8, color=PCOL[p], lw=0); L.text(7.6 + i * 15.0, KY, p, fontsize=6, va="center")
kx = 6 + len(present) * 15.0
L.plot([kx, kx + 4], [KY, KY], color="black", lw=1.4, solid_capstyle="butt"); L.text(kx + 5.2, KY, "Mean across patients", fontsize=6, va="center")
assert not any((OUT / f"figure6_v42.{e}").exists() for e in ("png", "pdf"))
OUTD = "drafts/"; VEC = OUTD.endswith("vector/")   # code/tools/run_vector.py points the output to the vector subfolder
fig.savefig(OUT / "figure6_v42.png", dpi=600)
fig.canvas.draw(); bb_ = dx.get_position()   # the image box after the equal-aspect adjustment, figure fraction
import json as _json; (OUT / "figure6_v42_dbox.json").write_text(_json.dumps({"x0_mm": bb_.x0 * WMM, "y0_mm": bb_.y0 * (HMM + EXT), "w_mm": bb_.width * WMM, "h_mm": bb_.height * (HMM + EXT), "page_mm": [WMM, HMM + EXT], "schematic_pdf": str(D / "four_source_neighbourhood_v4.pdf")}))
if VEC: d_img.set_visible(False)   # vector run: d comes from the schematic's own vector PDF afterwards
fig.savefig(OUT / "figure6_v42.pdf", dpi=600)   # dpi=600 for the raster panels b and d
print("written; present", present)

