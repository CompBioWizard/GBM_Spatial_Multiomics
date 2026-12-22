#!/usr/bin/env python3
"""Draw main Figure 4: Core vs Edge differential expression in tumour cells and macrophages (a), Ivy GAP validation of the
Core-enriched tumour genes (b) and survival in TCGA (c).

Inputs are read from data/figure_inputs/Fig4/ (project-relative paths).
  a  heatmap of DESeq2 log2FC (colour range -3 to 3, RdBu) for 19 genes in four groups: Tumour Core genes (11), Macrophage genes (3),
     Edge genes (3), IDH-mut genes (SERPINA3, SFRP2).  Columns: glioma type (Glioblastoma, Astrocytoma, Oligodendroglioma) x cell group (all
     malignant, MES, AC, OPC, NPC, macrophages), shown when they have >= 3 patient pairs; n pairs under each column.  Sources:
     gbm/pipeline/de/results_deseq2_main/all_genes.tsv, idhm_de/output/{aa,oligo}/all_genes.tsv and myeloid_de/output/within_all.tsv
     (macrophage-like cells; variant "main").  Rows: genes DE without possible spillover that are also DE in a tumour-state or macrophage
     column, have |log2FC| >= 1 in all malignant glioblastoma cells, or are RGS16, SERPINA3 (survival genes) or SFRP2; Core / Edge groups by
     the sign of the glioblastoma log2FC; Tumour Core genes are DE in a glioblastoma tumour column, the other Core genes form the
     Macrophage group.  The tables hold Edge-vs-Core values; the colour key is labelled log2FC Core vs Edge
     (red = higher in Core, on top).  Dot = DE (adjusted P < 0.05); grey = not tested; star = survival gene of c.
  b  Ivy GAP, 9 IDH-wildtype glioblastomas (gbm/pipeline/ivygap/output/v4_profiles_idhwt): mean z score of the 11 Tumour Core genes by
     anatomic structure (leading edge, infiltrating tumour, cellular tumour, microvascular proliferation, peri-necrotic); box plots (median,
     IQR, whiskers 1.5 IQR) with one point per tumour, points of the same tumour joined (the test is paired by tumour); peri-necrotic vs
     cellular tumour: tumours with a positive difference and adjusted P (tests.tsv).  An arrow, labelled "mean of 11 genes", links the group
     in a to b; the arrow under b gives the Edge -> Core direction.
  c  Kaplan-Meier overall survival in TCGA: RGS16 in glioblastoma (5 years) and SERPINA3 in oligodendroglioma (15 years); High / Low =
     expression above / below the cohort median; Cox model T, E ~ high + age10 + male (HR and P of 'high'); per-patient tables and Cox
     statistics from fig4c_km_patients.tsv and fig4c_stats.tsv.  Under each title, the three-cohort continuous-expression meta-analysis
     (per-s.d. HR, age and sex adjusted, FDR) from gbm/pipeline/survival/output/v2_deseq2_main/survival.tsv and
     idhm_de/output/oligo/survival_with_tcga.tsv (asserted: RGS16 HR 1.218, FDR 0.002905; SERPINA3 HR 1.879, FDR 0.002241).  No
     numbers-at-risk table.
183 mm wide.  Output: figures/Fig4/figure4_v31.{png,pdf} (600 dpi) when run directly; refuses to overwrite."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from common import ROOT, COHORT_NAME
from lifelines import KaplanMeierFitter, CoxPHFitter
from common import CFG; KMP = pd.read_csv(CFG.inputs("Fig4") / "fig4c_km_patients.tsv", sep="\t", float_precision="round_trip"); KMD = {g_: d_.set_index("row").rename_axis(None)[["cohort", "T", "E", "age10", "male", "x"]] for g_, d_ in KMP.groupby("gene", sort=False)}; KMH = {g_: d_.set_index("row").rename_axis(None).high for g_, d_ in KMP.groupby("gene", sort=False)}; KST = pd.read_csv(CFG.inputs("Fig4") / "fig4c_stats.tsv", sep="\t", float_precision="round_trip").set_index("gene")   # per-patient Kaplan-Meier tables and Cox statistics for c, prepared upstream from the TCGA survival data
from pathlib import Path
CC = {"GBM": "#333333", "AA": "#d4a017", "Oligo": "#2a9d8f"}; CORE_COL, EDGE_COL = "#b2182b", "#2166ac"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "hatch.linewidth": .4})
# ---------------------------------------------------------------- data, panel a
CANCERS = ["GBM", "AA", "Oligo"]; COLS = ["Malignant_all", "MES-like", "AC-like", "OPC-like", "NPC-like", "Myeloid"]
LAB = {"Malignant_all": "All", "MES-like": "MES", "AC-like": "AC", "OPC-like": "OPC", "NPC-like": "NPC"}
MYEL = {"GBM": ("macrophage-like", "Mac"), "AA": ("macrophage-like", "Mac"), "Oligo": ("macrophage-like", "Mac")}   # macrophages in all three gliomas; AA / Oligo untestable (main variant has no row)
STAR = {"RGS16": "GBM", "SERPINA3": "Oligo"}; RULE_EXTRA = {"SFRP2"}
KEEP = ["cancer", "group", "gene", "tested", "log2FC", "padj", "n_pairs", "possible_spillover", "de_gene", "highest_type"]
T = {"GBM": pd.read_csv(f"{ROOT}/gbm/pipeline/de/results_deseq2_main/all_genes.tsv", sep="\t")}
for c, d in [("AA", "aa"), ("Oligo", "oligo")]:
    x = pd.read_csv(f"{ROOT}/idhm_de/output/{d}/all_genes.tsv", sep="\t"); T[c] = x[x.variant == "main"]
A = pd.concat([t.assign(cancer=c)[KEEP] for c, t in T.items()], ignore_index=True); A = A[A.group.isin(COLS)]
M = pd.read_csv(f"{ROOT}/myeloid_de/output/within_all.tsv", sep="\t"); M = M[M.variant == "main"]
M = pd.concat([M[(M.cancer == c) & (M.group == g)] for c, (g, _) in MYEL.items()]).assign(group="Myeloid")[KEEP]
MAL = {"MES-like", "AC-like", "OPC-like", "NPC-like"}
A["open"] = A.possible_spillover.fillna(False).astype(bool); M["open"] = M.possible_spillover.fillna(False).astype(bool) | M.highest_type.isin(MAL)
A = pd.concat([A, M], ignore_index=True)
A["de_gene"] = A.de_gene.fillna(False).astype(bool); A["possible_spillover"] = A.possible_spillover.fillna(False).astype(bool)
npairs = A.groupby(["cancer", "group"]).n_pairs.max().to_dict(); D = A[A.de_gene]
clean = set(D[~D.possible_spillover].gene); gm = A[(A.cancer == "GBM") & (A.group == "Malignant_all")].set_index("gene").log2FC
in_col = set(D[(D.group != "Malignant_all") & ~D.possible_spillover].gene)
rows = [g for g in clean if g in in_col or abs(gm.get(g, 0)) >= 1 or g in STAR or g in RULE_EXTRA]
idhm = [g for g in ("SERPINA3", "SFRP2") if g in rows]
gbm_dir = {g: np.sign(A[(A.cancer == "GBM") & (A.gene == g) & A.de_gene & ~A.possible_spillover].log2FC.mean()) for g in rows if g not in idhm}
BLOCKS = [("Core ↑", sorted([g for g in gbm_dir if gbm_dir[g] < 0], key=lambda g: (round(gm.get(g, 0), 3), g))),
          ("Edge ↑", sorted([g for g in gbm_dir if gbm_dir[g] > 0], key=lambda g: (-round(gm.get(g, 0), 3), g))),
          ("IDH-mut", idhm)]
assert sum(len(b) for _, b in BLOCKS) == len(rows) == 19, (len(rows), BLOCKS)

CORE14 = BLOCKS[0][1]; EDGE = BLOCKS[1][1]
tum_clean = set(A[(A.cancer == "GBM") & A.group.isin(["Malignant_all", "MES-like", "AC-like", "OPC-like", "NPC-like"]) & A.de_gene & ~A.possible_spillover].gene)
GROUPS = [("Tumour Core genes", [g for g in CORE14 if g in tum_clean]), ("Macrophage", [g for g in CORE14 if g not in tum_clean]),
          ("Edge ↑", EDGE), ("IDH-mut", idhm)]
assert [len(g) for _, g in GROUPS] == [11, 3, 3, 2], GROUPS
GENES = sum([g for _, g in GROUPS], [])

# ---------------------------------------------------------------- canvas (mm)
WMM = 183; TH, GG, CG, TW = 3.6, 2.2, 1.8, 4.0   # row height, gap between gene groups (2.2 mm, so the vertical group names do not touch), gap between gliomas, column width
X0 = 17.0                                                 # heatmap left edge (gene labels to its left)
COLS_SHOWN = {c: [k for k in COLS if npairs.get((c, k), 0) >= 3] for c in CANCERS}
gh = len(GENES) * TH + (len(GROUPS) - 1) * GG
HDR = 16.0                                                # head + glioma names + rotated column labels above the heatmap
HMM = round(HDR + gh + 7.0, 1)
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
HT = HMM - HDR                                            # heatmap top
# columns (glioma x group) and rows (genes)
xc, x, cspan = {}, X0, []
for c in CANCERS:
    x0 = x
    for k in COLS_SHOWN[c]: xc[(c, k)] = x; x += TW
    cspan.append((c, x0, x)); x += CG
GX1 = x - CG
yg, y, gspan = {}, HT, []
for gn, gl in GROUPS:
    y0 = y
    for g in gl: yg[g] = y - TH; y -= TH
    gspan.append((gn, y, y0)); y -= GG
GY0 = y + GG                                              # heatmap bottom
norm = TwoSlopeNorm(vcenter=0, vmin=-3, vmax=3); cmap = plt.cm.RdBu
for (c, k), xx in xc.items():
    q = A[(A.cancer == c) & (A.group == k)].set_index("gene")
    for g in GENES:
        yy = yg[g]
        if g not in q.index or not q.loc[g, "tested"] or pd.isna(q.loc[g, "log2FC"]):
            L.add_patch(plt.Rectangle((xx, yy), TW, TH, facecolor="0.88", edgecolor="white", lw=.3)); continue
        r = q.loc[g]; L.add_patch(plt.Rectangle((xx, yy), TW, TH, facecolor=cmap(norm(np.clip(r.log2FC, -3, 3))), edgecolor="white", lw=.3))
        if r.de_gene: L.scatter(xx + TW / 2, yy + TH / 2, s=5.0, c="black", lw=0, zorder=3)   # adj. P < 0.05
# column labels (rotated, short), glioma names, n under the columns
for (c, k), xx in xc.items():
    lab = "Mac" if k == "Myeloid" else LAB[k]
    L.text(xx + TW / 2, HT + .8, lab, rotation=90, ha="center", va="bottom", fontsize=6, weight="bold" if k == "Malignant_all" else "normal")
    L.text(xx + TW / 2, GY0 - 1.0, str(npairs.get((c, k), 0)), ha="center", va="top", fontsize=6)
L.text(X0 - 1.0, GY0 - 1.0, "n", ha="right", va="top", fontsize=6, style="italic")
for c, a_, b_ in cspan:
    L.plot([a_ + .2, b_ - .2], [HMM - 9.6] * 2, color=CC[c], lw=1.0, solid_capstyle="butt")
    L.text((a_ + b_) / 2, HMM - 9.1, COHORT_NAME[c][0], ha="center", va="bottom", fontsize=6, weight="bold", color="black")   # black text; the rule carries the glioma colour
# gene labels (left), survival genes bold in glioma colour with a star
for g in GENES:
    st = g in STAR
    L.text(X0 - 1.0, yg[g] + TH / 2, g, ha="right", va="center", fontsize=6, style="italic", weight="bold" if st else "normal", color="black")
    if st: L.scatter(X0 - 3.2 - 1.3 * len(g), yg[g] + TH / 2, marker="*", s=12, color="black", lw=0)   # star: survival gene of c
# braces on the right of the heatmap, group names written vertically beside them
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
def vbrace(x, y0, y1, w=1.6):
    ym_ = (y0 + y1) / 2; verts = [(x, y1), (x + w / 2, y1), (x + w / 2, ym_), (x + w, ym_), (x + w / 2, ym_), (x + w / 2, y0), (x, y0)]
    L.add_patch(PathPatch(MPath(verts), fill=False, lw=.7, color="black", capstyle="round", joinstyle="round"))
BRX = GX1 + .6; GNAME = {"Tumour Core genes": "Tumour Core genes", "Macrophage": "Macrophage\ngenes", "Edge ↑": "Edge genes", "IDH-mut": "IDH-mut\ngenes"}   # an arrow glyph would turn sideways when rotated
for gn, a_, b_ in gspan:
    vbrace(BRX, a_ + .4, b_ - .4)
    L.text(BRX + 2.3, (a_ + b_) / 2, GNAME[gn], rotation=90, ha="left", va="center", fontsize=6, weight="normal", linespacing=1.0, multialignment="center")   # regular weight, so the short groups do not touch
head("a", "Core vs Edge in tumour cells and macrophages", 1.5, HMM - 3.0)
# ---------------------------------------------------------------- b (top right): tumour Core genes in Ivy GAP regions
PV = f"{ROOT}/gbm/pipeline/ivygap/output/v4_profiles_idhwt"
TSc = pd.read_csv(f"{PV}/scores_tumour_structure.tsv", sep="\t", index_col=[0, 1]); TT = pd.read_csv(f"{PV}/tests.tsv", sep="\t")
BX0, BW = 106.0, 75.0
head("b", "Ivy GAP validation of Core-enriched genes", BX0 - 12.0, HMM - 3.0)
core_a, core_b = gspan[0][1], gspan[0][2]; ym = (core_a + core_b) / 2
KH, KYB = 17.0, 7.5                                  # c: Kaplan-Meier height and bottom (no at-risk table)
CHY = KYB + KH + 9.3                                 # c heading (room for the meta-analysis line)
AYb = CHY + 4.8; BY0 = AYb + 9.0; BH = HMM - 12.0 - BY0
cx = fig.add_axes([BX0 / WMM, BY0 / HMM, BW / WMM, BH / HMM])
# a -> b link: the arrow starts right after the vertical "Tumour Core genes" label and ends at the y label of b;
# its explanation sits in a light-grey rounded tag under the arrow (canvas grey of Figure 1)
AX_S, AX_E = BRX + 5.4, BX0 - 10.6
L.annotate("", xy=(AX_E, ym), xytext=(AX_S, ym), arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", lw=1.0, color="#333333", mutation_scale=9, shrinkA=0, shrinkB=0))
from matplotlib.patches import FancyBboxPatch as _FBP
TGW, TGH = 9.6, 5.4; tgx = (AX_S + AX_E) / 2 - TGW / 2; tgy = ym - 1.3 - TGH
L.add_patch(_FBP((tgx, tgy), TGW, TGH, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#F2F3F5", edgecolor="0.6", lw=.4))
L.text(tgx + TGW / 2, tgy + TGH / 2, "mean of\n11 genes", ha="center", va="center", fontsize=6, linespacing=1.05)   # what the arrow means
ST = ["LE", "IT", "CT", "MVP", "PAN"]; NAMES = ["Leading\nedge", "Infiltrating\ntumour", "Cellular\ntumour", "Micro-\nvascular", "Peri-\nnecrotic"]
v = TSc["Tumour Core program"]; rng = np.random.default_rng(0); XY = {}
for j, st in enumerate(ST):
    sel = v[v.index.get_level_values("structure") == st]; yv = sel.values
    cx.boxplot([yv], positions=[j], widths=.5, whis=1.5, showfliers=False, patch_artist=True, zorder=2,
               boxprops=dict(facecolor="white", edgecolor="black", lw=.6), medianprops=dict(color="black", lw=1.1),
               whiskerprops=dict(color="black", lw=.6), capprops=dict(color="black", lw=.6))   # box plot: median, IQR, whiskers 1.5 IQR
    xs_ = j + rng.uniform(-.12, .12, len(yv)); cx.scatter(xs_, yv, s=6, color="0.55", lw=0, zorder=3)
    for (tum, _), x_, y_ in zip(sel.index, xs_, yv): XY.setdefault(tum, []).append((j, x_, y_))
for tum, pts in XY.items():                                             # the same tumour across regions (the test in b is paired by tumour)
    pts = sorted(pts); cx.plot([p[1] for p in pts], [p[2] for p in pts], color="0.72", lw=.4, zorder=2.5)
assert len(XY) == 9
cx.axhline(0, color="0.8", lw=.4, zorder=0)
cx.set_xticks(range(5)); cx.set_xticklabels(NAMES, fontsize=6, linespacing=1.0); cx.set_xlim(-.5, 4.5); cx.set_ylim(-2.0, 2.0); cx.set_yticks([-2, -1, 0, 1, 2])
cx.tick_params(labelsize=6, length=1.5, pad=1)
for s_ in ("top", "right"): cx.spines[s_].set_visible(False)
cx.set_ylabel("Tumour Core genes\n(mean z score)", fontsize=6, labelpad=1, linespacing=1.0)   # same words as the group name in a
t = TT[(TT.contrast == "PAN vs CT") & (TT.group == "Tumour Core program")].iloc[0]
cx.text(.02, .98, f"Each point: one Ivy GAP tumour (9 glioblastomas)\nperi-necrotic > cellular tumour: {int(t.n_positive)}/{int(t.n_tumours)}, adj. P {t.padj:.3f}", transform=cx.transAxes, ha="left", va="top", fontsize=6, linespacing=1.05)
L.annotate("", xy=(BX0 + BW - 11.0, AYb), xytext=(BX0 + 12.0, AYb), arrowprops=dict(arrowstyle="-|>", lw=.6, color="black", mutation_scale=5))
L.text(BX0 + 11.0, AYb, "Edge", ha="right", va="center", fontsize=6); L.text(BX0 + BW - 10.0, AYb, "Core", ha="left", va="center", fontsize=6)   # direction labelled with Edge / Core
# legend for a, split around the arrow: colour bar above it, symbols below it
LGX = BRX + 9.0
L.text(LGX, ym + 30.0, "log2FC,\nCore vs Edge", ha="left", va="top", fontsize=6, linespacing=1.0)   # sign shown as Core vs Edge, so red (Core) is positive
L.text(LGX, ym + 23.6, "Core \u2191", ha="left", va="center", color="black", fontsize=6, weight="bold")   # Core on top
cb = fig.add_axes([(LGX + .3) / WMM, (ym + 7.5) / HMM, 1.8 / WMM, 13.0 / HMM]); cb.imshow(np.linspace(-3, 3, 256)[:, None], aspect="auto", cmap=cmap, norm=norm, extent=[0, 1, -3, 3])   # rows hold Edge-vs-Core values -3..3 top to bottom = Core-vs-Edge +3..-3 (axis)
cb.set_xticks([]); cb.yaxis.tick_right(); cb.set_yticks([-3, 0, 3]); cb.tick_params(labelsize=6, length=1, pad=.6); [s_.set_linewidth(.3) for s_ in cb.spines.values()]
L.text(LGX, ym + 4.6, "Edge \u2191", ha="left", va="center", color="black", fontsize=6, weight="bold")   # placed clear of the tick "−3"
ly = BY0 - 1.0   # symbols at the lower left of b, below its y ticks and left of its x labels
L.scatter(LGX + .9, ly, marker="*", s=12, color="black", lw=0); L.text(LGX + 2.4, ly, "Survival (c)", ha="left", va="center", fontsize=6)
L.add_patch(plt.Rectangle((LGX - .2, ly - 4.4), 2.2, 1.8, facecolor="0.88", edgecolor="none")); L.text(LGX + 2.4, ly - 3.5, "not tested", ha="left", va="center", fontsize=6)
L.scatter(LGX + .9, ly - 7.0, s=5.0, c="black", lw=0); L.text(LGX + 2.4, ly - 7.0, "DE", ha="left", va="center", fontsize=6)
# ---------------------------------------------------------------- c (under b): Kaplan-Meier, TCGA only, side by side, flatter
KX_0 = BX0 - 10.0; KW = (BX0 + BW - KX_0 - 11.0) / 2; KXS = [KX_0, KX_0 + KW + 11.0]   # c starts 10 mm left of b
head("c", "Survival in TCGA", KX_0 - 10.0, CHY)
KM = [("RGS16", "GBM", KMD["RGS16"], 5), ("SERPINA3", "Oligo", KMD["SERPINA3"], 15)]   # per-patient tables (TCGA_U133A / TCGA_LGG rows of km_survival)
# three-cohort continuous-expression meta-analysis on the panel (per-s.d. HR, age and sex adjusted), read from the result tables
_mg = pd.read_csv(f"{ROOT}/gbm/pipeline/survival/output/v2_deseq2_main/survival.tsv", sep="\t").set_index("gene").loc["RGS16"]
_mo = pd.read_csv(f"{ROOT}/idhm_de/output/oligo/survival_with_tcga.tsv", sep="\t").query("gene == 'SERPINA3' and model == 'age_sex'").iloc[0]
assert abs(_mg.HR - 1.218) < 1e-3 and abs(_mg.FDR - 0.002905) < 1e-5 and int(_mg.cohorts) == 3 and abs(_mo.HR - 1.879) < 1e-3 and abs(_mo.FDR - 0.002241) < 1e-5 and int(_mo.cohorts) == 3
META = {"GBM": (_mg.HR, _mg.FDR), "Oligo": (_mo.HR, _mo.FDR)}
for k, (gene, c, Dk, tmax) in enumerate(KM):
    Dk = Dk.dropna(subset=["T", "E", "x", "age10", "male"]).copy(); Dk["high"] = KMH[gene]   # High / Low group (x > cohort median), from the prepared table
    cox = KST.loc[gene]   # Cox summary row 'high' (T, E ~ high + age10 + male), fitted upstream and read from fig4c_stats.tsv
    KX0 = KXS[k]; kx = fig.add_axes([KX0 / WMM, KYB / HMM, KW / WMM, KH / HMM])
    for s_ in ("top", "right"): kx.spines[s_].set_visible(False)
    for hi, col, lab in ((0, "0.6", "Low"), (1, CC[c], "High")):
        q = Dk[Dk.high == hi]; km = KaplanMeierFitter().fit(q["T"], q["E"]); sf = km.survival_function_
        kx.step(sf.index, sf.iloc[:, 0], where="post", color=col, lw=.9, label=lab)
        cens = q[(q.E == 0) & (q["T"] <= tmax)]["T"]; kx.scatter(cens, km.predict(cens), marker="|", s=4, color=col, lw=.4)
    kx.set_xlim(0, tmax); kx.set_ylim(0, 1.03); kx.set_yticks([0, .5, 1]); kx.set_xticks(range(0, tmax + 1, 1 if tmax <= 5 else 5)); kx.tick_params(labelsize=6, length=1.5, pad=1)
    kx.set_xlabel("Years", fontsize=6, labelpad=.5); kx.set_ylabel("Overall\nsurvival", fontsize=6, labelpad=1, linespacing=1.0)
    kx.legend(loc="upper right", bbox_to_anchor=(1, .62) if c == "GBM" else (1.04, .97), fontsize=6, frameon=False, handlelength=.8,
              handletextpad=.4, borderaxespad=.1, labelspacing=.2)
    if c == "GBM": kx.text(1.0, 1.04, f"HR {np.exp(cox['coef']):.2f}, P = {cox['p']:.3f}\n{len(Dk)} patients, {int(Dk.E.sum())} deaths", transform=kx.transAxes, ha="right", va="top", fontsize=6, linespacing=1.05)
    else: kx.text(.03, .03, f"HR {np.exp(cox['coef']):.2f}, P = {cox['p']:.3f}\n{len(Dk)} patients, {int(Dk.E.sum())} deaths", transform=kx.transAxes, ha="left", va="bottom", fontsize=6, linespacing=1.05)
    TY = KYB + KH + 6.4                                 # title row above the axes
    tn = L.text(KX0 - 7.0, TY, COHORT_NAME[c][0], fontsize=6.5, fontweight="bold", color="black", va="center")
    L.text(KX0 - 7.0 + {"GBM": 15.5, "Oligo": 21.5}[c], TY, gene, fontsize=6.5, fontweight="bold", style="italic", color="black", va="center")
    L.plot([KX0 - 7.0, KX0 - 7.0 + {"GBM": 14.0, "Oligo": 20.0}[c]], [TY - 1.7] * 2, color=CC[c], lw=1.0, solid_capstyle="butt")   # colour rule under the glioma name
    hr_m, fdr_m = META[c]
    L.text(KX0 - 7.0, KYB + KH + 2.9, f"3 cohorts: HR {hr_m:.2f} per s.d., FDR {fdr_m:.3f}", fontsize=6, va="center")   # meta-analysis line
if __name__ == "__main__":
    OUT = CFG.drafts("Fig4"); assert not any((OUT / f"figure4_v31.{e}").exists() for e in ("png", "pdf")), "v31 exists"   # output: figures/Fig4/
    for ext in ("png", "pdf"): fig.savefig(OUT / f"figure4_v31.{ext}", dpi=600)
print("size mm", WMM, HMM, "| heatmap x", X0, "-", round(GX1, 1), "| heatmap y", round(GY0, 1), "-", round(HT, 1), "| b y", round(BY0, 1), "| legend bottom", round(ly - 6.8, 1), "| KM y", KYB)
