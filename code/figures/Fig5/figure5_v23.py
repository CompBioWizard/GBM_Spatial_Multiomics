"""Draw main Figure 5: recurrent tumour niches in glioblastoma and the macrophages they hold.

Inputs are read from data/figure_inputs/Fig5/ (project-relative paths); nucleus outlines, H&E fields, grid niches and cell centroids of the
example ROI were extracted upstream from the full data.
  a  the five niches S1-S5 (one example each, selected_niche_examples.tsv): a 200 x 200 um H&E field (sampled at 0.25 um, 800 x 800 points,
     through the per-ROI H&E-Xenium affine) above the nucleus outlines coloured by RNA cell type (displayed_nuclei.tsv.gz); 50 um scale bars.
  b  tumour-state neighbourhoods, Core and Edge pooled, three glioma types: patient median of the log2 ratio of non-tumour neighbours within
     50 um, state vs other tumour states (distance_matrix/output/v2/matrix_cells.tsv, metric count, level a_region); lighter cell with a dot =
     not consistent across patients; grey = not evaluable (< 3 patients); Astrocyte row omitted; 72 cells (asserted).
  c  share of niches S3-S5 in Core and Edge, 6 paired patients (B_niche_shares/roi_shares.tsv): box plots with per-patient points; broken y
     axis, lower part 0-56 % and upper part 96-101 %, so values near 100 % are ordinary points; "E > C" / "C > E" by the majority of
     patients (counts in the caption).
  d  macrophages in niche S4 vs S1 + S2 (gbm/pipeline/niche_macrophage_de, DESeq2, 4 patients; 27 DE genes, asserted): the niche map of the
     example ROI (GBM9 Core, the ROI with the most niches holding >= 20 macrophages; asserted) with its macrophages (scale bar 100 um); the
     volcano (genes without adjusted P not drawn) with labels for the 5 most significant DE genes outside e, GPNMB and the homeostatic-microglia
     genes P2RY12, CX3CR1, P2RY13, and TGFBI (not DE) as a legend entry; crops i and ii: the most interior macrophage of S4 and of S1 or S2
     (largest share of grid points within 50 um in its own niche, then the largest distance to another niche, then cell id) over the niche
     grid, whose 110 x 110 um fields may not overlap those of e (|dx| >= 110 um or |dy| >= 110 um); per-patient log2FC of six genes.
  e  macrophages whose malignant neighbours within 50 um are mostly MES-like vs the rest of the same ROI (acmes_env_macrophage_de,
     rest/MES_vs_rest, 7 patients; 20 DE genes, asserted): the MES-dominant macrophage of GBM9 Core with the most malignant neighbours and the
     macrophage of the rest (>= 3 malignant neighbours) with the most malignant neighbours (ties by cell id), with the 50 um counting radius;
     per-patient log2FC of the same six genes.
Per-patient plots of d and e share rows: GPNMB | P2RY12, CX3CR1, P2RY13 (homeostatic microglia) | HLA-DMB | TGFBI, with the DESeq2 estimate
(black bar), q value and number of patients with the same direction; estimates, q values and counts are asserted against fixed values.
Volcano colours as in Figure 4 (#b2182b higher in S4, #2166ac higher in S1 + S2); patient colours as in Figure 6 (GBM5 added).
183 mm wide.  Output: figures/Fig5/figure5_v23.{png,pdf} (600 dpi) when run directly; refuses to overwrite."""
import json
from pathlib import Path
import numpy as np, pandas as pd   # H&E fields are read as prepared PNG files (panel a)
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["text.hinting"] = "no_hinting"   # volcano labels are placed from measured text extents, which depend on FreeType hinting; off = same placement on any machine
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.ndimage import map_coordinates
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG   # config.py from code/; volcano_common.py lies next to this script (its folder is on sys.path)
from volcano_common import draw_updown, repel   # imported before the rcParams below (the module sets its own defaults)
import volcano_common; volcano_common.UPDOWN.update({"up": "#b2182b", "down": "#2166ac"})   # Figure 4 red / blue poles (set here; volcano_common.py unchanged)
ROOT = CFG.inputs("Fig5"); FIG = ROOT / "Figures/Figure5_Niche"; CO = FIG / "compute/output/v1"   # ROOT = data/figure_inputs/Fig5/ (copies keep their project-relative paths)
CCI = ROOT / "cell_cell_interactions/figures"
HE = ROOT / "HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff"
TR = ROOT / "HE_Xenium_Dissections/Xenium_HE_alignment/alignment_results/transforms/per_core_affine_xenium_um_to_he_px_refit.json"
BOUND = ROOT / "Xenium Dataset/nucleus_boundaries.parquet"
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
PAL = pd.read_csv(ROOT / "Figures/Glioma_Proportions/data/palette.tsv", sep="\t").set_index("category").hex.to_dict()
PCOL = {"GBM1": "#0072B2", "GBM2": "#E69F00", "GBM3": "#009E73", "GBM4": "#999933", "GBM5": "#882255", "GBM6": "#CC79A7", "GBM7": "#56B4E9",
        "GBM9": "#D55E00", "GBM10": "#4d4d4d"}   # Figure 6 palette; GBM5 (not in Figure 6) added
COHORT = {"GBM": ("Glioblastoma", "#333333"), "AA": ("Astrocytoma", "#d4a017"), "Oligo": ("Oligodendroglioma", "#2a9d8f")}
STATES = ["AC-like", "OPC-like", "NPC-like", "MES-like"]
TARGETS = ["Macrophage-like", "Microglia-like", "Vascular", "Fibroblast/stromal", "Oligodendrocyte", "Astrocyte-lineage", "Neuron"]
TLAB = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "Vascular": "Vascular", "Fibroblast/stromal": "Fibroblast",
        "Oligodendrocyte": "Oligodendrocyte", "Astrocyte-lineage": "Astrocyte", "Neuron": "Neuron"}
NS = pd.read_csv(CO / "B_niche_shares/roi_shares.tsv", sep="\t")
WMM, HMM = 183, 192; DY = 52.0   # row 3 (d, e) under row 2
OFF = 800 * 25.4 / 600   # extra height below the base canvas; a whole number of pixels (800) at 600 dpi, so the upper rows rasterise unchanged
fig = plt.figure(figsize=(WMM / 25.4, (HMM + OFF) / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(-OFF, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, (y + OFF) / (HMM + OFF), w / WMM, h / (HMM + OFF)])   # offset by OFF
# ---------------------------------------------------------------- a: five niches in tissue
head("a", "Recurrent niches in glioblastoma", 1.5, HMM - 3.0)
chosen = pd.read_csv(CCI / "design_v6/selected_niche_examples.tsv", sep="\t").sort_values("niche")
disp = pd.read_csv(CCI / "design_v8/displayed_nuclei.tsv.gz", sep="\t")
_pz = np.load(ROOT / "fig5a_nucleus_polygons.npz"); polys = pd.DataFrame({k_: _pz[k_] for k_ in ("cell_id", "vertex_x", "vertex_y")}, index=_pz["index"]); from PIL import Image   # nucleus-boundary rows of the displayed nuclei, extracted upstream from the Xenium nucleus-boundary table
DT = {"AC-like": PAL["AC-like"], "OPC-like": PAL["OPC-like"], "NPC-like": PAL["NPC-like"], "MES-like": PAL["MES-like"], "macrophage": PAL["Macrophage-like"],
      "microglia": PAL["Microglia-like"], "T": PAL["T-like"], "vascular": PAL["Vascular"], "stromal": PAL["Fibroblast/stromal"], "brain": "#a9a9a9", "Unclassified / QC": "#e3e3e3"}
NAMES = {1: "S1  OPC-rich", 2: "S2  AC-rich", 3: "S3  NPC / microglia", 4: "S4  MES / macrophage /\nfibroblast", 5: "S5  Normal brain /\nvascular"}
PW = 33.3; PX0 = 5.5; PSTEP = 35.9   # the five images start next to the row labels and fill the width
ty = HMM - 7.5; hy = ty - 5.5 - PW; ry = hy - 1.6 - PW
for i, q in enumerate(chosen.itertuples()):
    x = PX0 + i * PSTEP
    L.text(x, ty, NAMES[q.niche], ha="left", va="top", fontsize=6, weight="bold", linespacing=1.0)
    ids = disp[disp.niche.eq(q.niche)].set_index("cell"); p = polys[polys.cell_id.isin(ids.index)]
    shapes, cols = [], []
    for cid, g in p.groupby("cell_id", sort=False):
        shapes.append(g[["vertex_x", "vertex_y"]].to_numpy(float) - [q.x_um - 100, q.y_um - 100]); cols.append(DT[ids.loc[cid, "display_type"]])
    assert len(shapes) == len(ids)
    # H&E field: the registration check and the per-ROI affine were applied upstream, sampling the 200 x 200 um field (800 x 800 points,
    # 0.25 um) of the full-resolution H&E image
    crop = np.asarray(Image.open(ROOT / "fig5a_he" / f"{q.roi}.png"))   # resampled field (map_coordinates, order 1; uint8 800 x 800 x 3) stored as a lossless PNG
    a1 = ax_mm(x, hy, PW, PW); a1.imshow(crop, extent=[0, 200, 200, 0]); a1.set_xticks([]); a1.set_yticks([])
    a2 = ax_mm(x, ry, PW, PW); a2.set_facecolor("white"); a2.add_collection(PolyCollection(shapes, facecolors=cols, edgecolors="white", linewidths=.13))
    a2.set_xlim(0, 200); a2.set_ylim(200, 0); a2.set_xticks([]); a2.set_yticks([])
    for a_ in (a1, a2):
        for s_ in a_.spines.values(): s_.set_linewidth(.3)
        a_.plot([140, 190], [188, 188], color="black", lw=1.2); a_.text(165, 186.5, "50 µm", ha="center", va="bottom", fontsize=6, color="black")
    pass
L.text(2.6, hy + PW / 2, "H&E", rotation=90, ha="center", va="center", fontsize=6, weight="bold")
L.text(2.6, ry + PW / 2, "RNA cell types", rotation=90, ha="center", va="center", fontsize=6, weight="bold")
LEG = [("AC", PAL["AC-like"]), ("OPC", PAL["OPC-like"]), ("NPC", PAL["NPC-like"]), ("MES", PAL["MES-like"]), ("Macrophage", PAL["Macrophage-like"]),
       ("Microglia", PAL["Microglia-like"]), ("T cell", PAL["T-like"]), ("Vascular", PAL["Vascular"]), ("Fibroblast", PAL["Fibroblast/stromal"]),
       ("Normal brain", "#a9a9a9"), ("Unclassified", "#e3e3e3")]
lx = 5.5; ly = ry - 3.2
for lab, col in LEG:
    L.add_patch(plt.Rectangle((lx, ly - .9), 2.0, 1.8, facecolor=col, edgecolor="none")); L.text(lx + 2.6, ly, lab, ha="left", va="center", fontsize=6)
    lx += 2.6 + len(lab) * 1.15 + 2.6
# ---------------------------------------------------------------- row 2 geometry
R2 = ly - 6.5; PY0, PY1 = 9.0 + DY, R2 - 9.0     # titles at R2; plot axes from PY0 to PY1 (row 2 lifted by DY)
# ---------------------------------------------------------------- c: niche share, Core vs Edge, 6 paired patients
XB = 142.0   # niche share (c) right of the matrix
head("c", "Niche share (6 patients)", XB + 1.5, R2)
PAIRED = ["GBM1", "GBM3", "GBM5", "GBM7", "GBM9", "GBM10"]
BT, BG = 4.0, 1.5; BTOP = PY1 - 2.0; HL = BTOP - BT - BG - PY0; YLO, YHI = -1.5, 56.0   # broken y axis (upper BT mm, gap BG mm)
bx = ax_mm(XB + 10.0, PY0, 25.0, HL); bxT = ax_mm(XB + 10.0, BTOP - BT, 25.0, BT)
for a_ in (bx, bxT): a_.axvspan(1 - .45, 1 + .45, color=PAL["MES-like"], alpha=.12, lw=0, zorder=0)
BXK = dict(widths=.3, showfliers=False, medianprops=dict(color="black", lw=.7), boxprops=dict(lw=.5), whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
SHOW = [3, 4, 5]; YCAP = 50.0
for j, n in enumerate(SHOW):
    w = NS[NS.niche.eq(n) & NS.patient.isin(PAIRED)].pivot_table(index="patient", columns="region", values="share") * 100
    assert len(w) == 6 and w.notna().all().all()
    bx.boxplot([w.Core, w.Edge], positions=[j - .2, j + .2], zorder=1, **BXK)
    up, dn = int((w.Edge > w.Core).sum()), int((w.Core > w.Edge).sum())
    lab = "E > C" if up > dn else "C > E"   # patient counts are given in the caption
    bxT.text(j, 1.15, lab, transform=bxT.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, linespacing=1.0)   # above the upper axis
    for k_, (pt, r) in enumerate(w.iterrows()):   # points only, no connecting lines; small fixed offsets so tied zeros stay visible
        dx_ = (k_ - 2.5) * .03
        for xp_, v_ in ((j - .2 + dx_, r.Core), (j + .2 + dx_, r.Edge)):   # values above 50 % go to the upper axis
            if v_ <= YCAP: bx.scatter([xp_], [v_], s=5, color=PCOL[pt], lw=0, zorder=3)
            else: assert v_ > 96; bxT.scatter([xp_], [v_], s=5, color=PCOL[pt], lw=0, zorder=3)   # upper axis, an ordinary point
bx.set_xlim(-.55, len(SHOW) - .45); bx.set_ylim(YLO, YHI); bx.set_yticks([0, 25, 50])   # 50 sits ~2.5 mm below the break
bxT.set_xlim(-.55, len(SHOW) - .45); bxT.set_ylim(96, 101); bxT.set_yticks([100]); bxT.tick_params(labelsize=6, length=1.5, pad=1); bxT.tick_params(axis="x", bottom=False, labelbottom=False)
for s_ in ("top", "right", "bottom"): bxT.spines[s_].set_visible(False)
for a_, yy, h_ in ((bxT, 0.0, BT), (bx, 1.0, HL)):   # break marks on the y axis (as Fig 1 d), 1.6 x 1.0 mm
    a_.plot([-0.8 / 25, 0.8 / 25], [yy - 0.5 / h_, yy + 0.5 / h_], transform=a_.transAxes, color="black", lw=0.6, clip_on=False)
bx.set_xticks([j + d for j in range(len(SHOW)) for d in (-.2, .2)]); bx.set_xticklabels(["C", "E"] * len(SHOW), fontsize=6)
for j, n in enumerate(SHOW): bx.text(j, YLO - 4.56 * (YHI - YLO) / HL, f"S{n}", ha="center", va="top", fontsize=6, weight="bold", transform=bx.transData, clip_on=False)
bx.tick_params(labelsize=6, length=1.5, pad=1)
for s_ in ("top", "right"): bx.spines[s_].set_visible(False)
bx.set_ylabel("% of ROI", fontsize=6, labelpad=1)
KP = sorted(set(PAIRED), key=lambda p: int(p[3:]))   # patient key for c and d (the d patients GBM1, 7, 9, 10 are all in c)
L.text(XB + 2.0, R2 - 3.6, "Patients", fontsize=6, weight="bold", va="center")   # 2 rows x 3, inside the width of c
for i_, pt in enumerate(KP):
    kx_, ky_ = XB + 12.5 + (i_ % 3) * 8.6, R2 - 3.6 - (i_ // 3) * 2.6
    L.scatter([kx_], [ky_], s=7, color=PCOL[pt], lw=0); L.text(kx_ + 1.3, ky_, pt, fontsize=6, va="center")
# ---------------------------------------------------------------- b: pooled Core + Edge distance-count matrix, three gliomas
DM = pd.read_csv(FIG / "distance_matrix/output/v2/matrix_cells.tsv", sep="\t")
DM = DM[(DM.metric == "count") & (DM.level == "a_region")].set_index(["cohort", "state", "target"]); assert not DM.index.duplicated().any()
TG8 = ["Macrophage-like", "Microglia-like", "Vascular", "Fibroblast/stromal", "Oligodendrocyte", "Neuron"]   # Astrocyte row omitted
TLAB = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "Vascular": "Vascular", "Fibroblast/stromal": "Fibroblast",
        "Oligodendrocyte": "Oligodendrocyte", "Neuron": "Neuron"}
X0, TW, TH, SG, CG = 19.5, 9.0, 4.0, 0.5, 4.0   # matrix at the left of row 2; 9.0 mm cells
head("b", "Tumour-state neighbourhoods", 1.5, R2)
gtop = R2 - 13.0; cmap = plt.cm.PRGn; norm = TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1); NAFILL = "#e5e5e5"
def na_cell(x, y, w, h):
    L.add_patch(plt.Rectangle((x, y), w, h, facecolor=NAFILL, edgecolor="white", lw=.35))
    L.plot([x + w * .37, x + w * .63], [y + h / 2] * 2, color="black", lw=.5, solid_capstyle="butt")
x = X0; ncell = dict(full=0, light=0, na=0)
for c in COHORT:
    x0 = x
    for st in STATES:
        L.text(x + TW / 2, gtop + 1.0, st.replace("-like", ""), ha="center", va="bottom", fontsize=6, weight="bold")
        for i, t in enumerate(TG8):
            yy = gtop - (i + 1) * TH; key = (c, st, t)
            if key not in DM.index or not DM.loc[key, "shown"]: na_cell(x, yy, TW, TH); ncell["na"] += 1; continue
            r = DM.loc[key]; fc_ = np.array(cmap(norm(np.clip(r.median_log2r, -1, 1)))[:3])
            if not r.consistent: fc_ = fc_ * .5 + .5
            L.add_patch(plt.Rectangle((x, yy), TW, TH, facecolor=fc_, edgecolor="white", lw=.35))
            if r.consistent: ncell["full"] += 1
            else: L.scatter([x + TW / 2], [yy + TH / 2], s=1.6, color="black", lw=0, zorder=5); ncell["light"] += 1
        x += TW + SG
    x -= SG
    L.plot([x0 + .2, x - .2], [gtop + 5.0, gtop + 5.0], color=COHORT[c][1], lw=1.2, solid_capstyle="butt")
    L.text((x0 + x) / 2, gtop + 5.6, COHORT[c][0], ha="center", va="bottom", fontsize=6.5, weight="bold")   # black text; cohort colour on the bar
    x += CG
AX1 = x - CG; sub = DM.loc[[k for k in DM.index if k[2] in TG8]]
assert ncell["full"] == int((sub.shown & sub.consistent).sum()) and ncell["light"] == int((sub.shown & ~sub.consistent).sum()) and sum(ncell.values()) == 72
for i, t in enumerate(TG8): L.text(X0 - .8, gtop - (i + .5) * TH, TLAB[t], ha="right", va="center", fontsize=6)
gbot = gtop - len(TG8) * TH
cb = ax_mm(X0, gbot - 5.0, 18.0, 1.6); cb.imshow(np.linspace(-1, 1, 256)[None, :], aspect="auto", cmap=cmap, norm=norm, extent=[-1, 1, 0, 1])
cb.set_yticks([]); cb.set_xticks([-1, 0, 1]); cb.set_xticklabels(["≤−1", "0", "≥1"]); cb.tick_params(labelsize=6, length=1, pad=.6); [s_.set_linewidth(.3) for s_ in cb.spines.values()]
L.text(X0 + 20.0, gbot - 4.2, "log2 ratio of non-tumour neighbours within 50 µm, state vs other tumour states (patient median)", ha="left", va="center", fontsize=6)
ly2 = gbot - 8.4; full_ = np.array(cmap(norm(.65))[:3])
L.add_patch(plt.Rectangle((X0 + 20.0, ly2 - .8), 2.6, 1.6, facecolor=full_, edgecolor="none")); L.text(X0 + 23.3, ly2, "consistent across patients", ha="left", va="center", fontsize=6)
L.add_patch(plt.Rectangle((X0 + 52.0, ly2 - .8), 2.6, 1.6, facecolor=full_ * .5 + .5, edgecolor="none")); L.scatter([X0 + 53.3], [ly2], s=1.6, color="black", lw=0, zorder=5)
L.text(X0 + 55.3, ly2, "not consistent (lighter, dot)", ha="left", va="center", fontsize=6)
na_cell(X0 + 86.0, ly2 - .8, 2.6, 1.6); L.text(X0 + 89.3, ly2, "not evaluable (< 3 patients)", ha="left", va="center", fontsize=6)
# ---------------------------------------------------------------- row 3 geometry and shared data
pass   # the annotated cell object is not read here: centroids and cells of the example ROI come from prepared tables (below)
from matplotlib.lines import Line2D
SR = ROOT / "gbm/pipeline/state_resolved/output/v1/6_5c_niche_macrophages"; PIPE = ROOT / "gbm/pipeline"; NDE = PIPE / "niche_macrophage_de/output/v1"
NA = pd.read_csv(SR / "roi_niche_adjusted_means.tsv", sep="\t"); NM = pd.read_csv(SR / "macrophages.tsv.gz", sep="\t", index_col=0)
NC = {"S1": PAL["OPC-like"], "S2": PAL["AC-like"], "S3": PAL["NPC-like"], "S4": PAL["MES-like"], "S5": "#b3b3b3"}
NLAB = {"S1": "S1 OPC-rich", "S2": "S2 AC-rich", "S3": "S3 NPC / microglia", "S4": "S4 MES / macrophage /\nfibroblast", "S5": "S5 Normal brain /\nvascular"}
R3 = PY0 - 12.0
# ---------------------------------------------------------------- d: example ROI + volcano, macrophages in S4 vs S1 + S2
cnt = NA[NA.gene == "TREM2"].groupby("roi").agg(n=("niche", "size"), mac=("macrophages", "sum")).sort_values(["n", "mac"], ascending=False); EX = cnt.index[0]
assert EX == "GBM9_Core"   # example rule: the ROI with the most niches holding >= 20 macrophages
gg = pd.read_csv(ROOT / f"fig5d_grid_niches_{EX}.tsv", sep="\t", index_col=0, float_precision="round_trip"); gg = gg[gg.ok50 & gg.primary_adequate & (gg.roi == EX)].copy()   # grid-point niches of the example ROI (rows of niche_redo/output/v1/.../grid_niches.parquet)
gg["niche"] = "S" + gg.niche.astype(int).astype(str)
xyo = pd.read_csv(ROOT / "fig5d_macrophage_centroids.tsv", sep="\t", index_col=0, float_precision="round_trip"); mmac = NM[NM.roi == EX].join(xyo)   # x / y centroids (annotated cell object, obs) of the cells in macrophages.tsv.gz
head("d", "Macrophages in niche S4 vs S1 + S2 (4 patients)", 1.5, R3)   # d = map + volcano + per-patient genes
mx = ax_mm(5.0, 8.5, 34.0, 34.0); mx.set_aspect("equal"); mx.axis("off"); gx0, gy0 = gg.x_um.min(), gg.y_um.min()   # map above the volcano
for n, q in gg.groupby("niche"): mx.scatter(q.x_um - gx0, -(q.y_um - gy0), s=3.0, marker="s", lw=0, color=NC[n], alpha=.85)
mx.scatter(mmac.x_centroid - gx0, -(mmac.y_centroid - gy0), s=1.2, color="black", lw=0, zorder=3)
yb_ = -(gg.y_um.max() - gy0) - 25; mx.plot([0, 100], [yb_, yb_], color="black", lw=.8); mx.text(50, yb_ + 20, "100 µm", ha="center", va="bottom", fontsize=6, color="black")   # scale bar 100 um
# the two example macrophages of e (MES-dominant and rest), chosen by fixed rules in GBM9 Core
MAC_ENV = pd.read_csv(PIPE / "acmes_env_macrophage_de/output/v1/macrophages.tsv.gz", sep="\t").set_index("cell_id"); ME9 = MAC_ENV[MAC_ENV.roi == EX]
ex_mes = ME9[ME9.env_MES == "MES"].reset_index().sort_values(["n_malignant", "cell_id"], ascending=[False, True]).cell_id.iloc[0]   # most malignant neighbours
ex_rest = ME9[(ME9.env_MES != "MES") & (ME9.n_malignant >= 3)].reset_index().sort_values(["n_malignant", "cell_id"], ascending=[False, True]).cell_id.iloc[0]
HALF = 55.0
from scipy.spatial import cKDTree
tg_ = cKDTree(gg[["x_um", "y_um"]].to_numpy()); ggn = gg.niche.to_numpy()
def interior(cid, n_):   # fraction of grid points within 50 um in the macrophage's niche, then distance to the nearest grid point of another niche
    p_ = mmac.loc[cid, ["x_centroid", "y_centroid"]].to_numpy(float); idx = tg_.query_ball_point(p_, 50.0)
    oth = gg[ggn != n_][["x_um", "y_um"]].to_numpy(); return (np.mean(ggn[idx] == n_) if idx else 0.0), float(np.min(np.hypot(*(oth - p_).T)))
def pick(niches):   # most interior macrophage of the niche(s); its window may not overlap those of the e examples
    far = lambda cid: all(np.max(np.abs(mmac.loc[cid, ["x_centroid", "y_centroid"]].to_numpy(float) - mmac.loc[e_, ["x_centroid", "y_centroid"]].to_numpy(float))) >= 2 * HALF for e_ in (ex_mes, ex_rest))   # square fields do not overlap iff |dx| or |dy| >= 110 um
    c_ = [(cid, *interior(cid, r_.niche)) for cid, r_ in mmac.iterrows() if r_.niche in niches and far(cid)]
    return sorted(c_, key=lambda t: (-t[1], -t[2], t[0]))[0][0]
ex_s4 = pick({"S4"}); ex_s12 = pick({"S1", "S2"})
for cid, lab in ((ex_s4, "i"), (ex_s12, "ii")):
    cx_, cy_ = mmac.loc[cid, "x_centroid"] - gx0, -(mmac.loc[cid, "y_centroid"] - gy0)
    mx.add_patch(plt.Rectangle((cx_ - HALF, cy_ - HALF), 2 * HALF, 2 * HALF, facecolor="none", edgecolor="black", lw=.6, zorder=5))
    mx.text(cx_ + HALF + 12, cy_ + HALF, lab, ha="left", va="top", fontsize=6, zorder=6, bbox=dict(fc="white", ec="none", pad=.3))

L.text(22.0, R3 - 4.4, f"Example: {EX.replace('_', ' ')}", ha="center", va="center", fontsize=6)
# compact legend, 3 rows x 2 columns (full niche names in the titles of a)
LG2 = [("S1", "S1 OPC-rich"), ("S2", "S2 AC-rich"), ("S3", "S3 NPC / microglia"), ("S4", "S4 MES-rich"), ("S5", "S5 Brain / vascular"), ("mac", "Macrophage")]
for k, (n, lab) in enumerate(LG2):
    lx_, ly_ = 3.0 + (k % 2) * 25.0, 5.2 - (k // 2) * 2.8
    if n == "mac": L.scatter([lx_ + .8], [ly_], s=4, color="black", lw=0)
    else: L.add_patch(plt.Rectangle((lx_, ly_ - .8), 1.6, 1.6, facecolor=NC[n], edgecolor="none"))
    L.text(lx_ + 2.3, ly_, lab, ha="left", va="center", fontsize=6)
DV = pd.read_csv(NDE / "all_genes.tsv", sep="\t"); T = DV[DV.tested]; assert int(T.de_gene.sum()) == 27
vx = ax_mm(57.0, 16.0, 50.0, 28.0)   # below the map; no subtitle (the header of d names the comparison); fixed size for the hand-placed labels
_, n_na = draw_updown(vx, T, "log2FC", "padj", "", "log2FC, S4 vs S1 + S2", "higher in S4", "higher in S1 + S2"); assert n_na == 62
vx.set_ylim(0, 34)   # head room for the legend above OLIG1
vx.set_ylabel("−log10 adjusted P", fontsize=6, labelpad=1); vx.set_xlabel("log2FC, S4 vs S1 + S2", fontsize=6, labelpad=1); vx.tick_params(labelsize=6, length=1.5, pad=1)
EG = ["GPNMB", "TGFBI", "P2RY12", "CX3CR1", "P2RY13"]   # the genes of e (not ringed in the volcano)
# legend drawn after the TGFBI point (below)
TOP = T[T.de_gene & ~T.gene.isin(EG)].nsmallest(5, "padj").gene.tolist()   # 5 genes, so the labels do not crowd the microglia genes
VLAB = [(r.log2FC, -np.log10(r.padj), r.gene, False) for r in T[T.gene.isin(TOP) & ~T.gene.isin(["LOX", "CAV1"])].itertuples()]; assert {"LOX", "CAV1"} <= set(TOP)   # LOX, CAV1 and GPNMB are labelled by hand (below); no bold
GPX, GPY = 1.95, 13.6   # GPNMB label position (data units)
MG = ["P2RY12", "CX3CR1", "P2RY13"]   # labelled by hand (clustered just above the threshold); stacked in the free space between the fold-change lines
# TGFBI (not DE): its grey point sits under the S4 cluster, so it is redrawn on top and named in the legend
tg_ = T.set_index("gene").loc["TGFBI"]; tx_, ty_ = tg_.log2FC, -np.log10(tg_.padj)
vx.scatter([tx_], [ty_], s=12, color="#d9d9d9", edgecolors="black", linewidths=.4, zorder=6)
vx.scatter([], [], s=12, color="#d9d9d9", edgecolors="black", linewidths=.4, label=f"TGFBI (q = {tg_.padj:.2g})")   # legend entry instead of a leader (TGFBI sits inside the S4 cluster)
vx.legend(fontsize=6, frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=.2, loc="upper left", bbox_to_anchor=(.03, 1.04), handletextpad=.1, borderaxespad=0).set_zorder(10)   # white box over the fold-change lines, clear of the y axis
gp_ = T.set_index("gene").loc["GPNMB"]; assert gp_.de_gene
vx.annotate("GPNMB", xy=(gp_.log2FC, -np.log10(gp_.padj)), xytext=(GPX, GPY), fontsize=6, ha="center", va="bottom", zorder=6,
            arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=0, shrinkB=2, relpos=(.5, 0)))   # own leader, clear of LOX
lo_ = T.set_index("gene").loc["LOX"]; vx.annotate("LOX", xy=(lo_.log2FC, -np.log10(lo_.padj)), xytext=(0, 3.0), textcoords="offset points", ha="center", va="bottom", fontsize=6, zorder=6)   # directly above its point
cv_ = T.set_index("gene").loc["CAV1"]; vx.annotate("CAV1", xy=(cv_.log2FC, -np.log10(cv_.padj)), xytext=(-3.5, 0), textcoords="offset points", ha="right", va="center", fontsize=6, zorder=6)   # left of its point
MY = {"P2RY12": 8.4, "CX3CR1": 6.0, "P2RY13": 3.6}   # rightmost point on top, so the leaders (from the left edge of each label) do not cross
for g in MG:
    r_ = T.set_index("gene").loc[g]; assert r_.de_gene
    vx.annotate(g, xy=(r_.log2FC, -np.log10(r_.padj)), xytext=(0, MY[g]), fontsize=6, ha="center", va="center", zorder=6,
                bbox=dict(fc="white", ec="none", pad=.4), arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=0, shrinkB=2, relpos=(0, .5)))
repel(vx, VLAB, extra_pts=[(xx_, yy_) for yy_ in MY.values() for xx_ in (-.5, -.2, .1, .4)] + [(r.log2FC, -np.log10(r.padj)) for r in T[T.de_gene].itertuples()] + [(xx_, GPY + dy_) for xx_ in (1.55, 1.95, 2.35) for dy_ in (.4, 1.4)] + [(1.95 + .53 * t_, GPY - 3.33 * t_) for t_ in (.2, .4, .6, .8)] + [(lo_.log2FC + dx_, -np.log10(lo_.padj) + dy_) for dx_ in (-.2, 0, .2) for dy_ in (1.0, 2.0)] + [(cv_.log2FC - dx_, -np.log10(cv_.padj)) for dx_ in (.25, .5, .75)])   # after all axes are placed; avoid all DE points and the hand-placed labels
# ---------------------------------------------------------------- per-patient genes of d (S4 vs S1 + S2) and panel e (MES-dominant vs rest)
from matplotlib.patches import Circle
from matplotlib.transforms import blended_transform_factory as btf
MDE = PIPE / "acmes_env_macrophage_de/output/v1/rest/MES_vs_rest"
MR = pd.read_csv(MDE / "all_genes.tsv", sep="\t").set_index("gene"); MPP = pd.read_csv(MDE / "deseq2/per_patient_log2FC.csv").set_index("gene")
SRV = DV.set_index("gene"); SPP = pd.read_csv(NDE / "deseq2/per_patient_log2FC.csv").set_index("gene")
assert int(MR[MR.tested].de_gene.sum()) == 20
EP = ["GBM1", "GBM7", "GBM9", "GBM10"]; MP_ = ["GBM1", "GBM2", "GBM4", "GBM6", "GBM7", "GBM9", "GBM10"]
assert sorted(SPP.columns) == sorted(EP) and sorted(MPP.columns) == sorted(MP_)
E6 = ["GPNMB", "P2RY12", "CX3CR1", "P2RY13", "HLA-DMB", "TGFBI"]; E6L = ["GPNMB", "P2RY12", "CX3CR1", "P2RY13", "HLA-DMB\n(MHC-II)", "TGFBI"]
EXPECT = {0: {"GPNMB": (2.483, 5.41e-11, 4), "P2RY12": (-.851, .0306, 4), "CX3CR1": (-.968, .0278, 4), "P2RY13": (-1.018, .0331, 4), "HLA-DMB": (-.502, .142, 4), "TGFBI": (.718, .0641, 4)},
          1: {"GPNMB": (1.138, .0884, 4), "P2RY12": (-1.134, .00677, 7), "CX3CR1": (-1.434, 5.26e-5, 6), "P2RY13": (-1.603, 1.28e-4, 7), "HLA-DMB": (-.748, .0361, 6), "TGFBI": (.778, .0134, 7)}}
YV = {"GPNMB": 6.3, "P2RY12": 4.9, "CX3CR1": 3.9, "P2RY13": 2.9, "HLA-DMB": 1.5, "TGFBI": .5}
XE = (-3.3, 3.6); AW = 30.0; AY0, AH = -25.5, 29.0; QX, NX = 1 + 1.2 / AW, 1 + 12.0 / AW   # the two plots share rows (same AY0, AH, YV)
def qtext(ax, y, q):
    if q < 1e-3:
        m_, e_ = f"{q:.0e}".split("e"); b_ = ax.text(QX, y, f"{m_} × 10", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6)
        ax.annotate(f"−{abs(int(e_))}", xy=(1, 1), xycoords=b_, xytext=(.3, -.6), textcoords="offset points", ha="left", va="center", fontsize=6)
    else: ax.text(QX, y, f"{q:.2g}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6)
def forest(x0, c, R_, P_, pats, xlabel, bracket):
    ax = ax_mm(x0, AY0, AW, AH); n_ = len(pats)
    for g in E6:
        y = YV[g]; v = P_.loc[g, pats].astype(float).to_numpy(); est, q = float(R_.at[g, "log2FC"]), float(R_.at[g, "padj"])
        same = int((np.sign(v) == np.sign(est)).sum()); e_ = EXPECT[c][g]
        assert abs(est - e_[0]) < 1e-3 and abs(q - e_[1]) / e_[1] < 5e-3 and same == e_[2], (c, g, est, q, same)
        ax.scatter(v, y + np.linspace(-.2, .2, n_), s=8, color=[PCOL[p] for p in pats], lw=0, zorder=3)
        ax.plot([est] * 2, [y - .32, y + .32], color="black", lw=1.2, zorder=4, solid_capstyle="butt")
        qtext(ax, y, q); ax.text(NX, y, f"{same}/{n_}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6)
    ax.text(QX, 1.0, "q", transform=ax.transAxes, ha="left", va="bottom", fontsize=6, weight="bold")
    ax.text(NX, 1.0, "Same dir.", transform=ax.transAxes, ha="left", va="bottom", fontsize=6, weight="bold")
    ax.axvline(0, color="black", lw=.5, ls=(0, (2, 2))); ax.set_xlim(*XE); ax.set_xticks([-2, 0, 2]); ax.set_ylim(-.15, 6.85)
    ax.set_yticks([YV[g] for g in E6]); ax.set_yticklabels(E6L, fontsize=6, linespacing=1.0)
    ax.set_xlabel(xlabel, fontsize=6, labelpad=1); ax.tick_params(labelsize=6, length=1.5, pad=1)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    if bracket:
        bt_ = btf(ax.transAxes, ax.transData); bx_, tx_ = -9.6 / AW, -11.4 / AW   # fixed in mm left of the gene names
        ax.plot([bx_, bx_], [YV["P2RY13"] - .3, YV["P2RY12"] + .3], color="black", lw=.6, transform=bt_, clip_on=False)
        ax.text(tx_, (YV["P2RY12"] + YV["P2RY13"]) / 2, "Homeostatic\nmicroglia", rotation=90, ha="center", va="center", fontsize=6, linespacing=1.0, transform=bt_)
def key(x, y, pats, est=True):
    for p in pats: L.scatter([x], [y], s=7, color=PCOL[p], lw=0); L.text(x + 1.3, y, p, fontsize=6, va="center"); x += 4.0 + 1.2 * len(p)
    if est: L.plot([x, x], [y - 1.0, y + 1.0], color="black", lw=1.2, solid_capstyle="butt"); L.text(x + 1.3, y, "DESeq2 estimate", fontsize=6, va="center")
# d, per-patient genes (under the volcano)
forest(62.0, 0, SRV, SPP, EP, "log2FC, S4 vs S1 + S2", bracket=True); key(52.0, 7.6, EP)
# ---------------------------------------------------------------- e: MES-dominant neighbourhood vs the rest of the ROI
XE0 = 112.0
head("e", "MES-dominant vs rest of the ROI (7 patients)", XE0, R3)
L.text(146.5, R3 - 4.4, f"Malignant neighbours within 50 µm (example: {EX.replace('_', ' ')})", ha="center", va="center", fontsize=6)
OBS9 = pd.read_csv(ROOT / "v23/fig5de_cells_GBM9_Core.tsv", sep="\t", index_col=0, float_precision="round_trip")[["annotation", "sample", "x_centroid", "y_centroid"]]   # cells of the example ROI (sample == EX) from the annotated cell object (obs, these four columns)
OBS9 = OBS9[OBS9["sample"].astype(str) == EX].copy(); OBS9["annotation"] = OBS9.annotation.astype(str)
DMAP = {"AC-like": "AC-like", "OPC-like": "OPC-like", "NPC-like": "NPC-like", "MES-like": "MES-like", "macrophage-like": "macrophage", "microglia-like": "microglia",
        "T-like": "T", "vascular": "vascular", "fibroblast-like": "stromal", "neuron": "brain", "oligodendrocyte": "brain", "normal astrocyte": "brain",
        "normal OPC": "brain", "Low-RNA (QC)": "Unclassified / QC"}   # = the display types of a (checked against design_v8/displayed_nuclei.tsv.gz)
OBS9["dtype"] = OBS9.annotation.map(DMAP); assert OBS9.dtype.notna().all()
_p9 = np.load(ROOT / "v23/fig5de_nucleus_polygons_GBM9_Core.npz"); P9 = pd.DataFrame({k_: _p9[k_] for k_ in ("cell_id", "vertex_x", "vertex_y")}, index=_p9["index"]); P9 = P9[P9.cell_id.isin(OBS9.index)]   # nucleus-boundary rows for the cells of the example ROI
for cid, n_mal, n_mes in ((ex_mes, 54, 36), (ex_rest, 54, 13)): assert (ME9.at[cid, "n_malignant"], ME9.at[cid, "MES-like"]) == (n_mal, n_mes)
def crop(xl, yb, cs, cid, grid=False, circle=False, num=None):
    ax_ = ax_mm(xl, yb, cs, cs); cx, cy = OBS9.at[cid, "x_centroid"], OBS9.at[cid, "y_centroid"]
    if grid:
        for r_ in gg[(abs(gg.x_um - cx) < HALF + 13) & (abs(gg.y_um - cy) < HALF + 13)].itertuples():
            ax_.add_patch(plt.Rectangle((r_.x_um - 12.5, r_.y_um - 12.5), 25, 25, facecolor=NC[r_.niche], edgecolor="none", alpha=.35, zorder=0))
    w_ = OBS9[(abs(OBS9.x_centroid - cx) < HALF + 15) & (abs(OBS9.y_centroid - cy) < HALF + 15)]
    shapes, fcs, ecs, lws = [], [], [], []
    for c_, g_ in P9[P9.cell_id.isin(w_.index)].groupby("cell_id", sort=False):
        shapes.append(g_[["vertex_x", "vertex_y"]].to_numpy(float)); fcs.append(DT[w_.at[c_, "dtype"]])
        ecs.append("black" if c_ == cid else "white"); lws.append(.8 if c_ == cid else .15)
    assert cid in set(P9[P9.cell_id.isin(w_.index)].cell_id)
    ax_.add_collection(PolyCollection(shapes, facecolors=fcs, edgecolors=ecs, linewidths=lws, zorder=2))
    if circle: ax_.add_patch(Circle((cx, cy), 50.0, facecolor="none", edgecolor="black", lw=.6, ls=(0, (2, 1.5)), zorder=3))
    if num: ax_.text(.04, .96, num, transform=ax_.transAxes, ha="left", va="top", fontsize=6, zorder=6, bbox=dict(fc="white", ec="none", pad=.4))
    ax_.set_xlim(cx - HALF, cx + HALF); ax_.set_ylim(cy + HALF, cy - HALF); ax_.set_xticks([]); ax_.set_yticks([])   # y down, as a and the map of d
    for s_ in ax_.spines.values(): s_.set_linewidth(.3)
# d: i, ii - the most interior macrophage of S4 and of S1 or S2, over the niche grid (boxes on the map)
DCS, DCB = 19.0, -24.5
for cid, xm, lab, num in ((ex_s4, 12.5, "in S4", "i"), (ex_s12, 37.5, "in S1 + S2", "ii")):
    crop(xm - DCS / 2, DCB, DCS, cid, grid=True, num=num); L.text(xm, DCB - .6, lab, ha="center", va="top", fontsize=6)
L.text(25.0, DCB + DCS / 2, "vs", ha="center", va="center", fontsize=6.5, weight="bold")
CS, CB = 23.0, 16.5
for cid, xm, lab in ((ex_mes, 127.5, "MES-like 36 / 54"), (ex_rest, 165.5, "MES-like 13 / 54")):
    crop(xm - CS / 2, CB, CS, cid, circle=True); L.text(xm, CB - .6, lab, ha="center", va="top", fontsize=6)
L.text(146.5, CB + CS / 2, "vs", ha="center", va="center", fontsize=6.5, weight="bold")
L.text(127.5, CB + CS + 1.0, "MES-dominant", ha="center", va="bottom", fontsize=6, weight="bold"); L.text(165.5, CB + CS + 1.0, "Rest", ha="center", va="bottom", fontsize=6, weight="bold")
forest(130.0, 1, MR, MPP, MP_, "log2FC, MES-dominant vs rest", bracket=False)
key(114.0, 11.2, MP_[:4], est=False); key(114.0, 8.0, MP_[4:])
print("examples", {"i": ex_s4, "ii": ex_s12, "MES-dominant": ex_mes, "rest": ex_rest})
if __name__ == "__main__":
    OUTP = CFG.drafts("Fig5") / "figure5_v23"   # output: figures/Fig5/
    assert not any(OUTP.with_suffix(e).exists() for e in (".png", ".pdf"))
    for ext in ("png", "pdf"): fig.savefig(OUTP.with_suffix("." + ext), dpi=600)
print("size mm", WMM, round(HMM + OFF, 2), "| R3", R3, "| volcano labels", [v[2] for v in VLAB])
