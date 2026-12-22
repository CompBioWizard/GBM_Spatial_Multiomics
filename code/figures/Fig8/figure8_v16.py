"""Figure 8, panels a-c, and the placeholder last row that figure8.py replaces: metabolite candidates linked to proliferation.

figure8.py runs this script as a module (nothing is saved then), removes the last row (the panel d placeholder and panel e, a
concept of proposed intraoperative use) and draws the new panel d. Run as a script, it writes figures/Fig8/figure8_v16.{png,pdf}
(183 x 157 mm, 600 dpi) and refuses to overwrite.
  a  Approach (GBM3_Edge): two modality pairs - Xenium + MSI ('Proliferating tumour cells': malignant cells with >= 1 MKI67
     transcript) and IMC + MSI ('Ki67+ nuclei' of any cell type) - converge on the 6 candidate metabolites.
  b  Selecting candidates: 430 MSI peaks plotted by pooled correlation with proliferation (minimum rho across Ki67+ nuclei and
     MKI67+ tumour cells) against the AUC of high vs other ROIs; 8 peaks pass the tier rule, of which 6 are the candidates (red)
     and 2 are tier-rule-only peaks (open circles); table of the candidates by AUC ('Unannotated' where no metabolite is assigned).
  c  Tissue by proliferation tier: nine ROIs, one per patient, three per tier (High: Ki67+ nuclei >= 10%; Intermediate: 4-10%;
     Low: < 4%; these thresholds reproduce the locked tiers for the ROIs shown), columns in decreasing Ki67+ %; rows: IMC DNA with
     Ki67+ nuclei (arcsinh Ki67 >= 0.5 at the nucleus peak), MSI glutathione, MSI m/z 102.021; every ROI at the same physical
     scale (1.5 x 1.5 mm window) with one 500-um scale bar per row.
  d  Placeholder for the MasSpec Pen data. e  Proposed intraoperative use: the pen samples the cavity wall, the spectrum shows the
     candidate peaks, and the goal is to test identification of high-proliferation tumour regions (low proliferation does not mean
     no tumour; no resection threshold exists).
Inputs: data/figure_inputs/Fig8/ (a_grids.npz, a_cells.tsv, tier_rule_all430.tsv, methods_lock_tiers.tsv, readouts.tsv,
c_imc/<ROI>.npz, c_msi_images.npz), precomputed from the Xenium, IMC and MSI data.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.inputs("Fig8"); OUT = CFG.drafts("Fig8")   # paths from config.py: frozen inputs (data/figure_inputs/Fig8) and output directory (figures/Fig8)
IMC = D / "c_imc"   # per ROI: DNA image, tissue mask, nucleus positions and nuclear Ki67 (precomputed)
# MSI preparation and registration, IMC-to-Xenium transforms, Xenium spot centres and the annotated Xenium object are read upstream
LOCK = D / "methods_lock_tiers.tsv"   # ROI lists of the three tiers of the locked (pre-specified) analysis
KNEW = D / "readouts.tsv"   # IMC readouts per ROI (multimodal_integration/00_prepare/output/imc/readouts.tsv)
TIERF = D / "tier_rule_all430.tsv"   # grid ranking of all 430 MSI peaks (steps 05b / 06b, with corrected handling of missing values)
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5})
NAME = {306.0767: "Glutathione", 102.0208: "m/z 102.021", 145.0620: "Glutamine", 124.0081: "Taurine", 136.0077: "m/z 136.008", 221.0670: "m/z 221.067",
        146.0467: "Glutamate"}
FINAL = [136.0077, 306.0767, 102.0208, 145.0620, 124.0081, 221.0670]; CTRL = 146.0467
TCOL = {"High": "#c0392b", "Middle": "#8c8c8c", "Low": "#2c7fb8"}
def near(a, b): return abs(float(a) - float(b)) < 0.002
from matplotlib.patches import ConnectionPatch
WMM, HMM = 183, 157
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
def head(letter, title, x, y): L.text(x, y, letter, fontsize=9, fontweight="bold", va="center"); L.text(x + 4, y, title, fontsize=7, fontweight="bold", va="center")
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6, length=1.5, pad=1)
R1 = HMM - 3.0; R2 = R1 - 50.0; R3 = R2 - 66.0
# ---------------------------------------------------------------- a: schematic - two modality pairs converge on the candidates
head("a", "Approach", 1.5, R1)
R = "GBM3_Edge"; GR = 3.0
A8 = np.load(D / "a_grids.npz")   # precomputed: ki and msi grids, window (x0, x1, y0, y1), MSI colour range
q = pd.read_csv(D / "a_cells.tsv", sep="\t", index_col=0, keep_default_na=False, float_precision="round_trip", dtype={"mki67": "int32"})   # Xenium cells of R (cell_id, local xl / yl, call, MKI67 count)
x0, x1 = A8["xr"]; y0, y1 = A8["yr"]   # window from the 0.1 / 99.9th percentiles
q = q[q.xl.between(x0, x1) & q.yl.between(y0, y1)]
ki = A8["ki"]   # IMC Ki67 sampled on a 3-um grid, NaN outside IMC tissue
msi = A8["msi"]   # MSI glutathione at the nearest MSI pixel within 12 um, else NaN
lo_m, hi_m = A8["msi_range"]   # 2nd / 98th percentile of the ROI's MSI glutathione values
def thumb(x, y, w, kind):
    a = ax_mm(x, y, w, w); a.set_facecolor("white")
    if kind == "imc":
        cm0 = plt.get_cmap("magma").copy(); cm0.set_bad("white"); a.imshow(ki, cmap=cm0, vmin=0, vmax=2, extent=(x0, x1, y1, y0), interpolation="antialiased")
    elif kind == "msi":
        cm2 = plt.get_cmap("viridis").copy(); cm2.set_bad("white"); a.imshow(msi, cmap=cm2, vmin=lo_m, vmax=hi_m, extent=(x0, x1, y1, y0), interpolation="nearest")
    else:
        a.scatter(q.xl, q.yl, s=.05, color="#d9d9d9", lw=0, rasterized=True)
        pr = q[(q.call == "malignant") & (q.mki67 >= 1)]; a.scatter(pr.xl, pr.yl, s=.35, color="#7b2fbe", lw=0, rasterized=True)
    a.set_xlim(x1, x0); a.set_ylim(y0, y1); a.set_aspect("equal"); a.axis("off")
BX0, BX1, BTOP, BBOT = 2.0, 66.0, R1 - 5.0, R1 - 44.0; BMID = (BTOP + BBOT) / 2; TW_ = 15.5; DY_ = -1.2   # box and thumbnail geometry (mm), with room for the modality names above the thumbnails
L.add_patch(FancyBboxPatch((BX0, BBOT), BX1 - BX0, BTOP - BBOT, boxstyle="round,pad=0,rounding_size=2", facecolor="none", edgecolor="black", lw=.6))
L.plot([BX0 + 1.5, BX1 - 1.5], [BMID, BMID], color="black", lw=.4, ls=(0, (3, 2)))
YC = (BMID + (BTOP - BMID) / 2, BMID - (BMID - BBOT) / 2)
NAME = {"msi": "MSI", "xen": "Xenium", "imc": "IMC"}
for (ka, kb, t2), yc in zip((("xen", "msi", "Proliferating\ntumour cells\n(Xenium MKI67+)"), ("imc", "msi", "Ki67+ nuclei\n(IMC)")), YC):   # modality names above the thumbnails
    yb = yc + DY_ - TW_ / 2
    for k_, xk in ((ka, BX0 + 2.0), (kb, BX0 + 2.0 + TW_ + 3.6)):
        thumb(xk, yb, TW_, k_); L.text(xk + TW_ / 2, yb + TW_ + .5, NAME[k_], ha="center", va="bottom", fontsize=7, fontweight="bold")
    L.text(BX0 + 2.0 + TW_ + 1.8, yc + DY_, "+", ha="center", va="center", fontsize=9)
    L.text(BX0 + 2.0 + 2 * TW_ + 5.5, yc + DY_, t2, ha="left", va="center", fontsize=7, fontweight="bold", linespacing=1.05)
CBX, CBW, CBH = 69.5, 14.0, 11.0
L.add_patch(FancyBboxPatch((CBX, BMID - CBH / 2), CBW, CBH, boxstyle="round,pad=0,rounding_size=1.5", facecolor="#fde0dd", edgecolor="black", lw=.6))
L.text(CBX + CBW / 2, BMID, "6 candidate\nmetabolites", ha="center", va="center", fontsize=6.5, fontweight="bold", linespacing=1.0)
for yc in YC:
    L.annotate("", xy=(CBX - .3, BMID + (1.5 if yc > BMID else -1.5)), xytext=(BX1 + .3, yc), arrowprops=dict(arrowstyle="-|>", lw=.7, color="black", mutation_scale=6))
# ---------------------------------------------------------------- b: 430 peaks -> 6 candidates; circled cluster -> table
head("b", "Selecting candidates", 85.0, R1)
TT = pd.read_csv(TIERF, sep="\t"); TT["score"] = TT[["rhoIMC_100", "rhoXen_100"]].min(1)
cx = ax_mm(93.5, R1 - 37.5, 47.0, 32.0); clean(cx)
cx.scatter(TT.score, TT.auc_high_vs_rest, s=3, color="#c8c8c8", lw=0, zorder=1)
tr8 = TT[TT.tier_rule.astype(bool)]
fin = TT[TT.mz.apply(lambda z: any(near(z, f) for f in FINAL))]; assert len(fin) == 6 and fin.index.isin(tr8.index).all()
tro = tr8.drop(fin.index); assert len(tro) == 2; cx.scatter(tro.score, tro.auc_high_vs_rest, s=12, facecolors="none", edgecolors="black", lw=.6, zorder=3)   # open circles: the tier-rule-only peaks
cx.scatter(fin.score, fin.auc_high_vs_rest, s=12, color="#c0392b", lw=0, zorder=4)
cx.set_xlim(-.32, .31); cx.set_ylim(.22, .95); cx.set_xticks([-.3, 0, .3]); cx.axhline(.8, xmin=.6, color="0.6", lw=.5, ls="--", zorder=0)
cx.set_xlabel("Pooled correlation with proliferation\n(minimum \u03c1 across Ki67+ nuclei and MKI67+ tumour cells)", fontsize=6, labelpad=1, linespacing=1.0)
cx.set_ylabel("High vs other ROIs (AUC)", fontsize=6, labelpad=1)
cx.text(.03, .98, f"{len(TT)} peaks \u2192 {len(tr8)} \u2192 {len(fin)}", transform=cx.transAxes, ha="left", va="top", fontsize=6)
for k_, (lab, kw) in enumerate((("Candidate", dict(color="#c0392b")),
                                ("Tier rule only", dict(facecolors="none", edgecolors="black", lw=.6)))):
    yy_ = .84 - k_ * .06; cx.scatter([-.285], [yy_], s=10, zorder=4, **kw); cx.text(-.26, yy_, lab, ha="left", va="center", fontsize=6)
# table: candidates by AUC, then the pen control
TB = fin.sort_values("auc_high_vs_rest", ascending=False).reset_index(drop=True)
ANN = {306.0767: "Glutathione (GSH)", 145.0620: "Glutamine", 124.0081: "Taurine", 146.0467: "Glutamate"}
TCOLS = [("m/z", 0.0, "left"), ("Metabolite", 11.0, "left")]
TX0, TX1, RH = 149.0, 181.0, 3.9; TTOP = R1 - 8.0
L.plot([TX0, TX1], [TTOP, TTOP], color="black", lw=.8)
for name, dx, ha in TCOLS: L.text(TX0 + dx + (1.0 if ha == "left" else 0), TTOP - RH / 2, name, ha=ha, va="center", fontsize=6.5, fontweight="bold")
L.plot([TX0, TX1], [TTOP - RH, TTOP - RH], color="black", lw=.5)
for i, r in TB.iterrows():
    yt = TTOP - RH * (i + 1.5)
    if i % 2 == 0: L.add_patch(plt.Rectangle((TX0, yt - RH / 2), TX1 - TX0, RH, facecolor="#fbe9e7", edgecolor="none", zorder=0))
    L.scatter([TX0 - 1.6], [yt], s=10, color="#c0392b", lw=0, clip_on=False)
    key = next(f for f in FINAL if near(r.mz, f))
    vals = [f"{r.mz:.3f}", ANN.get(key, "Unannotated")]
    for (name, dx, ha), v in zip(TCOLS, vals): L.text(TX0 + dx + (1.0 if ha == "left" else 0), yt, v, ha=ha, va="center", fontsize=6.5)
ybot = TTOP - RH * (len(TB) + 1); L.plot([TX0, TX1], [ybot, ybot], color="black", lw=.8)
L.add_artist(ConnectionPatch(xyA=(fin.score.max() + .02, fin.auc_high_vs_rest.mean()), coordsA=cx.transData, xyB=(TX0 - 3.2, TTOP - RH * 4.0), coordsB=L.transData,
                             arrowstyle="-|>", lw=.8, color="#c0392b", mutation_scale=7, shrinkA=0, shrinkB=0))
# ---------------------------------------------------------------- c: high vs low proliferation tissue
head("c", "Tissue by proliferation tier", 1.5, R2)
HI, MI, LO = ["GBM3_Edge", "GBM7_Edge", "GBM9_Edge"], ["GBM1_Edge", "GBM4_Edge", "GBM5_Edge"], ["GBM10_Edge", "GBM6_Core", "GBM2_Edge"]
LK = pd.read_csv(LOCK, sep="\t").groupby("tier", sort=False).roi.agg(list).to_dict()   # ROI lists of the three tiers
assert set(HI) <= set(LK["high"]) and set(MI) <= set(LK["middle_retained_in_original_analysis"]) and set(LO) <= set(LK["low"])
assert len({r.split("_")[0] for r in HI + MI + LO}) == 9   # one ROI per patient
K = pd.read_csv(KNEW, sep="\t").set_index("spot_id").ki67_pos_nuclei_frac * 100   # Ki67+ nuclei (%) per ROI, current nucleus detection (as the grid)
def first_per_patient(rois): out, seen = [], set(); [(out.append(r), seen.add(r.split("_")[0])) for r in rois if r.split("_")[0] not in seen]; return out
assert first_per_patient(K[LK["high"]].sort_values(ascending=False).index)[:3] == HI                     # highest Ki67+ %, distinct patients
assert first_per_patient(K[LK["low"]].sort_values().index)[:3] == LO                                     # lowest Ki67+ %, distinct patients
assert sorted(r for r in LK["middle_retained_in_original_analysis"] if r.split("_")[0] not in {x.split("_")[0] for x in HI + LO}) == sorted(MI)
def msi_img(roi, mz):
    return np.load(D / "c_msi_images.npz")[f"{roi}__{mz}"]   # precomputed images for the 9 ROIs x 2 m/z
ES, EG = 16.0, 1.2; EX0 = 15.5; ROI6 = HI + MI + sorted(LO, key=lambda r: -K[r])   # columns: decreasing Ki67+ % left to right
def ex(i): return EX0 + i * (ES + EG) + 2.5 * (i // 3)
WIN = 1500.0; MSIUM = 4 * float(np.load(D / "c_msi_images.npz")["msi_um_per_jpg_px"])   # common window (um); MSI block = 4 JPG px
def window(a, h_um, w_um, bar=False):   # same physical scale in every column; optional 500-um bar in the empty lower-left margin
    assert h_um <= WIN and w_um <= WIN, (h_um, w_um)
    cy_, cx_ = h_um / 2, w_um / 2; a.set_xlim(cx_ - WIN / 2, cx_ + WIN / 2); a.set_ylim(cy_ + WIN / 2, cy_ - WIN / 2)
    if bar: a.plot([cx_ - WIN / 2 + 30, cx_ - WIN / 2 + 530], [cy_ + WIN / 2 - 40] * 2, color="black", lw=1.2, solid_capstyle="butt", clip_on=False)
ROWE = [("IMC DNA,\nKi67+ nuclei", None), ("MSI\nglutathione", 306.0767), ("MSI\nm/z 102.021", 102.0208)]
KPOS = "#ff1f8e"   # Ki67+ nuclei (arcsinh Ki67 >= 0.5 at the nucleus peak, as the Ki67+ % readout) over grey DNA, so the tissue is visible
ey_top = R2 - 6.0
imgs = {mz: {r: msi_img(r, mz) for r in ROI6} for _, mz in ROWE if mz}
scl = {mz: np.nanpercentile(np.concatenate([im[np.isfinite(im)] for im in d.values()]), [2, 98]) for mz, d in imgs.items()}
cmv = plt.get_cmap("viridis").copy(); cmv.set_bad("white"); cmk = plt.get_cmap("magma")
for ri, (lab, mz) in enumerate(ROWE):
    yy = ey_top - (ri + 1) * ES - ri * EG
    L.text(EX0 - 1.5, yy + ES / 2, lab, ha="right", va="center", fontsize=6, fontweight="bold", linespacing=1.0)
    for i, r in enumerate(ROI6):
        a = ax_mm(ex(i), yy, ES, ES); a.axis("off")
        if mz is None:
            zi = np.load(IMC / f"{r}.npz"); dna = zi["dna"].astype(float); tis = zi["tissue"].astype(bool)
            lo_, hi_ = np.percentile(dna[tis], [1, 97]); im_ = .18 + .62 * np.clip((dna - lo_) / (hi_ - lo_), 0, 1) ** .7; im_[~tis] = np.nan   # tissue light grey, nuclei darker
            cmg = plt.get_cmap("Greys").copy(); cmg.set_bad("white"); a.imshow(im_, cmap=cmg, vmin=0, vmax=1, interpolation="antialiased", extent=(0, im_.shape[1], im_.shape[0], 0))   # 1 um / px
            kr = zi["nuclei_rc"][zi["nuclei_ki67"].astype(float) >= 0.5]; a.scatter(kr[:, 1], kr[:, 0], s=.35, color=KPOS, lw=0)
            assert abs((zi["nuclei_ki67"].astype(float) >= 0.5).mean() * 100 - K[r]) < .1, r
            window(a, im_.shape[0], im_.shape[1], bar=(i == 0))
        else:
            hh_, ww_ = imgs[mz][r].shape; a.imshow(imgs[mz][r], cmap=cmv, vmin=scl[mz][0], vmax=scl[mz][1], interpolation="nearest", extent=(0, ww_ * MSIUM, hh_ * MSIUM, 0))
            window(a, hh_ * MSIUM, ww_ * MSIUM, bar=(i == 0))
        if ri == len(ROWE) - 1: L.text(ex(i) + ES / 2, yy - 1.5, f"{r.replace('_', ' ')}\nKi67+ {K[r]:.1f}%", ha="center", va="top", fontsize=6, linespacing=1.0)
assert K[HI].min() >= 10 and 4 <= K[MI].min() and K[MI].max() < 10 and K[LO].max() < 4   # thresholds reproduce the locked tiers for these ROIs
for grp, xs, col in (("High: Ki67+ nuclei ≥ 10%", (ex(0), ex(2) + ES), TCOL["High"]), ("Intermediate: 4–10%", (ex(3), ex(5) + ES), "#7b4f9d"),
                     ("Low: < 4%", (ex(6), ex(8) + ES), TCOL["Low"])):
    L.plot(xs, [ey_top + 1.2] * 2, color=col, lw=1.2, solid_capstyle="butt"); L.text(sum(xs) / 2, ey_top + 1.8, grp, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="black")
cxb = ex(8) + ES + 1.8
for ri, (lab, mz) in enumerate(ROWE):
    yy = ey_top - (ri + 1) * ES - ri * EG
    cb = ax_mm(cxb, yy + 1.5, 1.1, ES - 3.0)
    if mz is None:
        cb.remove(); L.scatter([cxb + .6], [yy + ES * .66], s=6, color=KPOS, lw=0); L.text(cxb + 1.6, yy + ES * .66, "Ki67+", fontsize=6, va="center")
        L.add_patch(plt.Rectangle((cxb, yy + ES * .34 - .6), 1.2, 1.2, facecolor="0.55", edgecolor="none")); L.text(cxb + 1.6, yy + ES * .34, "DNA", fontsize=6, va="center")
        continue
    fig.colorbar(ScalarMappable(Normalize(0, 1), cmv), cax=cb, ticks=[0, 1]); cb.set_yticklabels(["low", "high"])
    cb.tick_params(labelsize=6, length=1, pad=.8); [s_.set_linewidth(.3) for s_ in cb.spines.values()]
# ---------------------------------------------------------------- d, e: placeholders side by side (pen data; proposed intraoperative use)
for letter, title, x_, note in (("d", "Detection with the MasSpec Pen", 1.5, "Pen data on fresh tumour tissue"),):
    head(letter, title, x_, R3)
    L.add_patch(plt.Rectangle((x_ + 1.5, R3 - 35.0), 86.0, 30.0, facecolor="none", edgecolor="black", lw=.5, ls=(0, (3, 2))))
    L.text(x_ + 1.5 + 43.0, R3 - 20.0, note, ha="center", va="center", fontsize=6)
# ---------------------------------------------------------------- e: concept - MasSpec Pen guiding resection at the margin (proposed)
from matplotlib.patches import Ellipse, Polygon as MPoly, FancyArrowPatch
head("e", "Proposed intraoperative use", 94.0, R3)
L.add_patch(FancyBboxPatch((165.5, R3 - 2.4), 15.5, 4.2, boxstyle="round,pad=0,rounding_size=1", facecolor="white", edgecolor="black", lw=.6))
L.text(173.25, R3 - .3, "PROPOSED", ha="center", va="center", fontsize=6, fontweight="bold")
ey0 = R3 - 33.0                                                           # bottom of the e area
# 1 brain section with resection cavity; residual proliferating tumour on one wall
cxc, cyc = 108.0, ey0 + 15.0
L.add_patch(Ellipse((cxc, cyc), 24.0, 20.0, facecolor="#f3e6e3", edgecolor="black", lw=.6))
t_ = np.linspace(0, 2 * np.pi, 80); rr = 5.2 * (1 + .12 * np.sin(3 * t_) + .06 * np.sin(5 * t_ + 1))
L.add_patch(MPoly(np.c_[cxc - 1.5 + rr * np.cos(t_), cyc + rr * .85 * np.sin(t_)], closed=True, facecolor="white", edgecolor="black", lw=.5))
ta = np.linspace(-.9, .9, 30); L.plot(cxc - 1.5 + 5.6 * np.cos(ta) * 1.06, cyc + 5.6 * .85 * np.sin(ta) * 1.06, color="#c0392b", lw=2.2, solid_capstyle="round")
L.text(cxc + 0.5, cyc - 5.6, "residual tumour", ha="center", va="top", fontsize=6)
# pen touching the margin
px, py = cxc + 3.6, cyc + 1.0; ang = np.deg2rad(55)
L.add_patch(MPoly([(px, py), (px + 1.1 * np.cos(ang + .9), py + 1.1 * np.sin(ang + .9)), (px + 13 * np.cos(ang) - .9 * np.sin(ang), py + 13 * np.sin(ang) + .9 * np.cos(ang)),
                   (px + 13 * np.cos(ang) + .9 * np.sin(ang), py + 13 * np.sin(ang) - .9 * np.cos(ang)), (px + 1.1 * np.cos(ang - .9), py + 1.1 * np.sin(ang - .9))],
                  closed=True, facecolor="#dfe7ef", edgecolor="black", lw=.6, zorder=4))
L.scatter([px - .2], [py - .2], s=7, color="#5dade2", lw=0, zorder=5)
L.text(cxc - 12.0, ey0 + 1.6, "Pen samples the cavity wall", ha="left", va="center", fontsize=6)
# 2 spectrum with the candidate peaks
L.add_patch(FancyArrowPatch((123.5, cyc), (128.0, cyc), arrowstyle="-|>", mutation_scale=7, lw=.8, color="black"))
sx_ = ax_mm(130.5, ey0 + 8.5, 20.0, 15.0); clean(sx_)
rng_ = np.random.default_rng(3); mzs = np.sort(rng_.uniform(80, 330, 28)); ints = rng_.uniform(.08, .45, 28)
sx_.vlines(mzs, 0, ints, color="0.65", lw=.6); sx_.vlines([102.0, 306.1], 0, [.9, .78], color="#c0392b", lw=1.1)
sx_.text(96.0, .93, "m/z 102", ha="left", va="bottom", fontsize=6); sx_.text(306.1, .81, "GSH", ha="center", va="bottom", fontsize=6)   # m/z 102 above its peak, clear of the axis
sx_.set_xlim(70, 340); sx_.set_ylim(0, 1.15); sx_.set_yticks([]); sx_.set_xticks([100, 300]); sx_.set_xlabel("m/z", fontsize=6, labelpad=.5)
L.text(140.5, ey0 + 1.6, "Spectrum: candidate metabolites", ha="center", va="center", fontsize=6)
# 3 decision
L.add_patch(FancyArrowPatch((152.5, cyc), (156.5, cyc), arrowstyle="-|>", mutation_scale=7, lw=.8, color="black"))
L.add_patch(FancyBboxPatch((158.0, cyc - 5.5), 23.0, 11.0, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#f3f4f6", edgecolor="black", lw=.6))   # a goal to test, not a decision
L.text(169.5, cyc, "Test identification of\nhigh-proliferation\ntumour regions", ha="center", va="center", fontsize=6, linespacing=1.1)
if __name__ == "__main__":   # importing builds the figure in memory only (figure8.py)
    assert not any((OUT / f"figure8_v16.{e}").exists() for e in ("png", "pdf"))
    for ext in ("png", "pdf"): fig.savefig(OUT / f"figure8_v16.{ext}", dpi=600)
    print("done")
