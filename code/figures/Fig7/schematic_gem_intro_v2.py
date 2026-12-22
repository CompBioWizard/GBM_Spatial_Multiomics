#!/usr/bin/env python3
"""Schematic of the IL-12 GEMs and the mouse study design (one panel, a); panel_a_timeline_v6.py reuses its mouse() and syringe() icons.

Left: MH-S mouse macrophages (SV40-transformed) with doxycycline (Dox)-inducible IL-12; all groups receive GEMs. Right: GL261 on
day 0, RT on day 5 (sham or 10 Gy), intratumoral GEMs on day 6 (2 x 10^5 cells), with icons for RT (bolt) and intratumoral injection
(syringe); groups as a 2 x 2 matrix (RT x Dox) in the survival-curve colours; 2 mice per group for scRNA-seq; the scRNA-seq day is
not shown.
Output: code/figures/schematics/gem_intro_v2.{pdf,png,svg} (300 dpi).
"""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, FancyArrowPatch, FancyBboxPatch, Circle, Rectangle
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
OUT = Path(__file__).resolve().parents[1] / "schematics"; MM = 1 / 25.4
W, H = 180, 58
fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
MAC, NUC, EDGE, IL12 = "#eaa77b", "#8c4a2f", "#6b3a22", "#7b3fa0"
COL = {("Sham", "−"): "#000000", ("Sham", "+"): "#1f5fbf", ("10 Gy", "−"): "#2a9d3c", ("10 Gy", "+"): "#d62728"}

def macrophage(cx, cy, r, seed, tag=True, lw=.8):
    t = np.linspace(0, 2 * np.pi, 240); ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, 3)
    rr = r * (1 + .16 * np.sin(5 * t + ph[0]) + .07 * np.sin(9 * t + ph[1]) + .05 * np.sin(3 * t + ph[2]))
    ax.add_patch(Polygon(np.c_[cx + rr * np.cos(t), cy + .9 * rr * np.sin(t)], closed=True, fc=MAC, ec=EDGE, lw=lw, zorder=2))
    ax.add_patch(Ellipse((cx - .15 * r, cy + .08 * r), .75 * r, .5 * r, angle=20, fc=NUC, ec="none", zorder=3))
    if tag:
        ax.add_patch(FancyBboxPatch((cx + .02 * r, cy - .6 * r), .62 * r, .24 * r, boxstyle="round,pad=0.04", fc="#ffffff", ec="#000000", lw=.45, zorder=4))
        ax.text(cx + .33 * r, cy - .48 * r, "SV40", ha="center", va="center", fontsize=5.5, zorder=5)

def il12_cloud(cx, cy, r0):
    rng = np.random.default_rng(7)
    for a in np.linspace(0, 2 * np.pi, 13, endpoint=False) + .2:
        d = r0 + rng.uniform(0, 2.2); ax.add_patch(Circle((cx + d * np.cos(a), cy + .9 * d * np.sin(a)), .75, fc=IL12, ec="none", zorder=3))

def mouse(cx, cy, s):
    ax.add_patch(Ellipse((cx, cy), 9 * s, 5 * s, fc="#f4f4f4", ec="#000000", lw=.6, zorder=2))
    ax.add_patch(Ellipse((cx - 5.2 * s, cy + .7 * s), 4.2 * s, 3.1 * s, fc="#f4f4f4", ec="#000000", lw=.6, zorder=3))
    ax.add_patch(Circle((cx - 4.5 * s, cy + 2.3 * s), .9 * s, fc="#f4c2c2", ec="#000000", lw=.5, zorder=4))
    ax.add_patch(Circle((cx - 7.0 * s, cy + .5 * s), .25 * s, fc="#000000", ec="none", zorder=5))
    ax.add_patch(Circle((cx - 5.6 * s, cy + 1.5 * s), .6 * s, fc="#c0392b", ec="none", zorder=5))  # GL261 tumour
    tx = np.linspace(cx + 4.5 * s, cx + 10 * s, 30); ax.plot(tx, cy - .8 * s + .8 * s * np.sin((tx - tx[0]) / (1.6 * s)), color="#000000", lw=.6, zorder=1)

def bolt(cx, cy, s):
    p = np.array([[0, 3], [-1.3, -.2], [-.1, -.2], [-.9, -3], [1.4, .6], [.2, .6], [1, 3]]) * s
    ax.add_patch(Polygon(p + [cx, cy], closed=True, fc="#f2c94c", ec="#000000", lw=.6, zorder=3))

def syringe(cx, cy, s):  # pointing down to the timeline
    ax.add_patch(Rectangle((cx - .9 * s, cy), 1.8 * s, 4.2 * s, fc="#ffffff", ec="#000000", lw=.6, zorder=3))
    ax.add_patch(Rectangle((cx - .9 * s, cy), 1.8 * s, 1.8 * s, fc=MAC, ec="none", zorder=3))
    ax.plot([cx, cx], [cy + 4.2 * s, cy + 5.4 * s], color="#000000", lw=.8, zorder=3); ax.plot([cx - .9 * s, cx + .9 * s], [cy + 5.4 * s] * 2, color="#000000", lw=1, zorder=3)
    ax.plot([cx, cx], [cy, cy - 1.6 * s], color="#000000", lw=.7, zorder=3)

ax.text(2, H - 2, "a", fontsize=9, weight="bold", va="top")
# ---------------- left: the GEM
ax.text(8, H - 2.5, "IL-12 GEMs", fontsize=8, weight="bold", va="top")
ax.text(8, H - 7.5, "MH-S mouse macrophages (SV40-transformed)\nwith doxycycline (Dox)-inducible IL-12", fontsize=6.5, va="top", linespacing=1.25)
macrophage(18, 27, 7.5, seed=3); macrophage(50, 27, 7.5, seed=4); il12_cloud(50, 27, 10.2)
ax.add_patch(FancyArrowPatch((28.5, 27), (36.5, 27), arrowstyle="-|>", mutation_scale=8, lw=.9, color="#000000"))
ax.text(32.5, 29, "+ Dox", ha="center", va="bottom", fontsize=6.5, weight="bold")
ax.text(18, 15.5, "IL-12 off", ha="center", va="top", fontsize=7)
ax.text(50, 15.5, "IL-12 on", ha="center", va="top", fontsize=7)
ax.text(62.5, 37.5, "IL-12", ha="left", va="center", fontsize=6.5)
ax.text(8, 6, "Every group receives GEMs; Dox switches IL-12 on.\nSV40 reads identify the injected GEMs in scRNA-seq.", fontsize=6.5, va="center", linespacing=1.25)
ax.plot([70, 70], [5, H - 4], color="#bfbfbf", lw=.5)
# ---------------- right: timeline
ax.text(75, H - 2.5, "Design (GL261 in C57BL/6 mice)", fontsize=8, weight="bold", va="top")
y0 = 31; X = {"d0": 86, "d5": 112, "d6": 130}
ax.add_patch(FancyArrowPatch((78, y0), (W - 3, y0), arrowstyle="-|>", mutation_scale=8, lw=1, color="#000000"))
for k, lab in [("d0", "Day 0"), ("d5", "Day 5"), ("d6", "Day 6")]:
    ax.plot([X[k]] * 2, [y0 - 1.3, y0 + 1.3], color="#000000", lw=1); ax.text(X[k], y0 - 2.5, lab, ha="center", va="top", fontsize=7)
mouse(X["d0"] + 1.5, y0 + 8.5, .95); ax.text(X["d0"], y0 + 14.5, "GL261 tumour\nimplanted", ha="center", va="bottom", fontsize=6.5, linespacing=1.2)
bolt(X["d5"], y0 + 8, 1.6); ax.text(X["d5"], y0 + 14.5, "RT: sham\nor 10 Gy", ha="center", va="bottom", fontsize=6.5, linespacing=1.2)
syringe(X["d6"], y0 + 4, 1.45); ax.text(X["d6"], y0 + 14.5, "2 × 10$^5$ GEMs\nintratumoral, ± Dox", ha="center", va="bottom", fontsize=6.5, linespacing=1.2)
ax.plot([146, 160], [y0 + 4.5] * 2, color="#000000", lw=.6); ax.text(153, y0 + 6, "scRNA-seq", ha="center", va="bottom", fontsize=7, weight="bold")
ax.text(W - 4, y0 + 2, "Survival", ha="right", va="bottom", fontsize=7, weight="bold")
# group matrix
gx, gy = 95, 15.5; cw, rh = 26, 6
for j, d in enumerate(["−", "+"]): ax.text(gx + 8 + j * cw + 5, gy + 4.6, f"{d} Dox", ha="center", va="bottom", fontsize=7, weight="bold")
for i, rt in enumerate(["Sham", "10 Gy"]):
    yy = gy - i * rh; ax.text(gx + 4, yy, f"{rt} RT", ha="right", va="center", fontsize=7, weight="bold")
    for j, d in enumerate(["−", "+"]):
        x = gx + 8 + j * cw; ax.plot([x, x + 10], [yy, yy], color=COL[(rt, d)], lw=2.2, solid_capstyle="butt")
ax.text(gx + 8 + 2 * cw - 2, gy - rh / 2, "2 mice per group\nfor scRNA-seq;\ncolours as in the\nsurvival curves", ha="left", va="center", fontsize=6.5, linespacing=1.2)
for ext in ["pdf", "png", "svg"]: fig.savefig(OUT / f"gem_intro_v2.{ext}", dpi=300)
print("written")
