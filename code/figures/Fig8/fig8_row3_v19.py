#!/usr/bin/env python3
"""Panel d of Figure 8: MasSpec Pen box plot and a detection table of the six MSI candidates and the pen positive control.

draw_panel_d() draws the box plot of fig8_row3_v18.draw_d (left, 98 mm wide, without the n.d. row) and the detection table
(draw_d_table, right, 77 mm wide, styled as the Fig. 8b table); figure8.py imports this module to build the published figure.
Table columns: metabolite | MSI m/z (as in the Fig. 8b table) | MasSpec Pen reference m/z | mass error (ppm) | patients with the
peak; rows in the order of the Fig. 8b table, then glutamate as the positive control; pen targets matched within 0.001 m/z.
Data (no new analysis), in data/figure_inputs/Fig8/panel_d/:
  pen reference m/z and ppm error: masspec_pen_matched_targets.csv (m/z 136.008: no match);
  detection: pen_long_wildtype.tsv (4 IDH-wildtype patients; P11, P18, P33 excluded).
Stand-alone: python fig8_row3_v19.py -> figures/Fig8/panel_d_standalone.{png,pdf} (the whole panel d).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

import fig8_row3_v18 as V18

BASE = V18.BASE
INP = V18.INP
MATCH = INP / "masspec_pen_matched_targets.csv"
CAND, INK, MUTED, SHADE = "#c0392b", "#222222", "0.40", "#fbe9e7"            # as the Fig. 8b table
ROWS = [("GSH", "Glutathione", 306.077), ("mz102", "Unannotated", 102.021), ("Gln", "Glutamine", 145.062),
        ("Tau", "Taurine", 124.008), ("mz136", "Unannotated", 136.008), ("mz221", "Unannotated", 221.067)]   # Fig. 8b table order
CTRL = ("Glu", "Glutamate", 146.046)
TITLE_D = V18.TITLE_D


def table_rows():
    M = pd.read_csv(MATCH)
    D = pd.read_csv(V18.PEN, sep="\t").pivot(index="patient", columns="key", values="intensity")
    N = len(D.index)
    out = []
    for key, name, mz in ROWS + [CTRL]:
        m = M[(M.target_mz - mz).abs() < .001]
        if len(m):
            ref, ppm = f"{m.ref_mz_match.iloc[0]:.4f}", f"{m.ppm_error.iloc[0]:+.2f}".replace("-", "−")
            det = f"{int(D[key].notna().sum())}/{N}"
        else:
            ref, ppm, det = "no match", "–", "–"
        out.append(dict(key=key, name=name, mz=f"{mz:.3f}", ref=ref, ppm=ppm, det=det, ctrl=key == CTRL[0]))
    return out


def draw_d_table(fig, L, WMM, HMM, x0, y0, w=77.0, h=33.0):
    """Detection table in the mm box (x0, y0, w, h); top rule at y0 + h - 1."""
    rows = table_rows()
    COLS = [("", 0.0, "left"), ("Metabolite", 2.2, "left"), ("MSI m/z", 33.5, "right"), ("Pen m/z", 49.0, "right"),
            ("Δ ppm", 60.0, "right"), ("Detected", 70.0, "center")]
    X1 = x0 + w
    top = y0 + h - 1.0
    RH = 3.35
    L.plot([x0, X1], [top, top], color="black", lw=.8)
    for name, dx, ha in COLS[1:]:
        L.text(x0 + dx, top - RH / 2, name, ha=ha, va="center", fontsize=6.5, fontweight="bold")
    L.plot([x0, X1], [top - RH, top - RH], color="black", lw=.5)
    y = top - RH
    for i, r in enumerate(rows):
        if r["ctrl"]:                                                      # positive-control block, as in the box plot
            L.plot([x0, X1], [y, y], color="0.6", lw=.4)
            L.text(x0 + 2.2, y - RH / 2, "Positive control", ha="left", va="center", fontsize=6, fontweight="bold", color=MUTED)
            y -= RH
        yt = y - RH / 2
        if not r["ctrl"] and i % 2 == 0:
            L.add_patch(plt.Rectangle((x0, y - RH), w, RH, facecolor=SHADE, edgecolor="none", zorder=0))
        L.scatter([x0 + .9], [yt], s=8, color="#6b6b6b" if r["ctrl"] else CAND, lw=0, clip_on=False)
        nd = r["det"].startswith("0/") or r["det"] == "–"
        col = MUTED if (r["ctrl"] or nd) else INK
        vals = [r["name"], r["mz"], r["ref"], r["ppm"], r["det"]]
        for (cname, dx, ha), v in zip(COLS[1:], vals):
            L.text(x0 + dx, yt, v, ha=ha, va="center", fontsize=6.5, color=col,
                   fontweight="bold" if cname == "Detected" and not nd and not r["ctrl"] else "normal")
        y -= RH
    L.plot([x0, X1], [y, y], color="black", lw=.8)
    return rows


def draw_panel_d(fig, L, WMM, HMM, x0, y0, header_y=None, head=None):
    """Whole panel d: box plot (x0 .. x0 + 98 mm) and table (x0 + 102 .. x0 + 179 mm)."""
    V18.draw_d(fig, L, WMM, HMM, x0=x0, y0=y0, w=98.0, h=33.0, show_nd=False)   # no n.d. row and a taller box plot (detection is shown in the table)
    return draw_d_table(fig, L, WMM, HMM, x0=x0 + 102.0, y0=y0, w=77.0, h=33.0)


if __name__ == "__main__":
    matplotlib.use("Agg"); V18._font()
    WMM, HMM = 183.0, 38.5
    fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
    L = fig.add_axes([0, 0, 1, 1], facecolor="none"); L.set_xlim(0, WMM); L.set_ylim(0, HMM); L.axis("off")
    L.text(1.5, HMM - 1.8, "d", fontsize=9, fontweight="bold", va="center")
    L.text(5.5, HMM - 1.8, TITLE_D, fontsize=7, fontweight="bold", va="center")
    draw_panel_d(fig, L, WMM, HMM, 2.0, 1.0)
    out = BASE / "figures/Fig8/panel_d_standalone"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=600)
    print("wrote", f"{out}.png")
    for r in table_rows():
        print(r)
