#!/usr/bin/env python3
"""Figure 8: panels a-c drawn by figure8_v16.py, with the last row replaced by panel d (MasSpec Pen box plot and detection table).

  1. figure8_v16.py is run as a module (it saves nothing) with config paths pointing to data/figure_inputs/Fig8; panels a, b and c
     are used exactly as drawn there (checked below: every pixel above the last row equals the figure8_v16.py render of this session,
     outside the new scale-bar labels).
  2. Last row: every artist of the layout axes whose drawn extent lies entirely below R3 + 2.5 mm (the d placeholder, the d and e
     headers, all of panel e including 'PROPOSED') and every inset axes in that band (the e spectrum) is removed; the list is
     written to REMOVED_ROW3.json.
  3. The panel d header is redrawn at the same position with the new title, and panel d is drawn full width (x 2-181 mm) by
     fig8_row3_v19.draw_panel_d: the pen box plot (left) and a detection table of the six MSI candidates and the pen positive control
     (right); pen data of 4 IDH-wildtype patients (P11, P18, P33 excluded).
  4. Panel c: a "500 um" label above each of the three scale bars (6 pt; right end flush with the bar's right end, 0.25 mm above
     the bar, drawn in the bar's own axes so that the image cannot cover it; right-aligned because the tissue lies to the upper
     right). Bar length checked: 500 units in the um frame of figure8_v16.py (IMC 1 um / px; registration scale 0.91-1.02 um / px;
     MSI 20.5 um / block). Checks: every pixel outside the three label boxes is unchanged, and the label ink is >= 0.3 mm from any
     tissue pixel.
Output: figures/Fig8/figure8_v21.{png,pdf} (600 dpi; PDF with TrueType fonts), REMOVED_ROW3.json, CHECK.json.
Font: Arial when installed; otherwise Liberation Sans is registered as 'Arial' (same metrics). The checks compare renders made in
the same session, so they do not depend on the font of earlier stored files.
"""
import dataclasses, json, runpy, sys, types
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.collections
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parent
NAME = "figure8_v21"
OUT = ROOT / "figures/Fig8"
sys.path.insert(0, str(HERE))
import fig8_row3_v19 as R3M   # noqa: E402

HAS_ARIAL = any(f.name == "Arial" for f in fm.fontManager.ttflist)
for f in ([] if HAS_ARIAL else [f for f in fm.fontManager.ttflist if f.name == "Liberation Sans"]):
    fm.fontManager.ttflist.append(dataclasses.replace(f, name="Arial"))
cfg = types.ModuleType("config")
cfg.inputs = lambda d: ROOT / "data/figure_inputs/Fig8"
cfg.drafts = lambda d, sub=None: OUT / "_unused"
sys.modules["config"] = cfg
ns = runpy.run_path(str(ROOT / "code/figures/Fig8/figure8_v16.py"), run_name="fig8_module")
fig, L, WMM, HMM, R3, head = ns["fig"], ns["L"], ns["WMM"], ns["HMM"], ns["R3"], ns["head"]
import io


def _png(f):
    b = io.BytesIO(); f.savefig(b, format="png", dpi=600); return np.asarray(Image.open(b).convert("RGB"))


FONT_FILE = fm.findfont(fm.FontProperties(family="Arial"))
V16_NOW = _png(fig)                                   # panels as drawn by figure8_v16.py, rendered in this session

# ---------------------------------------------------------------- 2. clear the last row
CUT = R3 + 2.5                                       # mm; the lowest panel-c label starts above this (checked by the pixel test)
fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = L.transData.inverted()
removed = []
for a in list(L.texts) + list(L.patches) + list(L.lines) + list(L.collections) + list(L.artists):
    if isinstance(a, matplotlib.collections.Collection):          # scatter: use its points (data mm); its window extent is unreliable
        off = np.asarray(a.get_offsets(), float)
        (bx0, by0), (bx1, by1) = off.min(0), off.max(0)
    else:
        bb = a.get_window_extent(rend)
        (bx0, by0), (bx1, by1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    if by1 < CUT:
        removed.append(dict(kind=type(a).__name__, text=a.get_text() if hasattr(a, "get_text") else "",
                            bbox_mm=[round(float(v), 2) for v in (bx0, by0, bx1, by1)]))
        a.remove()
for ax_ in [x for x in fig.axes if x is not L and x.get_position().y1 < CUT / HMM]:
    p = ax_.get_position()
    removed.append(dict(kind="Axes", text="", bbox_mm=[round(float(v), 2) for v in (p.x0 * WMM, p.y0 * HMM, p.x1 * WMM, p.y1 * HMM)]))
    ax_.remove()
names = [r["text"] for r in removed if r["text"]]
assert "Detection with the MasSpec Pen" in names and "Proposed intraoperative use" in names and "PROPOSED" in names
assert any(t.startswith("Pen data on fresh tumour tissue") for t in names) and sum(r["kind"] == "Axes" for r in removed) == 1
assert sum(r["kind"] == "PathCollection" for r in removed) == 1     # the e pen tip

# ---------------------------------------------------------------- 3. new panel d, full width
head("d", R3M.TITLE_D, 1.5, R3)
R3M.draw_panel_d(fig, L, WMM, HMM, x0=2.0, y0=R3 - 35.2)

# ---------------------------------------------------------------- 4. panel c: label the scale bars (above the bars)
fig.canvas.draw(); rend = fig.canvas.get_renderer(); invL = L.transData.inverted()
bars = []
for a_ in fig.axes:
    if a_ is L:
        continue
    for ln in a_.lines:
        xd, yd = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(xd) == 2 and ln.get_linewidth() == 1.2 and ln.get_color() == "black" and abs(abs(xd[1] - xd[0]) - 500.0) < 1e-9:
            (mx0, my0), (mx1, _) = invL.transform(a_.transData.transform(np.c_[xd, yd]))
            bars.append((min(mx0, mx1), my0, abs(mx1 - mx0), a_))
assert len(bars) == 3, bars                                                   # one bar per panel-c row
mm_per_um = ns["ES"] / ns["WIN"]                                              # 16 mm window = 1500 um
assert all(abs(b[2] - 500.0 * mm_per_um) < 1e-6 for b in bars), [b[2] for b in bars]
BAR_HALF_MM = 1.2 / 72 * 25.4 / 2                                            # half the bar's line width (1.2 pt)
GAP_MM = 0.25                                                                 # bar top to the bottom of the label box
PRE = _png(fig)                                       # the figure just before the labels, rendered in this session
labels = [a_.text(bx + w, by + BAR_HALF_MM + GAP_MM, "500 \u00b5m", ha="right", va="bottom", fontsize=6,
                  transform=L.transData, clip_on=False, zorder=5) for bx, by, w, a_ in bars]   # above the bar, flush right

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=600)
(OUT / "REMOVED_ROW3.json").write_text(json.dumps(removed, indent=1, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------- label check: identical to the unlabelled figure except the three labels
fig.canvas.draw(); rend = fig.canvas.get_renderer()
vnew = np.asarray(Image.open(OUT / f"{NAME}.png").convert("RGB")); v19 = PRE
mask = np.zeros(vnew.shape[:2], bool); Hpx = vnew.shape[0]; sc = 600 / fig.dpi
for t in labels:
    bb = t.get_window_extent(rend)
    mask[max(int(Hpx - bb.y1 * sc) - 6, 0):int(Hpx - bb.y0 * sc) + 6, max(int(bb.x0 * sc) - 6, 0):int(bb.x1 * sc) + 6] = True
diff = np.any(vnew != v19, axis=2)
from scipy import ndimage                                                    # label ink = changed pixels; tissue = non-white pixels of the unlabelled figure minus the bars
px_mm = 25.4 / 600
tissue = np.any(v19 < 245, axis=2)
for bx, by, w, _ in bars:
    tissue[int(Hpx - (by + BAR_HALF_MM + .05) / px_mm):int(Hpx - (by - BAR_HALF_MM - .05) / px_mm) + 1,
           int((bx - .05) / px_mm):int((bx + w + .05) / px_mm) + 1] = False
dist_mm = ndimage.distance_transform_edt(~tissue) * px_mm
LABEL_TO_TISSUE_MM = []
for t in labels:
    bb = t.get_window_extent(rend); m_ = np.zeros_like(mask)
    m_[max(int(Hpx - bb.y1 * sc) - 6, 0):int(Hpx - bb.y0 * sc) + 6, max(int(bb.x0 * sc) - 6, 0):int(bb.x1 * sc) + 6] = True
    LABEL_TO_TISSUE_MM.append(round(float(dist_mm[diff & m_].min()), 3))
label_check = dict(font_file=FONT_FILE, scale_bar_length_um=500.0, scale_bar_length_mm=round(500.0 * mm_per_um, 4), n_bars=len(bars),
                 pixels_differ_outside_labels=int((diff & ~mask).sum()), pixels_differ_inside_labels=int((diff & mask).sum()),
                 label_position="above the bar, right end flush with the bar's right end", gap_bar_top_to_label_box_mm=GAP_MM,
                 min_label_ink_to_tissue_mm_per_row=LABEL_TO_TISSUE_MM,
                 label_boxes_mm=[[round(float(v), 2) for v in invL.transform(t.get_window_extent(rend)).ravel()] for t in labels])
print(json.dumps(label_check, indent=1)); assert label_check["pixels_differ_outside_labels"] == 0
assert min(LABEL_TO_TISSUE_MM) >= 0.3, LABEL_TO_TISSUE_MM
# ---------------------------------------------------------------- 1. panels a-c vs the figure8_v16.py render, outside the new labels
new = np.asarray(Image.open(OUT / f"{NAME}.png").convert("RGB")); old = V16_NOW
rows_above = int((HMM - CUT) / HMM * new.shape[0])   # image rows from the top down to the cut line
same = new.shape == old.shape and not np.any(np.any(new[:rows_above] != old[:rows_above], axis=2) & ~mask[:rows_above])
chk = dict(size=list(new.shape[:2][::-1]), cut_mm_from_bottom=CUT, image_rows_compared=rows_above,
           panels_a_to_c_pixel_identical_to_v16_redraw_except_scale_labels=bool(same), n_removed=len(removed), v21=label_check)
(OUT / "CHECK.json").write_text(json.dumps(chk, indent=1) + "\n")
print(json.dumps(chk, indent=1))
assert same, "panels a-c changed"
print("wrote", OUT / f"{NAME}.png")
