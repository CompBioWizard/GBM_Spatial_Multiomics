#!/usr/bin/env python3
"""Assemble main Figure 1 from its eight panel images (raster PNG and PDF, 600 dpi).

Rows: [a, b], [c, d], [e, f, g, h] on a white canvas 183 mm wide.  Panels are top-aligned and not scaled; in each row the first panel
starts at the left edge, the last panel is flush right and the free width is split evenly between the gaps; 1.5 mm between rows 1 and 2,
3.5 mm above the e-h row (46 mm tall: e and g 47 mm wide, f 42 mm, h 46 mm).  Each row must fit within 183 mm.
  a  study design (panel_a_overview_v4.py)            b  the modalities (Xenium, H&E, IMC, MSI) with dataset totals; zoom lines to the Xenium image
  c  H&E-Xenium registration: Xenium DAPI | H&E | close-up (H&E nuclei as a light fill, Xenium nuclei as a thin outline)
  d  H&E-Xenium registration metric (panel_d_he_metric_v84.py)
  e, g  IMC and MSI registration: inputs stacked, result as tall as the inputs (g: registered MSI image with the before-fit outlines)
  f  IMC maps                                          h  pairwise agreement between modalities (panel_h_pairwise_all_v86.py)
Panels a, d and h are drawn earlier in the same run and read from figures/Fig1/; panels b, c, e, f and g (drawn from large image files)
are read as prepared images from data/figure_inputs/Fig1/panels/.
Output: figures/Fig1/figure1_v8_7_archive.{png,pdf} and figure1_v8_7_archive_manifest.json (panel positions in px, used by
assemble_vector.py; sha256 of the script, inputs and outputs).  Refuses to overwrite."""
import hashlib, json, sys, time
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; D = CFG.drafts("Fig1"); FROZEN = CFG.inputs("Fig1") / "panels"; REGEN = {"panel_a_compact90_v4_archive.png", "panel_d_he_metric_v84_archive.png", "panel_h_pairwise_all_v86_archive.png"}; P = lambda n: (D if n in REGEN else FROZEN) / n; OUT = "figure1_v8_7_archive"   # panels a, d, h are drawn in this run and read from figures/Fig1/; b, c, e, f, g from data/figure_inputs/Fig1/panels/
ROWS = [["panel_a_compact90_v4_archive.png", "panel_b_modalities_v87_archive.png"],
        ["panel_c_he_align_v84_archive.png", "panel_d_he_metric_v84_archive.png"],
        ["panel_e_imc_align_v86_archive.png", "panel_f_imc_maps_v86_archive.png", "panel_g_msi_align_v87_archive.png", "panel_h_pairwise_all_v86_archive.png"]]
DPI, W_MM, GAP_MM = 600, 183, 1.5
W, GAP = int(round(W_MM / 25.4 * DPI)), int(GAP_MM / 25.4 * DPI)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
outs = [D / f"{OUT}{e}" for e in (".png", ".pdf", "_manifest.json")]
if any(o.exists() for o in outs): sys.exit(f"refusing to overwrite {OUT}")
ims = [[Image.open(P(n)).convert("RGB") for n in r] for r in ROWS]
for names, r in zip(ROWS, ims):
    if sum(i.width for i in r) > W: sys.exit(f"row {names} wider than {W_MM} mm")
GAPS = [GAP, int(3.5 / 25.4 * DPI)]                                                    # 1.5 mm below row 1, 3.5 mm above the e-h row
fig = Image.new("RGB", (W, sum(max(i.height for i in r) for r in ims) + sum(GAPS)), "white"); y, layout = 0, []
for ri, (names, r) in enumerate(zip(ROWS, ims)):
    x = 0; free = W - sum(i.width for i in r); gaps = len(r) - 1
    for k, (n, i) in enumerate(zip(names, r)):
        xi = x if k < len(r) - 1 else W - i.width
        fig.paste(i, (xi, y)); layout.append({"panel": n, "x_px": xi, "y_px": y, "size_px": i.size})
        x += i.width + (free // gaps if gaps else 0)
    y += max(i.height for i in r) + (GAPS[ri] if ri < len(GAPS) else 0)
fig.save(outs[0], dpi=(DPI, DPI)); fig.save(outs[1], resolution=DPI)
info = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "script_sha256": sha(__file__), "size_px": fig.size,
        "size_mm": [round(v / DPI * 25.4, 1) for v in fig.size], "layout": layout, "inputs": {n: sha(P(n)) for r in ROWS for n in r},
        "outputs": {o.name: sha(o) for o in outs[:2]}}
outs[2].write_text(json.dumps(info, indent=1))
print(f"{OUT}: {info['size_mm'][0]} x {info['size_mm'][1]} mm")
