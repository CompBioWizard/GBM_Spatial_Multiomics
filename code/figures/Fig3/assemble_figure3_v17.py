#!/usr/bin/env python3
"""Assemble main Figure 3: panel d pasted onto the figure of panels a-c (raster PNG and PDF, 600 dpi).

Panels: Glioma_proportions_v11_abc.png (a-c, make_proportions_v11.py) and panel_d_dumbbell_v12.png (d, 05_dumbbell_v12.py), both drawn
earlier in the same run and read from figures/Fig3/.  Panel d is right-aligned, its top edge 60 mm above the bottom of the canvas.
Output: figures/Fig3/figure3_v17_archive.{png,pdf} and figure3_v17_archive_manifest.json (layout in px, used by assemble_vector.py;
sha256 of the inputs).  Refuses to overwrite."""
import hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; P = CFG.drafts("Fig3"); Q = lambda n: P / n; PX = 600 / 25.4; OUT = "figure3_v17_archive"   # output and this run's panels: figures/Fig3/
assert not any((P / f"{OUT}{e}").exists() for e in (".png", ".pdf", "_manifest.json")), OUT
def stitch(a_n, d_n):
    base = Image.open(Q(f"{a_n}.png")).convert("RGB"); d = Image.open(Q(f"{d_n}.png")).convert("RGB")
    x, y = base.width - d.width, base.height - int(60 * PX); out = base.copy(); out.paste(d, (x, y))
    return out, [{"panel": f"{a_n}.png", "x_px": 0, "y_px": 0}, {"panel": f"{d_n}.png", "x_px": x, "y_px": y}]
fig, layout = stitch("Glioma_proportions_v11_abc", "panel_d_dumbbell_v12")
fig.save(P / f"{OUT}.png", dpi=(600, 600)); fig.save(P / f"{OUT}.pdf", resolution=600)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
(P / f"{OUT}_manifest.json").write_text(json.dumps({"size_px": list(fig.size), "size_mm": [round(v / PX, 1) for v in fig.size], "layout": layout,
    "inputs": {l["panel"]: sha(Q(l["panel"])) for l in layout}}, indent=1))
print(OUT, [round(v / PX, 1) for v in fig.size])
