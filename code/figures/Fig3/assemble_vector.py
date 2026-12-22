#!/usr/bin/env python3
"""Assemble the vector (PDF) version of Figure 3: place the vector panel PDFs at exactly the positions used by the raster assembly.

This copy is run as "assemble_vector.py fig3_v17".  Layout source: figures/Fig3/figure3_v17_archive_manifest.json, written by
assemble_figure3_v17.py.  The other branches (fig1, fig2, fig2_v92, fig3) address project folders outside this repository and are not used here.
Pixel positions at 600 dpi are converted to points (72 / 600); panels are drawn in list order (in Figure 2, panel a first, so its 2.8-mm white
strip, cropped in the raster version, lies under the panels below).  Each panel PDF (figures/Fig3/vector/, written by run_vector.py) must have
the same size as its PNG in figures/Fig3/ (asserted to within 0.2 pt).
Output: figures/Fig3/vector/figure3_v17_vector.pdf with a %PDF-1.4 header (the panels contain transparency); refuses to overwrite.
Usage: python3 assemble_vector.py fig1|fig2|fig2_v92|fig3|fig3_v17"""
import json, sys
from pathlib import Path
from pypdf import PdfReader, PdfWriter, Transformation
from PIL import Image
F = Path(__file__).resolve().parents[1]; DPI = 600.0; PT = 72.0 / DPI; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG   # paths from config.py; only the "fig3_v17" branch is used in this repository
which = sys.argv[1]
if which == "fig1":
    D = F / "Figure1/drafts"; m = json.loads((D / "figure1_v8_7_archive_manifest.json").read_text())
    size_px, layout, OUT = m["size_px"], m["layout"], D / "vector/figure1_v8_7_vector_v2.pdf"
elif which == "fig3":
    D = F / "Glioma_Landscape/panels"; m = json.loads((D / "figure3_v16_archive_manifest.json").read_text())
    size_px, layout, OUT = m["size_px"], m["layout"], D / "vector/figure3_v16_vector.pdf"
elif which == "fig3_v17":
    D = CFG.drafts("Fig3"); m = json.loads((D / "figure3_v17_archive_manifest.json").read_text())   # figures/Fig3/: raster figure, its manifest and the vector panels of this run
    size_px, layout, OUT = m["size_px"], m["layout"], D / "vector/figure3_v17_vector.pdf"
elif which == "fig2_v92":
    D = F / "Figure2_Annotation/drafts"; sys.path.insert(0, str(F / "Figure2_Annotation/scripts"))
    import assemble_figure2_annotation as A5
    A5.A = "panel_a_annotation_v14_archive.png"; A5.HEAD = "panel_bc_header_v5_archive.png"
    A5.ROW2 = ["panel_b_agreement_v9_archive.png", "panel_c_state_region_v4_archive.png"]; A5.F = "panel_e_tissue_umap_v3_archive.png"; A5.E = "panel_d_markers_v3_archive.png"
    A5.INPUTS = [A5.A, A5.HEAD, *A5.ROW2, A5.F, A5.E]
    img, layout = A5.assemble(); size_px = list(img.size); OUT = D / "vector/figure2_v9_2_vector.pdf"
    ref = Image.open(D / "figure2_v9_2_archive.png"); assert list(ref.size) == size_px, (ref.size, size_px)
elif which == "fig2":
    D = F / "Figure2_Annotation/drafts"; sys.path.insert(0, str(F / "Figure2_Annotation/scripts"))
    import assemble_figure2_annotation as A5
    A5.A = "panel_a_annotation_v14_archive.png"; A5.HEAD = "panel_bc_header_v5_archive.png"
    A5.ROW2 = ["panel_b_agreement_v9_archive.png", "panel_c_state_region_v4_archive.png"]; A5.F = "panel_e_tissue_umap_v2_archive.png"; A5.E = "panel_d_markers_v3_archive.png"
    A5.INPUTS = [A5.A, A5.HEAD, *A5.ROW2, A5.F, A5.E]
    img, layout = A5.assemble(); size_px = list(img.size); OUT = D / "vector/figure2_v9_1_vector_v2.pdf"
    ref = Image.open(D / "figure2_v9_1_archive.png"); assert list(ref.size) == size_px, (ref.size, size_px)
else:
    sys.exit("fig1 or fig2")
assert not OUT.exists(), f"refuse to overwrite {OUT}"
W, H = size_px[0] * PT, size_px[1] * PT
w = PdfWriter(); page = w.add_blank_page(width=W, height=H)
for item in layout:
    name = item["panel"].replace(".png", ".pdf"); src = PdfReader(D / "vector" / name).pages[0]
    pw, ph = float(src.mediabox.width), float(src.mediabox.height)
    png = Image.open(D / item["panel"]); assert abs(pw - png.width * PT) < 0.2 and abs(ph - png.height * PT) < 0.2, (name, pw, ph, png.size)
    x = item["x_px"] * PT; y_top = item["y_px"] * PT
    page.merge_transformed_page(src, Transformation().translate(tx=x, ty=H - y_top - ph))
w.add_metadata({"/Title": OUT.stem, "/Creator": "vector_export/assemble_vector.py"}); w.pdf_header = "%PDF-1.4"   # transparency needs PDF >= 1.4
with open(OUT, "wb") as fh: w.write(fh)
print(OUT, f"{W / 72 * 25.4:.1f} x {H / 72 * 25.4:.1f} mm", len(layout), "panels")
