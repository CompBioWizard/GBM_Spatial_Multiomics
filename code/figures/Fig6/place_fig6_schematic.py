#!/usr/bin/env python3
"""Place panel d of Figure 6 into the vector PDF, using the schematic's own vector PDF.

The vector run of figure6_v42.py (code/tools/run_vector.py, which writes to figures/Fig6/vector/) leaves the panel d image out of
<name>.pdf and writes the image box, after the equal-aspect adjustment, to <name>_dbox.json. This script scales the first page of
the schematic PDF to that box, merges it on top of the figure page and writes <name>_vector.pdf with a PDF 1.4 header. It asserts
that the page size and the schematic's aspect ratio match the box, and refuses to overwrite an existing output.
Usage: python3 place_fig6_schematic.py <vector drafts dir> <figure name>
       (for the published figure: figures/Fig6/vector figure6_v42)
"""
import json, sys
from pathlib import Path
from pypdf import PdfReader, PdfWriter, Transformation
d, n = Path(sys.argv[1]), sys.argv[2]
box = json.loads((d / f"{n}_dbox.json").read_text()); src = d / f"{n}.pdf"; dst = d / f"{n}_vector.pdf"; assert not dst.exists(), dst
MM = 72 / 25.4
page = PdfReader(str(src)).pages[0]; sch = PdfReader(box["schematic_pdf"]).pages[0]
pw, ph = float(page.mediabox.width), float(page.mediabox.height); assert abs(pw - box["page_mm"][0] * MM) < .5 and abs(ph - box["page_mm"][1] * MM) < .5
sw, sh = float(sch.mediabox.width), float(sch.mediabox.height); s = box["w_mm"] * MM / sw
assert abs(sh * s - box["h_mm"] * MM) < .3, (sh * s, box["h_mm"] * MM)   # same aspect as the PNG it replaces (< 0.1 mm)
page.merge_transformed_page(sch, Transformation().scale(s, s).translate(box["x0_mm"] * MM, box["y0_mm"] * MM))
w = PdfWriter(); w.add_page(page); w.pdf_header = "%PDF-1.4"; w.write(str(dst)); print(dst, round(dst.stat().st_size / 1e6, 2), "MB; scale", round(s, 4))
