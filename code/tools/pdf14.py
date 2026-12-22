#!/usr/bin/env python3
"""Re-save a vector PDF with a PDF 1.4 header (last step of the vector export of Figures 4 and 5).

The PDF is re-written by pypdf, and nothing else is changed:
    w = PdfWriter(clone_from=str(src)); w.pdf_header = "%PDF-1.4"; w.write(dst)

Usage:  python3 code/tools/pdf14.py <figures/FigN/vector/NAME.pdf> <figures/FigN/vector/NAME_vector.pdf>
Refuses to overwrite; checks the header and the page count of the result."""
import sys
from pathlib import Path
from pypdf import PdfReader, PdfWriter

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
assert src.is_file(), f"not found: {src}"
assert not dst.exists(), f"refusing to overwrite {dst}"
w = PdfWriter(clone_from=str(src)); w.pdf_header = "%PDF-1.4"
with open(dst, "wb") as fh:
    w.write(fh)
n_src, n_dst = len(PdfReader(str(src)).pages), len(PdfReader(str(dst)).pages)
assert dst.read_bytes()[:8] == b"%PDF-1.4" and n_src == n_dst, (dst.read_bytes()[:8], n_src, n_dst)
print(f"written {dst.name}: PDF 1.4 header, {n_dst} page(s)")
