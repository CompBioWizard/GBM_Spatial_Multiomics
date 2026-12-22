#!/usr/bin/env python3
"""Assemble main Figure 2 from its six prepared panels, as a raster figure and as an editable vector file.

Inputs: data/figure_inputs/Fig2/: PNG (600 dpi) and SVG of the six panels (a cell annotation, labelled "Xenium, 3 glioma types";
b markers; c tissue maps and UMAP; the d/e header; d agreement; e states by region).
Layout: 183 mm wide, 600 dpi; 2.8 mm of white trimmed under panel a; b at the left below a; c, the d/e header and d + e (side by side) at the right.
Outputs (figures/Fig2/; the script stops if that folder exists):
  figure2_revised.png / .pdf             raster (the PDF holds the 600-dpi image)
  figure2_revised_vector.svg             vector: one <g id="panel_..."> per panel, placed at the raster positions (pt = px x 72 / 600);
                                         text is live text (font-family Arial), shapes are paths; the H&E tiles and the UMAP point clouds
                                         stay embedded images (as in the matplotlib panels); ids prefixed per panel so they cannot clash
  figure2_revised_vector.pdf             the same, converted by rsvg-convert (cairo) at 72 dpi: text stays text; the embedded font is the
                                         system substitute for Arial (e.g. Liberation Sans, same letter widths)
  figure2_revised_vector_render.png      the vector SVG rendered back at 600 dpi by rsvg-convert, compared with the raster as a placement check
  figure2_revised_manifest.json          layout, sizes, sha256, checks
The vector PDF and its render need rsvg-convert (librsvg); without it only the raster figure and the SVG are written.
Panel a is drawn first, so its trimmed white strip lies under the panels below.
Tested with Python 3.11 (~/.conda/envs/python_3.11_env/bin/python) and rsvg-convert 2.50.7 (/usr/bin).
"""
import copy, hashlib, json, re, shutil, subprocess, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
PAN_ROOT = ROOT / "data/figure_inputs"; OUTS = ROOT / "figures"   # panels from data/figure_inputs/, the figure to figures/
import argparse; _ap = argparse.ArgumentParser(); _ap.add_argument("--version", default="v4_arial"); V = _ap.parse_args().version   # --version is accepted but not used below; the panels are read from Fig2_revised/
PAN = PAN_ROOT / "Fig2"; OUT = OUTS / "Fig2"
DPI, W_MM, CROP_A_MM = 600, 183, 2.8
PX = DPI / 25.4; W = int(round(W_MM * PX)); PT = 72.0 / DPI
SVGNS, XLINK = "http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVGNS); ET.register_namespace("xlink", XLINK)
NAMES = {"a": "panel_a_annotation_reorder", "b": "panel_b_markers_reorder", "c": "panel_c_tissue_umap_reorder",
         "head": "panel_de_header_reorder", "d": "panel_d_agreement_reorder", "e": "panel_e_state_region_reorder"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if OUT.exists(): sys.exit(f"{OUT} exists; refusing to overwrite")
OUT.mkdir(parents=True)

# ---------------- layout
im = {k: Image.open(PAN / f"{n}.png").convert("RGB") for k, n in NAMES.items()}
a = im["a"].crop((0, 0, im["a"].width, im["a"].height - int(CROP_A_MM * PX))); top = a.height
xr = W - im["c"].width; yh = top + im["c"].height; yd = yh + im["head"].height
pos = {"a": (0, 0), "b": (0, top), "c": (xr, top), "head": (xr, yh), "d": (xr, yd), "e": (xr + im["d"].width, yd)}
assert im["b"].width <= xr and im["d"].width + im["e"].width <= im["c"].width
h_right = im["c"].height + im["head"].height + im["d"].height; assert abs(im["b"].height - h_right) <= 1
H = top + max(im["b"].height, h_right)

# ---------------- raster
fig = Image.new("RGB", (W, H), "white")
for k in NAMES: fig.paste(a if k == "a" else im[k], pos[k])
fig.save(OUT / f"figure2_revised.png", dpi=(DPI, DPI)); fig.save(OUT / f"figure2_revised.pdf", resolution=DPI)

# ---------------- vector: compose the panel SVGs
def ln(tag): return tag.split("}")[-1]
master = ET.Element(f"{{{SVGNS}}}svg", {"version": "1.1", "width": f"{W * PT:.4f}pt", "height": f"{H * PT:.4f}pt",
                                         "viewBox": f"0 0 {W * PT:.4f} {H * PT:.4f}"})
ET.SubElement(master, f"{{{SVGNS}}}rect", {"x": "0", "y": "0", "width": f"{W * PT:.4f}", "height": f"{H * PT:.4f}", "style": "fill: #ffffff"})
sizes = {}
for k, n in NAMES.items():
    root = ET.parse(PAN / f"{n}.svg").getroot(); pre = f"{k}_"
    vb = [float(v) for v in root.get("viewBox").split()]; sizes[k] = {"svg_pt": vb[2:], "png_px": list(im[k].size)}
    assert abs(vb[2] - im[k].width * PT) < 0.2 and abs(vb[3] - im[k].height * PT) < 0.2, (k, vb, im[k].size)   # PNG truncation < 1 px
    for el in root.iter():
        if "id" in el.attrib: el.set("id", pre + el.get("id"))
        for at, v in list(el.attrib.items()):
            if "url(#" in v: el.set(at, re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{pre}{m.group(1)})", v))
            if ln(at) == "href" and v.startswith("#"): el.set(at, "#" + pre + v[1:])
    g = ET.SubElement(master, f"{{{SVGNS}}}g", {"id": f"panel_{k}_{n}", "transform": f"translate({pos[k][0] * PT:.4f} {pos[k][1] * PT:.4f})"})
    for ch in list(root):
        if ln(ch.tag) != "metadata": g.append(ch)
ids = [el.get("id") for el in master.iter() if el.get("id")]; assert len(ids) == len(set(ids)), "duplicate ids"
SVG = OUT / f"figure2_revised_vector.svg"
ET.ElementTree(master).write(SVG, encoding="utf-8", xml_declaration=True)
PDF = OUT / f"figure2_revised_vector.pdf"; REN = OUT / f"figure2_revised_vector_render.png"
HAVE_RSVG = shutil.which("rsvg-convert") is not None   # the vector PDF needs librsvg; the raster figure does not
if HAVE_RSVG:
    subprocess.run(["rsvg-convert", "-f", "pdf", "--dpi-x", "72", "--dpi-y", "72", "-o", str(PDF), str(SVG)], check=True)   # 72 dpi: SVG pt = PDF pt (default 90 dpi scales by 1.25)
    subprocess.run(["rsvg-convert", "-f", "png", "--dpi-x", str(DPI), "--dpi-y", str(DPI), "-b", "white", "-o", str(REN), str(SVG)], check=True)
else:
    print("rsvg-convert not found: the editable SVG is written; the vector PDF and its check are skipped")

# ---------------- checks
chk = {"vector_pdf": "skipped: rsvg-convert not found"}
if HAVE_RSVG:
    pdfb = PDF.read_bytes()
    mb = [float(v) for v in re.search(rb"/MediaBox \[\s*([\d.\s-]+)\]", pdfb).group(1).split()]
    fonts = sorted({m.decode() for m in re.findall(rb"/BaseFont /([A-Za-z0-9+_-]+)", pdfb)})
    svgtxt = SVG.read_text(encoding="utf-8"); n_text = svgtxt.count("<text"); n_img = svgtxt.count("<image")
    r = np.asarray(Image.open(REN).convert("RGB")).astype(int); f = np.asarray(fig).astype(int)
    same_size = r.shape == f.shape
    chk = {"pdf_mediabox_pt": mb, "pdf_size_mm": [round((mb[2] - mb[0]) / 72 * 25.4, 2), round((mb[3] - mb[1]) / 72 * 25.4, 2)], "pdf_header": pdfb[:8].decode(),
           "pdf_fonts": fonts, "svg_text_elements": n_text, "svg_embedded_images": n_img, "render_same_size_as_raster": same_size}
    if same_size:
        d = np.abs(r - f).max(2)
        chk.update({"render_vs_raster_pixels_diff_gt_64_pct": round(100 * (d > 64).mean(), 3), "render_vs_raster_pixels_diff_gt_128_pct": round(100 * (d > 128).mean(), 3)})
        # per-panel agreement (excluding text is not possible here; large-area agreement shows correct placement)
        for k in NAMES:
            x0, y0 = pos[k]; w_, h_ = (a if k == "a" else im[k]).size
            chk[f"panel_{k}_mean_abs_diff"] = round(float(np.abs(r[y0:y0 + h_, x0:x0 + w_] - f[y0:y0 + h_, x0:x0 + w_]).mean()), 2)
man = {"layout_px": {k: list(v) for k, v in pos.items()}, "canvas_px": [W, H], "canvas_mm": [round(W / PX, 2), round(H / PX, 2)], "sizes": sizes,
       "inputs": {f"{n}.{e}": sha(PAN / f"{n}.{e}") for n in NAMES.values() for e in ("png", "svg")},
       "outputs": {p.name: sha(p) for p in sorted(OUT.glob(f"figure2_revised*")) if p.suffix in (".png", ".pdf", ".svg")}, "checks": chk,
       "script": str(Path(__file__).resolve()), "script_sha256": sha(__file__)}
(OUT / f"figure2_revised_manifest.json").write_text(json.dumps(man, indent=1))
print(json.dumps(chk, indent=1))
