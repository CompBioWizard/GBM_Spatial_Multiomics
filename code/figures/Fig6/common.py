"""Shared constants and helpers of the state-resolved analyses; figure6_v42.py imports the patient colours (PCOL) from here.

STATES lists the four malignant cell states; PCOL holds the patient colours of Figures 5 and 6; REF lists the 10 macrophage
reference genes. sha() returns the SHA-256 of a file; outdir() creates a new output directory and refuses to overwrite an existing
one; manifest() writes manifest.json with the SHA-256 of the script, its inputs and this module. The project paths used by outdir()
and manifest() are not set here, because the figure scripts do not call these two functions.
"""
import hashlib, json, datetime
from pathlib import Path
ROOT = PIPE = HERE = OUT = None   # project paths are not set (used only by outdir() and manifest(), which the figure scripts do not call)
STATES = ["AC-like", "MES-like", "OPC-like", "NPC-like"]
PCOL = {"GBM1": "#0072B2", "GBM2": "#E69F00", "GBM3": "#009E73", "GBM4": "#999933", "GBM5": "#882255", "GBM6": "#CC79A7",
        "GBM7": "#56B4E9", "GBM9": "#D55E00", "GBM10": "#4d4d4d"}          # Fig 5 / Fig 6 patient colours
REF = ["CD163", "CD68", "CD14", "AIF1", "FCER1G", "ITGB2", "MS4A6A", "SPI1", "LY86", "CTSS"]   # 10 macrophage reference genes


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def outdir(name):
    d = OUT / name
    assert not d.exists(), f"{d} exists; write a new version instead of overwriting"
    d.mkdir(parents=True); return d


def manifest(d, inputs, script, extra=None):
    json.dump({"written": datetime.datetime.now().isoformat(timespec="seconds"), "script": str(script), "script_sha256": sha(script),
               "inputs": {str(p): sha(p) for p in inputs}, "common_sha256": sha(HERE / "common.py"), **(extra or {})}, open(d / "manifest.json", "w"), indent=1)
