"""Shared paths and helpers for the state-resolved follow-up analyses; the project root is read from the environment variable GBM_ROOT."""
import os
import hashlib, json, datetime
from pathlib import Path
ROOT = Path(os.environ["GBM_ROOT"]); PIPE = ROOT / "gbm/pipeline"; HERE = PIPE / "state_resolved"; OUT = HERE / "output/v1"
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
