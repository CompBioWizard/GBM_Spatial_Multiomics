"""Shared helpers for the Figure 5 recomputation: project root (GBM_ROOT), versioned output folders and SHA-256 manifests of inputs and outputs."""
import os
import hashlib, json, time
from pathlib import Path
ROOT = Path(os.environ["GBM_ROOT"]); HERE = Path(__file__).resolve().parent; OUT = HERE / "output/v1"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def outdir(name):
    d = OUT / name
    if d.exists(): raise FileExistsError(f"{d} exists; bump the version")
    d.mkdir(parents=True); return d
def manifest(d, inputs, script, params):
    (d / "manifest.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "script": str(Path(script).relative_to(ROOT)), "script_sha256": sha(script),
        "inputs_sha256": {str(Path(p).relative_to(ROOT)): sha(p) for p in inputs}, "params": params,
        "outputs_sha256": {p.name: sha(p) for p in sorted(d.iterdir()) if p.name != "manifest.json"}}, indent=1))
