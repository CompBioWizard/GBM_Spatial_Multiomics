#!/usr/bin/env python3
"""Redraw the main figures of the manuscript from the inputs in data/figure_inputs/.

    python code/make_figures.py            # all eight figures
    python code/make_figures.py Fig3 Fig5  # selected figures

Each figure is produced by the scripts listed in code/figures/steps.json, run in order from the repository root.
Steps that merge or re-save PDFs need the optional package pypdf; without it they are skipped and the figure is still written
as a 600-dpi PNG and PDF, plus the per-panel vector PDFs.
Results are written to figures/<Fig>/ ; a figure whose output directory already exists is skipped unless --force is given,
in which case the old directory is moved aside (nothing is deleted).
"""
import argparse, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = json.loads((ROOT / "code/figures/steps.json").read_text())

ap = argparse.ArgumentParser()
ap.add_argument("figures", nargs="*", default=[], help="Fig1 ... Fig8 (default: all eight)")
ap.add_argument("--force", action="store_true", help="redraw figures that already exist")
a = ap.parse_args()
todo = a.figures or list(STEPS)
unknown = [f for f in todo if f not in STEPS]
if unknown: sys.exit(f"unknown figure(s): {unknown}; choose from {list(STEPS)}")

done, failed = [], []
for fig in todo:
    out = ROOT / "figures" / fig
    if out.exists():
        if not a.force:
            print(f"{fig}: figures/{fig} exists, skipping (use --force to redraw)"); continue
        shutil.move(str(out), str(out.parent / f"_previous_{fig}_{time.strftime('%Y%m%d_%H%M%S')}"))
    print(f"\n=== {fig} ===")
    skipped = []
    for i, st in enumerate(STEPS[fig], 1):
        missing = [m for m in st.get("requires", []) if importlib.util.find_spec(m) is None]
        if missing:
            print(f"  [{i}/{len(STEPS[fig])}] {st['run']}: SKIPPED, needs {', '.join(missing)} (raster figure is unaffected)")
            skipped.append(st["run"]); continue
        cmd = [sys.executable, str(ROOT / st["run"])] + [str(x) for x in st["args"]]
        print(f"  [{i}/{len(STEPS[fig])}] {st['run']} {' '.join(map(str, st['args']))}")
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "FIGURE_OUTPUT": fig})
        if r.returncode != 0:
            print(f"  !! {fig} failed at step {i} ({st['run']}, exit {r.returncode}); continuing with the next figure")
            failed.append(fig); break
    else:
        files = sorted(p.relative_to(ROOT) for p in out.rglob("*") if p.is_file())
        print(f"  -> {len(files)} file(s) in figures/{fig}/" + (f"; {len(skipped)} optional step(s) skipped" if skipped else ""))
        done.append(fig)

print(f"\ndrawn: {', '.join(done) if done else 'none'}")
if failed:
    print(f"failed: {', '.join(failed)}")
    print("A figure usually fails because a package it needs is missing; see env/requirements.txt (Figure 4 needs lifelines).")
    sys.exit(1)
