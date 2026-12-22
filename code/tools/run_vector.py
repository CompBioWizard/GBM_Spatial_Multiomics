#!/usr/bin/env python3
"""Run a figure script, unchanged on disk, in memory to write its vector (PDF) version.

Two differences from a direct run:
  1  outputs go to a vector/ subfolder: the script's single CFG.drafts("<id>") call becomes CFG.drafts("<id>", "vector")
     (figures/<id>/vector/); with --sub 'OLD=>NEW' (repeatable) the given text substitutions are made in the source instead;
  2  matplotlib writes TrueType (Type 42) fonts into PDF and PS files instead of Type 3, so text stays editable.
The original output files are never touched.  The script runs with its own __file__ and its folder on sys.path, so its sibling imports
(e.g. common.py) and paths work as in a direct run.  Fonts do not change the Agg raster, so the PNG also written to vector/ can be compared
pixel by pixel with the original PNG.
Usage: python3 code/tools/run_vector.py [--sub 'OLD=>NEW' ...] <script.py> [script args...]"""
import re, runpy, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["ps.fonttype"] = 42
args = sys.argv[1:]; subs = []
while args and args[0] == "--sub":                          # --sub 'OLD=>NEW': explicit text substitutions in the script source
    o, n = args[1].split("=>"); subs.append((o, n)); args = args[2:]
script = Path(args[0]).resolve(); src = script.read_text()
if subs:
    for o, n in subs:
        assert o in src, f"not found: {o}"; src = src.replace(o, n)
else:                                                      # CFG.drafts("<id>") -> CFG.drafts("<id>", "vector")
    hits = re.findall(r'CFG\.drafts\("([^"]+)"\)', src); assert len(hits) == 1, f"expected one CFG.drafts(<id>) output call, found {len(hits)}"
    src = src.replace(f'CFG.drafts("{hits[0]}")', f'CFG.drafts("{hits[0]}", "vector")')
sys.argv = [str(script)] + args[1:]
sys.path.insert(0, str(script.parent))   # as `python3 script.py` does (sibling modules such as common.py)
g = {"__file__": str(script), "__name__": "__main__"}
exec(compile(src, str(script), "exec"), g)
