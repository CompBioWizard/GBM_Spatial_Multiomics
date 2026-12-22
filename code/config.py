"""Paths for the figure-drawing scripts of this repository.

The drawing scripts were taken unchanged from the project's figure package, which addresses its files through this module:

    import config as CFG
    D   = CFG.inputs("Fig3")       # frozen inputs for one figure -> data/figure_inputs/Fig3/
    PAL = CFG.shared("palette.tsv")# input shared by several figures -> data/figure_inputs/_shared/palette.tsv
    OUT = CFG.drafts("Fig3")       # where the figure is written  -> figures/Fig3/

Nothing here depends on where the repository is checked out: every path is derived from this file's location.
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
INPUTS = ROOT / "data" / "figure_inputs"
FIGURES = ROOT / "figures"


def inputs(figure):
    """Frozen input directory of one figure (read-only)."""
    p = INPUTS / figure
    if not p.is_dir(): raise FileNotFoundError(f"missing figure inputs: {p}\nSee data/README.md for how to fetch them.")
    return p


def shared(name):
    """An input shared by several figures."""
    return INPUTS / "_shared" / name


def drafts(figure, sub=None):
    """Output directory of one figure; created on first use.

    code/make_figures.py sets FIGURE_OUTPUT to the name of the figure it is drawing."""
    name = os.environ.get("FIGURE_OUTPUT") or figure
    p = FIGURES / name / sub if sub else FIGURES / name
    p.mkdir(parents=True, exist_ok=True)
    return p


output = drafts   # the table deliverables of the package used this name
