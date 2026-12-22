"""Shared Figure 1 style (module v8): canvas colour, scale bars, keyed titles and square-padding helpers.

- CANVAS: every whole-ROI image (e result, f maps, g) sits on the same light-grey square, so the lower rows read as one grid and light map
  values do not merge into the paper.
- Scale bars: plain bars, no text (lengths in the legend), imported from fig1_style_v71.
- Keyed titles (black title plus a colour key line) imported from fig1_style_v7.
- pad_square / on_canvas: helpers to make a square image whose outside-tissue pixels are the canvas colour."""
import numpy as np
from fig1_style_v7 import keyed_title, draw_keys   # noqa: F401
from fig1_style_v71 import bar                      # noqa: F401

CANVAS_HEX = "#F2F3F5"
CANVAS = np.array([0xF2, 0xF3, 0xF5]) / 255.0
TITLE_FS = 6.5


def pad_square(a, fill=np.nan):
    """Pad a 2-D (or H x W x C) array symmetrically to a square."""
    h, w = a.shape[:2]; n = max(h, w); py, px = (n - h) // 2, (n - w) // 2
    pad = [(py, n - h - py), (px, n - w - px)] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad, constant_values=fill)


def on_canvas(rgb, inside):
    """RGB image with pixels outside `inside` set to the canvas colour."""
    out = np.array(rgb, dtype=float, copy=True); out[~inside] = CANVAS; return out
