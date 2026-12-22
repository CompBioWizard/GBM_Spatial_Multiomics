"""Shared Figure 1 style (module v7.1): scale bars are plain bars with no text and no halo; their lengths are given in the figure legend.

Keyed titles (black title plus a colour key line) are re-exported from fig1_style_v7."""
from fig1_style_v7 import keyed_title, draw_keys   # noqa: F401  (re-exported)

BAR_LW = 1.2


def bar(ax, xs, ys, col):
    ax.plot(xs, ys, color=col, lw=BAR_LW, solid_capstyle="butt", zorder=8)
