"""Shared Figure 1 style (module v7): scale bars and keyed titles.

- Scale bars: one style in every panel (1.0 pt bar, 6 pt label above it); white on dark images, black on light ones, each with a thin halo in
  the opposite colour so the bar stays readable where the background is mixed.
- Keyed titles: tile titles are black; the colour that identifies the overlay (nucleus outlines, masks) is shown by a short line to the left of
  the title instead of coloured text (annotation text is black and >= 6 pt).
"""
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

BAR_LW, BAR_FS = 1.0, 6
_KEYED = []


def halo(col):
    """Path effect: thin outline in the opposite colour."""
    return [pe.withStroke(linewidth=1.6, foreground="black" if col == "white" else "white", alpha=0.55)]


def bar(ax, xs, ys, col):
    ax.plot(xs, ys, color=col, lw=BAR_LW, solid_capstyle="butt", zorder=8, path_effects=halo(col))


def bar_label(ax, x, y, s, col, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "bottom")
    ax.text(x, y, s, color=col, fontsize=BAR_FS, zorder=8, path_effects=halo(col), **kw)


def keyed_title(fig, ax, text, col, size=6.5, pad=1.6):
    t = ax.set_title(text, fontsize=size, pad=pad, color="black")
    _KEYED.append((fig, t, col))
    return t


def draw_keys(fig, width_mm):
    """Call once after all artists are placed: adds the colour key line left of each keyed title."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for f, t, col in [k for k in _KEYED if k[0] is fig]:
        bb = inv.transform(t.get_window_extent(r)); y = bb[:, 1].mean(); x0 = bb[0, 0]
        fig.add_artist(Line2D([x0 - 3.0 / width_mm, x0 - 0.8 / width_mm], [y, y], color=col, lw=1.8, solid_capstyle="butt",
                              transform=fig.transFigure))
