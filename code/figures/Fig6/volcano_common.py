"""Shared volcano drawing for the macrophage DE drafts (environment DE here, Fig 6 f in tgfbi_receiver/10_volcano_fig6f.py).
Colours as niche_macrophage_de/08: grey = not DE; DE coloured by the provisional direction-aware mixing label; 'cannot explain' labels in bold."""
import numpy as np, matplotlib.pyplot as plt
COL = {True: "#8da0cb", False: "#d95f02"}; LAB = {True: "neighbour RNA could explain", False: "neighbour RNA cannot explain"}
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})

def draw(ax, T, x, y, title, xlabel, ylabel="−log10 adjusted P", fc=.5, alpha=.05):
    """T: tested genes with columns gene, de_gene, mixing_possible and the x / y columns (y = adjusted P).  Returns label items for repel()."""
    T = T.copy(); T["nlp"] = -np.log10(T[y].clip(lower=1e-30).fillna(1))
    ax.scatter(T[~T.de_gene][x], T[~T.de_gene].nlp, s=4, color="#d9d9d9", lw=0)
    for flag in (True, False):
        d = T[T.de_gene & (T.mixing_possible == flag)]; ax.scatter(d[x], d.nlp, s=14, color=COL[flag], lw=0, label=LAB[flag], zorder=3)
    ax.axhline(-np.log10(alpha), color="black", lw=.5, ls=(0, (2, 2))); [ax.axvline(v, color="0.7", lw=.5, ls=(0, (2, 2))) for v in (-fc, fc)]
    lim = max(1.5, T[x].abs().max() + .6); ax.set_xlim(-lim, lim); ax.set_ylim(0, max(2, T.nlp.max() * 1.3))
    ax.set_title(title, fontsize=7, loc="left"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    return [(getattr(r, x), r.nlp, r.gene, not r.mixing_possible) for r in T[T.de_gene].itertuples()]

def repel(ax, items, fs=6, extra_pts=()):
    """Call after the final layout.  Tries positions around each point (above, outer side, inner side, below; then further out) and keeps the first
    whose box clears the DE points, the labels already placed and the axes edges; a thin leader line is drawn when the label sits away from its point."""
    from matplotlib.transforms import Bbox
    fig = ax.figure; fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted(); box = ax.get_window_extent(rend)
    pts = [ax.transData.transform((xv, yv)) for xv, yv, *_ in list(items) + [(a, b) for a, b in extra_pts]]   # extra_pts: unlabelled points to avoid
    placed = [Bbox.from_extents(px - 3, py - 3, px + 3, py + 3) for px, py in pts]
    for xv, yv, txt, bold in sorted(items, key=lambda t: -t[1]):
        px, py = ax.transData.transform((xv, yv)); out = 1 if xv >= 0 else -1
        t = ax.text(xv, yv, txt, fontsize=fs, fontweight="bold" if bold else "normal", zorder=5); far = False
        for ring in range(12):
            d = 4 + 7 * ring
            for dx, dy, ha, va in ((0, d, "center", "bottom"), (out * d, 0, "left" if out > 0 else "right", "center"),
                                   (-out * d, 0, "right" if out > 0 else "left", "center"), (0, -d, "center", "top"),
                                   (out * d, d, "left" if out > 0 else "right", "bottom"), (-out * d, d, "right" if out > 0 else "left", "bottom")):
                t.set_position(inv.transform((px + dx, py + dy))); t.set_ha(ha); t.set_va(va); bb = t.get_window_extent(rend).expanded(1.06, 1.25)
                if bb.x0 >= box.x0 and bb.x1 <= box.x1 and bb.y1 <= box.y1 + 10 and bb.y0 >= box.y0 and not any(bb.overlaps(q) for q in placed): break
            else: continue
            break
        placed.append(bb); far = ring >= 2
        if far:
            cx, cy = inv.transform(((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2))
            ax.annotate("", xy=(xv, yv), xytext=(cx, cy), arrowprops=dict(arrowstyle="-", lw=.4, color="black", shrinkA=4, shrinkB=2), zorder=4)

def legend(fig, ax, y=0):
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(.5, y))

# ---- after the 10-19 audit (niche_macrophage_de/audit_20261019): the direction-aware mixing label is withdrawn; colour by direction only ----
UPDOWN = {"up": "#d95f02", "down": "#3a7dbf"}

def draw_updown(ax, T, x, y, title, xlabel, up_label, down_label, ylabel="−log10 adjusted P", fc=.5, alpha=.05, de="de_gene"):
    """Genes without an adjusted P (DESeq2 independent filtering) are left out, not drawn at y = 0; returns (label items, n left out)."""
    n_na = int(T[y].isna().sum()); T = T[T[y].notna()].copy(); T["nlp"] = -np.log10(T[y].clip(lower=1e-30))
    ax.scatter(T[~T[de]][x], T[~T[de]].nlp, s=4, color="#d9d9d9", lw=0)
    for key, lab in (("up", up_label), ("down", down_label)):
        d = T[T[de] & ((T[x] > 0) if key == "up" else (T[x] < 0))]; ax.scatter(d[x], d.nlp, s=14, color=UPDOWN[key], lw=0, label=f"{lab} ({len(d)})", zorder=3)
    ax.axhline(-np.log10(alpha), color="black", lw=.5, ls=(0, (2, 2))); [ax.axvline(v, color="0.7", lw=.5, ls=(0, (2, 2))) for v in (-fc, fc)]
    lim = max(1.5, T[x].abs().max() + .6); ax.set_xlim(-lim, lim); ax.set_ylim(0, max(2, T.nlp.max() * 1.3))
    ax.set_title(title, fontsize=7, loc="left"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    return [(getattr(r, x), r.nlp, r.gene, False) for r in T[T[de]].itertuples()], n_na
