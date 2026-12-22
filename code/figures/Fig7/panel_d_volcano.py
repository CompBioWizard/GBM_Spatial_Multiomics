#!/usr/bin/env python3
"""Figure 7d: volcano plot of differential expression in endogenous TAMs, 10 Gy RT + IL-12 GEMs vs sham RT + IL-12 GEMs.

draw_volcano() draws natively (vector) into a millimetre box of an existing figure, with the typography of the other Figure 7
panels (Arial; panel letter 9 pt bold, title 8.5 pt bold, axis labels 7 pt, ticks and labels 6.5 pt, black text). It is imported
by assemble_figure7.py; run alone it writes a standalone panel to figures/Fig7/.
Input: data/figure_inputs/Fig7/panel_d/DE_<variant>_ConvIL12_vs_ShamIL12.csv.gz, differential expression of
endogenous (SV40-negative) TAM-BMDMs by two-sided Wilcoxon rank-sum test with Benjamini-Hochberg adjustment (Seurat v5
FindMarkers convention), computed from the mouse single-cell data (available on request).
Colouring: BH-adjusted P < 0.05 and |log2FC| > 0.5 (dashed lines); |log2FC| > 8 is drawn
as triangles at the edge; the genes named in the caption (B2m, H2-T23, H2-Eb1, Arg1, Mrc1, Hmox1) are labelled in bold.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]   # repository root
TABLES = ROOT / 'data/figure_inputs/Fig7/panel_d'   # read-only
PADJ, LFC = 0.05, 0.5
UP, DOWN, NS = '#C62828', '#1F5FA8', '#C8C8C8'
KEY = ['B2m', 'H2-T23', 'H2-Eb1', 'Arg1', 'Mrc1', 'Hmox1']          # named in the caption: bold
XLIM = 8.0                                                          # |log2FC| > 8 drawn as triangles at the edge
# label positions in data coordinates (x, y, ha) per (variant, layout); genes absent here are not labelled
LABELS = {
    ('tam_mg_bmdm', 'square'): {
        'Hmox1': (-3.25, 333, 'left'), 'Ftl1': (-2.15, 287, 'right'), 'Pf4': (-5.51, 272, 'center'),
        'Arg1': (-4.85, 222, 'right'), 'Adam8': (-4.35, 176, 'right'), 'Mrc1': (-4.05, 133, 'right'),
        'B2m': (1.9, 163, 'left'), 'Cd74': (2.15, 121, 'left'), 'H2-T23': (2.45, 97, 'left'),
        'H2-Eb1': (2.75, 74, 'left')},
    ('tam_mg_bmdm', 'wide'): {
        'Hmox1': (-3.4, 330, 'left'), 'Ftl1': (-2.2, 283, 'right'), 'Pf4': (-6.3, 262, 'right'),
        'Arg1': (-4.7, 214, 'right'), 'Adam8': (-4.4, 168, 'right'), 'Mrc1': (-1.9, 172, 'left'),
        'B2m': (1.5, 190, 'left'), 'Cd74': (1.9, 150, 'left'), 'H2-T23': (2.3, 110, 'left'),
        'H2-Eb1': (2.7, 70, 'left')},
    ('tam_bmdm', 'square'): {
        'Hmox1': (-5.4, 112, 'right'), 'Ftl1': (-2.2, 88, 'right'), 'Pf4': (-4.97, 196, 'center'),
        'Arg1': (-4.1, 150, 'right'), 'Adam8': (-2.6, 186, 'center'), 'Mrc1': (-1.2, 127, 'center'),
        'B2m': (1.7, 82, 'left'), 'Cd74': (2.0, 64, 'left'), 'H2-T23': (2.3, 48, 'left'),
        'H2-Eb1': (2.6, 33, 'left')},
}
LABELS[('tam_bmdm', 'wide')] = LABELS[('tam_bmdm', 'square')]


def load(variant):
    df = pd.read_csv(TABLES / f'DE_{variant}_ConvIL12_vs_ShamIL12.csv.gz')
    df['y'] = df['neg_log10_padj_BH']
    sig = df['p_val_adj_BH'] < PADJ
    df['direction'] = np.where(sig & (df.avg_log2FC > LFC), 'up', np.where(sig & (df.avg_log2FC < -LFC), 'down', 'ns'))
    return df


def draw_volcano(fig, mm_axes, text, box, variant='tam_mg_bmdm', layout='square', letter='d',
                 title='Endogenous TAMs: RT vs sham, with IL-12 GEMs'):
    """box = (x, top, w, h) in mm of the whole panel (letter and title included)."""
    x0, top, w, h = box
    df = load(variant)
    text(fig, x0 + 2, top + 3.5, letter, 9, True)
    text(fig, x0 + 8, top + 3.5, title, 8.5, True)
    left, right = (12, 3) if layout == 'square' else (14, 4)
    ax_top, ax_bottom = 9.5, 9
    ax = mm_axes(fig, x0 + left, top + ax_top, w - left - right, h - ax_top - ax_bottom)
    order = {'ns': 0, 'down': 1, 'up': 2}
    d = df.sort_values('direction', key=lambda s: s.map(order))
    colours = d['direction'].map({'ns': NS, 'up': UP, 'down': DOWN})
    inside = d.avg_log2FC.abs() <= XLIM
    ax.scatter(d.avg_log2FC[inside], d.y[inside], s=1.6, c=colours[inside].tolist(), linewidths=0, alpha=.75,
               rasterized=False, zorder=2)
    for sign, marker in ((-1, '<'), (1, '>')):
        out = d[(np.sign(d.avg_log2FC) == sign) & ~inside]
        ax.scatter(np.full(len(out), sign * (XLIM - .05)), out.y, s=5, marker=marker, linewidths=0,
                   c=colours[out.index].tolist(), zorder=2, clip_on=False)
    ymax = float(np.ceil(df.y.max() / 50) * 50) + 25
    xlim = XLIM + .3
    ax.set(xlim=(-xlim, xlim), ylim=(-6, ymax), xticks=[-8, -4, 0, 4, 8],
           yticks=np.arange(0, ymax, 50 if layout == 'square' else 100))
    for xv in (-LFC, LFC):
        ax.axvline(xv, color='#555555', lw=.5, ls=(0, (3, 2)), zorder=1)
    ax.axhline(-np.log10(PADJ), color='#555555', lw=.5, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel('log$_2$ fold change (10 Gy RT vs sham RT)', fontsize=7, labelpad=1.5)
    ax.set_ylabel('−log$_{10}$ BH-adjusted $P$', fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6.5, length=2, width=.6, pad=1.5)
    ax.spines[['top', 'right']].set_visible(False)
    n_up, n_down = int((df.direction == 'up').sum()), int((df.direction == 'down').sum())
    ax.text(.985, .985, f'Up after RT\n{n_up:,} genes', transform=ax.transAxes, ha='right', va='top',
            fontsize=6.5, color=UP, linespacing=1.1)
    ax.text(.015, .985, f'Down after RT\n{n_down:,} genes', transform=ax.transAxes, ha='left', va='top',
            fontsize=6.5, color=DOWN, linespacing=1.1)
    g = df.set_index('gene')
    labelled = []
    for gene, (tx, ty, ha) in LABELS.get((variant, layout), {}).items():
        r = g.loc[gene]
        colour = UP if r.direction == 'up' else DOWN if r.direction == 'down' else '#555555'
        ax.annotate(gene, (r.avg_log2FC, r.y), xytext=(tx, ty), textcoords='data', fontsize=6.5,
                    fontstyle='italic', fontweight='bold' if gene in KEY else 'normal', color='black',
                    ha=ha, va='center', zorder=4,
                    arrowprops=dict(arrowstyle='-', lw=.45, color='#333333', shrinkA=1.5, shrinkB=1.6))
        ax.scatter([r.avg_log2FC], [r.y], s=7, facecolors=colour, edgecolors='black', linewidths=.35, zorder=3)
        labelled.append(dict(gene=gene, caption_gene=gene in KEY, avg_log2FC=r.avg_log2FC, direction=r.direction,
                             neg_log10_padj_BH=r.y, p_val_adj_BH=r.p_val_adj_BH, pct_test=r.pct_test, pct_ref=r.pct_ref))
    assert all(k in [l['gene'] for l in labelled] for k in KEY), 'every caption gene must be labelled'
    return ax, dict(variant=variant, n_up=n_up, n_down=n_down, n_cells_test=int(df.n_cells_test.iloc[0]),
                    n_cells_ref=int(df.n_cells_ref.iloc[0]), n_genes=len(df), labelled=labelled,
                    ylim=[-6, ymax], xlim=[-xlim, xlim])


def setup_rc():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 7, 'text.color': 'black', 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'mathtext.default': 'regular',
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .65})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', default='tam_mg_bmdm')
    p.add_argument('--layout', default='square', choices=['square', 'wide'])
    args = p.parse_args()
    setup_rc()
    W, H = (88., 91.) if args.layout == 'square' else (183., 62.)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor='white')
    mm_axes = lambda f, x, top, w, h: f.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])
    text = lambda f, x, top, s, size=6.5, bold=False, **kw: f.text(x / W, 1 - top / H, s, fontsize=size, color='black',
                                                                   va='center', weight='bold' if bold else 'normal', **kw)
    _, info = draw_volcano(fig, mm_axes, text, (0, 0, W, H), args.variant, args.layout)
    out = ROOT / 'figures/Fig7'
    stem = f'panel_d_volcano_{args.variant}_{args.layout}'
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{stem}.{ext}', dpi=600, facecolor='white')
    pd.DataFrame(info['labelled']).to_csv(out / f'{stem}_labelled_genes.csv', index=False)
    print(out / f'{stem}.png', info['n_up'], info['n_down'])


if __name__ == '__main__':
    main()
