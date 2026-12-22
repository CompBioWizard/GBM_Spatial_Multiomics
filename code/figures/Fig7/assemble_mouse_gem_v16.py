#!/usr/bin/env python3
"""Mouse GEM figure, panels a-c of Figure 7: study timeline, survival of the irradiated groups, TGF-beta-related gene expression.

assemble_figure7.py loads this module and uses its panel functions (survival_rt_three, draw_expression) and page helpers (mm_axes,
text, brace) to build the published Figure 7.
- a: study timeline from panel_a_timeline_v6.draw_timeline, with '10 Gy RT or sham' relabelled 'Radiotherapy (10 Gy)'.
- b: Kaplan-Meier survival of the three irradiated groups - radiotherapy alone (n = 8), + GEM without IL-12 induction (n = 9),
  + IL-12-induced GEM (n = 10) - from the frozen mouse records (n, events, numbers at risk and last KM value asserted against
  verification.json); the log-rank P versus radiotherapy alone (0.068 and 0.0067) is recomputed here and asserted equal to the stored
  contrasts, whose Holm-adjusted values (across the original four contrasts) go to the caption; x ticks 0-160 every 40 days.
  Numbers at risk are written to a supplementary table.
- c: mean ln(1 + CP10k) and cells expressing (%) of Tgfb1, Tgfb2, Tgfbi, Tgfbr1 | Tgfbr2, Itgb3, Gpnmb, Lair1 in eight groups
  (GEM, macrophage, microglia, T cell, DC, NK cell, B cell, tumour; cell numbers asserted); the two receptors sit next to each
  other across the divide between 'TGF-beta related' genes and 'candidate targets'. The group braces do not assert functional
  validation.
All 14 GEMs and the frozen host groups are included. No new inferential tests.
Inputs: data/figure_inputs/Fig7/ (expression_targets_v2/, survival/).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; ROOT = CFG.inputs("Fig7")   # frozen inputs (data/figure_inputs/Fig7) via config.py
DATA = ROOT / 'expression_targets_v2'
W, H = 183., 91.
GENES = ['Tgfb1', 'Tgfb2', 'Tgfbi', 'Tgfbr1', 'Tgfbr2', 'Itgb3', 'Gpnmb', 'Lair1']   # the two receptors sit next to each other across the divide
GROUPS = ['GEM', 'Macrophage', 'Microglia', 'T cell', 'DC', 'NK cell', 'B cell', 'Tumour']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mm_axes(fig, x, top, w, h):
    return fig.add_axes([x/W, 1-(top+h)/H, w/W, h/H])


def text(fig, x, top, value, size=6.5, bold=False, **kw):
    return fig.text(x/W, 1-top/H, value, fontsize=size, color='black',
                    va='center', weight='bold' if bold else 'normal', **kw)


def brace(fig, x0, x1, top):
    """Horizontal curly brace in page coordinates, pointing up toward its label."""
    mid = (x0+x1)/2
    points = [(x0, top), (x0, top-.8), (x0+.7, top-1.1), (x0+1.6, top-1.1),
              (mid-1.1, top-1.1), (mid-.6, top-1.1), (mid, top-2),
              (mid+.6, top-1.1), (mid+1.1, top-1.1), (x1-1.6, top-1.1),
              (x1-.7, top-1.1), (x1, top-.8), (x1, top)]
    vertices = [(x/W, 1-y/H) for x, y in points]
    path = MplPath(vertices, [MplPath.MOVETO]+[MplPath.CURVE4]*12)
    fig.add_artist(PathPatch(path, transform=fig.transFigure, fc='none', ec='black', lw=.55))


SURV = [(1, 'Radiotherapy alone', '#777777'), (4, 'Radiotherapy + GEM', '#237A9B'), (5, 'Radiotherapy + IL-12 GEM', '#D56833')]


def logrank_chi2(a, b):
    """Two-group log-rank chi-squared (1 df)."""
    O = E = V = 0.
    for t in sorted(set(a.loc[a.event == 1, 'time']) | set(b.loc[b.event == 1, 'time'])):
        na, nb = int((a.time >= t).sum()), int((b.time >= t).sum())
        d = int(((a.time == t) & (a.event == 1)).sum() + ((b.time == t) & (b.event == 1)).sum()); n = na + nb
        O += int(((a.time == t) & (a.event == 1)).sum()); E += d*na/n
        if n > 1: V += d*(na/n)*(1-na/n)*(n-d)/(n-1)
    return (O-E)**2/V


def survival_rt_three(fig, layout):
    """Kaplan-Meier curves of the three irradiated groups from the frozen records; log-rank P versus radiotherapy alone printed."""
    from scipy.stats import chi2
    records = pd.read_csv(layout.DATA / 'mouse_records.csv')
    verified = json.loads((layout.DATA / 'verification.json').read_text())
    frozen = pd.read_csv(layout.FOCUS / 'mouse_records_RT.csv')
    idx_ = [s[0] for s in SURV]
    pd.testing.assert_frame_equal(records[records.group_index.isin(idx_)].reset_index(drop=True), frozen.reset_index(drop=True))
    stats = pd.read_csv(layout.FOCUS / 'four_exploratory_logrank_contrasts.tsv', sep='\t')
    ptext = {}
    for idx, name in ((4, '10Gy RT+ GEMs'), (5, '10Gy RT+IL-12 GEMs')):
        r = stats[(stats['group'] == name) & (stats.comparator == '10Gy RT')]; assert len(r) == 1
        c2 = logrank_chi2(records[records.group_index == idx], records[records.group_index == 1])
        assert abs(c2 - r.iloc[0].chi_squared) < 1e-9 and abs(chi2.sf(c2, 1) - r.iloc[0].p_raw) < 1e-12   # recomputed = stored
        ptext[idx] = (r.iloc[0].p_raw, r.iloc[0].p_Holm_four_contrasts)
    assert abs(ptext[4][0] - .0683179285485904) < 1e-12 and abs(ptext[5][0] - .0067030117306559) < 1e-12
    text(fig, 2, 40.5, 'b', 9, True)
    text(fig, 8, 40.5, 'GEMs combined with radiotherapy', 8.5, True)
    ax = mm_axes(fig, 12, 47, 74, 32)
    risk_t = verified['risk_times']; checks = []
    for idx, lab, col in SURV:
        q, expected = records[records.group_index == idx], verified['groups'][idx]
        value, curve = 1., [(0., 100.)]
        for t in sorted(q.time.unique()):
            n = int((q.time >= t).sum()); d = int(((q.time == t) & (q.event == 1)).sum())
            value *= 1 - d/n; curve.append((float(t), value*100))
        c = np.array(curve)
        ax.step(c[:, 0], c[:, 1], where='post', color=col, lw=1.25, label=f'{lab} (n = {len(q)})')
        for t in sorted(q.loc[q.event == 0, 'time'].unique()):
            ax.plot(t, c[c[:, 0] <= t][-1, 1], '+', color=col, ms=4, mew=.8)
        row = [int((q.time >= t).sum()) for t in risk_t]
        assert len(q) == expected['n'] and int(q.event.sum()) == expected['events'] and row == expected['at_risk']
        assert abs(c[-1, 1] - expected['last_KM_percent']) < 1e-10
        checks.append(dict(label=lab, n=len(q), events=int(q.event.sum()), at_risk=row, curve=curve))
    ax.set(xlim=(0, 172), ylim=(-1, 103), xticks=[0, 40, 80, 120, 160], yticks=[0, 50, 100], xlabel='Time (days)', ylabel='Survival (%)')
    ax.tick_params(labelsize=6.5, length=2, width=.6, pad=2)
    ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 2, 3
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, fontsize=6.5, handlelength=1.5, borderaxespad=.25, labelspacing=.3, handletextpad=.5)
    for k, line in enumerate(['Log-rank vs radiotherapy alone', f'+ GEM: P = {ptext[4][0]:.3f}', f'+ IL-12 GEM: P = {ptext[5][0]:.4f}']):
        ax.text(170, 22 - k*8.5, line, ha='right', va='center', fontsize=6.5, color='black')
    return checks, {k: dict(p_raw=v[0], p_holm=v[1]) for k, v in ptext.items()}


def draw_expression(fig):
    mean = pd.read_csv(DATA / 'mean_lognorm.tsv', sep='\t', index_col=0).loc[GROUPS, GENES]
    pct = pd.read_csv(DATA / 'pct_expressing.tsv', sep='\t', index_col=0).loc[GROUPS, GENES]
    sizes = pd.read_csv(DATA / 'group_sizes.tsv', sep='\t', index_col=0).loc[GROUPS, 'n_cells']
    assert sizes.tolist() == [14, 1799, 609, 992, 528, 112, 91, 201]
    assert float(mean.to_numpy().max()) < 2.4
    text(fig, 88, 3.5, 'c', 9, True)
    text(fig, 94, 3.5, 'TGF-β-related genes and candidate targets', 8.5, True)
    labels = [f'{group} ({int(sizes[group]):,})' for group in GROUPS]   # cell numbers with thousands separators
    x, width = 112, 69
    for left, right, group_label in [(x, x+width/2, 'TGF-β related'),
                                     (x+width/2, x+width, 'Candidate targets')]:
        text(fig, (left+right)/2, 7.0, group_label, 6.5, ha='center')
        brace(fig, left+.6, right-.6, 10.5)
    for j, g in enumerate(GENES):   # gene names above the upper heatmap
        text(fig, x + (j+.5)*width/8, 12.7, g, 6.5, ha='center', fontstyle='italic')
    for k, (table, title, title_top, matrix_top, bar_top, vmax, cmap, ticks, fmt) in enumerate([
        (mean, '', 0, 15, 41, 2.4, 'viridis', [0, 1, 2], '.2f'),
        (pct, '', 47.5, 51, 84, 100, 'YlOrRd', [0, 50, 100], '.0f'),   # no title; the label is placed at the colour bar
    ]):
        if title:
            text(fig, x+width/2, title_top, title, 7, ha='center')
        ax = mm_axes(fig, x, matrix_top, width, 24)
        ax.set(xlim=(-.5, 7.5), ylim=(7.5, -.5))
        colours = plt.get_cmap(cmap)
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            colour = colours(value/vmax)
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fc=colour, ec='none'))
            luminance = np.dot(colour[:3], [.299, .587, .114])
            ax.text(j, i, format(value, fmt), fontsize=6.5, va='center', ha='center',
                    color='white' if luminance < .55 else 'black',
                    weight='bold' if i == 0 else 'normal')
        ax.axhline(.5, color='white', lw=1.2)
        ax.axvline(3.5, color='white', lw=1.5)
        if k == 1:
            ax.set_xticks(range(8), GENES, fontsize=6.5, fontstyle='italic', rotation=45,
                          ha='right', rotation_mode='anchor')
        else:
            ax.set_xticks([])
        ax.set_yticks(range(8), labels, fontsize=6.5)
        ax.get_yticklabels()[0].set_fontweight('bold')
        ax.tick_params(length=0, pad=2)
        ax.spines[:].set_visible(False)
        cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), colours),
                          cax=mm_axes(fig, x, bar_top, width, 1.7),
                          orientation='horizontal', ticks=ticks)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.outline.set_linewidth(.4)
        cb.ax.tick_params(labelsize=6.5, length=1.5, width=.4, pad=1.5)
        text(fig, x - 1.5, bar_top + .85, ['Mean ln(1 + CP10k)', 'Cells expressing (%)'][k], 6.5, ha='right')   # label left of each colour bar
    return dict(groups=GROUPS, genes=GENES, n_cells=sizes.tolist(),
                mean_log_normalized=mean.to_numpy().tolist(), percent_detected=pct.to_numpy().tolist(),
                candidate_targets=GENES[4:], original_five_genes_reproduced=True,
                mean_colour_limits=[0, 2.4], percentage_colour_limits=[0, 100])
