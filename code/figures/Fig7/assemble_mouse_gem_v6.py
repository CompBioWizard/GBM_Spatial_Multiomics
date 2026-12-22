#!/usr/bin/env python3
"""Earlier mouse GEM figure page (timeline in a, three irradiated survival groups with numbers at risk in b); provides the survival data paths.

assemble_mouse_gem_v16.py and assemble_figure7.py load this module for its data paths (DATA, FOCUS: the frozen survival records in
data/figure_inputs/Fig7/survival/) and page size. survival() draws the Kaplan-Meier curves and numbers at risk of groups 1, 4 and 5
(RT, RT + GEM, RT + IL-12 GEM) from the frozen records, asserted against verification.json.
main() redraws the earlier draft page with native vectors at final size and reuses its panels c and d without changing their
content; it needs earlier draft scripts and outputs (scripts/assemble_mouse_gem_v5.py, scripts/assemble_mouse_gem_v1.py,
drafts/combined_v5) that are not part of this repository. Existing output directories are protected; --check renders without writing.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text

import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; ROOT = CFG.inputs("Fig7")   # frozen inputs (data/figure_inputs/Fig7) via config.py
DATA = ROOT / 'survival/kaplan_meier'
FOCUS = ROOT / 'survival/rt_focus'
W, H = 183., 143.
SHIFT = -14.


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mm_axes(fig, x, top, w, h):
    return fig.add_axes([x/W, 1-(top+h)/H, w/W, h/H])


def page_text(fig, x, top, text, size=6.5, bold=False, **kw):
    return fig.text(x/W, 1-top/H, text, fontsize=size, va='center',
                    weight='bold' if bold else 'normal', color='#202020', **kw)


def survival(fig):
    records = pd.read_csv(DATA / 'mouse_records.csv')
    verified = json.loads((DATA / 'verification.json').read_text())
    frozen = pd.read_csv(FOCUS / 'mouse_records_RT.csv')
    subset = records[records.group_index.isin([1, 4, 5])].reset_index(drop=True)
    pd.testing.assert_frame_equal(subset, frozen)
    labels = ['RT', 'RT + GEM', 'RT + IL-12 GEM']
    colours = ['#777777', '#237A9B', '#D56833']
    ticks = verified['risk_times']
    page_text(fig, 95, 3.5, 'b', 9, True)
    page_text(fig, 101, 3.5, 'GEMs combined with radiotherapy', 8.5, True)
    ax = mm_axes(fig, 117, 12, 62, 32)
    check = []
    for k, idx in enumerate([1, 4, 5]):
        q = records[records.group_index == idx]
        expected = verified['groups'][idx]
        value, curve = 1., [(0., 100.)]
        for t in sorted(q.time.unique()):
            risk = int((q.time >= t).sum())
            deaths = int(((q.time == t) & (q.event == 1)).sum())
            value *= 1 - deaths/risk
            curve.append((float(t), value*100))
        c = np.array(curve)
        ax.step(c[:, 0], c[:, 1], where='post', color=colours[k], lw=1.25,
                label=f'{labels[k]} (n = {len(q)})')
        for t in sorted(q.loc[q.event == 0, 'time'].unique()):
            ax.plot(t, c[c[:, 0] <= t][-1, 1], '+', color=colours[k], ms=4, mew=.8)
        row = [int((q.time >= t).sum()) for t in ticks]
        assert len(q) == expected['n'] and int(q.event.sum()) == expected['events']
        assert row == expected['at_risk']
        assert abs(c[-1, 1] - expected['last_KM_percent']) < 1e-10
        y = 57.5 + k*4.5
        page_text(fig, 114, y, labels[k], ha='right')
        for t, n in zip(ticks, row):
            page_text(fig, 117 + t/172*62, y, str(n), ha='center')
        check.append(dict(label=labels[k], n=len(q), events=int(q.event.sum()),
                          at_risk=row, curve=curve))
    ax.set(xlim=(0, 172), ylim=(-1, 103), xticks=ticks, yticks=[0, 50, 100],
           xlabel='Time (days)', ylabel='Survival (%)')
    ax.tick_params(labelsize=6.5, length=2, width=.6, pad=2)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 3
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, fontsize=6.5, handlelength=1.5,
              borderaxespad=.25, labelspacing=.3, handletextpad=.5)
    page_text(fig, 95, 52.5, 'Number at risk', 6.5, True)
    return check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'drafts/combined_v6')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if out.exists() and not args.check:
        raise SystemExit('Output exists; use a new --out-dir or --check.')
    saved = out / 'figure_mouse_gem_v6.png'
    if args.check and not saved.is_file():
        raise SystemExit('--check requires the existing PNG.')
    v5 = load('gem_v5', ROOT / 'scripts/assemble_mouse_gem_v5.py')
    old = load('gem_v1', ROOT / 'scripts/assemble_mouse_gem_v1.py')
    timeline = load('gem_timeline_v6', ROOT / 'scripts/panel_a_timeline_v6.py')
    old.H = v5.H = H
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'text.color': '#202020', 'axes.labelcolor': '#202020',
                         'xtick.color': '#202020', 'ytick.color': '#202020',
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.linewidth': .65})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=600, facecolor='white')
    timeline.draw_timeline(mm_axes(fig, 0, 0, 90, 44))
    checks = survival(fig)
    # Translate the intact second row upward; do not resize artists or typography.
    old_axes, old_text = old.mm_axes, old.page_text
    old.mm_axes = lambda fig, x, top, w, h: old_axes(fig, x, top+SHIFT, w, h)
    old.page_text = lambda fig, x, top, *a, **kw: old_text(fig, x, top+SHIFT, *a, **kw)
    expression = v5.draw_expression_v5(old, fig)
    v5_axes = v5.axes
    v5.axes = lambda fig, x, top, w, h: v5_axes(fig, x, top+SHIFT, w, h)
    v5.concept(fig)
    previous = json.loads((ROOT / 'drafts/combined_v5/verification.json').read_text())
    assert expression == previous['expression']
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sizes = []
    for item in fig.findobj(match=Text):
        if not item.get_visible() or not item.get_text():
            continue
        bb = item.get_window_extent(renderer)
        assert bb.x0 >= -1 and bb.y0 >= -1 and bb.x1 <= fig.bbox.x1+1 and bb.y1 <= fig.bbox.y1+1, item.get_text()
        sizes.append(item.get_fontsize())
    assert min(sizes) >= 6.5
    if args.check:
        from PIL import Image
        stored = np.asarray(Image.open(saved).convert('RGBA'))
        current = np.asarray(fig.canvas.buffer_rgba())
        if stored.shape != current.shape or not np.array_equal(stored, current):
            raise SystemExit('Pixel check failed; no files written.')
        print('Pixel check passed; no files written.')
        plt.close(fig)
        return
    out.mkdir(parents=True)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / f'figure_mouse_gem_v6.{ext}', dpi=600, facecolor='white')
    fig.savefig(out / 'figure_mouse_gem_v6_preview.png', dpi=240, facecolor='white')
    plt.close(fig)
    previous_caption = (ROOT / 'drafts/combined_v5/CAPTION.txt').read_text()
    tail = previous_caption[previous_caption.index('c, Mean log-normalized'):]
    a_caption = (ROOT / 'schematics/timeline_v6/CAPTION.txt').read_text().strip()
    b_caption = (FOCUS / 'CAPTION.txt').read_text().strip()
    (out / 'CAPTION.txt').write_text(previous_caption.split('\n\n')[0] + '\n\n' +
                                    a_caption + '\n\nb, ' + b_caption + '\n\n' + tail)
    verification = dict(size_mm=[W, H], png_dpi=600, minimum_font_pt=min(sizes),
                        survival=checks, expression=expression,
                        expression_identical_to_v5=True,
                        concept_reused_from_v5=True, old_versions_preserved=True)
    (out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    inputs = [Path(__file__), Path(v5.__file__), Path(old.__file__), Path(timeline.__file__),
              timeline.ART, timeline.SOURCE, DATA / 'mouse_records.csv',
              DATA / 'verification.json', FOCUS / 'mouse_records_RT.csv',
              FOCUS / 'CAPTION.txt', FOCUS / 'four_exploratory_logrank_contrasts.tsv',
              ROOT / 'schematics/timeline_v6/CAPTION.txt',
              ROOT / 'drafts/combined_v5/CAPTION.txt',
              ROOT / 'drafts/combined_v5/verification.json',
              v5.EXPR / 'tgfb_mean_lognorm.tsv', v5.EXPR / 'tgfb_pct_expressing.tsv',
              v5.EXPR / 'group_sizes.tsv']
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps({
        'inputs': {str(p): sha(p) for p in inputs},
        'outputs': {p.name: sha(p) for p in sorted(out.iterdir())}}, indent=2) + '\n')
    print(out / 'figure_mouse_gem_v6_preview.png')


if __name__ == '__main__':
    main()
