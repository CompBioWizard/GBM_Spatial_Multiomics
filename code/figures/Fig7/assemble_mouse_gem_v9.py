#!/usr/bin/env python3
"""Earlier two-group mouse GEM figure page (radiotherapy alone vs radiotherapy + GEM); assemble_mouse_gem_v16.py loads it only to record its file in the manifest.

survival_rt_gem() draws the Kaplan-Meier curves and numbers at risk of group indices 1 and 4 from the same frozen records and KM
algorithm, and asserts the stored log-rank P of RT + GEM vs RT (0.0683). main() places the existing drawing functions with positions
adapted in mm ('RT' written out as 'Radiotherapy'); it needs earlier draft scripts and outputs (scripts/, drafts/combined_v6) that
are not part of this repository.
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

ROOT = Path(__file__).resolve().parents[1]
W, H = 183., 114.


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def survival_rt_gem(fig, layout):
    """Same frozen records and KM algorithm; display only group indices 1 and 4."""
    records = pd.read_csv(layout.DATA / 'mouse_records.csv')
    verified = json.loads((layout.DATA / 'verification.json').read_text())
    frozen = pd.read_csv(layout.FOCUS / 'mouse_records_RT.csv')
    pd.testing.assert_frame_equal(
        records[records.group_index.isin([1, 4])].reset_index(drop=True),
        frozen[frozen.group_index.isin([1, 4])].reset_index(drop=True))
    stats = pd.read_csv(layout.FOCUS / 'four_exploratory_logrank_contrasts.tsv', sep='\t')
    contrast = stats[(stats['group'] == '10Gy RT+ GEMs') & (stats.comparator == '10Gy RT')]
    assert len(contrast) == 1 and abs(contrast.iloc[0].p_raw - 0.0683179285485904) < 1e-12
    ticks = verified['risk_times']
    labels, colours = ['Radiotherapy alone', 'Radiotherapy + GEM'], ['#777777', '#237A9B']
    layout.page_text(fig, 95, 3.5, 'b', 9, True)
    layout.page_text(fig, 101, 3.5, 'GEMs combined with radiotherapy', 8.5, True)
    ax = layout.mm_axes(fig, 117, 12, 62, 32)
    checks = []
    for k, idx in enumerate([1, 4]):
        q, expected = records[records.group_index == idx], verified['groups'][idx]
        value, curve = 1., [(0., 100.)]
        for t in sorted(q.time.unique()):
            n = int((q.time >= t).sum())
            d = int(((q.time == t) & (q.event == 1)).sum())
            value *= 1 - d/n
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
        layout.page_text(fig, 115.5, y, labels[k], ha='right')
        for t, n in zip(ticks, row):
            layout.page_text(fig, 117 + t/172*62, y, str(n), ha='center')
        checks.append(dict(label=labels[k], n=len(q), events=int(q.event.sum()),
                           at_risk=row, curve=curve))
    ax.set(xlim=(0, 172), ylim=(-1, 103), xticks=ticks, yticks=[0, 50, 100],
           xlabel='Time (days)', ylabel='Survival (%)')
    ax.tick_params(labelsize=6.5, length=2, width=.6, pad=2)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 2, 3
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, fontsize=6.5, handlelength=1.5,
              borderaxespad=.25, labelspacing=.3, handletextpad=.5)
    layout.page_text(fig, 95, 52.5, 'Number at risk', 6.5, True)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'drafts/combined_v9')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = args.out_dir.resolve()
    saved = out / 'figure_mouse_gem_v9.png'
    if out.exists() and not args.check:
        raise SystemExit('Output exists; use a new --out-dir or --check.')
    if args.check and not saved.is_file():
        raise SystemExit('--check requires an existing PNG.')

    v6 = load('gem_v6_layout', ROOT / 'scripts/assemble_mouse_gem_v6.py')
    v5 = load('gem_v5_expression', ROOT / 'scripts/assemble_mouse_gem_v5.py')
    old = load('gem_v1_helpers', ROOT / 'scripts/assemble_mouse_gem_v1.py')
    timeline = load('gem_timeline', ROOT / 'scripts/panel_a_timeline_v6.py')
    v6.W, v6.H, old.W, old.H = W, H, W, H
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'text.color': '#202020', 'axes.labelcolor': '#202020',
                         'xtick.color': '#202020', 'ytick.color': '#202020',
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.linewidth': .65})
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=600, facecolor='white')
    native_axes = v6.mm_axes
    timeline_ax = timeline.draw_timeline(native_axes(fig, 0, 0, 90, 44))
    radiation_label = [t for t in timeline_ax.texts if t.get_text() == '10 Gy RT\nor sham']
    assert len(radiation_label) == 1
    radiation_label[0].set_text('Radiotherapy\n(10 Gy)')

    # b moves from the upper right to directly below a. Physical size is retained.
    native_text = v6.page_text
    v6.mm_axes = lambda fig, x, top, w, h: native_axes(fig, x-93, top+44, w, h)
    v6.page_text = lambda fig, x, top, *a, **kw: native_text(fig, x-93, top+44, *a, **kw)
    survival = survival_rt_gem(fig, v6)

    # c fills the right column. Only row spacing changes; text and data are intact.
    expression_axes, expression_text = old.mm_axes, old.page_text

    def move_expression_axes(fig, x, top, w, h):
        if top == 104:
            return expression_axes(fig, x+93, 23, w, 72)
        if top == 149.5:
            return expression_axes(fig, x+93, 106.5, w, h)
        raise ValueError(f'Unexpected expression axis position: {top}')

    old.mm_axes = move_expression_axes
    old.page_text = lambda fig, x, top, *a, **kw: expression_text(fig, x+93, top-81.5, *a, **kw)
    expression = v5.draw_expression_v5(old, fig)
    previous = json.loads((ROOT / 'drafts/combined_v6/verification.json').read_text())
    # JSON-normalize tuples to compare every KM coordinate as well as risk counts.
    assert [{k: v for k, v in row.items() if k != 'label'}
            for row in json.loads(json.dumps(survival))] == [
            {k: v for k, v in row.items() if k != 'label'}
            for row in previous['survival'][:2]]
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
        fig.savefig(out / f'figure_mouse_gem_v9.{ext}', dpi=600, facecolor='white')
    fig.savefig(out / 'figure_mouse_gem_v9_preview.png', dpi=240, facecolor='white')
    plt.close(fig)
    caption = (ROOT / 'drafts/combined_v6/CAPTION.txt').read_text()
    c_caption = caption[caption.index('c, Mean log-normalized'):].split('\n\nd, ')[0].rstrip()
    a_caption = ('a, Mouse study timeline for the irradiated cohorts shown here. GL261 tumours '
                 'were established in C57BL/6 mice on day 0, followed by 10 Gy conventional '
                 'radiotherapy on day 5 (Gy, gray, the unit of absorbed radiation dose). The GEM-treated group received intratumoral GEMs '
                 'on day 6 without Dox (IL-12 not induced); RT-only controls did not receive '
                 'GEMs. Separate cohorts were used for scRNA-seq and survival follow-up. '
                 'Timeline spacing is schematic; an exact scRNA-seq sampling day is not shown.')
    b_caption = ('b, Kaplan-Meier survival of mice receiving 10 Gy RT alone (n = 8) or RT '
                 'plus GEMs without IL-12 induction (n = 9). Plus signs indicate censoring; '
                 'numbers at risk refer to immediately before each time point. These two '
                 'groups are displayed to match the uninduced-GEM condition in c. The complete '
                 'six-group experiment, including IL-12-induced GEMs, is retained for supplementary '
                 'reporting. The previously computed log-rank comparison is P = 0.0683 '
                 '(Holm-adjusted P = 0.205 across the original four contrasts). Displaying two '
                 'groups does not redefine that correction family. No animals were excluded '
                 'from these groups and no new tests were performed. This comparison does not '
                 'establish a significant survival benefit.')
    body = a_caption + '\n\n' + b_caption + '\n\n' + c_caption
    (out / 'CAPTION.txt').write_text('Genetically engineered macrophages in the GL261 model.\n\n' + body.rstrip() + '\n')
    verification = dict(size_mm=[W, H], png_dpi=600, minimum_font_pt=min(sizes),
                        layout='Left: a above b. Right: c. Panel d omitted.',
                        survival=survival, expression=expression,
                        retained_survival_curves_and_expression_identical_to_v6=True,
                        displayed_survival_group_indices=[1, 4],
                        omitted_survival_groups_retained_in_full_six_group_output=True,
                        old_versions_preserved=True)
    (out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    old_inputs = json.loads((ROOT / 'drafts/combined_v6/manifest.json').read_text())['inputs']
    inputs = set(map(Path, old_inputs)) | {Path(__file__), Path(v6.__file__),
             ROOT / 'drafts/combined_v6/CAPTION.txt',
             ROOT / 'drafts/combined_v6/verification.json',
             ROOT / 'drafts/combined_v6/manifest.json'}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps({
        'inputs': {str(p): sha(p) for p in sorted(inputs)},
        'outputs': {p.name: sha(p) for p in sorted(out.iterdir())}}, indent=2) + '\n')
    print(out / 'figure_mouse_gem_v9_preview.png')


if __name__ == '__main__':
    main()
