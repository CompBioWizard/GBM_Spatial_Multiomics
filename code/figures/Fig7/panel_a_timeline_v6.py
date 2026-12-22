#!/usr/bin/env python3
"""Panel a of Figure 7: mouse study timeline (GL261 in C57BL/6 mice).

Day 0 GL261 tumour implantation, day 5 10 Gy RT or sham, day 6 intratumoral GEM injection; scRNA-seq and survival as endpoints.
draw_timeline() draws natively (vector) in millimetre coordinates at half-page width (90 x 44 mm) without scaling the typography;
assemble_mouse_gem_v16.py and assemble_figure7.py call it. The mouse and syringe icons are the functions of the same name in
schematic_gem_intro_v2.py, read from that file as text. No experimental data are drawn.
Run alone, main() writes the standalone panel (PNG, PDF, SVG), CAPTION.txt and manifest.json, checks font size >= 6.5 pt, text
inside the panel and no overlapping text, and refuses to overwrite an existing output directory.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle, Wedge

ROOT = Path(__file__).resolve().parents[1]
ART = Path(__file__).resolve().parent / 'schematic_gem_intro_v2.py'   # read as text: the mouse and syringe drawing functions
SOURCE = ROOT.parents[1] / 'correspondence/mouse_GEM/RT_IL12_GEM_intro_and_samples.md'
WIDTH, HEIGHT = 90., 44.


def icons(ax):
    nodes = [n for n in ast.parse(ART.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in {'mouse', 'syringe'}]
    assert len(nodes) == 2
    env = dict(np=np, ax=ax, Ellipse=Ellipse, Circle=Circle,
               Rectangle=Rectangle, MAC='#eaa77b')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ART), 'exec'), env)
    return env


def draw_timeline(ax):
    """Draw in millimetre coordinates; embed without scaling the typography."""
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis('off')
    art = icons(ax)

    def label(x, y, s, size=6.5, ha='left', bold=False):
        ax.text(x, y, s, fontsize=size, ha=ha, va='center', color='black',
                weight='bold' if bold else 'normal', linespacing=1.15)

    label(2, 40.5, 'a', 9, bold=True)
    label(8, 40.5, 'Mouse study design', 8.5, bold=True)
    label(8, 34.5, 'GL261 in C57BL/6 mice', 7)
    for x, s in [(12, 'GL261 tumour\nimplantation'), (33, '10 Gy RT\nor sham'),
                 (55, 'Intratumoral\nGEM injection')]:
        label(x, 27.5, s, ha='center')

    art['mouse'](13, 19.3, .66)
    ax.add_patch(Circle((33, 19.3), 2.7, fc='#fff1b3', ec='black', lw=.5))
    for theta in [30, 150, 270]:
        ax.add_patch(Wedge((33, 19.3), 2.1, theta, theta + 60,
                           width=1.25, fc='black', ec='none'))
    ax.add_patch(Circle((33, 19.3), .5, fc='black', ec='none'))
    art['syringe'](55, 17, .8)

    ax.plot([7, 67], [12.5, 12.5], color='black', lw=.8)
    for x, day in [(12, 'Day 0'), (33, 'Day 5'), (55, 'Day 6')]:
        ax.plot([x, x], [11.7, 13.3], color='black', lw=.8)
        label(x, 8.5, day, ha='center')
    ax.plot([67, 67], [8, 20.5], color='black', lw=.7)
    for y, endpoint in [(20.5, 'scRNA-seq'), (8, 'Survival')]:
        ax.add_patch(FancyArrowPatch((67, y), (72, y), arrowstyle='-|>',
                                    mutation_scale=7, lw=.7, color='black'))
        label(73, y, endpoint, bold=True)
    return ax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path,
                        default=ROOT / 'schematics/timeline_v6')
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing directory: {args.out_dir}')
    plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none',
                         'text.color': 'black', 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_timeline(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in ax.texts]
    assert min(t.get_fontsize() for t in ax.texts) >= 6.5
    assert all(fig.bbox.contains(b.x0, b.y0) and fig.bbox.contains(b.x1, b.y1)
               for b in boxes), 'Text outside panel'
    assert not any(boxes[i].overlaps(boxes[j]) for i in range(len(boxes))
                   for j in range(i + 1, len(boxes))), 'Overlapping text'
    args.out_dir.mkdir(parents=True)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(args.out_dir / f'panel_a_timeline_v6.{ext}', dpi=600)
    plt.close(fig)
    caption = (
        'a, Mouse study timeline. GL261 tumours were established in C57BL/6 mice '
        'on day 0. Radiotherapy (10 Gy) or sham handling was scheduled on day 5; '
        'GEM-treated groups received intratumoral GEMs on day 6. Separate cohorts '
        'were used for scRNA-seq and survival follow-up. The injection step applies '
        'to the GEM-treated groups, not to untreated or RT-only controls. '
        'Treatment groups and IL-12 induction are specified in the survival legend '
        'and Methods. Timeline spacing is schematic; sampling dates are not specified '
        'here because the source materials contain inconsistent dates.\n'
    )
    (args.out_dir / 'CAPTION.txt').write_text(caption)
    manifest = {
        'size_mm': [WIDTH, HEIGHT], 'minimum_font_pt': 6.5,
        'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__), ART, SOURCE]},
        'output_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(args.out_dir.iterdir()) if p.is_file()},
        'text_overlap_check': 'pass', 'text_bounds_check': 'pass',
        'scope': 'Standalone panel a preview; combined_v5 not modified.',
    }
    (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(args.out_dir)


if __name__ == '__main__':
    main()
