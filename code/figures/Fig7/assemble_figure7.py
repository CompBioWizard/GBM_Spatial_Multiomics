#!/usr/bin/env python3
"""Assemble Figure 7: panels a-c from the panel functions of assemble_mouse_gem_v16.py, and panel d (volcano).

Panels a-c are drawn by functions loaded from other scripts in this folder: the study timeline (panel_a_timeline_v6.draw_timeline),
the survival plot (assemble_mouse_gem_v16.survival_rt_three, with the data paths of assemble_mouse_gem_v6.py) and the TGF-beta
expression heatmaps (assemble_mouse_gem_v16.draw_expression). Their content and typography are unchanged; only their position on
the page changes (millimetre offsets applied to the helpers mm_axes / text / brace). Their data assertions (survival records,
log-rank P, expression tables) run unchanged. Panel d is drawn by panel_d_volcano.draw_volcano.

Layouts (panel letters 9 pt bold, titles 8.5 pt bold, body text 6.5-7 pt):
  grid   : 183 x 141 mm.  a | b on top, c | d below (the published figure, run with --variant tam_bmdm).
  stack  : 183 x 154 mm.  the a-c page of assemble_mouse_gem_v16.py on top (a, b left; c right), d full width below.
Checks: font size >= 6.5 pt and all text inside the page; overlapping text boxes are listed in the verification file.
Fonts: Arial if matplotlib can find it, else Liberation Sans (metric-compatible with Arial).
Output: figures/Fig7/figure7_v17_<layout><tag>.{pdf,png,svg}, a 200-dpi preview PNG and <stem>_verification.json.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # do not write __pycache__ next to the scripts
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_hex
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]   # repository root
PKG_FIG7 = ROOT / 'code/figures/Fig7'   # scripts with the panel a-c functions
OUT = ROOT / 'figures/Fig7'

LAYOUTS = {
    # name: (W, H, offsets of the panel a-c blocks {'a': (dx, dy), 'b': ..., 'c': ...}, panel d box (x, top, w, h), d layout)
    'grid': (183., 141., {'a': (0, 0), 'b': (95, -37), 'c': (-86, 50)}, (95, 50, 88, 91), 'square'),
    'stack': (183., 154., {'a': (0, 0), 'b': (0, 0), 'c': (0, 0)}, (0, 92, 183, 62), 'wide'),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--layout', choices=list(LAYOUTS), default='grid')
    p.add_argument('--variant', default='tam_mg_bmdm')
    p.add_argument('--tag', default='')
    args = p.parse_args()
    W, H, offs, dbox, dlayout = LAYOUTS[args.layout]

    m16 = load('mouse_v16', PKG_FIG7 / 'assemble_mouse_gem_v16.py')
    v6 = load('mouse_helpers', PKG_FIG7 / 'assemble_mouse_gem_v6.py')
    timeline = load('mouse_timeline', PKG_FIG7 / 'panel_a_timeline_v6.py')
    volcano = load('panel_d', HERE / 'panel_d_volcano.py')
    m16.W, m16.H = W, H
    v6.W, v6.H = W, H
    base_mm, base_text, base_brace = m16.mm_axes, m16.text, m16.brace
    shift = {'dx': 0., 'dy': 0.}
    m16.mm_axes = lambda fig, x, top, w, h: base_mm(fig, x + shift['dx'], top + shift['dy'], w, h)
    m16.text = lambda fig, x, top, value, size=6.5, bold=False, **kw: base_text(fig, x + shift['dx'], top + shift['dy'], value, size, bold, **kw)
    m16.brace = lambda fig, x0, x1, top: base_brace(fig, x0 + shift['dx'], x1 + shift['dx'], top + shift['dy'])

    volcano.setup_rc()
    have_arial = any(f.name == 'Arial' for f in font_manager.fontManager.ttflist)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=600, facecolor='white')

    shift.update(dx=offs['a'][0], dy=offs['a'][1])
    a = timeline.draw_timeline(m16.mm_axes(fig, 0, 0, 90, 44))
    radiation = [t for t in a.texts if t.get_text() == '10 Gy RT\nor sham']
    assert len(radiation) == 1
    radiation[0].set_text('Radiotherapy\n(10 Gy)')                        # as in assemble_mouse_gem_v16.py
    shift.update(dx=offs['b'][0], dy=offs['b'][1])
    survival, logrank = m16.survival_rt_three(fig, v6)
    shift.update(dx=offs['c'][0], dy=offs['c'][1])
    expression = m16.draw_expression(fig)
    shift.update(dx=0, dy=0)
    _, dinfo = volcano.draw_volcano(fig, m16.mm_axes, m16.text, dbox, args.variant, dlayout)
    for t_ in fig.findobj(match=Text):                                    # remaining #202020 text -> black, as in assemble_mouse_gem_v16.py
        if to_hex(t_.get_color()) == '#202020':
            t_.set_color('black')

    # checks: font size floor, text inside the page, no overlapping text boxes
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes, sizes = [], []
    for item in fig.findobj(match=Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        b = Text.get_window_extent(item, renderer)   # text only (an Annotation's own extent includes its leader line)
        assert b.x0 >= -1 and b.y0 >= -1 and b.x1 <= fig.bbox.x1 + 1 and b.y1 <= fig.bbox.y1 + 1, item.get_text()
        sizes.append(item.get_fontsize())
        boxes.append((item.get_text().replace('\n', ' '), b))
    assert min(sizes) >= 6.5, min(sizes)
    overlaps = [(boxes[i][0], boxes[j][0]) for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                if boxes[i][1].overlaps(boxes[j][1])
                and min(boxes[i][1].x1, boxes[j][1].x1) - max(boxes[i][1].x0, boxes[j][1].x0) > 1
                and min(boxes[i][1].y1, boxes[j][1].y1) - max(boxes[i][1].y0, boxes[j][1].y0) > 1]

    OUT.mkdir(parents=True, exist_ok=True)
    stem = f'figure7_v17_{args.layout}{args.tag}'
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=600, facecolor='white')
    fig.savefig(OUT / f'{stem}_preview.png', dpi=200, facecolor='white')
    plt.close(fig)
    info = dict(layout=args.layout, size_mm=[W, H], font='Arial' if have_arial else 'Liberation Sans (Arial metrics)',
                minimum_font_pt=float(min(sizes)), text_overlaps=overlaps, panel_offsets_mm=offs, panel_d_box_mm=dbox,
                panel_d=dinfo, logrank_printed=logrank, expression_checks_passed=True, survival_checks_passed=True)
    (OUT / f'{stem}_verification.json').write_text(json.dumps(info, indent=2, default=float) + '\n')
    print(OUT / f'{stem}_preview.png', 'overlaps:', overlaps, 'font:', info['font'])


if __name__ == '__main__':
    main()
