#!/usr/bin/env python3
"""Survival data paths and helpers for Figure 7b.

assemble_mouse_gem_v16.py and assemble_figure7.py load this module for its data paths (DATA, FOCUS: the frozen survival records in
data/figure_inputs/Fig7/survival/) and page size. survival() draws the Kaplan-Meier curves and numbers at risk of groups 1, 4 and 5
(RT, RT + GEM, RT + IL-12 GEM) from the frozen records, asserted against verification.json.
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
