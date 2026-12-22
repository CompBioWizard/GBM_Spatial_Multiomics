"""Draw Figure 3 panels a-c: cell-type and tumour-state composition of every ROI and of paired Core and Edge regions, by glioma type.

  a  non-QC cell fractions of every ROI, 35 ROIs, no averaging (Figures/Glioma_Proportions/data/roi_proportions.tsv), grouped by glioma type
     and patient
  b  Core / Edge cell composition, paired patients, patient-equal means (cohort_patient_mean_proportions.tsv, scope paired_regions;
     8 glioblastoma, 3 astrocytoma and 6 oligodendroglioma pairs, asserted)
  c  Core / Edge malignant-state composition (% of tumour cells), same patients
Tables are read through make_layout.py from data/figure_inputs/Fig3/ (sha256 checked against each folder's manifest.json, and checked again
before the manifest of this script is written); nothing is recalculated.  AA4 is shown as oligodendroglioma patient 6* (source ID unchanged;
the figure legend states the reassignment).  Cohorts: Glioblastoma, Astrocytoma, Oligodendroglioma (WHO CNS5 names), names in black with a
rule in the cohort colour (#333333, #d4a017, #2a9d8f, as in Figures 1, 4 and 5).  Display names as in Figure 2: tumour states keep '-like';
non-tumour classes Macrophage, Microglia, Other myeloid, T cell, Oligodendrocyte, Normal OPC (non-malignant, distinct from OPC-like),
Astrocyte, Neuron, Vascular, Fibroblast.  Stacked bars with white separators of 0.12 pt (make_layout.stack is patched in memory; the file is
unchanged).  Legend in two rows of 7 under b and c.  Arial, all text >= 6 pt; 183 x 114 mm.
Output: figures/Fig3/Glioma_proportions_v11_abc.{png,pdf,svg} (600 dpi) and manifest_proportions_v11.json; refuses to overwrite."""
from pathlib import Path
import importlib.util, json, os
from datetime import datetime, timezone
pass   # the matplotlib cache location (MPLCONFIGDIR) is left to the environment
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; OUT = CFG.drafts("Fig3")   # output: figures/Fig3/
spec = importlib.util.spec_from_file_location("base_layout", Path(__file__).with_name("make_layout.py")); base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
import inspect as _ins                                                                  # thinner white separators in the stacked bars (0.12 pt instead of 0.3 pt)
_src = _ins.getsource(base.stack); assert _src.count('edgecolor="white", linewidth=.3') == 1
exec(_src.replace('edgecolor="white", linewidth=.3', 'edgecolor="white", linewidth=.12'), base.__dict__)
ROI = base.read_verified("Figures/Glioma_Proportions", "data/roi_proportions.tsv")
ORDER = ["GBM", "AA", "Oligo"]; NAME = {"GBM": "Glioblastoma", "AA": "Astrocytoma", "Oligo": "Oligodendroglioma"}; CCOL = {"GBM": "#333333", "AA": "#d4a017", "Oligo": "#2a9d8f"}; NPAIR = {"AA": 3, "GBM": 8, "Oligo": 6}
WMM, HMM = 183, 114
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False})
fig = plt.figure(figsize=(WMM / 25.4, HMM / 25.4))
def ax_mm(x, y, w, h): return fig.add_axes([x / WMM, y / HMM, w / WMM, h / HMM])
def head(letter, title, x, y):
    fig.text(x / WMM, y / HMM, letter, fontsize=9, fontweight="bold", va="center"); fig.text((x + 4) / WMM, y / HMM, title, fontsize=7, fontweight="bold", va="center")
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_linewidth(.6)
    ax.tick_params(labelsize=6, length=1.5, pad=1); ax.set_ylim(0, 1); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
DISP = {"Macrophage-like": "Macrophage", "Microglia-like": "Microglia", "T-like": "T cell", "OPC (non-malignant)": "Normal OPC", "Astrocyte-lineage": "Astrocyte",
        "Fibroblast/stromal": "Fibroblast"}                                            # names as in Figure 2; tumour states keep "-like"
def pnum(p): return 6 if p == "AA4" else int("".join(c for c in p if c.isdigit()))
# ---------------- a: every ROI
table = ROI[ROI.kind == "cell_composition"]; ids, pos, groups, pats, x = [], [], [], [], 0.0
for coh in ORDER:
    blk = table[table.cohort == coh]; start = x - .5
    for p in sorted(blk.patient.unique(), key=pnum):
        pp = []
        for reg in base.REGIONS:
            r = blk[(blk.patient == p) & (blk.region == reg)]
            if r.empty: continue
            assert r["sample"].nunique() == 1; ids.append((coh, p, reg)); pos.append(x); pp.append(x); x += 1
        pats.append((np.mean(pp), "6*" if p == "AA4" else str(pnum(p))))
    groups.append((coh, start, x - .5)); x += 1
assert len(ids) == 35
M = table.pivot(index=["cohort", "patient", "region"], columns="category", values="fraction").reindex(index=pd.MultiIndex.from_tuples(ids), columns=base.TYPES)
assert np.allclose(M.sum(1), 1, atol=1e-6)
ax = ax_mm(12, 69, 169, 34); base.stack(ax, M, base.TYPES, pos, width=.9); style(ax); ax.set_xlim(-.7, pos[-1] + .7)
ax.set_xticks(pos); ax.set_xticklabels([i[2][0] for i in ids], fontsize=6); ax.set_ylabel("Cells (%)", fontsize=6, labelpad=1)
for c_, t_ in pats: ax.text(c_, -.12, t_, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
for coh, s0, s1 in groups:
    ax.plot([s0, s1], [1.04, 1.04], transform=ax.get_xaxis_transform(), color=CCOL[coh], lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text((s0 + s1) / 2, 1.06, NAME[coh], transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="black")   # black text; the rule carries the cohort colour
head("a", "Cell composition of every ROI", 1.5, HMM - 2.5)
fig.text(11 / WMM, 63.6 / HMM, "Patient", fontsize=6, color="black", ha="right", va="center")
# ---------------- b, c: paired Core / Edge
def paired(kind, classes, x0, w, letter, title):
    t = base.MEANS[(base.MEANS.kind == kind) & (base.MEANS.scope == "paired_regions")]; ax = ax_mm(x0, 18, w, 34); rows, ps = [], []
    for j, coh in enumerate(ORDER):
        for k, reg in enumerate(base.REGIONS):
            b = t[(t.cohort == coh) & (t.region == reg)]; rows.append(b.set_index("category").mean_fraction.reindex(classes)); ps.append(j * 2.75 + k * .9)
        n = int(t[t.cohort == coh].n_patients.iloc[0]); assert n == NPAIR[coh]
        ax.text(j * 2.75 + .45, 1.03, f"{n} pairs", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color="black")
        ax.text(j * 2.75 + .45, -.13, NAME[coh], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, fontweight="bold", color="black")
        ax.plot([j * 2.75 - .36, j * 2.75 + 1.26], [-.215, -.215], transform=ax.get_xaxis_transform(), color=CCOL[coh], lw=1.0, solid_capstyle="butt", clip_on=False)   # colour rule under the name
    F = pd.DataFrame(rows); assert np.allclose(F.sum(1), 1, atol=1e-6); base.stack(ax, F, classes, ps, width=.72); style(ax)
    ax.set_xlim(-.6, ps[-1] + .6); ax.set_xticks(ps); ax.set_xticklabels(["Core", "Edge"] * 3, fontsize=6)
    ax.set_ylabel(("Cells" if kind == "cell_composition" else "Tumour cells") + " (%)", fontsize=6, labelpad=1); head(letter, title, x0 - 10.5, 58.5)
paired("cell_composition", base.TYPES, 12, 48, "b", "Core and Edge: cell types")
paired("malignant_states", base.STATES, 72.0, 48, "c", "Core and Edge: tumour states")
# legend: two rows under b and c
lg = ax_mm(2, 1.5, 120, 7.5); lg.axis("off"); lg.set_xlim(0, 120); lg.set_ylim(0, 7.5)
# each legend row centred under b + c (axes span 12-120 mm -> centre 66 mm = 64 in legend coordinates)
items = [(c_, DISP.get(c_, c_)) for c_ in base.TYPES]; rows_ = [items[:7], items[7:]]
for r_i, row in enumerate(rows_):
    widths = [2.6 + 1.15 * len(t_) + 2.4 for _, t_ in row]; lx = 64.0 - (sum(widths) - 2.4) / 2; ly = 5.6 - r_i * 3.6
    for (c_, t_), w_ in zip(row, widths):
        lg.add_patch(plt.Rectangle((lx, ly - 0.9), 2.0, 1.8, fc=base.COLORS[c_], ec="none")); lg.text(lx + 2.6, ly, t_, fontsize=6, va="center"); lx += w_
    assert lx < 124, lx
assert not any((OUT / f"Glioma_proportions_v11_abc.{e}").exists() for e in ("png", "pdf", "svg")), "v11 exists"
for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"Glioma_proportions_v11_abc.{ext}", dpi=600, facecolor="white")
for rel, h in base.input_hashes.items(): assert base.sha(base.ROOT / rel) == h
(OUT / "manifest_proportions_v11.json").write_text(json.dumps(dict(written=datetime.now(timezone.utc).isoformat(), inputs=base.input_hashes, script_sha256=base.sha(__file__),
    dimensions_mm=[WMM, HMM], change="v11: white separators 0.12 pt (were 0.3 pt); otherwise as v10"), ensure_ascii=False, indent=2) + "\n")
print("Created", OUT / "Glioma_proportions_v11_abc.png")
