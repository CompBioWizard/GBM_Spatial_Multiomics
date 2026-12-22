"""Shared inputs, colours and plotting functions for the Figure 3 proportion panels, plus an earlier six-panel layout of the same data.

make_proportions_v11.py imports this module.  On import it reads, without recalculation, the verified tables under data/figure_inputs/Fig3/
(Figures/Glioma_Proportions/data/cohort_patient_mean_proportions.tsv; Figures/GBM_Marker_Heatmaps/data/gene_panel_membership.tsv,
category_counts.tsv and heatmap_{c,d}_unclipped_z.tsv) and the shared palette (data/figure_inputs/_shared/palette.tsv); read_verified()
checks each file's sha256 against the manifest.json of its folder and records it in input_hashes.
main() (not run in this repository) draws the earlier layout: a/b overall patient means; c/d GBM marker expression (row z-scores; the two
marker grids share top and bottom edges); e/f paired-region patient means.  Pooled-cell composition is deliberately not used.
"""
from pathlib import Path
import os
import json
import hashlib
from datetime import datetime, timezone
pass   # the matplotlib cache location (MPLCONFIGDIR) is left to the environment
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import PercentFormatter

import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; HERE = CFG.inputs("Fig3") / "Figures/Glioma_Landscape"   # inputs keep the project layout under data/figure_inputs/Fig3/, so ROOT = data/figure_inputs/Fig3/
ROOT = HERE.parents[1]
OUT = CFG.drafts("Fig3")   # output: figures/Fig3/
OUT.mkdir(parents=True, exist_ok=True)
COHORTS = ["AA", "GBM", "Oligo"]
REGIONS = ["Core", "Edge"]
STATES = ["MES-like", "AC-like", "OPC-like", "NPC-like"]
IMMUNE = ["Macrophage-like", "Microglia-like", "Other myeloid", "T-like"]
NONMAL = ["Oligodendrocyte", "OPC (non-malignant)", "Astrocyte-lineage", "Neuron",
          "Vascular", "Fibroblast/stromal"]
TYPES = STATES + IMMUNE + NONMAL
DISPLAY = {"AA": "AA\nGrade 3", "GBM": "GBM\nGrade 4", "Oligo": "Oligo\nGrades 2–3"}
HEAT_CATS = {
    "c": ["AC-like", "OPC-like", "NPC-like", "MES-like", "Vascular", "Immune"],
    "d": ["Microglia-like", "Macrophage-like", "T-like"],
}
input_hashes = {}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_verified(folder, name):
    base = ROOT / folder
    mp = base / "manifest.json"
    manifest = json.loads(mp.read_text())
    p = base / name
    assert sha(p) == manifest["outputs"][name], (name, "SHA mismatch")
    for q in [p, mp]: input_hashes[str(q.relative_to(ROOT))] = sha(q)
    return pd.read_csv(p, sep="\t")


MEANS = read_verified("Figures/Glioma_Proportions", "data/cohort_patient_mean_proportions.tsv")
PALETTE = pd.read_csv(CFG.shared("palette.tsv"), sep="\t"); assert sha(CFG.shared("palette.tsv")) == json.loads((ROOT / "Figures/Glioma_Proportions/manifest.json").read_text())["outputs"]["data/palette.tsv"], ("data/palette.tsv", "SHA mismatch")   # shared copy of Figures/Glioma_Proportions/data/palette.tsv; same sha256 check as read_verified (not recorded in input_hashes)
COLORS = dict(zip(PALETTE.category, PALETTE.hex))
COLORS.update({"Immune": "#dd8452", "Shared myeloid": "#ab8c6b"})
MEMBERS = read_verified("Figures/GBM_Marker_Heatmaps", "data/gene_panel_membership.tsv")
COUNTS = read_verified("Figures/GBM_Marker_Heatmaps", "data/category_counts.tsv")
Z = {p: read_verified("Figures/GBM_Marker_Heatmaps", f"data/heatmap_{p}_unclipped_z.tsv")
     for p in ["c", "d"]}
assert MEANS.mean_fraction.between(0, 1).all()
assert set(Z["c"].cohort) == {"GBM"} and set(Z["d"].cohort) == {"GBM"}


def label(fig, letter, title, x, y):
    fig.text(x, y, letter, fontsize=12, fontweight="bold", va="top")
    fig.text(x + .035, y, title, fontsize=8.2, va="top", fontweight="bold")


def stack(ax, frame, classes, positions, width, numbers=False):
    bottom = np.zeros(len(frame))
    for category in classes:
        vals = frame[category].to_numpy(float)
        assert np.isfinite(vals).all()
        ax.bar(positions, vals, bottom=bottom, width=width, color=COLORS[category],
               edgecolor="white", linewidth=.3, zorder=3)
        if numbers:
            rgb = np.asarray(to_rgb(COLORS[category]))
            col = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .57 else "#222222"
            for x, base, val in zip(positions, bottom, vals):
                if val >= .085:
                    ax.text(x, base + val / 2, f"{val:.0%}", color=col, fontsize=6.3,
                            ha="center", va="center", zorder=4)
        bottom += vals
    assert np.allclose(bottom, 1, rtol=0, atol=1e-12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(.6)
    ax.yaxis.grid(True, color="#e7e7e7", lw=.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=3, labelsize=7)
    ax.tick_params(axis="y", length=2, width=.5, labelsize=6.7)


def proportions(fig, overall=True):
    for i, (kind, classes) in enumerate([("cell_composition", TYPES), ("malignant_states", STATES)]):
        ax = fig.add_axes([.090 if i == 0 else .580, .824 if overall else .108,
                           .370, .115 if overall else .120])
        table = MEANS[(MEANS.kind == kind) &
                      (MEANS.scope == ("overall" if overall else "paired_regions"))]
        if overall:
            frame = table.pivot(index="cohort", columns="category", values="mean_fraction").reindex(
                index=COHORTS, columns=classes)
            stack(ax, frame, classes, np.arange(3), width=.55, numbers=i == 1)
            ax.set_xlim(-.6, 2.6)
            ax.set_xticks(np.arange(3), [DISPLAY[c] for c in COHORTS])
            for j, cohort in enumerate(COHORTS):
                n = int(table[table.cohort == cohort].n_patients.iloc[0])
                assert n == {"AA": 3, "GBM": 9, "Oligo": 6}[cohort]
                ax.text(j, 1.035, f"n = {n}", ha="center", va="bottom", fontsize=6.7)
            label(fig, "ab"[i], "Overall cell composition" if i == 0 else "Overall malignant states",
                  .038 if i == 0 else .528, .975)
        else:
            rows, pos = [], []
            for j, cohort in enumerate(COHORTS):
                for k, region in enumerate(REGIONS):
                    block = table[(table.cohort == cohort) & (table.region == region)]
                    rows.append(block.set_index("category").mean_fraction.reindex(classes))
                    pos.append(j * 2.1 + k * .75)
                n = int(table[table.cohort == cohort].n_patients.iloc[0])
                assert n == {"AA": 3, "GBM": 8, "Oligo": 6}[cohort]
                center = j * 2.1 + .375
                ax.text(center, 1.035, f"n = {n} pairs", ha="center", va="bottom", fontsize=6.5)
                ax.text(center, -.22, cohort, transform=ax.get_xaxis_transform(), fontsize=7,
                        fontweight="bold", ha="center", va="top")
            stack(ax, pd.DataFrame(rows), classes, pos, width=.6, numbers=i == 1)
            ax.set_xlim(-.65, 5.6)
            ax.set_xticks(pos, REGIONS * 3, fontsize=6.7)
            label(fig, "ef"[i], "Cell composition: Core vs Edge" if i == 0 else "Malignant states: Core vs Edge",
                  .038 if i == 0 else .528, .271)
        ax.set_ylabel("Fraction of non-QC cells" if i == 0 else "Fraction of malignant cells",
                      fontsize=7, labelpad=4)


def markers(fig, panel, rect, gx, title_xy):
    table = MEMBERS[MEMBERS.panel == panel]
    groups = {g: list(part.gene) for g, part in table.groupby("group", sort=False)}
    genes = sum(groups.values(), [])
    n_rows = len(genes)
    assert n_rows == (44 if panel == "c" else 13)
    matrix = Z[panel].pivot(index="gene", columns="category", values="z_unclipped").reindex(
        index=genes, columns=HEAT_CATS[panel])
    cmap = LinearSegmentedColormap.from_list("teal_magenta", ["#67b7c0", "#f7f7f7", "#a42a9b"])
    cmap.set_bad("#dedede")
    x, y, w, h = rect
    ax = fig.add_axes(rect)
    mesh = ax.pcolormesh(np.ma.masked_invalid(matrix.to_numpy()), cmap=cmap,
                        vmin=-2, vmax=2, rasterized=False, shading="flat")
    ax.set_xlim(0, len(HEAT_CATS[panel])); ax.set_ylim(n_rows, 0)
    ax.set_yticks(np.arange(n_rows) + .5)
    ax.set_yticklabels(genes, fontsize=6.3 if panel == "c" else 7.3)
    ax.set_xticks(np.arange(len(HEAT_CATS[panel])) + .5)
    ax.set_xticklabels(HEAT_CATS[panel], rotation=90, ha="center", fontsize=6.7)
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values(): spine.set_linewidth(.45); spine.set_color("#555555")
    strip = fig.add_axes([x, y + h + .002, w, .006])
    for k, category in enumerate(HEAT_CATS[panel]):
        strip.add_patch(Rectangle((k, 0), 1, 1, fc=COLORS[category], ec="white", lw=.3))
    strip.set_xlim(0, len(HEAT_CATS[panel])); strip.set_ylim(0, 1); strip.set_axis_off()
    offset = 0
    for group, group_genes in groups.items():
        if offset: ax.axhline(offset, color="#555555", lw=.4)
        low = y + h * (1 - (offset + len(group_genes)) / n_rows)
        gh = h * len(group_genes) / n_rows
        fig.add_artist(Rectangle((gx, low), .010, gh, transform=fig.transFigure,
                                 fc=COLORS[group], ec="white", lw=.4))
        display = group.replace("-like", "")
        if panel == "d":
            if group == "Shared myeloid": display = "Shared\nmyeloid"
            fig.text(gx - .008, low + gh / 2, display, fontsize=6.4, fontweight="bold",
                     ha="right", va="center")
        else:
            fig.text(gx - .012, low + gh / 2, display, rotation=90, fontsize=6.5,
                     fontweight="bold", ha="center", va="center")
        offset += len(group_genes)
    label(fig, panel, "GBM: major cell markers" if panel == "c" else "GBM: immune markers", *title_xy)
    return mesh


def save(fig, name):
    for ext in ["png", "pdf", "svg"]: fig.savefig(OUT / f"{name}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


def scale(fig, mesh, rect):
    ax = fig.add_axes(rect)
    cb = fig.colorbar(mesh, cax=ax, orientation="horizontal", ticks=[-2, 0, 2])
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(.4)
    cb.ax.tick_params(labelsize=6.2, width=.5, length=2)
    cb.set_label("Row z-score", fontsize=6.6, labelpad=2)


def main():
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    mm = 1 / 25.4
    fig = plt.figure(figsize=(183 * mm, 265 * mm))
    proportions(fig, overall=True)
    mesh = markers(fig, "c", [.145, .360, .365, .385], .038, (.035, .785))
    markers(fig, "d", [.788, .360, .172, .385], .671, (.595, .785))
    scale(fig, mesh, [.557, .330, .155, .010])
    proportions(fig, overall=False)
    fig.legend(handles=[Patch(fc=COLORS[c], label=c) for c in TYPES], loc="lower center",
               bbox_to_anchor=(.52, .009), ncol=4, frameon=False, fontsize=6.3,
               handlelength=1, handleheight=.85, labelspacing=.55, columnspacing=1.3)
    save(fig, "Glioma_landscape_layout_v1")
    # Enlarged c/d can be used separately; top and bottom edges remain aligned.
    fig = plt.figure(figsize=(183 * mm, 160 * mm))
    mesh = markers(fig, "c", [.160, .205, .350, .700], .040, (.025, .970))
    markers(fig, "d", [.790, .205, .170, .700], .670, (.605, .970))
    scale(fig, mesh, [.550, .130, .160, .017])
    save(fig, "GBM_markers_aligned_v2")
    for rel, h in input_hashes.items(): assert sha(ROOT / rel) == h, (rel, "input changed")
    manifest = dict(written=datetime.now(timezone.utc).isoformat(), inputs=input_hashes,
                    script_sha256=sha(__file__), proportions="patient means only",
                    marker_expression="GBM pooled counts; existing row z copied exactly",
                    layout="a/b overall; c/d GBM markers, same top and bottom; e/f paired Core/Edge",
                    dimensions_mm={"full": [183, 265], "markers": [183, 160]},
                    outputs={str(p.relative_to(HERE)): sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("Created", OUT / "Glioma_landscape_layout_v1.png")


if __name__ == "__main__": main()
