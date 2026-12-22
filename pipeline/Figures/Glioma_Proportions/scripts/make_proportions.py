"""Descriptive glioma composition figures from the three current final h5ad files.

Main figure: patient means, overall then matched Core/Edge; no hypothesis tests.
QC is excluded from cell-composition denominators. All malignant primary states,
including weak/ambiguous programs, are retained. Labels and input h5ad are untouched.
Also exports pooled-cell summaries and per-ROI figures for transparent comparison.
Run from any directory: python3 /absolute/path/to/this/script.py
"""
from pathlib import Path
import os
import json
import hashlib
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import anndata as ad
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import to_rgb

COHORTS = ["AA", "GBM", "Oligo"]
REGIONS = ["Core", "Edge"]
STATES = ["MES-like", "AC-like", "OPC-like", "NPC-like"]
LINEAGES = ["Macrophage-like", "Microglia-like", "Other myeloid", "T-like",
            "Oligodendrocyte", "OPC (non-malignant)", "Astrocyte-lineage",
            "Neuron", "Vascular", "Fibroblast/stromal"]
TYPES = STATES + LINEAGES
COLORS = {
    "MES-like": "#c44e52", "AC-like": "#55a868", "OPC-like": "#4c72b0", "NPC-like": "#8172b2",
    "Macrophage-like": "#dd8452", "Microglia-like": "#f2b880", "Other myeloid": "#f7dcbb",
    "T-like": "#d992bd", "Oligodendrocyte": "#a68a6d", "OPC (non-malignant)": "#705a44",
    "Astrocyte-lineage": "#d6c58f", "Neuron": "#9e9e9e", "Vascular": "#7fbfd6",
    "Fibroblast/stromal": "#c3e1ec",
}
LINEAGE_MAP = {
    "macrophage-like": "Macrophage-like", "microglia-like": "Microglia-like",
    "myeloid (subtype by patient / undetermined)": "Other myeloid", "T-like": "T-like",
    "oligodendrocyte": "Oligodendrocyte", "normal OPC": "OPC (non-malignant)",
    "normal astrocyte": "Astrocyte-lineage",
    "astrocyte (reactive-like / astrocyte-like)": "Astrocyte-lineage",
    "astrocyte-like (normality undetermined)": "Astrocyte-lineage",
    "neuron": "Neuron", "vascular": "Vascular", "fibroblast-like": "Fibroblast/stromal",
    "fibroblast-like / perivascular stromal": "Fibroblast/stromal",
}
SOURCES = {
    "AA": "aa/pipeline/annotate/output/v1/aa_annotated.h5ad",
    "GBM": "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad",
    "Oligo": "oligo/pipeline/annotate/output/v1/oligo_annotated.h5ad",
}
EXPECTED = {"AA": (14280, 6024, 152, 3, 6), "GBM": (84467, 60975, 2761, 9, 17),
            "Oligo": (49955, 33193, 152, 6, 12)}
EXPECTED_PAIRS = {"AA": 3, "GBM": 8, "Oligo": 6}
DISPLAY = {"AA": "AA\nGrade 3", "GBM": "GBM\nGrade 4", "Oligo": "Oligo\nGrades 2–3"}
DATA = HERE / "data"
OUT = HERE / "panels"
for p in (DATA, OUT):
    p.mkdir(parents=True, exist_ok=True)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

input_hashes = {}
frames = []
mapping_rows = []
metadata = {}
for cohort, rel in SOURCES.items():
    path = ROOT / rel
    manifest_path = path.parent / "manifest.json"
    input_hashes[str(manifest_path.relative_to(ROOT))] = sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    input_hashes[rel] = sha(path)
    assert input_hashes[rel] == manifest["outputs"][path.name], rel
    a = ad.read_h5ad(path, backed="r")
    cols = ["patient", "region", "sample", "call", "lineage", "state", "unit",
            "state_support", "state_stability", "tumor_grade_corrected"]
    o = a.obs[cols].copy()
    metadata[cohort] = dict(a.uns["annotation_v1"])
    a.file.close()
    for c in ["patient", "region", "sample", "call", "unit", "tumor_grade_corrected"]:
        assert not o[c].isna().any(), (cohort, c)
        o[c] = o[c].astype(str)
    got = (len(o), int((o.call == "malignant").sum()), int((o.call == "Low-RNA (QC)").sum()),
           o.patient.nunique(), o["sample"].nunique())
    assert got == EXPECTED[cohort], (cohort, got)
    assert set(o.call) == {"malignant", "non-malignant", "Low-RNA (QC)"}
    assert set(o.region) == set(REGIONS)
    mal = o.call == "malignant"
    nonmal = o.call == "non-malignant"
    assert set(o.loc[mal, "state"].astype(str)) == set(STATES)
    assert o.loc[~mal, "state"].isna().all()
    assert o.loc[nonmal, "lineage"].notna().all()
    unknown = set(o.loc[nonmal, "lineage"].astype(str)) - set(LINEAGE_MAP)
    assert not unknown, (cohort, unknown)
    o["plot_type"] = "Low-RNA (QC)"
    o.loc[mal, "plot_type"] = o.loc[mal, "state"].astype(str)
    o.loc[nonmal, "plot_type"] = o.loc[nonmal, "lineage"].astype(str).map(LINEAGE_MAP)
    o["cohort"] = cohort
    for original in sorted(set(o.loc[nonmal, "lineage"].astype(str))):
        mapping_rows.append({"cohort": cohort, "original_lineage": original, "display_category": LINEAGE_MAP[original]})
    frames.append(o)
cells = pd.concat(frames)
assert cells.index.is_unique and len(cells) == 148702
usable = cells[cells.call != "Low-RNA (QC)"].copy()
malignant = cells[cells.call == "malignant"].copy()
assert len(usable) == 145637 and len(malignant) == 100192
pd.DataFrame(mapping_rows).to_csv(DATA / "display_mapping.tsv", sep="\t", index=False)
pd.DataFrame({"category": list(COLORS), "hex": list(COLORS.values())}).to_csv(DATA / "palette.tsv", sep="\t", index=False)

def composition(frame, keys, labels, kind):
    count = frame.groupby(keys + ["plot_type"], observed=True).size().unstack("plot_type", fill_value=0)
    count = count.reindex(columns=labels, fill_value=0)
    denom = count.sum(axis=1)
    assert (denom > 0).all()
    frac = count.div(denom, axis=0)
    assert np.allclose(frac.sum(axis=1), 1, rtol=0, atol=1e-12)
    table = count.reset_index().melt(id_vars=keys, var_name="category", value_name="n_cells")
    fractions = frac.reset_index().melt(id_vars=keys, var_name="category", value_name="fraction")
    table = table.merge(fractions, on=keys + ["category"], validate="one_to_one")
    table = table.merge(denom.rename("denominator_cells").reset_index(), on=keys, validate="many_to_one")
    table["kind"] = kind
    return table

patient_tables = []
region_tables = []
roi_tables = []
for kind, frame, labels in [("cell_composition", usable, TYPES), ("malignant_states", malignant, STATES)]:
    patient_tables.append(composition(frame, ["cohort", "patient"], labels, kind))
    region_tables.append(composition(frame, ["cohort", "patient", "region"], labels, kind))
    roi_tables.append(composition(frame, ["cohort", "patient", "region", "sample"], labels, kind))
patient = pd.concat(patient_tables, ignore_index=True)
region = pd.concat(region_tables, ignore_index=True)
roi = pd.concat(roi_tables, ignore_index=True)
patient.to_csv(DATA / "patient_overall_proportions.tsv", sep="\t", index=False, float_format="%.17g")
region.to_csv(DATA / "patient_region_proportions.tsv", sep="\t", index=False, float_format="%.17g")
roi.to_csv(DATA / "roi_proportions.tsv", sep="\t", index=False, float_format="%.17g")

pair_rows = []
paired = {}
for cohort in COHORTS:
    all_regions = cells[cells.cohort == cohort].groupby("patient").region.agg(set)
    paired[cohort] = sorted(p for p, rs in all_regions.items() if set(REGIONS) <= rs)
    assert len(paired[cohort]) == EXPECTED_PAIRS[cohort]
    for p, rs in all_regions.items():
        pair_rows.append({"cohort": cohort, "patient": p, "has_Core": "Core" in rs, "has_Edge": "Edge" in rs,
                          "in_overall": True, "in_matched_region_panels": p in paired[cohort]})
pd.DataFrame(pair_rows).to_csv(DATA / "patient_inclusion.tsv", sep="\t", index=False)

means = []
pooled = []
for kind, frame, labels in [("cell_composition", usable, TYPES), ("malignant_states", malignant, STATES)]:
    for cohort in COHORTS:
        for scope, reg in [("overall", "Overall"), ("paired_regions", "Core"), ("paired_regions", "Edge")]:
            table = patient[(patient.kind == kind) & (patient.cohort == cohort)] if scope == "overall" else region[
                (region.kind == kind) & (region.cohort == cohort) & (region.region == reg) & region.patient.isin(paired[cohort])]
            n_patients = table.patient.nunique()
            group = table.groupby("category", sort=False)
            means.append(pd.DataFrame({"mean_fraction": group.fraction.mean(), "sd": group.fraction.std(ddof=1),
                                       "sem": group.fraction.std(ddof=1) / np.sqrt(n_patients)}).reset_index().assign(
                cohort=cohort, scope=scope, region=reg, kind=kind, n_patients=n_patients))
            f = frame[frame.cohort == cohort]
            if scope != "overall":
                f = f[(f.region == reg) & f.patient.isin(paired[cohort])]
            counts = f.plot_type.value_counts().reindex(labels, fill_value=0)
            pooled.append(pd.DataFrame({"category": labels, "n_cells": counts.values, "fraction": counts.values / len(f),
                                       "denominator_cells": len(f), "cohort": cohort, "scope": scope, "region": reg,
                                       "kind": kind, "n_patients": n_patients}))
means = pd.concat(means, ignore_index=True)
pooled = pd.concat(pooled, ignore_index=True)
for _, group in means.groupby(["cohort", "scope", "region", "kind"]):
    assert np.isclose(group.mean_fraction.sum(), 1, rtol=0, atol=1e-12)
means.to_csv(DATA / "cohort_patient_mean_proportions.tsv", sep="\t", index=False, float_format="%.17g")
pooled.to_csv(DATA / "cohort_pooled_cell_proportions.tsv", sep="\t", index=False, float_format="%.17g")

# Independent audit values (AC, OPC, NPC, MES; per-patient means).
audit_values = {
    ("AA", "Overall"): [37.41490731, 12.48614190, 20.81131361, 29.28763718],
    ("GBM", "Overall"): [34.87613067, 19.31589660, 18.65558670, 27.15238603],
    ("Oligo", "Overall"): [25.84402604, 22.40426148, 29.66609757, 22.08561491],
    ("AA", "Core"): [41.05986147, 15.60690473, 15.55833005, 27.77490375],
    ("AA", "Edge"): [37.06889507, 5.05841560, 29.65254312, 28.22014620],
    ("GBM", "Core"): [38.93270458, 16.53873603, 6.08208830, 38.44647108],
    ("GBM", "Edge"): [41.47505918, 28.44298505, 28.86740848, 1.21454729],
    ("Oligo", "Core"): [18.56421816, 20.32324925, 37.58831231, 23.52422028],
    ("Oligo", "Edge"): [39.52188198, 22.00546123, 16.19067817, 22.28197862],
}
for (cohort, reg), expected in audit_values.items():
    s = means[(means.kind == "malignant_states") & (means.cohort == cohort) & (means.region == reg)].set_index("category")
    assert np.allclose(s.loc[["AC-like", "OPC-like", "NPC-like", "MES-like"], "mean_fraction"] * 100,
                       expected, rtol=0, atol=1e-7), (cohort, reg)

# QC and uncertainty are recorded, not used to choose a more attractive state subset.
q = cells.groupby(["cohort", "patient", "region", "sample", "call"], observed=True).size().rename("n_cells").reset_index()
q.to_csv(DATA / "sample_identity_counts.tsv", sep="\t", index=False)
malignant.groupby(["cohort", "patient", "region", "state", "state_support", "state_stability"], observed=True).size().rename(
    "n_cells").reset_index().to_csv(DATA / "state_support_counts.tsv", sep="\t", index=False)

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "normal",
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})
MM = 1 / 25.4

def clean(ax):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, lw=.4, color="#e7e7e7")
    ax.tick_params(axis="x", length=0, pad=5)

def stack(ax, values, labels, positions, width=.55, numbers=False):
    base = np.zeros(len(values))
    for cat in labels:
        v = values[cat].to_numpy(float)
        ax.bar(positions, v, bottom=base, width=width, color=COLORS[cat], edgecolor="white", linewidth=.35, zorder=3)
        if numbers:
            rgb = np.array(to_rgb(COLORS[cat]))
            color = "white" if np.dot(rgb, [.2126, .7152, .0722]) < .57 else "#222222"
            for x, y, h in zip(positions, base, v):
                if h >= .085:
                    ax.text(x, y + h / 2, f"{h:.0%}", ha="center", va="center", color=color, fontsize=7.5, zorder=4)
        base += v
    assert np.allclose(base, 1, rtol=0, atol=1e-12)
    clean(ax)

def letter(ax, char):
    ax.text(-.145, 1.10, char, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=12)

def main_figure(table, value, weighting, suffix):
    fig, axs = plt.subplots(2, 2, figsize=(183 * MM, 160 * MM))
    fig.subplots_adjust(left=.085, right=.985, top=.85, bottom=.275, wspace=.34, hspace=.60)
    for i, (kind, labels) in enumerate([("cell_composition", TYPES), ("malignant_states", STATES)]):
        ax = axs[0, i]
        overall = table[(table.kind == kind) & (table.scope == "overall")].pivot(index="cohort", columns="category", values=value)
        overall = overall.reindex(index=COHORTS, columns=labels)
        stack(ax, overall, labels, np.arange(3), numbers=i == 1)
        ax.set_xlim(-.6, 2.6)
        ax.set_xticks(np.arange(3), [DISPLAY[c] for c in COHORTS])
        ax.set_ylabel("Fraction of non-QC cells" if i == 0 else "Fraction of malignant cells")
        ax.set_title("Overall cell composition" if i == 0 else "Overall malignant states", loc="left", pad=18)
        for j, c in enumerate(COHORTS):
            n = table[(table.kind == kind) & (table.scope == "overall") & (table.cohort == c)].n_patients.iloc[0]
            ax.text(j, 1.025, f"n = {n}", ha="center", va="bottom", fontsize=7, clip_on=False)
        letter(ax, "ab"[i])
        ax = axs[1, i]
        rows = []
        pos = []
        for j, c in enumerate(COHORTS):
            for r, reg in enumerate(REGIONS):
                v = table[(table.kind == kind) & (table.scope == "paired_regions") & (table.cohort == c) & (table.region == reg)]
                rows.append(v.set_index("category")[value].reindex(labels))
                pos.append(j * 2.1 + r * .75)
        values = pd.DataFrame(rows)
        stack(ax, values, labels, pos, width=.6, numbers=i == 1)
        ax.set_xlim(-.65, 5.6)
        ax.set_xticks(pos, REGIONS * 3, fontsize=7.5)
        for j, c in enumerate(COHORTS):
            center = j * 2.1 + .375
            ax.text(center, -.22, c, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, fontweight="bold")
            ax.text(center, 1.025, f"n = {len(paired[c])} pairs", ha="center", va="bottom", fontsize=7, clip_on=False)
        ax.set_ylabel("Fraction of non-QC cells" if i == 0 else "Fraction of malignant cells")
        ax.set_title("Cell composition: Core vs Edge" if i == 0 else "Malignant states: Core vs Edge", loc="left", pad=18)
        letter(ax, "cd"[i])
    handles = [Patch(facecolor=COLORS[c], label=c) for c in TYPES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .045), ncol=4, frameon=False,
               fontsize=7, handlelength=1.0, handleheight=.85, columnspacing=1.5, labelspacing=.65)
    fig.text(.085, .975, "Cellular and tumor-state composition across diffuse gliomas", fontsize=11, fontweight="bold", ha="left")
    fig.text(.085, .938, weighting, fontsize=8, color="#555555", ha="left")
    stem = OUT / f"Glioma_proportions_{suffix}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=400)
    # Untitled journal version; titles of the four panels and letters are retained.
    fig.texts[0].set_visible(False)
    fig.texts[1].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Glioma_proportions_{suffix}_untitled.{ext}", dpi=400)
    plt.close(fig)

main_figure(means, "mean_fraction", "Patient means • overall cohort, then matched Core/Edge patients", "patient_mean")
main_figure(pooled, "fraction", "Pooled-cell fractions • descriptive companion; patient contributions follow captured cell counts", "pooled_cells")

def patient_key(p):
    digits = "".join(c for c in p if c.isdigit())
    return 6 if p == "AA4" else (int(digits) if digits else 0)

def roi_figure():
    # A pair of ROI-level stacked plots for each cohort, retaining patient heterogeneity.
    fig = plt.figure(figsize=(183 * MM, 220 * MM))
    gs = fig.add_gridspec(3, 2, left=.085, right=.985, top=.88, bottom=.225, wspace=.24, hspace=.75)
    for r, cohort in enumerate(COHORTS):
        ps = sorted(cells.loc[cells.cohort == cohort, "patient"].unique(), key=patient_key)
        ids = [(p, reg) for p in ps for reg in REGIONS if ((cells.cohort == cohort) & (cells.patient == p) & (cells.region == reg)).any()]
        names = [("Oligo6*" if p == "AA4" else p) + (" C" if reg == "Core" else " E") for p, reg in ids]
        for col, (kind, labels) in enumerate([("cell_composition", TYPES), ("malignant_states", STATES)]):
            ax = fig.add_subplot(gs[r, col])
            t = roi[(roi.cohort == cohort) & (roi.kind == kind)]
            values = t.pivot(index=["patient", "region"], columns="category", values="fraction").reindex(index=pd.MultiIndex.from_tuples(ids), columns=labels)
            assert values.notna().all().all()
            stack(ax, values, labels, np.arange(len(values)), width=.87)
            ax.set_xticks(np.arange(len(values)), names, rotation=60, ha="right", rotation_mode="anchor", fontsize=6)
            ax.set_xlim(-.65, len(values) - .35)
            ax.set_title(f"{cohort}: " + ("cell composition" if col == 0 else "malignant states"), loc="left", pad=9)
            ax.set_ylabel("Fraction of non-QC cells" if col == 0 else "Fraction of malignant cells", fontsize=7)
            letter(ax, "abcdef"[r * 2 + col])
    fig.text(.085, .97, "Composition of each sampled region", fontsize=11, fontweight="bold")
    fig.text(.085, .945, "C, Core; E, Edge. Oligo6* retains source ID AA4 (grade 3).", fontsize=8, color="#555555")
    fig.legend(handles=[Patch(facecolor=COLORS[c], label=c) for c in TYPES], loc="lower center", bbox_to_anchor=(.53, .05),
               ncol=4, frameon=False, fontsize=7, handlelength=1, columnspacing=1.5, labelspacing=.65)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"Glioma_proportions_per_ROI.{ext}", dpi=400)
    plt.close(fig)

roi_figure()

for rel, h in input_hashes.items():
    assert sha(ROOT / rel) == h, f"Input changed while drawing: {rel}"
outputs = sorted(list(DATA.glob("*.tsv")) + list(OUT.glob("Glioma_proportions*")))
manifest = {
    "created_utc": datetime.now(timezone.utc).isoformat(), "inputs": input_hashes,
    "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha(__file__),
    "main_weighting": "Each patient's overall fraction is computed after pooling that patient's sampled regions; arithmetic mean of patient fractions within each cohort.",
    "region_weighting": "Each region fraction computed within patient; equal-patient means among patients with both Core and Edge.",
    "cell_composition_denominator": "malignant + non-malignant; Low-RNA (QC) excluded",
    "state_denominator": "all working-identity malignant cells, retaining weak/ambiguous program states",
    "paired_patients": paired, "display_mapping": LINEAGE_MAP, "palette": COLORS,
    "label_sources": {c: {"identity": metadata[c]["identity"], "states": metadata[c]["states"]} for c in COHORTS},
    "outputs": {str(p.relative_to(HERE)): sha(p) for p in outputs},
    "checks": {"source_hashes_match": True, "no_shared_cell_ids": True, "all_fractions_sum_to_one": True,
               "independent_numerical_audit_match": True, "input_files_unchanged": True},
}
(HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print("Main figure:", OUT / "Glioma_proportions_patient_mean.png")
print("ROI figure:", OUT / "Glioma_proportions_per_ROI.png")
print("All inputs and numerical checks passed.")
