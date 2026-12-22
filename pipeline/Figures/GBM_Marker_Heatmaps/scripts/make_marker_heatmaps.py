"""Marker heatmaps c/d using the current GBM final annotations and original counts.

Display only: no gene selection, differential expression, state reassignment or
filtering by support/confidence. Main-state rows are the full current GBM scoring panel, with membership preserved in an output table.
Counts are pooled by cohort/category, normalized by all 361 measured genes, then
log1p-transformed. Each gene is standardized across categories WITHIN each cohort
and each heatmap (sample SD). Missing categories are NA, not zero expression.
"""
from pathlib import Path
import os
import json
import hashlib
import platform
from importlib.metadata import version
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import anndata as ad
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DATA, OUT = HERE / "data", HERE / "panels"
COHORTS = ["GBM"]
STATES = ["AC", "OPC", "NPC", "MES"]
SOURCES = {
    "GBM": "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad",
}
STATE_JSON = {
    "GBM": "State/GENE_SET_v1.1.json",
}
STATE_MANIFEST = {
    "GBM": "gbm/pipeline/state/output/v1/manifest.json",
}
EXPECTED = {"GBM": (84467, 60975)}
CATEGORIES = {
    "c": ["AC-like", "OPC-like", "NPC-like", "MES-like", "Vascular", "Immune"],
    "d": ["Microglia-like", "Macrophage-like", "T-like"],
}
IMMUNE_MAP = {
    "microglia-like": "Microglia-like", "macrophage-like": "Macrophage-like",
    "T-like": "T-like",
}
COLORS = {
    "AC-like": "#55a868", "OPC-like": "#4c72b0", "NPC-like": "#8172b2",
    "MES-like": "#c44e52", "Vascular": "#7fbfd6", "Immune": "#dd8452",
    "Microglia-like": "#f2b880", "Macrophage-like": "#dd8452", "T-like": "#d992bd",
    "Shared myeloid": "#ab8c6b",
}
VASCULAR = ["PECAM1", "FLT1", "KDR", "ESAM", "RGS5", "PDGFRB", "ACTA2", "TAGLN"]
IMMUNE_C = ["AIF1", "FCER1G", "CD68", "CD163", "TRAC", "CD3G", "CD2"]
IMMUNE_D = {
    "Microglia-like": ["P2RY12", "CX3CR1", "GPR34"],
    "Macrophage-like": ["CD163", "TGFBI", "GPNMB"],
    "Shared myeloid": ["AIF1", "FCER1G", "CD68", "CD14"],
    "T-like": ["TRAC", "CD3G", "CD2"],
}
# These are associated-expression groups, not proof of cell origin. CD68 and
# CD14 are explicitly shared myeloid; PTPRC is not used as myeloid-specific.
EVIDENCE_SOURCES = [
    "gbm/pipeline/review/frozen/v1/review_evidence.tsv",
]
input_hashes = {}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def track(rel):
    input_hashes[rel] = sha(ROOT / rel)
    return ROOT / rel


def load_programs():
    panels = {}
    for cohort in COHORTS:
        mp = track(STATE_MANIFEST[cohort])
        manifest = json.loads(mp.read_text())
        rel = STATE_JSON[cohort]
        jp = track(rel)
        expected = (manifest["inputs"][rel] if cohort == "GBM"
                    else manifest["outputs"][jp.name])
        assert input_hashes[rel] == expected, (cohort, "gene-panel SHA256")
        j = json.loads(jp.read_text())
        key = "four_state" if cohort == "GBM" else "programs"
        panels[cohort] = {s: j[key][s] for s in STATES}
    for rel in EVIDENCE_SOURCES:
        track(rel)
    return panels


def gene_tables(panels):
    cgroups, rows = {}, []
    for state in STATES:
        genes = list(panels["GBM"][state])
        cgroups[state + "-like"] = genes
        for gene in genes:
            rows.append(dict(panel="c", group=state + "-like", gene=gene,
                             used_in_gbm_state_panel=True, source="GBM formal four_state JSON"))
    assert sum(map(len, cgroups.values())) == 29
    cgroups["Vascular"] = VASCULAR
    cgroups["Immune"] = IMMUNE_C
    for group, genes in [("Vascular", VASCULAR), ("Immune", IMMUNE_C)]:
        for gene in genes:
            rows.append(dict(panel="c", group=group, gene=gene,
                             used_in_gbm_state_panel=False, source="existing identity/admixture markers"))
    for group, genes in IMMUNE_D.items():
        for gene in genes:
            rows.append(dict(panel="d", group=group, gene=gene,
                             used_in_gbm_state_panel=False, source="existing identity/review markers"))
    for groups in [cgroups, IMMUNE_D]:
        genes = sum(groups.values(), [])
        assert len(genes) == len(set(genes))
    return {"c": cgroups, "d": IMMUNE_D}, pd.DataFrame(rows), {}


def summarize(groups):
    count_rows, expression_rows, mapping_rows = [], [], []
    all_genes = None
    for cohort in COHORTS:
        rel = SOURCES[cohort]
        path = track(rel)
        manifest_path = track(str(Path(rel).parent / "manifest.json"))
        manifest = json.loads(manifest_path.read_text())
        assert input_hashes[rel] == manifest["outputs"][path.name]
        a = ad.read_h5ad(path)
        genes = a.var_names.astype(str).tolist()
        assert a.n_vars == 361 and len(set(genes)) == 361
        assert all_genes is None or genes == all_genes
        all_genes = genes
        obs = a.obs
        malignant = obs["call"].eq("malignant").to_numpy()
        nonmal = obs["call"].eq("non-malignant").to_numpy()
        assert (a.n_obs, int(malignant.sum())) == EXPECTED[cohort]
        assert obs.loc[malignant, "state"].notna().all()
        assert obs.loc[nonmal, "lineage"].notna().all()
        x = a.layers["counts"]
        values = x.data if sparse.issparse(x) else np.asarray(x)
        assert np.isfinite(values).all() and (values >= 0).all()
        assert np.equal(values, np.floor(values)).all()
        fine = obs["lineage"].astype("object").map(IMMUNE_MAP)
        masks = {s + "-like": malignant & obs["state"].eq(s + "-like").to_numpy()
                 for s in STATES}
        masks["Vascular"] = nonmal & obs["lineage"].eq("vascular").to_numpy()
        masks["Immune"] = nonmal & fine.notna().to_numpy()
        for name in CATEGORIES["d"]:
            masks[name] = nonmal & fine.eq(name).to_numpy()
        assert sum(int(masks[s + "-like"].sum()) for s in STATES) == int(malignant.sum())
        assert sum(int(masks[k].sum()) for k in CATEGORIES["d"]) == int(masks["Immune"].sum())
        for original, display in IMMUNE_MAP.items():
            mapping_rows.append(dict(cohort=cohort, original_lineage=original,
                                     panel_c="Immune", panel_d=display,
                                     n_cells=int((nonmal & obs.lineage.eq(original).to_numpy()).sum())))
        for panel in ["c", "d"]:
            panel_genes = sum(groups[panel].values(), [])
            positions = [genes.index(g) for g in panel_genes]
            for category in CATEGORIES[panel]:
                mask = masks[category]
                n = int(mask.sum())
                n_pat = int(obs.loc[mask, "patient"].nunique())
                profile = np.asarray(x[mask].sum(axis=0), dtype=np.float64).ravel()
                library = float(profile.sum())
                assert (n == 0 and library == 0) or (n > 0 and library > 0)
                count_rows.append(dict(panel=panel, cohort=cohort, category=category,
                                       n_cells=n, n_patients=n_pat, library_counts_361=library))
                cp10k = profile * (10000 / library) if n else np.full(361, np.nan)
                detected = np.asarray((x[mask][:, positions] > 0).sum(axis=0)).ravel() if n else np.zeros(len(positions))
                for pos, gene, n_det in zip(positions, panel_genes, detected):
                    expression_rows.append(dict(panel=panel, cohort=cohort, category=category,
                                                gene=gene, pooled_gene_count=profile[pos] if n else np.nan,
                                                n_cells=n, n_patients=n_pat, cp10k=cp10k[pos],
                                                log1p_cp10k=np.log1p(cp10k[pos]),
                                                detection_fraction=n_det / n if n else np.nan))
        del a, x
    return pd.DataFrame(count_rows), pd.DataFrame(expression_rows), pd.DataFrame(mapping_rows)


def row_z(expression, groups):
    matrices, records = {}, []
    for panel in ["c", "d"]:
        panel_genes = sum(groups[panel].values(), [])
        for cohort in COHORTS:
            df = expression[(expression.panel == panel) & (expression.cohort == cohort)]
            matrix = df.pivot(index="gene", columns="category", values="log1p_cp10k").reindex(
                index=panel_genes, columns=CATEGORIES[panel])
            center = matrix.mean(axis=1)
            sd = matrix.std(axis=1, ddof=1)
            z = matrix.sub(center, axis=0).div(sd.where(sd > 0), axis=0)
            assert np.allclose(z.mean(axis=1).dropna(), 0, atol=1e-12)
            assert np.allclose(z.std(axis=1, ddof=1).dropna(), 1, atol=1e-12)
            matrices[(panel, cohort)] = z
            for gene in panel_genes:
                for category in CATEGORIES[panel]:
                    records.append(dict(panel=panel, cohort=cohort, gene=gene, category=category,
                                        row_center_log1p_cp10k=center[gene], row_sd=sd[gene],
                                        z_unclipped=z.loc[gene, category]))
    return matrices, pd.DataFrame(records)


def draw_panel(fig, panel, groups, matrices, counts, rect, group_x, title_xy, font_size=7):
    genes = sum(groups[panel].values(), [])
    n_rows = len(genes)
    cmap = LinearSegmentedColormap.from_list("teal_magenta", ["#67b7c0", "#f7f7f7", "#a42a9b"])
    cmap.set_bad("#dedede")
    left, bottom, width, height = rect
    ax = fig.add_axes(rect)
    im = ax.pcolormesh(np.ma.masked_invalid(matrices[(panel, "GBM")].to_numpy()),
                       cmap=cmap, vmin=-2, vmax=2, shading="flat", rasterized=False)
    ax.set_xlim(0, len(CATEGORIES[panel])); ax.set_ylim(n_rows, 0)
    ax.set_yticks(np.arange(n_rows) + .5)
    ax.set_yticklabels(genes, fontsize=font_size)
    categories = CATEGORIES[panel]
    labels = []
    for category in categories:
        row = counts[(counts.panel == panel) & (counts.cohort == "GBM") &
                     (counts.category == category)].iloc[0]
        labels.append(category + f"\nn = {int(row.n_cells):,}")
    ax.set_xticks(np.arange(len(categories)) + .5)
    ax.set_xticklabels(labels, rotation=90, fontsize=7, ha="center")
    ax.tick_params(axis="both", length=0, pad=2)
    offset = 0
    for group, gs in groups[panel].items():
        if offset:
            ax.axhline(offset, color="#555555", lw=.45)
        offset += len(gs)
    for spine in ax.spines.values():
        spine.set_linewidth(.45); spine.set_color("#555555")
    strip = fig.add_axes([left, bottom + height + .003, width, .010])
    for k, category in enumerate(categories):
        strip.add_patch(Rectangle((k, 0), 1, 1, fc=COLORS[category], ec="white", lw=.3))
    strip.set_xlim(0, len(categories)); strip.set_ylim(0, 1); strip.set_axis_off()
    offset = 0
    for group, gs in groups[panel].items():
        low = bottom + height * (1 - (offset + len(gs)) / n_rows)
        h = height * len(gs) / n_rows
        fig.add_artist(Rectangle((group_x, low), .012, h, transform=fig.transFigure,
                                 fc=COLORS[group], ec="white", lw=.4))
        display = group.replace("-like", "")
        if panel == "d":
            if group == "Shared myeloid": display = "Shared\nmyeloid"
            fig.text(group_x - .012, low + h / 2, display, ha="right", va="center",
                     fontsize=6.6, fontweight="bold")
        else:
            fig.text(group_x - .012, low + h / 2, display, ha="center", va="center",
                     rotation=90, fontsize=7, fontweight="bold")
        offset += len(gs)
    tx, ty = title_xy
    title = "Tumor-state and identity markers" if panel == "c" else "Immune markers"
    fig.text(tx, ty, panel, fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(tx + .050, ty, title, fontsize=9.3, fontweight="bold", ha="left", va="top")
    return im


def save_figure(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / (name + "." + ext), dpi=400, facecolor="white")
    plt.close(fig)


def colorbar(fig, im, rect, horizontal=False):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, ticks=[-2, 0, 2], orientation="horizontal" if horizontal else "vertical")
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=7, length=2, width=.5)
    cb.outline.set_linewidth(.5)
    if horizontal:
        cb.set_label("Row z-score", fontsize=7, labelpad=3)
    else:
        cb.ax.set_title("z-score", fontsize=6.7, pad=5)


def plot(groups, matrices, counts, suffix):
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    mm = 1 / 25.4
    fig = plt.figure(figsize=(183 * mm, 170 * mm))
    im = draw_panel(fig, "c", groups, matrices, counts, [.175, .205, .385, .700],
                    .040, (.025, .970), font_size=6.7)
    draw_panel(fig, "d", groups, matrices, counts, [.780, .440, .185, .345],
               .680, (.615, .865), font_size=7.2)
    colorbar(fig, im, [.782, .180, .180, .018], horizontal=True)
    fig.text(.635, .070, "GBM · current annotations", fontsize=7.5)
    fig.text(.635, .043, "Pooled log1p CP10k; gene-wise z", fontsize=6.6)
    save_figure(fig, "GBM_marker_heatmaps_cd")
    for panel, w_mm, h_mm, rect, gx in [
        ("c", 100, 165, [.300, .210, .580, .690], .065),
        ("d", 110, 90, [.440, .285, .440, .550], .245)]:
        fig = plt.figure(figsize=(w_mm * mm, h_mm * mm))
        im = draw_panel(fig, panel, groups, matrices, counts, rect, gx, (.035, .966), font_size=7.2)
        colorbar(fig, im, [.922, .450, .015, .230])
        save_figure(fig, "GBM_panel_" + panel + "_markers")


def main():
    for p in [DATA, OUT]: p.mkdir(parents=True, exist_ok=True)
    programs = load_programs()
    groups, membership, suffix = gene_tables(programs)
    counts, expression, mapping = summarize(groups)
    matrices, z = row_z(expression, groups)
    membership.to_csv(DATA / "gene_panel_membership.tsv", sep="\t", index=False)
    counts.to_csv(DATA / "category_counts.tsv", sep="\t", index=False)
    expression.to_csv(DATA / "expression_logcp10k.tsv", sep="\t", index=False, float_format="%.17g", na_rep="NA")
    mapping.to_csv(DATA / "immune_display_mapping.tsv", sep="\t", index=False)
    for panel in ["c", "d"]:
        z[z.panel == panel].to_csv(DATA / f"heatmap_{panel}_unclipped_z.tsv", sep="\t", index=False,
                                  float_format="%.17g", na_rep="NA")
    plot(groups, matrices, counts, suffix)
    for rel, before in input_hashes.items():
        assert sha(ROOT / rel) == before, (rel, "input changed during run")
    script = Path(__file__).resolve()
    outputs = {str(p.relative_to(HERE)): sha(p) for folder in [DATA, OUT]
               for p in sorted(folder.iterdir()) if p.is_file()}
    manifest = dict(written=datetime.now(timezone.utc).isoformat(),
                    script=str(script.relative_to(ROOT)), script_sha256=sha(script),
                    inputs=input_hashes, outputs=outputs,
                    method="pooled counts; CP10k over 361 genes; log1p; within-cohort and within-panel row z (ddof=1)",
                    gene_rows={p: sum(map(len, gs.values())) for p, gs in groups.items()},
                    source_state_versions={"GBM": "v1"},
                    no_label_or_panel_changes=True, packages={"python": platform.python_version(),
                    "anndata": version("anndata"), "numpy": np.__version__, "pandas": pd.__version__,
                    "scipy": scipy.__version__, "matplotlib": matplotlib.__version__})
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(counts.to_string(index=False))
    print("Written:", OUT / "GBM_marker_heatmaps_cd.png")


if __name__ == "__main__":
    main()
