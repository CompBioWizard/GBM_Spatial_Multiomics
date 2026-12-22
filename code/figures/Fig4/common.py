"""Shared settings for Figure 4 (Core vs Edge differential expression): input paths, colours, cohort names and small helpers."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); import config as CFG; ROOT = str(CFG.inputs("Fig4")); FIG = f"{ROOT}/Figures/Figure4"   # ROOT = data/figure_inputs/Fig4/ (copies keep their project-relative paths); config.py from code/
DE = f"{ROOT}/gbm/pipeline/de"; SPATIAL = f"{ROOT}/gbm/pipeline/de_spatial/output/v1"; SURV = f"{ROOT}/gbm/pipeline/survival/output/v1"
CORE_COL, EDGE_COL = "#b2182b", "#2166ac"          # Core-higher red, Edge-higher blue (also the heatmap's RdBu ends)
GROUP_LABEL = {"MES-like": "MES", "AC-like": "AC", "OPC-like": "OPC", "NPC-like": "NPC", "Malignant_all": "all malignant",
               "macrophage-like": "macrophage", "vascular": "vascular"}
def heading(f, letter, text, proj, x0=0.0, y=0.95, dx=0.03):
    f.text(x0, y, letter, fontsize=40, weight="bold", va="baseline"); f.text(x0 + dx, y, text, fontsize=32 if proj else 27, weight="bold", va="baseline")
def save(f, name, version):   # not used by figure4_v31.py, which writes to figures/Fig4/
    import os
    os.makedirs(f"{FIG}/drafts", exist_ok=True)
    for ext in ("png", "pdf"): f.savefig(f"{FIG}/drafts/{name}_{version}.{ext}", dpi=90 if ext == "png" else None, bbox_inches="tight")
# WHO CNS5 (2021) names for the three cohorts, from Table 1 (Table1_clinical_molecular.tsv):
# GBM1-10 IDH1 R132H negative, grade 4; AA1-3 IDH1 R132H, no 1p/19q codeletion, grade 3; Oligo1-5 + AA4 IDH1 R132H, 1p/19q codeleted, grade 2 (AA4: 3).
# Internal keys stay GBM / AA / Oligo.
COHORT_NAME = {"GBM": ("Glioblastoma", "IDH-wildtype, grade 4"), "AA": ("Astrocytoma", "IDH-mutant, grade 3"),
               "Oligo": ("Oligodendroglioma", "IDH-mut, 1p/19q-codel, grade 2–3")}
