# Pipeline: the analyses behind the main figures

This directory is optional: redrawing the figures with `code/make_figures.py` needs none of it and no downloaded data.

This directory holds the analysis code that produced the tables and images in `data/figure_inputs/`, which `code/make_figures.py` draws. Codes used for the eight main figures are included. The directory structure is the one the analyses were developed in, so the relative paths inside the scripts keep their meaning; a few folder names (for example `Figures/Figure2_Alignment/`) follow an earlier figure order.

The scripts document what was done; they are not a one-command pipeline. Their starting point is the three annotated single-cell objects (one per glioma type) deposited at GEO, together with the intermediate results deposited at Zenodo (below). Several steps also need a GPU, gated model weights, or long Markov chain Monte Carlo runs. Each script states its method, inputs and outputs in its header. Most steps record the SHA-256 of their inputs and outputs and refuse to overwrite an existing output. The scripts find the project data through the environment variable `GBM_ROOT`:

```bash
export GBM_ROOT=/path/to/project/data    # the tree the scripts read and write
python3 pipeline/gbm/pipeline/niche_redo/02_discover.py
```

The scripts read the deposited files under the names and folders of the original project tree:

| Deposited file | Read by the scripts as (under `GBM_ROOT`) |
|---|---|
| GEO: `TMA_slide0006234_transcripts.parquet`, `TMA_slide0006234_morphology_focus.ome.tif` | `Xenium Dataset/transcripts.parquet`, `Xenium Dataset/morphology_focus.ome.tif` |
| GEO: `<core>_cell_boundaries.parquet`, `<core>_nucleus_boundaries.parquet` (40 cores) | `Xenium Dataset/cell_boundaries.parquet`, `Xenium Dataset/nucleus_boundaries.parquet`: the 40 per-core files concatenated (every cell of the slide belongs to exactly one core) |
| GEO: `TMA_slide0006234_gbm_annotated.h5ad`, `..._aa_annotated.h5ad`, `..._oligo_annotated.h5ad` | `gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad`, and the same under `aa/` and `oligo/` |
| Zenodo: `TMA_IMC_adjacent_section.mcd` | `Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd` |
| Zenodo: `TMA_MSI_peak_statistics_with_intensities.xlsx`, `TMA_MSI_ion_images_metabolites.zip` | `TMA repeat results/repeat analysis peak statistics with intensities.xlsx`, `TMA repeat results/met images/` (the unzipped ion images) |
| Zenodo: `TMA_slide0006234_HE_post-Xenium.qptiff` | `Chiba_Data/High Resolution H&E staining/TMA_slide0006234_HE_post-Xenium.qptiff`, relative to the folder two levels above `IMC_HE_Alignment/imc_he_complete_pipeline.py` |
| Zenodo: `TMA_intermediate_*.zip` (five archives) | unzip all five into `GBM_ROOT`: each file is stored under the path the scripts read |

The intermediate archives at Zenodo hold the results of the steps that precede these scripts: the division of the slide into the 40 cores, the per-core H&E crops with their CellViT nucleus segmentation and registration to the Xenium coordinates, the IMC arrays and registration, the decoded and registered MSI signal, and the records of the cell annotation. The annotation combined clustering with manual review of marker genes and H&E; its result is the annotated objects at GEO, and the structured review records (subclusters with their call and lineage, cell-to-subcluster assignment, anchor subclusters and the evidence for each anchor decision) are in the annotation archive. The methods of these steps are described in the paper. The UNI2-h embeddings of the matched H&E nuclei, which the morphology cross-check of Figure 2 (`gbm/pipeline/he_nucleus_embed/`) reads, are not deposited: they were computed from the deposited H&E crops, segmentation and cell matching with `idhm_he_nucleus_embed/scripts/gbm_extract_core.py` and the UNI2-h weights (gated access), and are available from the authors on request.

## Which code belongs to which figure

| Figure | Analysis code |
|---|---|
| 1 | `multimodal_integration/00_prepare/` (assignment of MSI acquisitions to cores, MSI decoding, IMC readouts and thresholds, spleen-control check); `IMC_HE_Alignment/` (IMC registration); `imc_xenium_proliferation/10_gbm_msi_prep.py`, `11_gbm_msi_register.py`, `11b_all_msi_register.py` (MSI registration); `multimodal_integration/09_imc_xenium_tiles/`; `Figures/Figure2_Alignment/` (protein and RNA maps, example region); `Figures/Figure1/` |
| 2 | `gbm/pipeline/he_nucleus_embed/` (tumour-likeness of each subcluster from UNI2-h embeddings of matched H&E nuclei; morphology of tumour states); `idhm_he_nucleus_embed/`; `Figures/HE_FM/` |
| 3 | `Figures/Glioma_Proportions/`; `Figures/Glioma_Landscape/core_edge_diff/` (cell counts per region, sccomp with and without outlier removal, summary); `Figures/GBM_Marker_Heatmaps/`; `Figures/ExtendedData/ED3_core_edge_composition/` |
| 4 | `gbm/pipeline/de/` (pseudobulk, edgeR and DESeq2, tables); `idhm_de/` and `myeloid_de/` (the same for IDH-mutant gliomas and for myeloid cells); `gbm/pipeline/ivygap/`; `gbm/pipeline/survival/` (TCGA and CGGA Cox models, meta-analysis); `Figures/Figure4/` |
| 5 | `gbm/pipeline/niche_redo/` (grid, neighbourhoods, niches, resolution checks); `Figures/Figure5_Niche/` (niche shares, vessel distance, tumour-state neighbourhood matrix); `cell_cell_interactions/`; `gbm/pipeline/state_environment/`; `gbm/pipeline/state_resolved/`; `gbm/pipeline/niche_macrophage_de/`; `gbm/pipeline/acmes_env_macrophage_de/` |
| 6 | `gbm/pipeline/tgfb/` (TGFB2 exposure of each macrophage); `gbm/pipeline/state_resolved/` (total and source-split exposure models); `gbm/pipeline/tgfbi_sender_de/`, `tgfbi_neighbour_de/`, `tgfbi_receiver/` (per-patient models and DESeq2); `gbm/pipeline/tgfbi_imc/` (protein validation); `Figures/figure_TGFB/`; `Figures/Figure6_Macrophage/`; `Figures/ExtendedData/ED7_tgfbi_macrophage_robustness/` |
| 7 | drawn from the processed tables in `data/figure_inputs/Fig7/` (see "Mouse experiment") |
| 8 | the MSI and IMC steps of Figure 1, then `imc_xenium_proliferation/14_gbm_core_level_msi.py`, `37_msi_patient_holdout.py`; `MSI_Co/ki67_tiers/` (proliferation tiers and candidate selection); `Figures/ExtendedData/ED10_msi_selection/` |

## Methods in brief

**Registration of H&E, IMC and MSI onto the Xenium cells.** H&E was stained on the Xenium section itself. Nuclei segmented with CellViT (SAM-H) were matched to Xenium nuclei per region by an affine transform refined with iterative closest point; mutual nearest neighbours within 5 µm count as matched (median residual 0.73 µm). IMC (adjacent section) was aligned with a global projective transform, then a per-region affine fit of nuclear density. MSI (separate section) was aligned with a slide-level similarity transform, then a per-region fit of the tissue outline maximising Dice overlap.

**Morphology cross-check of the annotation.** 53,194 glioblastoma nuclei with one-to-one matched segmentation were embedded with the pathology foundation model UNI2-h; each subcluster's embedding was scored for tumour-likeness against the anchor prototypes (cosine similarity), giving 86.3% balanced accuracy against the RNA calls in 115 non-anchor subclusters.

**Core versus Edge composition.** sccomp 1.6.0 (Bayesian compositional model; `~ region + patient`, variability `~ region`), run with and without outlier removal; a change is reported when FDR < 0.05 and the 95% credible interval excludes zero in both runs, in the same direction as the patient-mean difference.

**Differential expression.** Patient-paired pseudobulk DESeq2 1.42.1 (`~ patient + region`), Wald test, Benjamini-Hochberg correction, adjusted P < 0.05 and |log2FC| ≥ 0.5, DESeq2's independent filtering.

**Niches.** A 25 µm grid over each glioblastoma region; at every grid point the cells within 50 µm are counted in ten classes; the square-root class fractions are clustered by k-means with equal weight per patient; k = 5 is the smallest k whose silhouette score is within 0.02 of the maximum. Stability was checked by refits leaving out each patient.

**Ligand exposure.** For each macrophage, the density of TGFB2 transcripts of tumour cells within 50 µm; models of macrophage TGFBI on exposure are fitted within each patient (total exposure, and exposure split by the tumour state of the source cell), and the within-patient coefficients are tested across patients.

**Survival.** Multivariable Cox models adjusted for age and sex in each cohort (TCGA, CGGA), pooled by fixed-effect meta-analysis (I² reported), Benjamini-Hochberg across genes; proportional hazards checked with Schoenfeld residuals.

**Metabolite candidates.** MSI peaks evaluated on registered 100 µm and 200 µm grid squares against transcriptomic (Xenium MKI67+ tumour cells) and proteomic (IMC Ki67+ nuclei) proliferation density; candidates need AUC ≥ 0.80 for high-proliferation regions and a top-20 rank at both resolutions; checked with patient hold-out.

## External data

Not redistributed. Each is obtained under its own terms:

| Dataset | Used for |
|---|---|
| TCGA (GBM, LGG), CGGA (mRNAseq 325 and 693) | survival associations (Fig. 4) |
| Ivy GAP | anatomical structures (Fig. 4) |
| GBmap | reference tumour-state signatures |
| MSigDB (Hallmark, Reactome) | gene-set analysis |
| UNI2-h, CellViT model weights | morphology embeddings, nucleus segmentation |

## Mouse experiment (Figure 7)

The mouse single-cell data support a separate study in progress and are not deposited. The processed tables Figure 7 is drawn from are in `data/figure_inputs/Fig7/`; the raw sequencing data are available from the corresponding author on request.

## Steps that involved judgement

Three steps were decided by inspection and then fixed, so they can be examined but not recomputed: the identity of each subcluster (recorded in the annotated objects), the assignment of MSI acquisitions to cores (an automatic mapping corrected for a few cores, then locked; `multimodal_integration/00_prepare/01_msi_mapping.py`), and the choice of the example regions shown in Figures 1, 5 and 6, which affects no statistic.
