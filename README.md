# Spatial multi-omics of the tumour core and infiltrating edge in diffuse glioma

Code and data to reproduce the main figures of

> **\<PAPER TITLE\>**
> \<AUTHORS\>. *Nature Cancer* (2026). doi:\<DOI\>

Matched **tumour Core** and **Infiltrating Edge** regions from **18 patients** with diffuse glioma (glioblastoma IDH-wildtype, *n* = 9;
astrocytoma IDH-mutant, *n* = 3; oligodendroglioma IDH-mutant and 1p/19q-codeleted, *n* = 6) were assembled into one tissue microarray and
profiled with four spatial modalities on the same or adjacent sections: **Xenium** in situ transcriptomics (361 genes, 148,702 analysed
cells), **H&E** whole-slide imaging, **imaging mass cytometry** (IMC) and **MALDI mass spectrometry imaging** (MSI). A mouse glioma
experiment tests one of the resulting hypotheses.

---

## Quick start

```bash
git clone https://github.com/<ORG>/<REPO>.git
cd <REPO>
conda env create -f env/environment.yml && conda activate glioma-spatial-multiomics   # or: pip install -r env/requirements.txt
python code/make_figures.py          # redraws all eight main figures into figures/
python code/make_figures.py Fig5     # or one of them
```

Each figure is written to `figures/<Fig>/` as a 600-dpi PNG and PDF, with the individual panels beside it. Nothing is downloaded:
the inputs each figure needs are in `data/figure_inputs/` (61 MB) and are only read.

---

## The eight main figures

| Figure | What it shows | Drawn by | Inputs |
|---|---|---|---|
| **1** | Study design; one region in all four modalities; registration of H&E, IMC and MSI onto the Xenium cells, and its accuracy across 35 regions | `code/figures/Fig1/` | 22 MB |
| **2** | Cell annotation: marker-based RNA calls cross-checked against a pathology foundation model (UNI2-h) on the matched H&E nuclei | `code/figures/Fig2/` (assembles the six rendered panels) | 14 MB |
| **3** | Cell composition of every region; Core versus Edge composition and tumour states; compositional shifts in glioblastoma | `code/figures/Fig3/` | 0.2 MB |
| **4** | Differential expression between Core and Edge in tumour cells and macrophages; Ivy GAP validation; survival associations in TCGA | `code/figures/Fig4/` | 2.0 MB |
| **5** | Five recurrent cellular niches; tumour-state neighbourhoods; macrophage programmes in the mesenchymal niche | `code/figures/Fig5/` | 5.5 MB |
| **6** | TGF-β signalling: tumour *TGFB2* exposure and macrophage *TGFBI*, a four-source neighbourhood model, and protein validation | `code/figures/Fig6/` | 0.8 MB |
| **7** | Mouse glioma: radiotherapy with IL-12-expressing macrophages (GEMs); survival, gene expression, and differential expression in tumour-associated macrophages | `code/figures/Fig7/` | 1.3 MB |
| **8** | Metabolite candidates linked to proliferation, and their detection in fresh tissue | `code/figures/Fig8/` | 16 MB |

The steps that draw each figure, in order, are listed in `code/figures/steps.json`.

<details>
<summary><b>Preview of the eight figures</b> (click to expand)</summary>


**Figure 1**

![Figure 1](docs/figure_previews/Figure1.png)

**Figure 2**

![Figure 2](docs/figure_previews/Figure2.png)

**Figure 3**

![Figure 3](docs/figure_previews/Figure3.png)

**Figure 4**

![Figure 4](docs/figure_previews/Figure4.png)

**Figure 5**

![Figure 5](docs/figure_previews/Figure5.png)

**Figure 6**

![Figure 6](docs/figure_previews/Figure6.png)

**Figure 7**

![Figure 7](docs/figure_previews/Figure7.png)

**Figure 8**

![Figure 8](docs/figure_previews/Figure8.png)

</details>

The published PDFs are in [`docs/published_figures/`](docs/published_figures/).

## Repository layout

```
code/
  config.py              where the drawing scripts find their inputs and write their output
  make_figures.py        runs the drawing steps of each figure in order
  figures/Fig1 … Fig8/   the drawing scripts, one directory per figure
  figures/steps.json     the order of the steps of each figure
  tools/                 vector-PDF helpers (the merging step needs pypdf)
data/
  figure_inputs/         the tables and images each figure reads, one directory per figure (see data/README.md)
  pipeline_outputs/      the niche-discovery outputs (5 MB), for inspection and reuse
docs/
  published_figures/     the figures as published
  figure_previews/       the PNG previews shown above
  FIGURE_VERIFICATION.tsv  this repository's output compared with the published figures
env/                     environment files, and the R session the statistical models were run in
pipeline/                the analyses that produced data/figure_inputs/ (see pipeline/README.md)
figures/                 output, created when you run make_figures.py
```

## How the figures relate to the data

The drawing scripts plot prepared tables and images and assert the numbers printed on them. The analyses upstream of them are in
`pipeline/`, and their outputs are the files in `data/figure_inputs/`:

```
Xenium run, annotated objects (GEO <GSE ACCESSION>)     H&E / IMC / MSI images (Zenodo <DOI>)
                    |                                                   |
                    +-------------------------+-------------------------+
                                              |
          pipeline/   registration of IMC and MSI onto the Xenium cells; morphology scoring with UNI2-h; niche discovery;
                      compositional, differential-expression, exposure and survival models; metabolite candidates
                                              |
                              data/figure_inputs/   (the tables and images the figures read)
                                              |
                              code/make_figures.py  ->  figures/
```

## Reproducibility

`docs/FIGURE_VERIFICATION.tsv` compares what this repository draws with the published figures, pixel by pixel:

| Figure | Result |
|---|---|
| 2, 5, 6, 8 | **identical** to the published figures |
| 1, 3, 4 | identical apart from 0.4–0.5% of pixels, spread over 1,000–2,600 small letter-sized regions: the text, which different FreeType versions rasterise slightly differently (these figures were built on macOS). No region is large enough to be a layout or data change |
| 7 | the published figure was set in Liberation Sans: drawn with Liberation Sans in place of Arial it is **identical**; drawn in Arial, only the text differs |

Random seeds are fixed in the scripts that use them. The compositional model (sccomp) and the niche clustering are run in `pipeline/`;
the figures read their stored outputs, because the sccomp fit is not bit-for-bit reproducible across platforms.

## Data availability

| What | Where |
|---|---|
| Xenium: morphology images and decoded transcripts of the slide; per core, the cells, cell and nucleus boundaries and cell-feature matrix; the three annotated objects (one per glioma type) | NCBI GEO, accession `<GSE ACCESSION>` |
| H&E whole-slide image (Xenium section), IMC acquisitions (adjacent section), MSI ion images, peak statistics and optical scan | Zenodo, doi:`<ZENODO DOI>` |
| Intermediate results read by the analysis code in `pipeline/` (H&E crops, nucleus segmentation and registration, IMC and MSI arrays and registrations, annotation records; 2.8 GB) | Zenodo, doi:`<ZENODO DOI>` (`TMA_intermediate_*.zip`; see `pipeline/README.md`) |
| Inputs to the figures | this repository, `data/figure_inputs/` |
| Clinical characteristics of the 18 patients | Supplementary Table 1 of the paper |
| Mouse single-cell data (Figure 7) | processed tables in `data/figure_inputs/Fig7/`; raw data from the corresponding author on request |

No patient identifiers are present: samples are identified by study code only.

Public datasets used for validation are not redistributed here; `pipeline/README.md` lists them: TCGA and CGGA (survival), Ivy GAP
(anatomical structures), GBmap (reference cell states), MSigDB (gene sets) and the UNI2-h and CellViT model weights.

## Licence and citation

Code is released under the **MIT Licence** (`LICENSE`); data files under **CC BY 4.0** (`LICENSE-DATA`). If you use either, please cite
the paper (see `CITATION.cff`).

## Contact

\<CORRESPONDING AUTHOR AND E-MAIL\>. Questions about the code: open an issue.
