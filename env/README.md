# Environment

Redrawing the eight main figures needs Python and the packages in `requirements.txt` (or `environment.yml`). Nothing else:
the drawing scripts read prepared tables and images from `data/figure_inputs/` and write to `figures/`.

**Fonts.** The figures are set in Arial. Where Arial is not installed, matplotlib falls back to another sans-serif face: the
layout is the same (Liberation Sans has the same metrics) but the glyphs are drawn slightly differently, so a pixel comparison
with the published PNG will show differences in the text. `docs/FIGURE_VERIFICATION.tsv` records this for every figure.

**Optional.** Two tools are used only for the editable vector PDF of a figure, never for the figure itself:
- `pypdf` (Python) merges the per-panel vector PDFs of Figures 1, 3, 4, 5 and 6 into one file;
- `rsvg-convert` (the librsvg command-line tool; `apt install librsvg2-bin`, `brew install librsvg`, `conda install -c conda-forge librsvg`)
  converts the assembled SVG of Figure 2 into a PDF.
Without them those steps are skipped with a message, and every figure is still written as a 600-dpi PNG and PDF (Figure 2 also as an
editable SVG).

**The upstream analyses** (`pipeline/`) need more: scanpy and scikit-learn for the niche and neighbourhood steps, torch and timm
for the morphology foundation model, and R (4.3.2) with DESeq2, edgeR, limma and sccomp for the differential-expression and
compositional models. `install_r_packages.R` lists the R packages; `r_sessionInfo.txt` records the session the published
results were computed in.
