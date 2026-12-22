# Data in this repository

`figure_inputs/` holds everything `code/make_figures.py` reads: one directory per figure, 61 MB in all. These are the outputs of the
analyses in `pipeline/`, at the state the published figures were drawn from. The figure scripts only read them.

| Directory | Read by |
|---|---|
| `Fig1/` … `Fig8/` | the figure of the same number; `Fig7/panel_d/` and `Fig8/panel_d/` hold the data of panel d of those figures |
| `ED7/` | Figure 6g (two tables shared with Extended Data Fig. 7) |
| `_shared/` | the colour palette used by several figures |

Each figure directory has a `MANIFEST.tsv` listing every file with its size and SHA-256.

The files are tables (TSV, CSV, Parquet), small AnnData objects, and the pre-rendered image panels of Figures 1 and 2, whose source
images are whole-slide scans too large to include (they are deposited; see the main README).

`pipeline_outputs/` holds the niche-discovery outputs, which the figures do not read (see `pipeline_outputs/README.md`).

**Licence.** CC BY 4.0, see `../LICENSE-DATA`.

**No patient identifiers.** Samples are identified by study code (GBM1–GBM10 without GBM8, AA1–AA4, Oligo1–Oligo5) and region (Core,
Edge). AA4 is shown in the figures as Oligo6*, the sixth oligodendroglioma.
