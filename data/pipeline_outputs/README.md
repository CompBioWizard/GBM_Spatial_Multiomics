# Analysis outputs included with the code

The figures do not read these files; `data/figure_inputs/` holds what they read. They are the outputs of the niche analysis, which is the
hardest to re-run, included so that it can be inspected and reused.

## `niche_redo/`

Niche discovery (Fig. 5, Extended Data Fig. 5): the 25 µm grid with its neighbourhood composition, the k selection, the niche
definitions, the niche shares per region, the paired Core–Edge comparison and the leave-one-patient-out refits.
`v1/resolution_checks/state_composition/` is the view the published niches S1–S5 come from; `v2_resolution_diagnostic/` holds the check
of recurrence and recovery at a finer resolution (k = 7). Produced by `pipeline/gbm/pipeline/niche_redo/`.

## `niche_examples/`

The niche example regions shown in Fig. 5, chosen by fixed rules. Produced by `pipeline/cell_cell_interactions/scripts/`.

`MANIFEST.tsv` gives the size, SHA-256 and the path in the project tree of every file.
