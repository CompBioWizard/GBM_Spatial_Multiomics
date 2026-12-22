#!/usr/bin/env python3
"""Fig 6 g.1 in DESeq2: per-patient pseudobulk of the matched MES-like source cells next to TGFBI-high / -low macrophages,
summed over the patient's ROIs from the ROI x group pseudobulks (output/v1/prepared/counts.csv).  Output: output/v1/deseq2_mes/pb/ (refuses to overwrite)."""
from pathlib import Path
import hashlib, json
import pandas as pd
B = Path(__file__).resolve().parent; PR = B / "output/v1/prepared"; OUT = B / "output/v1/deseq2_mes"; (OUT / "pb").mkdir(parents=True, exist_ok=False)
S = pd.read_csv(PR / "samples.tsv", sep="\t"); S = S[(S.variant == "matched") & (S.state == "MES-like")].copy()
C = pd.read_csv(PR / "counts.csv", index_col=0)[S.sample_id]
assert S.roi.nunique() == 7 and S.patient.nunique() == 6 and len(S) == 14
S[["roi", "patient", "condition", "n_cells"]].pivot_table(index=["patient", "roi"], columns="condition", values="n_cells").to_csv(OUT / "cells_per_roi.tsv", sep="\t")
cols, rows = [], []
for p, q in S.groupby("patient"):
    for g in ["low", "high"]:
        ids = q[q.condition == g].sample_id; cols.append(C[ids].sum(axis=1))
        rows.append(dict(sample=f"{p}__{g}", patient=p, group=g, n_cells=int(q[q.condition == g].n_cells.sum()), rois=";".join(sorted(q.roi.unique()))))
M = pd.concat(cols, axis=1); M.columns = [r["sample"] for r in rows]; M.index.name = "gene"
M.to_csv(OUT / "pb/counts.csv"); T = pd.DataFrame(rows); T.to_csv(OUT / "pb/samples.csv", index=False); print(T.to_string(index=False))
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
json.dump({"inputs": {str(f): sha(f) for f in [PR / "counts.csv", PR / "samples.tsv", Path(__file__)]}}, open(OUT / "PREPARED.json", "w"), indent=1)
