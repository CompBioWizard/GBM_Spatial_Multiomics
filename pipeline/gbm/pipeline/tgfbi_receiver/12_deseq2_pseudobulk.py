#!/usr/bin/env python3
"""Fig 6 f in DESeq2: per-patient pseudobulk of the matched TGFBI-high / -low macrophages of main analysis A, summed over
the patient's ROIs from the ROI x group pseudobulks (output/v1/prepared/counts.csv, A__<ROI>__high/low); TGFBI row removed.
Output: output/v1/deseq2_main/pb/ (refuses to overwrite)."""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
B = Path(__file__).resolve().parent; PR = B / "output/v1/prepared"; OUT = B / "output/v1/deseq2_main"; (OUT / "pb").mkdir(parents=True, exist_ok=False)
S = pd.read_csv(PR / "samples.tsv", sep="\t"); S = S[S.analysis == "A_main"].copy()
C = pd.read_csv(PR / "counts.csv", index_col=0)[S.sample_id]
assert len(S) == 24 and S.roi.nunique() == 12 and S.patient.nunique() == 8
w = S.pivot_table(index="roi", columns="condition", values="n_cells"); assert (w.high == w.low).all()   # matched: equal cells per ROI
assert int(S[S.condition == "high"].n_cells.sum()) == 1748
cols, rows = [], []
for p, q in S.groupby("patient"):
    for g in ["low", "high"]:
        ids = q[q.condition == g].sample_id; cols.append(C[ids].sum(axis=1))
        rows.append(dict(sample=f"{p}__{g}", patient=p, group=g, n_cells=int(q[q.condition == g].n_cells.sum()), rois=";".join(sorted(q.roi.unique()))))
M = pd.concat(cols, axis=1); M.columns = [r["sample"] for r in rows]
assert "TGFBI" in M.index; M = M.drop(index="TGFBI")   # TGFBI defines the groups: excluded from testing and size factors
M.to_csv(OUT / "pb/counts.csv"); T = pd.DataFrame(rows); T.to_csv(OUT / "pb/samples.csv", index=False); print(T.to_string(index=False))
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
json.dump({"inputs": {str(f): sha(f) for f in [PR / "counts.csv", PR / "samples.tsv", Path(__file__)]}}, open(OUT / "PREPARED.json", "w"), indent=1)
