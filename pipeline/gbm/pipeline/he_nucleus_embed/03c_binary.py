"""Post hoc binary malignant / non-malignant readouts of the nucleus-only embedding (only malignant vs non-malignant is judged, not the lineage label).
Same embedding, pieces, anchors and references as 03_pairwise_lineage.py (nucleus-only + ROI-centred; anchor pieces of the same region from other
patients).  A strict rule (tumour must beat every non-tumour lineage) is biased against the tumour side (best of 4 vs 1), so symmetric rules are used:
  B1 pooled       one non-tumour centroid = normalised sum of all non-tumour anchor-piece centroids; tumour if closer to the tumour group
  B2 balanced     one non-tumour centroid = normalised sum of the four lineage-group centroids (each lineage weighted equally)
  B3 calibrated   score = cos(tumour) - max cos(non-tumour lineage groups); cut-off = midpoint of the median scores of the malignant and of the
                  non-malignant ANCHOR pieces from other patients of the same region (anchors only; evaluated on non-anchor pieces)
Reported per region: malignant pieces correct, non-malignant pieces correct, balanced; all pieces and non-anchor pieces.
Output: output/analysis_v1/binary.tsv, binary_pieces.tsv"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
src = (HERE / "03_pairwise_lineage.py").read_text().split("units = o.unit.values")[0].replace('assert not OUT.exists(), "output exists: bump the version"', "pass")
exec(compile(src, "03_pairwise_lineage.py", "exec"))
P, A = build(np.ones(len(o), bool)); X = XN
anchor_cells = o.anchor.notna().values; P["is_anchor"] = [anchor_cells[i].mean() >= 0.5 for i in P.idx]
Cp = nrm(np.stack([X[i].mean(0) for i in P.idx])); Ca = nrm(np.stack([X[i].mean(0) for i in A.idx]))
rows = []
for i, p in P.iterrows():
    ok = (A.region.values == p.region) & (A.patient.values != p.patient); t = ok & (A.group.values == "tumour"); n = ok & (A.group.values != "tumour")
    r = {"unit": p.unit, "roi": p.roi, "patient": p.patient, "region": p.region, "call": p.call, "lineage": p.group, "is_anchor": p.is_anchor, "cells": len(p.idx)}
    if t.any() and n.any():
        ct = float(Cp[i] @ nrm(Ca[t].sum(0))); r["B1"] = ct - float(Cp[i] @ nrm(Ca[n].sum(0)))
        gc = [nrm(Ca[ok & (A.group.values == g)].sum(0)) for g in LS if (ok & (A.group.values == g)).any()]
        r["B2"] = ct - float(Cp[i] @ nrm(np.sum(gc, 0))); r["B3_score"] = ct - max(float(Cp[i] @ v) for v in gc)
    rows.append(r)
T = pd.DataFrame(rows)
thr = []
for p in T.itertuples():
    a = T[(T.region == p.region) & (T.patient != p.patient) & T.is_anchor]
    thr.append((a[a.call == "malignant"].B3_score.median() + a[a.call != "malignant"].B3_score.median()) / 2)
T["B3"] = T.B3_score - np.array(thr); T.to_csv(HERE / "output/analysis_v1/binary_pieces.tsv", sep="\t", index=False, float_format="%.4f")
S = []
for rule in ("B1", "B2", "B3"):
    for reg in ("Core", "Edge"):
        for sub, msk in (("all pieces", np.ones(len(T), bool)), ("non-anchor pieces", ~T.is_anchor.values)):
            if rule == "B3" and sub == "all pieces": continue
            d = T[(T.region == reg) & msk & T[rule].notna()]; m, n = d[d.call == "malignant"], d[d.call != "malignant"]
            pm, pn = 100 * (m[rule] > 0).mean(), 100 * (n[rule] <= 0).mean()
            S.append({"rule": rule, "region": reg, "pieces": sub, "n_mal": len(m), "n_nonmal": len(n), "malignant_ok": pm, "nonmal_ok": pn, "balanced": (pm + pn) / 2,
                      "cells_malignant_ok": 100 * m.cells[m[rule] > 0].sum() / m.cells.sum(), "cells_nonmal_ok": 100 * n.cells[n[rule] <= 0].sum() / n.cells.sum()})
S = pd.DataFrame(S); S.to_csv(HERE / "output/analysis_v1/binary.tsv", sep="\t", index=False, float_format="%.1f")
pd.set_option("display.width", 220); print(S.round(0).to_string(index=False))
