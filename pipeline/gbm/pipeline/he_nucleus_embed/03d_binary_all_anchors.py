"""Post hoc variant of 03c_binary.py with anchors from all patients: the binary readouts B1 / B2 / B3 and the per-lineage call use the anchors of
the same region from ALL patients, own ROI included (the embedding is ROI-centred).  Each anchor piece's centroid is recomputed without the cells
of the scored piece's unit (>= 20 cells left, else that anchor piece is dropped for this piece), so a unit is never compared with itself.
B3 cut-off: anchor pieces' own scores computed the same way (all patients), midpoint of the malignant / non-malignant anchor medians of the region.
Also reported: the 03c (other patients) result for the same pieces and how many piece calls change.
Output: output/analysis_v1/binary_all_anchors.tsv, binary_all_anchors_pieces.tsv"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
src = (HERE / "03_pairwise_lineage.py").read_text().split("units = o.unit.values")[0].replace('assert not OUT.exists(), "output exists: bump the version"', "pass")
exec(compile(src, "03_pairwise_lineage.py", "exec"))
P, A = build(np.ones(len(o), bool)); X = XN; units = o.unit.values
anchor_cells = o.anchor.notna().values; P["is_anchor"] = [anchor_cells[i].mean() >= 0.5 for i in P.idx]
Cp = nrm(np.stack([X[i].mean(0) for i in P.idx])); rows = []
for i, p in P.iterrows():
    ok = A.region.values == p.region; cents = {}
    for k in np.flatnonzero(ok):
        ii = A.idx.iloc[k]; ii = ii[units[ii] != p.unit]
        if len(ii) >= MIN: cents.setdefault(A.group.iloc[k], []).append(nrm(X[ii].mean(0)))
    r = {"unit": p.unit, "roi": p.roi, "patient": p.patient, "region": p.region, "call": p.call, "lineage": p.group, "is_anchor": p.is_anchor, "cells": len(p.idx)}
    if "tumour" in cents and len(cents) > 1:
        ct = float(Cp[i] @ nrm(np.sum(cents["tumour"], 0))); nt = [v for g, vs in cents.items() if g != "tumour" for v in vs]
        gc = {g: nrm(np.sum(vs, 0)) for g, vs in cents.items() if g != "tumour"}
        r.update({"cos_tumour": ct, **{f"cos_{g}": float(Cp[i] @ v) for g, v in gc.items()}, "B1": ct - float(Cp[i] @ nrm(np.sum(nt, 0))),
                  "B2": ct - float(Cp[i] @ nrm(np.sum(list(gc.values()), 0))), "B3_score": ct - max(float(Cp[i] @ v) for v in gc.values())})
    rows.append(r)
T = pd.DataFrame(rows)
thr = {reg: (T[(T.region == reg) & T.is_anchor & (T.call == "malignant")].B3_score.median() + T[(T.region == reg) & T.is_anchor & (T.call != "malignant")].B3_score.median()) / 2 for reg in ("Core", "Edge")}
T["B3"] = T.B3_score - T.region.map(thr)
T["own_lineage_vs_tumour"] = [(r[f"cos_{r.lineage}"] > r.cos_tumour) if (r.call != "malignant" and f"cos_{r.lineage}" in T and pd.notna(r.get(f"cos_{r.lineage}"))) else np.nan for _, r in T.iterrows()]
old = pd.read_csv(HERE / "output/analysis_v1/binary_pieces.tsv", sep="\t").set_index(["unit", "roi"])
S = []
for rule in ("B1", "B2", "B3"):
    for reg in ("Core", "Edge"):
        for sub, msk in (("all pieces", np.ones(len(T), bool)), ("non-anchor pieces", ~T.is_anchor.values)):
            if rule == "B3" and sub == "all pieces": continue
            d = T[(T.region == reg) & msk & T[rule].notna()]; m, n = d[d.call == "malignant"], d[d.call != "malignant"]
            pm, pn = 100 * (m[rule] > 0).mean(), 100 * (n[rule] <= 0).mean()
            prev = old.reindex(list(zip(d.unit, d.roi)))[rule].values; changed = int(np.nansum((prev > 0) != (d[rule].values > 0)))
            S.append({"rule": rule, "region": reg, "pieces": sub, "n_mal": len(m), "n_nonmal": len(n), "malignant_ok": pm, "nonmal_ok": pn, "balanced": (pm + pn) / 2,
                      "cells_malignant_ok": 100 * m.cells[m[rule] > 0].sum() / m.cells.sum(), "cells_nonmal_ok": 100 * n.cells[n[rule] <= 0].sum() / n.cells.sum(),
                      "calls_changed_vs_other_patients": changed})
S = pd.DataFrame(S); S.to_csv(HERE / "output/analysis_v1/binary_all_anchors.tsv", sep="\t", index=False, float_format="%.1f")
T.to_csv(HERE / "output/analysis_v1/binary_all_anchors_pieces.tsv", sep="\t", index=False, float_format="%.4f")
pd.set_option("display.width", 230); print(S.round(0).to_string(index=False))
nm = T[T.call != "malignant"]; print("non-malignant pieces closer to own lineage than tumour:", nm.groupby("region").own_lineage_vs_tumour.agg(lambda s: f"{100 * pd.to_numeric(s, errors='coerce').mean():.0f}% of {pd.to_numeric(s, errors='coerce').notna().sum()}").to_string())
