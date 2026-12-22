"""Step 1 (rules in common.py): pseudobulk for (a) within-cancer paired Core vs Edge and (b) between-cancer per region; expression tables for spill flags.
Outputs: output/within/<cancer>/<variant>/{pb/, pb_overview.tsv, inputs_manifest.json}, output/within/<cancer>/celltype_expression.tsv,
         output/cross/<variant>/<region>_<group>/{samples.csv, counts.csv}, output/cross/overview.tsv"""
import json, shutil
import numpy as np, pandas as pd
from common import HERE, H5, GROUPS, VARIANTS, MYELOID, fname, load, mask
OUT = HERE / "output"; shutil.rmtree(OUT, ignore_errors=True)
data = {c: load(c) for c in H5}; genes = data["GBM"][1]; assert all(d[1] == genes for d in data.values())
for c, (cells, _, C) in data.items():
    tested = set()
    for v, (mc, mp) in VARIANTS.items():
        O = OUT / "within" / c / v; (O / "pb").mkdir(parents=True); (O / "inputs_manifest.json").write_text(json.dumps({"h5ad": str(H5[c]), "min_cells": mc, "min_pairs": mp}))
        rows = []
        for g in GROUPS:
            m = mask(cells, g)
            if not m.any() or (v == "relaxed" and g in tested): continue
            ct = pd.crosstab(cells.patient[m], cells.region[m]).reindex(columns=["Core", "Edge"], fill_value=0)
            pts = sorted(ct.index[(ct.Core >= mc) & (ct.Edge >= mc)]); ok = len(pts) >= mp
            if v == "main" and ok: tested.add(g)
            rows.append({"group": g, "file": fname(g), "n_cells_total": int(m.sum()), "n_pairs": len(pts), "patients": ",".join(pts), "tested": ok})
            if not ok: continue
            S, Mw = [], []
            for p in pts:
                for r in ["Core", "Edge"]:
                    mm = m & (cells.patient.values == p) & (cells.region.values == r)
                    S.append({"patient": p, "region": r, "n_cells": int(mm.sum()), "sample": f"{p}_{r}"}); Mw.append(np.asarray(C[mm].sum(0)).ravel())
            pd.DataFrame(S).to_csv(O / "pb" / f"{fname(g)}_samples.csv", index=False)
            pd.DataFrame(np.array(Mw).T, index=genes, columns=[s["sample"] for s in S]).to_csv(O / "pb" / f"{fname(g)}_counts.csv")
        P = pd.DataFrame(rows); P.to_csv(O / "pb_overview.tsv", sep="\t", index=False); print(f"[{c} {v}]\n" + P.drop(columns="file").to_string(index=False))
    types = sorted(set(cells.type)); E = {}
    for t in types + ["Myeloid_all"]:
        w = np.asarray(C[mask(cells, t) if t == "Myeloid_all" else (cells.type.values == t)].sum(0)).ravel(); E[t] = w / w.sum() * 1000
    pd.DataFrame(E, index=genes).to_csv(OUT / "within" / c / "celltype_expression.tsv", sep="\t", float_format="%.5g")
# between cancers
recs = []; mats = {}
for c, (cells, _, C) in data.items():
    for g in GROUPS:
        m = mask(cells, g)
        if not m.any(): continue
        for (p, r), q in cells[m].groupby(["patient", "region"]):
            mm = m & (cells.patient.values == p) & (cells.region.values == r)
            recs.append({"cancer": c, "patient": p, "region": r, "group": g, "n_cells": int(mm.sum()), "sample": f"{p}_{r}"}); mats[(c, p, r, g)] = np.asarray(C[mm].sum(0)).ravel()
R = pd.DataFrame(recs); ov = []
for v, (mc, mp) in VARIANTS.items():
    for reg in ["Core", "Edge"]:
        for g in ["Myeloid_all", "macrophage-like", "microglia-like"]:
            q = R[(R.region == reg) & (R.group == g) & (R.n_cells >= mc)]; ok = [c for c in H5 if (q.cancer == c).sum() >= mp]
            qm = R[(R.region == reg) & (R.group == g) & (R.n_cells >= 20)]; main_ok = [c for c in H5 if (qm.cancer == c).sum() >= 3]
            if v == "relaxed" and set(ok) <= set(main_ok): ok = []
            ov.append({"variant": v, "region": reg, "group": g, **{f"n_{c}": int((q.cancer == c).sum()) for c in H5}, "cancers": ",".join(ok), "tested": len(ok) >= 2,
                       "new_vs_main": ",".join(sorted(set(ok) - set(main_ok))) if v == "relaxed" else ""})
            if len(ok) < 2: continue
            q = q[q.cancer.isin(ok)]; d = OUT / "cross" / v / f"{reg}_{fname(g)}"; d.mkdir(parents=True)
            q[["sample", "cancer", "patient", "region", "n_cells"]].to_csv(d / "samples.csv", index=False)
            pd.DataFrame(np.array([mats[(r.cancer, r.patient, r.region, g)] for r in q.itertuples()]).T, index=genes, columns=q["sample"]).to_csv(d / "counts.csv")
O = pd.DataFrame(ov); O.to_csv(OUT / "cross" / "overview.tsv", sep="\t", index=False); print("\n[between cancers]\n" + O.to_string(index=False))
# sanity: one pseudobulk equals a direct sum
cells, _, C = data["GBM"]; mm = cells.type.isin(MYELOID).values & (cells.patient.values == "GBM7") & (cells.region.values == "Core")
f = pd.read_csv(OUT / "within/GBM/main/pb/Myeloid_all_counts.csv", index_col=0)["GBM7_Core"].to_numpy()
assert np.array_equal(f, np.asarray(C[mm].sum(0)).ravel()); print("sanity check passed (GBM7 Core Myeloid_all)")
