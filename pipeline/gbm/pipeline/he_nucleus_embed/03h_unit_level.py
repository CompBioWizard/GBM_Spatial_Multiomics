"""Unit-level summary of the binary B2 readout: labels are assigned per whole cluster / sub-cluster, so each unit is counted once.
Inputs: 03c binary_pieces.tsv (anchors from other patients) and 03d binary_all_anchors_pieces.tsv (all patients).  Unit score = cell-weighted mean
of the B2 scores of its pieces (unit x ROI, ROI-centred, references as in 03c / 03d); malignant if > 0.  Units grouped by the region holding most of
their cells (all non-QC cells of the unit; display only).  Units without any piece of >= 20 embedded cells are not scored.
Output: output/analysis_v1/unit_level_other_anchors.tsv, unit_level_all_anchors.tsv, unit_level_summary.tsv"""
import os
import pandas as pd, numpy as np, anndata as ad
o = ad.read_h5ad(os.environ.get('GBM_ROOT', '<PROJECT_ROOT>') + '/gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad', backed='r').obs[['unit','call','region']].astype(str)
units_all = o[o.call != 'Low-RNA (QC)'].groupby('unit').agg(call=('call', lambda s: s.mode().iloc[0]), cells=('call','size'), core_share=('region', lambda s: (s=='Core').mean()))
res = []
for name, f in (("pre-specified anchors (other patients)", "binary_pieces.tsv"), ("all-patient anchors", "binary_all_anchors_pieces.tsv")):
    T = pd.read_csv(f'output/analysis_v1/{f}', sep='\t').dropna(subset=['B2'])
    U = T.groupby('unit').apply(lambda d: pd.Series({'B2_unit': np.average(d.B2, weights=d.cells), 'pieces': len(d), 'cells_scored': d.cells.sum(),
        'pieces_agree': (np.where(d.call=='malignant', d.B2>0, d.B2<=0)).mean(), 'is_anchor': d.is_anchor.any()}), include_groups=False).join(units_all)
    U['main_region'] = np.where(U.core_share >= 0.5, 'Core-dominant', 'Edge-dominant')
    U['correct'] = np.where(U.call=='malignant', U.B2_unit > 0, U.B2_unit <= 0)
    for sub, d in (("all units", U), ("non-anchor units", U[~U.is_anchor.astype(bool)])):
        for reg in ("all", "Core-dominant", "Edge-dominant"):
            x = d if reg == "all" else d[d.main_region == reg]; m, n = x[x.call=='malignant'], x[x.call!='malignant']
            res.append({'anchors': name, 'units': sub, 'region': reg, 'n_mal': len(m), 'n_nonmal': len(n), 'malignant_ok': 100*m.correct.mean(), 'nonmal_ok': 100*n.correct.mean(),
                        'balanced': 50*(m.correct.mean()+n.correct.mean()), 'cells_malignant_ok': 100*m.cells[m.correct].sum()/m.cells.sum(), 'cells_nonmal_ok': 100*n.cells[n.correct].sum()/n.cells.sum()})
    U.to_csv(f"output/analysis_v1/unit_level_{'other' if 'other' in name else 'all'}_anchors.tsv", sep='\t', float_format='%.4f')
    print(name, ': units scored', len(U), 'of', len(units_all))
R = pd.DataFrame(res); R.to_csv('output/analysis_v1/unit_level_summary.tsv', sep='\t', index=False, float_format='%.1f'); print(R.round(0).to_string(index=False))
