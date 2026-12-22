#!/usr/bin/env python3
"""Receiver-defined, unique-nearest sender pseudobulks of MES-like and AC-like malignant cells around TGFBI-high / -low macrophages.
Receivers: per ROI, macrophage-like cells split by TGFBI ln(1 + CP10k) at the 1/3 and 2/3 quantiles (low / middle / high).  Matched groups:
within quintile bins of the depth excluding TGFBI, equal numbers of high and low cells drawn at random (seed 20261018).  A ROI is eligible
with >= 30 macrophages and >= 10 matched cells per group.
Senders: each MES-like / AC-like malignant cell is assigned to its nearest macrophage (exact ties: lowest cell ID) and used if within 50 um;
a ROI x state x group pseudobulk needs >= 10 senders per group.  Variants: matched (primary), unmatched_all, unmatched_common (unmatched
groups in the ROIs used by the matched variant).  Matched macrophage pseudobulks and a descriptive source background (per ROI and cell
type) are also written.  Output: output/v1/prepared/ (refuses to overwrite)."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
INPUT = ROOT / 'gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad'
OUT = BASE / 'output/v1/prepared'
OUT.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(20261018)
a = ad.read_h5ad(INPUT)
X = a.layers['counts'].tocsr().astype(np.int64)
assert np.array_equal(X.data, a.layers['counts'].tocsr().data)
o = a.obs.copy()
for c in ['sample', 'patient', 'annotation', 'call', 'state', 'unit']:
    o[c] = o[c].astype(str)
o['cell_id'] = o.index.astype(str)
o['idx'] = np.arange(len(o))
o['total'] = np.asarray(X.sum(axis=1)).ravel()
tg = a.var_names.get_loc('TGFBI')
o['tg_count'] = X[:, tg].toarray().ravel()
o['depth_ex_tgfbi'] = o.total - o.tg_count
o['tg_expr'] = np.log1p(o.tg_count / o.total * 1e4)
thresholds, receivers, links, validations = [], [], [], []

for roi, roi_cells in o.groupby('sample', sort=True):
    mac = roi_cells[roi_cells.annotation == 'macrophage-like'].sort_index().copy()
    if not len(mac):
        continue
    q1, q2 = mac.tg_expr.quantile([1/3, 2/3])
    mac['group_raw'] = 'middle'
    mac.loc[mac.tg_expr <= q1, 'group_raw'] = 'low'
    mac.loc[(mac.tg_expr >= q2) & (mac.tg_expr > q1), 'group_raw'] = 'high'
    # Quantile cut points preserve equal depth values; repeated cut points collapse.
    cuts = np.unique(mac.depth_ex_tgfbi.quantile([.2, .4, .6, .8]).to_numpy())
    mac['depth_bin'] = np.searchsorted(cuts, mac.depth_ex_tgfbi, side='left')
    mac['group_matched'] = 'unused'
    for _, b in mac.groupby('depth_bin', sort=True):
        hi = b.index[b.group_raw == 'high'].to_numpy()
        lo = b.index[b.group_raw == 'low'].to_numpy()
        n = min(len(hi), len(lo))
        for ids, group in [(hi, 'high'), (lo, 'low')]:
            if n:
                mac.loc[rng.choice(ids, n, replace=False), 'group_matched'] = group
    eligible = len(mac) >= 30 and min((mac.group_matched == 'high').sum(),
                                     (mac.group_matched == 'low').sum()) >= 10
    mac['eligible_roi'] = eligible
    receivers.append(mac)
    for variant, col in [('raw', 'group_raw'), ('matched', 'group_matched')]:
        for g in ['high', 'low']:
            m = mac[mac[col] == g]
            thresholds.append(dict(roi=roi, patient=mac.patient.iloc[0], variant=variant,
                group=g, n_mac_total=len(mac), n_mac=len(m), q1=q1, q2=q2,
                eligible_roi=eligible, median_depth_ex_tgfbi=m.depth_ex_tgfbi.median(),
                mean_depth_ex_tgfbi=m.depth_ex_tgfbi.mean(), median_tgfbi=m.tg_expr.median()))
    src = roi_cells[(roi_cells.call == 'malignant') & roi_cells.state.isin(['MES-like', 'AC-like'])].copy()
    if src.empty:
        continue
    xy = mac[['x_centroid', 'y_centroid']].to_numpy(dtype=float)
    sxy = src[['x_centroid', 'y_centroid']].to_numpy(dtype=float)
    tree = cKDTree(xy)
    d, j = tree.query(sxy)
    # Exact ties use lexicographic cell ID (mac has sorted index).
    if len(mac) > 1:
        dd, jj = tree.query(sxy, k=2)
        for i in np.flatnonzero(dd[:, 0] == dd[:, 1]):
            pool = tree.query_ball_point(sxy[i], np.nextafter(d[i], np.inf))
            ds = np.linalg.norm(xy[pool] - sxy[i], axis=1)
            j[i] = min(np.array(pool)[ds == ds.min()])
    src['receiver_id'] = mac.index.to_numpy()[j]
    src['distance_um'] = d
    src['group_raw'] = mac.group_raw.to_numpy()[j]
    src['group_matched'] = mac.group_matched.to_numpy()[j]
    src['eligible_roi'] = eligible
    src['in_radius'] = d <= 50
    links.append(src)
    # Independent brute force closest receiver check (all ROI macrophages).
    for i in np.linspace(0, len(src)-1, min(20, len(src)), dtype=int):
        direct = np.sqrt(((xy - sxy[i])**2).sum(axis=1))
        assert np.isclose(direct.min(), d[i], rtol=0, atol=1e-10)
        assert np.flatnonzero(direct == direct.min())[0] == j[i]
        validations.append(dict(roi=roi, sender_id=src.index[i], error=abs(direct.min()-d[i])))

rec = pd.concat(receivers)
lnk = pd.concat(links)
assert rec.index.is_unique and lnk.index.is_unique
pd.DataFrame(thresholds).to_csv(OUT/'receiver_thresholds_depth.tsv', sep='\t', index=False)
rec.to_csv(OUT/'receivers.tsv.gz', sep='\t', index=False)
lnk.to_csv(OUT/'sender_mapping.tsv.gz', sep='\t', index=False)
pd.DataFrame(validations).to_csv(OUT/'distance_checks.tsv', sep='\t', index=False)

samples, count_vectors, support, units = [], [], [], []
primary_rois = {}
for variant in ['matched', 'unmatched_all', 'unmatched_common']:
    group_col = 'group_matched' if variant == 'matched' else 'group_raw'
    for state in ['MES-like', 'AC-like']:
        primary_rois.setdefault(state, [])
        for roi, s in lnk[lnk.state == state].groupby('sample', sort=True):
            s = s[s.in_radius & s[group_col].isin(['high', 'low'])]
            ns = {g: int((s[group_col] == g).sum()) for g in ['high', 'low']}
            roi_ok = bool(rec.loc[rec['sample'] == roi, 'eligible_roi'].iloc[0])
            eligible = roi_ok and min(ns.values()) >= 10
            if variant == 'unmatched_common':
                eligible &= roi in primary_rois[state]
            support.append(dict(variant=variant, state=state, roi=roi,
                patient=o.loc[o['sample'] == roi, 'patient'].iloc[0],
                n_high=ns['high'], n_low=ns['low'], eligible=eligible, receiver_roi_ok=roi_ok))
            if not eligible:
                continue
            if variant == 'matched':
                primary_rois[state].append(roi)
            for g in ['high', 'low']:
                sub = s[s[group_col] == g]
                sid = f'{variant}__{state}__{roi}__{g}'
                v = np.asarray(X[sub.idx.to_numpy()].sum(axis=0)).ravel()
                assert v.sum() == sub.total.sum()
                samples.append(dict(sample_id=sid, variant=variant, state=state, roi=roi,
                    patient=sub.patient.iloc[0], condition=g, n_cells=len(sub),
                    n_receivers=sub.receiver_id.nunique(), median_distance_um=sub.distance_um.median(),
                    median_sender_counts=sub.total.median()))
                count_vectors.append(v)
                for unit, u in sub.groupby('unit'):
                    units.append(dict(sample_id=sid, unit=unit, n_cells=len(u), fraction=len(u)/len(sub)))

for roi, mac in rec[rec.eligible_roi].groupby('sample', sort=True):
    for g in ['high', 'low']:
        sub = mac[mac.group_matched == g]
        sid = f'matched__macrophage-like__{roi}__{g}'
        samples.append(dict(sample_id=sid, variant='matched', state='macrophage-like', roi=roi,
            patient=sub.patient.iloc[0], condition=g, n_cells=len(sub), n_receivers=len(sub),
            median_distance_um=0, median_sender_counts=sub.total.median()))
        v = np.asarray(X[sub.idx.to_numpy()].sum(axis=0)).ravel()
        assert v.sum() == sub.total.sum()
        count_vectors.append(v)

samples = pd.DataFrame(samples)
assert samples.sample_id.is_unique
samples.to_csv(OUT/'samples.tsv', sep='\t', index=False)
pd.DataFrame(np.asarray(count_vectors).T, index=a.var_names, columns=samples.sample_id).to_csv(OUT/'counts.csv')
pd.DataFrame(support).to_csv(OUT/'support.tsv', sep='\t', index=False)
pd.DataFrame(units).to_csv(OUT/'sender_units.tsv', sep='\t', index=False)
lnk[lnk.in_radius].groupby(['sample','receiver_id','state','group_matched'], observed=True).size().rename('n_senders').reset_index().to_csv(OUT/'receiver_sender_counts.tsv', sep='\t', index=False)

# Descriptive source background: ROI/type totals and cell-level mean transforms.
profiles = []
types = ['MES-like','AC-like','macrophage-like','microglia-like','vascular','fibroblast-like']
for (roi, typ), s in o[o.annotation.isin(types)].groupby(['sample','annotation'], observed=True):
    m = X[s.idx.to_numpy()].toarray().astype(float)
    cp = m/s.total.to_numpy()[:, None]*1e4
    profiles.append(pd.DataFrame(dict(roi=roi, patient=s.patient.iloc[0], celltype=typ,
        gene=a.var_names, n_cells=len(s), counts=m.sum(axis=0),
        pooled_cp10k=m.sum(axis=0)/m.sum()*1e4,
        mean_cp10k=cp.mean(axis=0), mean_log1p_cp10k=np.log1p(cp).mean(axis=0),
        detected_fraction=(m>0).mean(axis=0))))
pd.concat(profiles).to_csv(OUT/'source_background.tsv.gz', sep='\t', index=False)

def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20), b''): h.update(b)
    return h.hexdigest()
manifest = dict(input=str(INPUT), input_sha256=sha(INPUT), seed=20261018,
    script_sha256=sha(Path(__file__)),
    n_cells=len(o), n_macrophages=len(rec), n_senders=len(lnk),
    n_brute_force_checks=len(validations), primary_rois=primary_rois,
    output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
(OUT/'PREPARED.json').write_text(json.dumps(manifest, indent=2))
print(samples.groupby(['variant','state']).agg(n_rois=('roi','nunique'),
    n_patients=('patient','nunique'), n_cells=('n_cells','sum')).to_string())
