#!/usr/bin/env python3
"""Patient-held-out MSI screening of Ki67-high GBM ROIs.

Rules fixed before running: 9 patients / 18 ROIs; Ki67-high = Ki67 >=10%;
both ROIs of a patient are left out together.
Primary pipeline: training-only split-half rho>=.8, choose the single peak
with highest positive-direction training AUC (ties: lower m/z).
Common held-out score = percentile among training signals, NOT a probability.
Classification cutoff = maximum training Youden J; ties: middle cutoff (upper
middle when even). No hyperparameter tuning. Fixed GSH/taurine are explicitly
post-selection follow-ups, not independently validated biomarkers.
Whole-patient binary-label pair permutations are exhaustively enumerated;
the entire selection and cutoff pipeline is rerun for each assignment.
The latest decoded MSI data and tissue-threshold Ki67
(multimodal_integration/00_prepare/output) are primary; the earlier cached
inputs (msi_v1_prep, msi_v4_core_level) are a pre-specified sensitivity
analysis. A global-brightness baseline averages per-peak training
percentiles, avoiding ratios of intensities across different m/z.
"""
from pathlib import Path
import datetime
import hashlib
import json
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "imc_xenium_proliferation/output"
PREP = ROOT / "multimodal_integration/00_prepare/output"
OUT = BASE / "msi_v12_patient_holdout"
MODELS = ["training_selected_peak", "fixed_glutathione", "fixed_taurine", "global_brightness"]
FIXED = {"fixed_glutathione": 306.0767, "fixed_taurine": 124.0081}
INPUTS = []


def read_table(path, **kwargs):
    INPUTS.append(Path(path))
    return pd.read_csv(path, sep="\t", **kwargs)


def half_corr(a, b):
    a = rankdata(a, axis=0); b = rankdata(b, axis=0)
    a -= a.mean(0); b -= b.mean(0)
    den = np.sqrt((a*a).sum(0) * (b*b).sum(0))
    return np.divide((a*b).sum(0), den, out=np.full(a.shape[1], np.nan), where=den>0)


def load_version(version, cores):
    if version == "latest":
        means = read_table(PREP / "msi/metabolite_core_means.tsv", index_col=0).loc[cores]
        ann = read_table(PREP / "msi/metabolite_annotation.tsv")
        recheck = read_table(PREP / "imc/recheck_old_values.tsv", index_col=0).loc[cores]
        ki = recheck.new_ki67_pct.to_numpy()
        lockpath = PREP / "MAPPING_LOCK.json"
        INPUTS.extend([lockpath, PREP / "msi_mapping.tsv"])
        lock = json.loads(lockpath.read_text())
        assert lock["status"] == "LOCKED"
        assert hashlib.sha256((PREP / "msi_mapping.tsv").read_bytes()).hexdigest() == lock["mapping_tsv_sha256"]
    else:
        means = read_table(BASE / "msi_v4_core_level/msi_core_means.tsv.gz", index_col=0).loc[cores]
        ann = read_table(BASE / "msi_v1_prep/metabolites.tsv")
        ki = read_table(BASE / "msi_v4_core_level/cores.tsv", index_col=0).loc[cores].imc_ki67pos_pct.to_numpy()
    assert np.allclose(means.columns.astype(float), ann.mz, atol=1e-6)
    halves = [[], []]
    recovered_means = []
    for c in cores:
        path = (PREP / f"msi/metabolite/{c}.npz" if version == "latest" else BASE / f"msi_v1_prep/{c}.npz")
        INPUTS.append(path)
        z = np.load(path); vals = z["vals"].astype(float)
        if version == "latest":
            inner = z["edge_um"] >= 60
            byx = np.floor(z["block_yx_px"] / 4).astype(int)
            check = (byx[:, 0] // 5 + byx[:, 1] // 5) % 2
        else:
            bp = z["block_px"].astype(int)
            bx = bp[:, 0] - bp[:, 0].min() + 2
            by = bp[:, 1] - bp[:, 1].min() + 2
            mask = np.zeros((by.max()+3, bx.max()+3), bool); mask[by, bx] = True
            inner = ndimage.distance_transform_edt(mask)[by, bx] * (4*5.196) >= 60
            check = (bx // 5 + by // 5) % 2
        assert inner.any()
        recovered_means.append(np.nanmean(vals[inner], axis=0))
        for h in (0, 1):
            halves[h].append(np.nanmean(vals[inner & (check == h)], axis=0))
    error = float(np.max(np.abs(np.array(recovered_means) - means.to_numpy())))
    # Latest NPZ values are float16; cached means were calculated before rounding.
    assert error < (0.0002 if version == "latest" else 1e-10), error
    x = means.to_numpy(float)
    h0, h1 = np.asarray(halves[0]), np.asarray(halves[1])
    assert np.isfinite(x).all() and np.isfinite(h0).all() and np.isfinite(h1).all()
    return x, h0, h1, ki, ann, error


def get_cutoffs(train_x, train_y):
    """Vectorized independent Youden cutoffs; shape B x n_training."""
    order = np.argsort(train_x, axis=1, kind="stable")
    xs = np.take_along_axis(train_x, order, 1)
    ys = np.take_along_axis(train_y, order, 1)
    n = xs.shape[1]
    tp = train_y.sum(1, keepdims=True) - np.column_stack([np.zeros(len(xs)), np.cumsum(ys, axis=1)])
    fp = (n-train_y.sum(1, keepdims=True)) - np.column_stack([np.zeros(len(xs)), np.cumsum(1-ys, axis=1)])
    j = tp / train_y.sum(1, keepdims=True) - fp / (n-train_y.sum(1, keepdims=True))
    candidates = np.column_stack([np.nextafter(xs[:, 0], -np.inf), (xs[:, :-1]+xs[:, 1:])/2, np.nextafter(xs[:, -1], np.inf)])
    valid = np.column_stack([np.ones(len(xs), bool), xs[:, :-1] < xs[:, 1:], np.ones(len(xs), bool)])
    j[~valid] = -np.inf
    tied = np.isclose(j, j.max(1, keepdims=True), atol=1e-12, rtol=0)
    target = tied.sum(1)//2 + 1
    position = ((tied.cumsum(1) == target[:, None]) & tied).argmax(1)
    return candidates[np.arange(len(xs)), position]


def evaluate(x, h0, h1, all_y, patients, ann, obs_index, only_patient=None):
    b, n = all_y.shape
    score = {m: np.zeros((b, n)) for m in MODELS}
    pred = {m: np.zeros((b, n), bool) for m in MODELS}
    folds, details = [], []
    for pat in np.unique(patients):
        if only_patient is not None and pat != only_patient:
            continue
        test = np.flatnonzero(patients == pat); train = np.flatnonzero(patients != pat)
        assert len(test) == 2 and len(train) == 16
        xt = x[train]; yt = all_y[:, train]
        # With 16 ROIs, rho can equal 0.8 exactly; allow only roundoff tolerance.
        rel = half_corr(h0[train], h1[train]); eligible = np.isfinite(rel) & (rel >= .8-1e-12)
        assert eligible.any()
        ranks = rankdata(xt, axis=0)
        nh = yt.sum(1, keepdims=True); nl = len(train)-nh
        auc = (yt @ ranks - nh*(nh+1)/2) / (nh*nl)
        selection_auc = np.where(eligible[None,:],auc,-np.inf)
        selected = np.argmax(selection_auc, axis=1)
        # Empirical percentile fitted only to training ROIs; ties get half weight.
        test_percentile = ((xt[:, None, :] < x[test][None, :, :]).sum(0) +
                           .5*(xt[:, None, :] == x[test][None, :, :]).sum(0))/len(train)
        train_brightness = ((ranks[:, eligible]-.5)/len(train)).mean(1)
        test_brightness = test_percentile[:, eligible].mean(1)
        for model in MODELS:
            if model == "global_brightness":
                tx = np.broadcast_to(train_brightness, (b, len(train)))
                vx = np.broadcast_to(test_brightness, (b, len(test)))
                # Bring this baseline to the same train-relative scale.
                s = (train_brightness[:, None] < test_brightness[None, :]).mean(0) + .5*(train_brightness[:, None] == test_brightness[None, :]).mean(0)
                score[model][:, test] = s
                js = None
            else:
                if model == "training_selected_peak":
                    js = selected
                else:
                    j = int(np.argmin(abs(ann.mz.to_numpy()-FIXED[model])))
                    assert abs(ann.mz.iloc[j]-FIXED[model]) < 1e-6
                    js = np.full(b, j)
                tx = xt[:, js].T
                vx = x[test][:, js].T
                score[model][:, test] = test_percentile[:, js].T
            cutoff = get_cutoffs(tx, yt)
            pred[model][:, test] = vx >= cutoff[:, None]
            j = int(js[obs_index]) if js is not None else None
            folds.append({"patient": pat, "model": model, "n_train": len(train), "n_high_train": int(nh[obs_index, 0]),
                          "n_eligible_train": int(eligible.sum()), "j": j, "mz": float(ann.mz.iloc[j]) if j is not None else np.nan,
                          "name": ann['name'].iloc[j] if j is not None else "mean training percentiles",
                          "training_reliability": float(rel[j]) if j is not None else np.nan,
                          "passes_training_reliability": bool(eligible[j]) if j is not None else True,
                          "cutoff": float(cutoff[obs_index]), "train_auc": float(auc[obs_index,j]) if j is not None else np.nan})
            for ti, idx in enumerate(test):
                details.append({"roi_index": int(idx), "patient": pat, "model": model, "selected_mz": float(ann.mz.iloc[j]) if j is not None else np.nan,
                                "signal": float(vx[obs_index,ti]), "cutoff": float(cutoff[obs_index]),
                                "score": float(score[model][obs_index,idx]), "prediction": bool(pred[model][obs_index,idx])})
    return score, pred, pd.DataFrame(folds), pd.DataFrame(details)


def metrics(y, score, pred):
    pos = y.astype(bool); neg = ~pos
    comparisons = (score[:, :, None] > score[:, None, :]) + .5*(score[:, :, None] == score[:, None, :])
    pairs = pos[:, :, None] & neg[:, None, :]
    auc = (comparisons*pairs).sum((1,2))/(pos.sum(1)*neg.sum(1))
    sens = (pred & pos).sum(1)/pos.sum(1)
    spec = (~pred & neg).sum(1)/neg.sum(1)
    return {"auc": auc, "balanced_accuracy": (sens+spec)/2, "sensitivity": sens, "specificity": spec,
            "accuracy": (pred == pos).mean(1)}


def bootstrap_intervals(y, score, pred):
    # Conditional descriptive cluster bootstrap of fixed OOF predictions;
    # it is NOT a refit bootstrap or a guaranteed generalization CI.
    rng = np.random.default_rng(3708)
    weights = np.repeat(rng.multinomial(9, np.full(9, 1/9), size=10000), 2, axis=1)
    a = weights*y; b = weights*(1-y)
    ok = (a.sum(1)>0) & (b.sum(1)>0); a=a[ok]; b=b[ok]
    cmp = (score[:,None]>score[None,:]) + .5*(score[:,None]==score[None,:])
    auc = np.einsum('bi,ij,bj->b',a,cmp,b)/(a.sum(1)*b.sum(1))
    ba = .5*((a*pred).sum(1)/a.sum(1)+(b*(~pred)).sum(1)/b.sum(1))
    return {"auc_boot_lo": float(np.quantile(auc,.025)), "auc_boot_hi": float(np.quantile(auc,.975)),
            "ba_boot_lo": float(np.quantile(ba,.025)), "ba_boot_hi": float(np.quantile(ba,.975))}


def verify_scalar(x, h0, h1, y, patients, ann, folds, details):
    """Independent sklearn AUC + direct threshold enumeration for observed folds."""
    from sklearn.metrics import roc_auc_score
    maxerr=0.
    for p in np.unique(patients):
        tr=patients!=p; te=np.flatnonzero(~tr)
        rel=np.array([spearmanr(h0[tr,j],h1[tr,j]).statistic for j in range(x.shape[1])])
        elig=np.flatnonzero(rel>=.8-1e-12)
        aa=np.array([roc_auc_score(y[tr],x[tr,j]) for j in elig])
        selected=int(elig[np.argmax(aa)])
        row=folds[(folds.patient==p)&(folds.model=='training_selected_peak')].iloc[0]
        # Numerical ties are resolved by lower m/z in both calculations.
        assert np.isclose(aa.max(), roc_auc_score(y[tr],x[tr,int(row.j)]))
        for model in MODELS:
            rr=folds[(folds.patient==p)&(folds.model==model)].iloc[0]
            if model=='global_brightness':
                ranks=rankdata(x[tr],axis=0)
                vals=((ranks[:,elig]-.5)/tr.sum()).mean(1)
            else:
                vals=x[tr,int(rr.j)]
            u=np.unique(vals); cuts=np.r_[np.nextafter(u[0],-np.inf),(u[:-1]+u[1:])/2,np.nextafter(u[-1],np.inf)]
            jstat=np.array([(vals[y[tr]==1]>=t).mean()-(vals[y[tr]==0]>=t).mean() for t in cuts])
            ties=cuts[np.isclose(jstat,jstat.max(),atol=1e-12,rtol=0)]
            expected=ties[len(ties)//2]
            assert np.isclose(expected,rr.cutoff,rtol=0,atol=1e-12)
            maxerr=max(maxerr,float(abs(expected-rr.cutoff)))
    return {"all_9_folds_independently_verified": True,"max_cutoff_difference":maxerr}


def main():
    assert not OUT.exists(), f"Refusing to overwrite {OUT}"
    OUT.mkdir()
    method = {"written_before_results": datetime.datetime.now().isoformat(), "threshold_ki67_pct":10,
              "fold_unit":"patient, both Core and Edge held out", "feature_direction":"higher MSI = higher proliferation",
              "selection":"training-only split-half >=0.8 (1e-12 roundoff tolerance), highest training AUC, tie lower m/z",
              "cutoff":"training Youden maximum, middle of tied candidate cutoffs", "heldout_score":"training empirical percentile; not probability",
              "primary_model":"training_selected_peak", "primary_metric":"heldout AUC, exact pair-label permutation",
              "fixed_candidates":"post-selection internal follow-up, not independent confirmation", "baseline":"mean per-peak training percentiles",
              "bootstrap":"10000 patient cluster resamples of fixed OOF predictions; descriptive conditional intervals",
              "versions":["latest","legacy"], "msi_scope":"670 metabolite peaks; no peptide/glycan expansion"}
    (OUT/'METHODS_LOCK.json').write_text(json.dumps(method,indent=2))
    oldc=read_table(BASE/'msi_v4_core_level/cores.tsv',index_col=0)
    pats=sorted({c.split('_')[0] for c in oldc.index},key=lambda p:int(p[3:]))
    cores=[f'{p}_{r}' for p in pats for r in ['Core','Edge']]
    patients=np.array([c.split('_')[0] for c in cores])
    assert len(cores)==18 and len(pats)==9
    summaries=[]; all_folds=[]; all_details=[]; nulls={}; checks={}; associations=[]
    for version in method['versions']:
        x,h0,h1,ki,ann,err=load_version(version,cores)
        y=(ki>=10).astype(int)
        assert np.array_equal(y,(oldc.loc[cores].imc_ki67pos_pct>=10).astype(int))
        patterns=tuple(2*y[::2]+y[1::2])
        assignments=np.array(sorted(set(itertools.permutations(patterns))))
        all_y=np.empty((len(assignments),18),int)
        all_y[:,::2]=assignments//2; all_y[:,1::2]=assignments%2
        obs_index=int(np.flatnonzero((all_y==y).all(1))[0])
        assert len(assignments)==1512 and np.unique(all_y,axis=0).shape[0]==1512
        print(version,'running',len(assignments),'exact label assignments',flush=True)
        scores,preds,folds,details=evaluate(x,h0,h1,all_y,patients,ann,obs_index)
        checks[version]={"mean_reconstruction_max_error":err,**verify_scalar(x,h0,h1,y,patients,ann,folds,details)}
        for model in MODELS:
            mm=metrics(all_y,scores[model],preds[model])
            row={"version":version,"model":model,"n_patients":9,"n_rois":18,"n_high_rois":int(y.sum()),"n_permutations_exact":len(all_y)}
            for metric,values in mm.items():
                row[metric]=float(values[obs_index])
                if metric in ['auc','balanced_accuracy']:
                    row[f'{metric}_exact_perm_p']=float((values>=values[obs_index]-1e-12).mean())
                    nulls[f'{version}_{model}_{metric}']=values
            row.update(bootstrap_intervals(y,scores[model][obs_index],preds[model][obs_index]))
            row.update({"true_positive":int((preds[model][obs_index]&(y==1)).sum()),"false_positive":int((preds[model][obs_index]&(y==0)).sum())})
            summaries.append(row)
        folds['version']=version
        details['version']=version; details['roi']=details.roi_index.map(dict(enumerate(cores)))
        details['ki67_pct']=details.roi_index.map(dict(enumerate(ki)))
        details['high_ki67']=details.roi_index.map(dict(enumerate(y)))
        details['correct']=details.prediction==details.high_ki67.astype(bool)
        all_folds.append(folds); all_details.append(details)
        # RNA is only a secondary regional anchor, never used in prediction.
        for name,mz in FIXED.items():
            j=int(np.argmin(abs(ann.mz.to_numpy()-mz)))
            rna=oldc.loc[cores].xen_mki67pos_malignant_pct.to_numpy()
            ok=np.isfinite(rna)
            associations.append({'version':version,'model':name,'mz':mz,'rho_imc':spearmanr(x[:,j],ki).statistic,
                                 'rho_malignant_rna':spearmanr(x[ok,j],rna[ok]).statistic,'n_rna_rois':int(ok.sum())})
        pd.DataFrame(x,index=cores,columns=ann.mz).to_csv(OUT/f'inputs_{version}_msi.tsv.gz',sep='\t')
    summary=pd.DataFrame(summaries); folds=pd.concat(all_folds); details=pd.concat(all_details)
    summary.to_csv(OUT/'metrics.tsv',sep='\t',index=False)
    folds.to_csv(OUT/'folds.tsv',sep='\t',index=False)
    details.to_csv(OUT/'heldout_predictions.tsv',sep='\t',index=False)
    pd.DataFrame(associations).to_csv(OUT/'rna_associations.tsv',sep='\t',index=False)
    np.savez_compressed(OUT/'exact_permutation_metrics.npz',**nulls)
    oldc.loc[cores].to_csv(OUT/'legacy_roi_metadata.tsv',sep='\t')
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(INPUTS))}
    (OUT/'manifest.json').write_text(json.dumps({'created':datetime.datetime.now().isoformat(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'input_hashes':hashes,'checks':checks,'patient_order':pats,'notes':['MSI relative decoded signal, putative annotations','Working ROI correspondence, not independently verified metadata','Fixed-peak historical selection is not erased by LOPO']},indent=2))
    print(summary.round(4).to_string(index=False),flush=True)
    print('FOLD SELECTIONS\n',folds[folds.model=='training_selected_peak'][['version','patient','mz','name','n_eligible_train','cutoff']].to_string(index=False),flush=True)
    make_figure(summary,details,folds,cores)


def make_figure(summary,details,folds,cores):
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    names=['Train-selected peak','Glutathione*','Taurine*','Global brightness']
    fig=plt.figure(figsize=(12,9),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1.2,1])
    ax=fig.add_subplot(gs[0,:])
    d=details[details.version=='latest']
    z=np.array([d[d.model==m].set_index('roi').loc[cores].score.to_numpy() for m in MODELS])
    im=ax.imshow(z,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_yticks(range(4),names); ax.set_xticks(range(18),[c.replace('_Core',' C').replace('_Edge',' E') for c in cores],rotation=55,ha='right')
    for mi,m in enumerate(MODELS):
        dd=d[d.model==m].set_index('roi').loc[cores]
        for ci,(_,r) in enumerate(dd.iterrows()):
            ax.text(ci,mi,'H' if r.prediction else 'L',ha='center',va='center',color='black' if r.score>.6 else 'white',fontweight='bold')
            if not r.correct:
                ax.add_patch(plt.Rectangle((ci-.46,mi-.46),.92,.92,fill=False,ec='#ed6a5a',lw=2))
    truth=d[d.model==MODELS[0]].set_index('roi').loc[cores].high_ki67.to_numpy()
    for label,hi in zip(ax.get_xticklabels(),truth):
        if hi: label.set_color('#c33132'); label.set_fontweight('bold')
    for pos in np.arange(1.5,18,2): ax.axvline(pos,color='white',lw=.8)
    ax.set_title('Held-out ROI screening | H/L: predicted class; red box: error; red ROI label: measured Ki67 >=10%',loc='left',fontsize=11)
    fig.colorbar(im,ax=ax,shrink=.5,label='Signal percentile in training ROIs')
    ax=fig.add_subplot(gs[1,0])
    s=summary[summary.version=='latest'].set_index('model').loc[MODELS]
    yy=np.arange(4)
    ax.errorbar(s.auc,yy,xerr=[s.auc-s.auc_boot_lo,s.auc_boot_hi-s.auc],fmt='o',color='#267b98',capsize=4)
    ax.axvline(.5,color='grey',ls='--');ax.set_xlim(0,1.03);ax.set_yticks(yy,names);ax.set_ylim(3.5,-.6);ax.set_xlabel('Held-out AUC (conditional patient-bootstrap interval)')
    for k,(model,r) in enumerate(s.iterrows()):
        label=f'{r.auc:.2f}'
        if model=='training_selected_peak': label+=f' (exact P={r.auc_exact_perm_p:.3f})'
        elif model in FIXED: label+='*'
        ax.annotate(label,(r.auc,k),xytext=(0,12),textcoords='offset points',ha='right' if r.auc>.85 else 'center',fontsize=9)
    ax.set_title('* Prior-selected candidate; selection bias remains',fontsize=10)
    ax=fig.add_subplot(gs[1,1]);width=.35
    ax.bar(yy-width/2,s.sensitivity,width,label='Sensitivity',color='#c86558')
    ax.bar(yy+width/2,s.specificity,width,label='Specificity',color='#267b98')
    ax.set_xticks(yy,['Selected','GSH*','Taurine*','Brightness']);ax.set_ylim(0,1.17);ax.set_ylabel('Fraction correctly classified');ax.legend(loc='upper right',fontsize=9)
    for k,(_,r) in enumerate(s.iterrows()):
        ax.text(k-width/2,r.sensitivity+.03,f'{int(r.true_positive)}/6',ha='center',fontsize=9)
        ax.text(k+width/2,r.specificity+.03,f'{12-int(r.false_positive)}/12',ha='center',fontsize=9)
    fig.suptitle('MSI → high-proliferation GBM ROI | 9 patients, 18 ROIs | leave one patient out',fontsize=14)
    fig.savefig(OUT/'patient_holdout.png',dpi=180)
    fig.savefig(OUT/'patient_holdout.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
