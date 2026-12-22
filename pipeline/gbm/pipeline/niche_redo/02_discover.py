"""Balanced grid-based, Xenium-only compositional niches; frozen sensitivity suite."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=HERE/'output/v1'
TYPES=['tumor','macrophage','microglia','T','vascular','stromal','brain']
SEED=20261008

def weights(frame):
    sizes=frame.groupby('roi',observed=True).size()
    nr=frame[['patient','roi']].drop_duplicates().groupby('patient').size()
    return 1/frame.roi.map(sizes).to_numpy(float)/frame.patient.map(nr).to_numpy(float)/frame.patient.nunique()

def fractions(frame,r=50):
    v=frame[[f'n{r}_{t}' for t in TYPES]].to_numpy(float)
    return v/v.sum(1,keepdims=True)

def coarse(v):return np.column_stack([v[:,0],v[:,1]+v[:,2],v[:,3],v[:,4]+v[:,5],v[:,6]])

def fit(v,w,k,seed=SEED,root=True,coarsen=False):
    x=coarse(v) if coarsen else v
    x=np.sqrt(x) if root else x
    model=KMeans(n_clusters=k,n_init=20,random_state=seed,algorithm='lloyd')
    with threadpool_limits(limits=1):model.fit(x,sample_weight=w*len(w))
    return model

def balanced_sample(frame,seed=SEED,perpatient=400):
    rng=np.random.default_rng(seed);out=[]
    for p,q in frame.groupby('patient',sort=True):
        nroi=q.roi.nunique()
        for roi,s in q.groupby('roi',sort=True):
            ids=s.index.to_numpy();out.extend(rng.choice(ids,min(len(ids),perpatient//nroi),replace=False))
    return np.array(out,int)

def mean_composition(v,labels,w,k):
    return np.array([np.average(v[labels==j],axis=0,weights=w[labels==j]) for j in range(k)])

def map_labels(v,labels,w,reference,k):
    means=mean_composition(v,labels,w,k)
    rows,cols=linear_sum_assignment(cdist(np.sqrt(means),np.sqrt(reference)))
    remap=np.zeros(k,int);remap[rows]=cols
    return remap,means

def roi_shares(frame,labels,k):
    d=frame[['roi','patient','region']].copy();d['niche']=labels+1
    tab=pd.crosstab(d.roi,d.niche).reindex(columns=np.arange(1,k+1),fill_value=0)
    result=[]
    meta=frame[['roi','patient','region']].drop_duplicates().set_index('roi')
    for roi,row in tab.iterrows():
        for n,count in row.items():
            result.append(dict(roi=roi,patient=meta.loc[roi,'patient'],region=meta.loc[roi,'region'],niche=int(n),
                               n_centers=int(count),n_eligible=int(row.sum()),share=float(count/row.sum()),
                               substantial=bool(count>=20 and count/row.sum()>=.05)))
    return pd.DataFrame(result)

def paired(shares,adequate,version):
    rows=[]
    for (p,n),q in shares.groupby(['patient','niche']):
        q=q.set_index('region')
        if not {'Core','Edge'}.issubset(q.index):continue
        c,e=q.loc['Core'],q.loc['Edge']
        rows.append(dict(version=version,patient=p,niche=int(n),Core=c['share'],Edge=e['share'],delta=e['share']-c['share'],
                         substantial_Core=bool(c.substantial),substantial_Edge=bool(e.substantial),
                         primary_pair=bool(adequate.get(c.roi,False) and adequate.get(e.roi,False))))
    return pd.DataFrame(rows)

def main():
    if (OUT/'DISCOVERY_LOCK.json').exists():raise RuntimeError('Discovery v1 already completed; use another version to change it.')
    lock=json.loads((OUT/'INPUTS_LOCK.json').read_text())
    for name,sha in lock['output_sha256'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==sha
    G=pd.read_parquet(OUT/'grid_features.parquet')
    Q=pd.read_csv(OUT/'ROI_quality_and_old_audit.tsv',sep='\t')
    Q['support_coverage']=Q.grid_eligible/Q.grid_supported
    # Explicit amendment before clustering: QC retention conditional on already-rich
    # windows was insufficient to assess representation of the whole ROI footprint.
    Q['initial_conditional_adequate']=Q.primary_adequate
    Q['primary_adequate']=(Q.grid_eligible>=100)&Q.support_coverage.ge(.5)
    amendment=dict(written_before_any_new_fit=datetime.datetime.now().isoformat(),
        reason='Preparation found GBM4_Core 145/780 supported grids despite 145/169 retention conditional on >=10 good cells. The conditional denominator cannot establish ROI coverage.',
        supersedes='METHODS.json ROI_adequacy',rule='Require >=100 eligible grids AND eligible/all supported grid centers >=50%. No clustering or Core-Edge niche results had been inspected.',
        excluded_from_discovery=Q.loc[~Q.primary_adequate,'roi'].tolist(),
        handling='Fit adequate ROIs only; project valid windows of low-coverage ROIs, mark partial coverage, exclude affected pairs from primary regional comparison; retain all pairs descriptively.')
    (OUT/'PRE_FIT_COVERAGE_AMENDMENT.json').write_text(json.dumps(amendment,indent=2))
    Q.to_csv(OUT/'ROI_quality.tsv',sep='\t',index=False)
    adequate=Q.set_index('roi').primary_adequate.to_dict()
    G['primary_adequate']=G.roi.map(adequate)
    train=G[G.ok50&G.primary_adequate].copy().reset_index().rename(columns={'index':'grid_index'})
    V=fractions(train);W=weights(train)
    assert np.isfinite(V).all() and np.allclose(V.sum(1),1)
    ev=balanced_sample(train);X=np.sqrt(V)
    candidates=[];models={}
    for k in range(2,9):
        m=fit(V,W,k);models[k]=m
        mass=np.bincount(m.labels_,weights=W,minlength=k)
        with threadpool_limits(limits=1):sil=silhouette_score(X[ev],m.labels_[ev])
        candidates.append(dict(k=k,silhouette=sil,min_weighted_mass=mass.min(),admissible=mass.min()>=.02,
                               inertia_per_weight=m.inertia_/len(W),n_training=len(V),n_evaluation=len(ev)))
        print('k',k,'silhouette',round(sil,4),'min mass',round(mass.min(),4),flush=True)
    KS=pd.DataFrame(candidates);KS.to_csv(OUT/'k_selection.tsv',sep='\t',index=False)
    eligible=KS[KS.admissible]
    assert len(eligible),'No admissible partition; do not force a niche count.'
    maximum=eligible.silhouette.max()
    k=int(eligible[eligible.silhouette>=maximum-.02].k.min())
    model=models[k]
    rawmeans=mean_composition(V,model.labels_,W,k)
    order=sorted(range(k),key=lambda j:(-rawmeans[j,0],-rawmeans[j,1],-rawmeans[j,4]))
    mapping=np.zeros(k,int);mapping[order]=np.arange(k)
    lab=mapping[model.labels_];reference=rawmeans[order]
    centers=model.cluster_centers_[order]
    print('SELECTED',k,flush=True)
    main_frame=G[G.ok50].copy()
    vv=fractions(main_frame)
    distances=cdist(np.sqrt(vv),centers)
    main_lab=distances.argmin(1)
    G['niche']=0;G.loc[main_frame.index,'niche']=main_lab+1
    G['centroid_distance']=np.nan;G.loc[main_frame.index,'centroid_distance']=distances.min(1)
    train_labels=G.loc[train.grid_index,'niche'].to_numpy(int)-1
    np.testing.assert_array_equal(train_labels,lab)
    thresholds=np.array([np.quantile(cdist(X[lab==j],centers[j:j+1]).ravel(),.95) for j in range(k)])
    G['outside_training95']=False
    G.loc[main_frame.index,'outside_training95']=distances.min(1)>thresholds[main_lab]
    G.to_parquet(OUT/'grid_niches.parquet',index=False)
    S=roi_shares(main_frame,main_lab,k);S=S.merge(Q[['roi','support_coverage','primary_adequate']],on='roi')
    S.to_csv(OUT/'ROI_niche_shares.tsv',sep='\t',index=False)
    pairs=paired(S,adequate,'primary');pairs.to_csv(OUT/'paired_Core_Edge.tsv',sep='\t',index=False)
    definitions=[]
    for j in range(k):
        q=S[(S.niche==j+1)&S.primary_adequate]
        presence=q[q.substantial]
        counts=q.groupby('patient').n_centers.sum();maxpatient=counts.idxmax()
        same=pairs[(pairs.niche==j+1)&pairs.primary_pair]
        definitions.append(dict(niche=j+1,**{t:reference[j,i] for i,t in enumerate(TYPES)},
            training_weight=float(W[lab==j].sum()),substantial_patients=presence.patient.nunique(),substantial_ROIs=len(presence),
            patients_any=q.loc[q.n_centers.gt(0),'patient'].nunique(),top_patient=maxpatient,top_patient_unweighted_share=counts.max()/counts.sum(),
            recurrent_candidate=presence.patient.nunique()>=3,n_paired=len(same),median_Core=same.Core.median(),median_Edge=same.Edge.median(),
            median_paired_delta=same.delta.median(),Edge_higher=int(same.delta.gt(0).sum()),Core_higher=int(same.delta.lt(0).sum()),
            substantial_both=int((same.substantial_Core&same.substantial_Edge).sum()),
            substantial_Core_only=int((same.substantial_Core&~same.substantial_Edge).sum()),
            substantial_Edge_only=int((~same.substantial_Core&same.substantial_Edge).sum())))
    DEF=pd.DataFrame(definitions);DEF.to_csv(OUT/'niche_definitions.tsv',sep='\t',index=False)

    # Random initialization and leave-entire-patient-out refits.
    stability=[];clusterst=[];loo_predictions=[]
    for name,keep,seed in [(f'seed_{s}',np.ones(len(train),bool),SEED+s) for s in range(1,6)]+[(f'leave_{p}',train.patient.ne(p).to_numpy(),SEED) for p in sorted(train.patient.unique())]:
        sub=train.loc[keep].copy();v=V[keep];w=weights(sub)
        m=fit(v,w,k,seed)
        remap,_=map_labels(v,m.labels_,w,reference,k)
        pred=remap[m.predict(X)]
        if name.startswith('leave_'):
            p=name.removeprefix('leave_');test=~keep
        else:p='';test=np.ones(len(train),bool)
        stable=dict(version=name,held_patient=p,ARI_all=adjusted_rand_score(lab,pred),
                    balanced_agreement=float(W[pred==lab].sum()),n_held=int(test.sum()),
                    ARI_held=adjusted_rand_score(lab[test],pred[test]),held_agreement=float(np.mean(pred[test]==lab[test])))
        stability.append(stable)
        newmeans=mean_composition(v,m.labels_,w,k)
        for oldlabel in range(k):
            original=lab==oldlabel;new=pred==oldlabel
            union=original|new
            heldunion=union&test
            source=int(np.flatnonzero(remap==oldlabel)[0])
            clusterst.append(dict(version=name,niche=oldlabel+1,
                                 weighted_Jaccard=float(W[original&new].sum()/W[union].sum()) if union.any() else np.nan,
                                 held_Jaccard=float(np.sum(original&new&test)/heldunion.sum()) if heldunion.any() else np.nan,
                                 centroid_Hellinger_distance=float(np.linalg.norm(np.sqrt(newmeans[source])-np.sqrt(reference[oldlabel])))))
        if p:
            trdist=cdist(X[test],m.cluster_centers_)
            loo_predictions.append(pd.DataFrame(dict(grid_index=train.loc[test,'grid_index'],patient=p,reference=lab[test]+1,
                                                    heldout_label=pred[test]+1,distance=trdist.min(1))))
    pd.DataFrame(stability).to_csv(OUT/'fit_stability.tsv',sep='\t',index=False)
    pd.DataFrame(clusterst).to_csv(OUT/'cluster_stability.tsv',sep='\t',index=False)
    pd.concat(loo_predictions,ignore_index=True).to_parquet(OUT/'heldout_grid_assignments.parquet',index=False)

    # Sensitivity specifications are frozen above and all are retained.
    versions=[('radius30',30,'normal',True,False),('radius100',100,'normal',True,False),
              ('unweighted',50,'normal',True,False),('raw_fractions',50,'normal',False,False),
              ('five_lineages',50,'normal',True,True),('QC_unrestricted',50,'noqc',True,False),
              ('min20_neighbors',50,'min20',True,False),('hull_interior50',50,'interior',True,False)]
    sens=[];sp=[];slabels=[]
    for name,r,policy,root,coarsen in versions:
        ok=G[f'n{r}_valid'].ge(10)&G[f'qc{r}'].le(.2)
        if policy=='noqc':ok=G.n50_valid.ge(10)
        if policy=='min20':ok=G.n50_valid.ge(20)&G.qc50.le(.2)
        if policy=='interior':ok &= G.hull_distance.ge(50)
        frame=G[ok].copy();v=fractions(frame,r)
        fitmask=frame.primary_adequate.to_numpy()
        w=weights(frame.loc[fitmask]);wf=np.ones(len(w))/len(w) if name=='unweighted' else w
        m=fit(v[fitmask],wf,k,root=root,coarsen=coarsen)
        remap,_=map_labels(v[fitmask],m.labels_,w,reference,k)
        xx=coarse(v) if coarsen else v;xx=np.sqrt(xx) if root else xx
        pred=remap[m.predict(xx)]
        common=frame.niche.gt(0).to_numpy()
        labels0=frame.loc[common,'niche'].to_numpy(int)-1
        wcommon=weights(frame.loc[common])
        sens.append(dict(version=name,n_common=int(common.sum()),ARI=adjusted_rand_score(labels0,pred[common]),
                         balanced_agreement=float(wcommon[labels0==pred[common]].sum())))
        shares=roi_shares(frame,pred,k)
        # Every version also needs its own >=50% coverage; fixed primary adequacy alone is insufficient.
        size=frame.groupby('roi').size()
        aq={roi:bool(adequate.get(roi,False) and size.get(roi,0)>=100 and size.get(roi,0)/n>=.5) for roi,n in Q.set_index('roi').grid_supported.items()}
        sp.append(paired(shares,aq,name))
        slabels.append(pd.DataFrame(dict(version=name,grid_index=frame.index,niche=pred+1)))
    # Exact old-centered unit with the new lineages and weights, for estimand sensitivity.
    cells=pd.read_parquet(OUT/'cell_features.parquet')
    cf=cells[cells.ok].copy().rename(columns={'sample':'roi'})
    v=cf[['n_'+t for t in TYPES]].to_numpy(float);v/=v.sum(1,keepdims=True)
    keep=cf.roi.map(adequate).to_numpy(bool);cw=weights(cf[keep])
    cm=fit(v[keep],cw,k);remap,_=map_labels(v[keep],cm.labels_,cw,reference,k)
    cp=remap[cm.predict(np.sqrt(v))]
    cs=roi_shares(cf,cp,k);cs.to_csv(OUT/'cell_centered_shares.tsv',sep='\t',index=False)
    sp.append(paired(cs,adequate,'cell_centered'))
    pd.DataFrame(sens).to_csv(OUT/'sensitivity_agreement.tsv',sep='\t',index=False)
    pd.concat(sp,ignore_index=True).to_csv(OUT/'sensitivity_paired.tsv',sep='\t',index=False)
    pd.concat(slabels,ignore_index=True).to_parquet(OUT/'sensitivity_grid_labels.parquet',index=False)
    # Assign exact cell neighborhoods to frozen primary centroids for later RNA characterization.
    cellpred=cdist(np.sqrt(v),centers).argmin(1)+1
    cf['primary_niche']=cellpred;cf.to_parquet(OUT/'cell_projected_niches.parquet')

    # Within-ROI spatial-label null, with positions and QC unchanged.
    import anndata as ad
    a=ad.read_h5ad(ROOT/'gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad',backed='r');obs=a.obs.copy();a.file.close()
    lineagemap={'AC-like':0,'OPC-like':0,'NPC-like':0,'MES-like':0,'macrophage-like':1,'microglia-like':2,'T-like':3,
                'vascular':4,'fibroblast-like':5,'oligodendrocyte':6,'normal OPC':6,'normal astrocyte':6,'neuron':6}
    nullrows=[];rng=np.random.default_rng(SEED)
    for roi,frame in main_frame.groupby('roi',sort=True):
        oo=obs[obs['sample'].eq(roi)&obs.call.ne('Low-RNA (QC)')]
        xy=oo[['x_centroid','y_centroid']].to_numpy(float);labels=oo.annotation.astype(str).map(lineagemap).to_numpy(int)
        neighborhoods=cKDTree(xy).query_ball_point(frame[['x_um','y_um']].to_numpy(float),50)
        counts=np.array([len(b) for b in neighborhoods]);assert np.array_equal(counts,frame.n50_valid)
        rr=np.repeat(np.arange(len(frame)),counts);cc=np.concatenate(neighborhoods)
        mat=csr_matrix((np.repeat(1/counts,counts),(rr,cc)),shape=(len(frame),len(oo)))
        onehot=np.eye(7)[labels]
        original=mat@onehot
        np.testing.assert_allclose(original,fractions(frame),atol=1e-12)
        average=onehot.mean(0)
        score=float(np.mean(np.sum((original-average)**2,axis=1)))
        for rep in range(20):
            perm=mat@onehot[rng.permutation(len(oo))]
            nullrows.append(dict(roi=roi,replicate=rep,observed=score,shuffled=float(np.mean(np.sum((perm-average)**2,axis=1))),
                                 adequate=adequate[roi]))
    pd.DataFrame(nullrows).to_csv(OUT/'spatial_label_null.tsv',sep='\t',index=False)
    np.savez_compressed(OUT/'model.npz',sqrt_centroids=centers,mean_compositions=reference,distance95=thresholds,types=np.array(TYPES))
    (OUT/'DISCOVERY_LOCK.json').write_text(json.dumps(dict(created=datetime.datetime.now().isoformat(),k=k,
        selection='best balanced silhouette, smallest k within .02, cluster mass >=2%',training_ROIs=sorted(train.roi.unique()),
        training_patients=sorted(train.patient.unique()),main_paired_patients=sorted(pairs.loc[pairs.primary_pair,'patient'].unique()),
        feature_names=TYPES,grid_um=25,radius_um=50,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256((OUT/'model.npz').read_bytes()).hexdigest()),indent=2))
    print(DEF.round(4).to_string(index=False))
    print(pd.DataFrame(sens).round(4).to_string(index=False))

if __name__=='__main__':main()
