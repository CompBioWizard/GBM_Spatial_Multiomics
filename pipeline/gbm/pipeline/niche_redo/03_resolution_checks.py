"""Explicitly exploratory resolution checks after primary k=2 was frozen.

k=4 had the highest silhouette but k=2 won the frozen parsimony rule.
Keep both, rather than rewrite that rule after seeing the result. Splitting
malignant cells into their frozen four states is a separate discovery view.
"""
import importlib.util,json,datetime,hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score,adjusted_rand_score

spec=importlib.util.spec_from_file_location('discovery',__file__.replace('03_resolution_checks.py','02_discover.py'))
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
OUT=d.OUT/'resolution_checks';OUT.mkdir(exist_ok=True)
STATES=['AC-like','OPC-like','NPC-like','MES-like']

def run_view(name,G,V,types,k=None):
    target=OUT/name;target.mkdir(exist_ok=True)
    use=(G.ok50&G.primary_adequate).to_numpy();f=G[use].reset_index();v=V[use];w=d.weights(f)
    eval_ids=d.balanced_sample(f);models={};selection=[]
    for kk in ([k] if k else range(2,9)):
        m=d.fit(v,w,kk);models[kk]=m
        mass=np.bincount(m.labels_,weights=w,minlength=kk)
        sil=silhouette_score(np.sqrt(v[eval_ids]),m.labels_[eval_ids])
        selection.append(dict(k=kk,silhouette=sil,min_mass=mass.min(),admissible=mass.min()>=.02))
    ks=pd.DataFrame(selection);ks.to_csv(target/'k_selection.tsv',sep='\t',index=False)
    if k is None:
        e=ks[ks.admissible];k=int(e[e.silhouette>=e.silhouette.max()-.02].k.min())
    m=models[k];means=d.mean_composition(v,m.labels_,w,k)
    tumor=means[:,:4].sum(1) if len(types)==10 else means[:,0]
    order=sorted(range(k),key=lambda j:(-tumor[j],-means[j,types.index('macrophage')]))
    reference=means[order];centers=m.cluster_centers_[order]
    labels=cdist(np.sqrt(v),centers).argmin(1)
    pred=cdist(np.sqrt(V[G.ok50]),centers).argmin(1)
    out=G[['roi','patient','region','gx','gy','x_um','y_um','ok50','primary_adequate']].copy()
    out['niche']=0;out.loc[G.ok50,'niche']=pred+1
    out.to_parquet(target/'grid_niches.parquet',index=False)
    shares=d.roi_shares(G[G.ok50],pred,k)
    adequate=G[['roi','primary_adequate']].drop_duplicates().set_index('roi').primary_adequate.to_dict()
    shares['primary_adequate']=shares.roi.map(adequate)
    shares.to_csv(target/'ROI_niche_shares.tsv',sep='\t',index=False)
    pairs=d.paired(shares,adequate,name);pairs.to_csv(target/'paired_Core_Edge.tsv',sep='\t',index=False)
    stats=[];stability=[];cvpred=[]
    for i in range(k):
        q=shares[(shares.niche==i+1)&shares.primary_adequate]
        p=pairs[(pairs.niche==i+1)&pairs.primary_pair]
        present=q[q.substantial]
        stats.append(dict(niche=i+1,**dict(zip(types,reference[i])),training_weight=w[labels==i].sum(),
            substantial_patients=present.patient.nunique(),patients=';'.join(sorted(present.patient.unique())),
            substantial_Core_ROIs=int((present.region=='Core').sum()),substantial_Edge_ROIs=int((present.region=='Edge').sum()),
            n_pairs=len(p),Edge_higher=int((p.delta>0).sum()),Core_higher=int((p.delta<0).sum()),zero=int((p.delta==0).sum()),median_delta=p.delta.median()))
    defs=pd.DataFrame(stats);defs.to_csv(target/'niche_definitions.tsv',sep='\t',index=False)
    for patient in sorted(f.patient.unique()):
        keep=f.patient.ne(patient).to_numpy();ww=d.weights(f[keep]);mm=d.fit(v[keep],ww,k)
        remap,_=d.map_labels(v[keep],mm.labels_,ww,reference,k)
        pp=remap[mm.predict(np.sqrt(v))];held=~keep
        for j in range(k):
            a=labels==j;b=pp==j;u=(a|b)&held
            stability.append(dict(held_patient=patient,niche=j+1,all_weighted_Jaccard=w[a&b].sum()/w[a|b].sum(),
                held_Jaccard=float(((a&b)&held).sum()/u.sum()) if u.any() else np.nan,
                held_agreement=float((labels[held]==pp[held]).mean()),held_ARI=adjusted_rand_score(labels[held],pp[held])))
        cvpred.append(pd.DataFrame({'grid_index':f.loc[held,'index'],'held_patient':patient,'niche':pp[held]+1}))
    pd.DataFrame(stability).to_csv(target/'leave_patient_out.tsv',sep='\t',index=False)
    pd.concat(cvpred).to_parquet(target/'heldout_grid_niches.parquet',index=False)
    np.savez(target/'model.npz',centers=centers,mean_compositions=reference,types=types)
    print(name,'K=',k,flush=True);print(defs.round(3).to_string(index=False),flush=True)
    return out

def main():
    if (OUT/'COMPLETE.json').exists():raise RuntimeError('Exploratory resolution checks already completed.')
    (OUT/'RULES.json').write_text(json.dumps(dict(created=datetime.datetime.now().isoformat(),
        status='Exploratory after inspecting the primary k=2 result; primary frozen results are untouched.',
        motivation='k=4 has the highest silhouette and k=2 mixes vascular and brain-rich environments; tumor substate composition was hidden by the broad lineage representation.',
        coarse_k4='Same patient/ROI-balanced seven-lineage model and quality rules; k fixed to highest-silhouette resolution 4, not chosen from MSI or Core/Edge association.',
        state_view='Split tumor into frozen AC, OPC, NPC, MES states; retain other six categories. No RNA expression or new state calling. Same k=2..8, .02 silhouette tolerance and >=2% mass rule.',
        interpretation='These are alternative composition resolutions, not independent validations or new molecular programs. Primary Core/Edge pairs remain six.',
        validation='Leave each patient out; exact four-state count sum must equal previously verified tumor counts; grid-level IDs preserved.'),indent=2))
    G=pd.read_parquet(d.OUT/'grid_niches.parquet');V=d.fractions(G)
    run_view('lineage_k4',G,V,d.TYPES,k=4)
    C=pd.read_parquet(d.OUT/'cell_features.parquet');states=np.zeros((len(G),4),int)
    for roi,f in G.groupby('roi',sort=True):
        c=C[C['sample']==roi];xy=f[['x_um','y_um']].to_numpy()
        for j,s in enumerate(STATES):
            q=c[c.state==s][['x_centroid','y_centroid']].to_numpy()
            if len(q):states[f.index,j]=cKDTree(q).query_ball_point(xy,50,return_length=True)
    np.testing.assert_array_equal(states.sum(1),G.n50_tumor.to_numpy())
    types=STATES+d.TYPES[1:]
    counts=np.column_stack([states,G[[f'n50_{t}' for t in d.TYPES[1:]]].to_numpy()])
    vv=np.divide(counts,counts.sum(1,keepdims=True),out=np.zeros_like(counts,dtype=float),where=counts.sum(1,keepdims=True)>0)
    st=pd.DataFrame(counts,columns=types);st.index.name='grid_index';st.to_parquet(OUT/'state_counts.parquet')
    run_view('state_composition',G,vv,types)
    # Coverage-threshold sensitivity: include valid grids from both poor-coverage
    # ROIs in fitting; this does not turn missing footprint into observed tissue.
    main=np.load(d.OUT/'model.npz');mainmean=main['mean_compositions'] if 'mean_compositions' in main else main['reference']
    f=G[G.ok50];v=V[G.ok50];w=d.weights(f);m=d.fit(v,w,2)
    remap,_=d.map_labels(v,m.labels_,w,mainmean,2);pred=remap[m.labels_]
    s=d.roi_shares(f,pred,2);s.to_csv(OUT/'all_ROIs_fit_shares.tsv',sep='\t',index=False)
    d.paired(s,dict.fromkeys(G.roi.unique(),True),'all_ROIs_fit').to_csv(OUT/'all_ROIs_fit_pairs.tsv',sep='\t',index=False)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(finished=datetime.datetime.now().isoformat(),
        code_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest()),indent=2))

if __name__=='__main__':main()
