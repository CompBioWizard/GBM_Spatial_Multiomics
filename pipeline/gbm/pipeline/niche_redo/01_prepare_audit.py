"""Recompute old neighborhoods and prepare fixed-grid Xenium-only discovery."""
from pathlib import Path
import json, hashlib, datetime
import numpy as np
import pandas as pd
import anndata as ad
from scipy.spatial import cKDTree, ConvexHull

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'output/v1'
SOURCE=ROOT/'gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad'
OLD=ROOT/'gbm/pipeline/niche/output'
SEED=20261008
TYPES=['tumor','macrophage','microglia','T','vascular','stromal','brain']
MAPPING={'AC-like':'tumor','OPC-like':'tumor','NPC-like':'tumor','MES-like':'tumor',
         'macrophage-like':'macrophage','microglia-like':'microglia','T-like':'T',
         'vascular':'vascular','fibroblast-like':'stromal','oligodendrocyte':'brain',
         'normal OPC':'brain','normal astrocyte':'brain','neuron':'brain'}
OLD_TYPES=['tumour','myeloid','T','vascular_stromal','normal_brain']

def coarse(v):
    return np.column_stack([v[:,0],v[:,1]+v[:,2],v[:,3],v[:,4]+v[:,5],v[:,6]])

def counts_at(centers,xy,labels,radius):
    values=np.zeros((len(centers),8),dtype=np.int32)
    for j in range(8):
        points=xy[labels==j]
        if len(points):values[:,j]=cKDTree(points).query_ball_point(centers,radius,return_length=True)
    return values

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'INPUTS_LOCK.json').exists():
        raise RuntimeError('Preparation already frozen; use saved inputs or a new version directory.')
    methods=dict(written_before_discovery=datetime.datetime.now().isoformat(),scope='GBM frozen v1 only; no MSI, HE, IMC, expression program or Core/Edge labels in feature matrix.',
        source=str(SOURCE),primary_features=TYPES,malignant_states='Collapsed into tumor during discovery; state composition characterized afterward.',
        units='25 um square lattice at global coordinates; primary radius 50 um. Centers inside the convex hull of all retained/QC cells and within 25 um of any cell.',
        primary_eligible='At least 10 non-QC cells in the disk; QC cells <=20% of all disk cells. QC cells never assigned a lineage. Hull and nearest-cell support are proxies, not a true tissue mask.',
        ROI_adequacy='At least 100 primary-eligible lattice centers and >=50% of basic supported centers (>=10 nonQC neighbors before QC filter) retained, required for discovery/primary regional comparison. Other ROIs projected/described only.',
        weights='Equal total weight per discovery patient and equal weight per eligible ROI within each patient. Equal lattice weights within ROI; not one observation per RNA cell.',
        transform='Square root of lineage fractions (Hellinger geometry), no rare-type z scoring and no pseudocount.',
        k_selection='KMeans k=2..8, 20 initializations. Highest silhouette on a balanced evaluation sample (up to 200 lattice centers/ROI). Candidate clusters must each have >=2% of weighted training mass. Among candidates within 0.02 of best silhouette choose the smallest k. No core/edge/MSI criterion. If none pass mass criterion, report no selected partition.',
        cluster_caveat='KMeans yields compositional partitions; silhouette or stability alone does not establish discrete biological niche types.',
        recurrence='Substantial ROI presence: >=5% of eligible centers and >=20 centers. A recurrent candidate is substantial in >=3 patients; patient-restricted partitions retained and labeled, not erased.',
        stability='Five alternate random seeds; refit leaving each entire patient out. Centroids matched by Hungarian assignment. Held-out label agreement is internal reproducibility, not external validation; coverage and distance also reported.',
        sensitivities='Fixed selected k: radii 30/100 um; equal-center unweighted fitting; raw fractions vs sqrt; merge to original five lineages; remove QC restriction; 20-neighbor minimum; remove centers within 50 um of all-cell convex hull; cell-centered instead of grid. Each version is separately refit and matched by seven-lineage mean composition.',
        comparison='Per-patient paired Edge-Core proportions and grid footprint share; no cells or windows treated as biological replicates. Core/Edge enriched descriptive direction, not unique. Any-region exclusivity only observed-sample language.',
        spatial_null='Shuffle nonQC lineage labels within each ROI, preserving positions, counts, QC distribution and global composition; 20 permutations. Compare local excess concentration against expectation within ROI, rather than use silhouette as a spatial-organization test.',
        MSI_readiness='Report connected components and inscribed support at 50/100 um erosion. Candidate patches area>=0.04 mm2 and inscribed diameter>=200 um; geometry screen only, not a registration acceptance threshold.',
        limitations='Grid centers overlap; footprint covers supported centers, not total tissue area. Missing/low-quality regions are not zero niches. Do not use absent cluster as proof of biological absence. No naming hypoxic/proliferative/invasive without separate evidence.')
    (OUT/'METHODS.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2))
    a=ad.read_h5ad(SOURCE,backed='r');o=a.obs.copy();a.file.close()
    assert len(o)==84467 and o.index.is_unique
    assert o['sample'].nunique()==17 and o.patient.nunique()==9
    isqc=o.call.eq('Low-RNA (QC)')
    assert np.array_equal(isqc,o.annotation.eq('Low-RNA (QC)'))
    assert set(o.loc[~isqc,'annotation'].astype(str)).issubset(MAPPING)
    labels=o.annotation.astype(str).map(MAPPING).map({k:i for i,k in enumerate(TYPES)}).fillna(7).to_numpy(int)
    cellparts=[];gridparts=[];audit=[];orig=pd.read_csv(OLD/'v2_lineage/cells.tsv.gz',sep='\t',index_col=0)
    oldglobal=pd.read_csv(OLD/'v3_global/cells.tsv.gz',sep='\t',index_col=0)
    assert set(orig.index)==set(o.index[~isqc])
    cell_positions={idx:i for i,idx in enumerate(o.index)}
    rng=np.random.default_rng(SEED)
    exact50=[]
    for roi,d in o.groupby('sample',observed=True,sort=True):
        pos=np.array([cell_positions[x] for x in d.index]);lab=labels[pos]
        xy=d[['x_centroid','y_centroid']].to_numpy(float)
        good=lab<7;goodxy=xy[good]
        hull=ConvexHull(xy)
        low=np.ceil(xy.min(0)/25).astype(int);high=np.floor(xy.max(0)/25).astype(int)
        xx,yy=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1))
        ij=np.c_[xx.ravel(),yy.ravel()];gxy=ij*25.0
        hdist=np.min(-(gxy@hull.equations[:,:2].T+hull.equations[:,2])/np.linalg.norm(hull.equations[:,:2],axis=1),axis=1)
        nearest=cKDTree(xy).query(gxy)[0]
        support=(hdist>=0)&(nearest<=25)
        ij,gxy,hdist,nearest=ij[support],gxy[support],hdist[support],nearest[support]
        base=pd.DataFrame(dict(roi=str(roi),patient=str(d.patient.iloc[0]),region=str(d.region.iloc[0]),
                               gx=ij[:,0],gy=ij[:,1],x_um=gxy[:,0],y_um=gxy[:,1],hull_distance=hdist,nearest_cell=nearest))
        for radius in [30,50,100]:
            count=counts_at(gxy,xy,lab,radius)
            for j,t in enumerate(TYPES+['qc']):base[f'n{radius}_{t}']=count[:,j]
            n=count[:,:7].sum(1);total=count.sum(1)
            base[f'n{radius}_valid']=n
            base[f'qc{radius}']=np.divide(count[:,7],total,out=np.ones(len(n)),where=total>0)
            base[f'ok{radius}']=(n>=10)&(base[f'qc{radius}']<=.2)
        gridparts.append(base)
        count=counts_at(goodxy,xy,lab,50)
        count[np.arange(good.sum()),lab[good]]-=1  # old cell-centered leave-self-out rule
        n=count[:,:7].sum(1);tot=count.sum(1)
        c=d.loc[good,['patient','region','sample','annotation','state','call_confidence','x_centroid','y_centroid']].copy()
        c.index.name='cell_id';c['n_valid']=n;c['qc_fraction']=np.divide(count[:,7],tot,out=np.ones(len(n)),where=tot>0)
        for j,t in enumerate(TYPES):c['n_'+t]=count[:,j]
        c['ok']=(n>=10)&(c.qc_fraction<=.2);cellparts.append(c)
        f=np.divide(coarse(count[:,:7]),n[:,None],out=np.zeros((len(n),5)),where=n[:,None]>0)
        saved=orig.loc[c.index];elig=n>=5
        np.testing.assert_array_equal(saved.n_neighbours,n)
        np.testing.assert_array_equal(saved[[f'nb_{t}' for t in OLD_TYPES]].notna().all(1),elig)
        err=np.max(abs(saved.loc[elig,[f'nb_{t}' for t in OLD_TYPES]].to_numpy()-f[elig]))
        assert err<=.0000501
        # Direct distance enumeration independent of KD trees.
        selected=rng.choice(len(c),min(20,len(c)),replace=False)
        for ix in selected:
            sel=np.sum((xy-goodxy[ix])**2,axis=1)<=2500
            direct=np.bincount(lab[sel],minlength=8);direct[lab[good][ix]]-=1
            np.testing.assert_array_equal(count[ix],direct)
        exact50.append(pd.DataFrame(f,index=c.index,columns=[f'nb_{t}' for t in OLD_TYPES]).assign(n_neighbours=n))
        audit.append(dict(roi=str(roi),patient=str(d.patient.iloc[0]),region=str(d.region.iloc[0]),n_all=len(d),n_nonQC=int(good.sum()),
                          qc_pct=100*(~good).mean(),old_eligible=int(elig.sum()),old_fraction_max_rounding_error=err,
                          grid_supported=len(base),grid_basic=int(base.n50_valid.ge(10).sum()),grid_eligible=int(base.ok50.sum()),
                          grid_QC_retention=float(base.ok50.sum()/max(base.n50_valid.ge(10).sum(),1))))
        print('prepared',roi,'old',int(elig.sum()),'grid',int(base.ok50.sum()),flush=True)
    G=pd.concat(gridparts,ignore_index=True)
    C=pd.concat(cellparts);Q=pd.DataFrame(audit)
    Q['primary_adequate']=(Q.grid_eligible>=100)&(Q.grid_QC_retention>=.5)
    G['primary_adequate']=G.roi.map(Q.set_index('roi').primary_adequate)
    Q.to_csv(OUT/'ROI_quality_and_old_audit.tsv',sep='\t',index=False)
    G.to_parquet(OUT/'grid_features.parquet',index=False)
    C.to_parquet(OUT/'cell_features.parquet')
    E=pd.concat(exact50);E.to_parquet(OUT/'old_exact_features.parquet')
    np.testing.assert_array_equal(E.n_neighbours.reindex(oldglobal.index).ge(5),True)
    assert set(oldglobal.index)==set(E.index[E.n_neighbours.ge(5)])
    oldweights=oldglobal.patient.value_counts(normalize=True).rename('old_training_weight')
    oldweights.to_csv(OUT/'old_patient_weights.tsv',sep='\t')
    ns=[]
    for nid,q in oldglobal.groupby('gniche'):
        old_share=q.patient.value_counts(normalize=True)
        nvec=C.loc[q.index,'n_valid']
        ns.append(dict(old_niche=int(nid),n_cells=len(q),any_patients=q.patient.nunique(),top_patient=old_share.index[0],
                       top_patient_fraction=old_share.iloc[0],median_valid_neighbors=float(nvec.median()),
                       near_core_fraction=float(q.region.eq('Core').mean())))
    pd.DataFrame(ns).to_csv(OUT/'old_niche_audit.tsv',sep='\t',index=False)
    source_paths=[SOURCE,OLD/'v2_lineage/cells.tsv.gz',OLD/'v3_global/cells.tsv.gz',OLD/'v2_lineage/manifest.json',OLD/'v3_global/manifest.json']
    lock=dict(created=datetime.datetime.now().isoformat(),source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
              output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'grid_features.parquet',OUT/'cell_features.parquet',OUT/'METHODS.json']},
              old_counts_exact=True,old_fractions_agree_to_saved_rounding=True,direct_distance_checks=340,
              original_global_cell_set_exact=True,radii=[30,50,100],grid_um=25,types=TYPES)
    (OUT/'INPUTS_LOCK.json').write_text(json.dumps(lock,indent=2))
    print(Q.to_string(index=False))
    print('OLD PATIENT WEIGHTS\n',oldweights.to_string())

if __name__=='__main__':main()
