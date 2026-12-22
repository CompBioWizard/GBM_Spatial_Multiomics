"""Independent audit of tgfbi_imc; no original outputs modified.
Rebuild Xenium readouts and all six statistics, then diagnose area-ratio interpretation
using existing IMC pixel images and registered common-footprint masks (no new registration).
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,anndata as ad
from scipy import stats,ndimage
O=Path(__file__).resolve().parent;B=O.parent;PIPE=B.parent;ROOT=B.parents[2]
IROOT=ROOT/'multimodal_integration/00_prepare/output/imc'
a=ad.read_h5ad(PIPE/'annotate/output/v1/gbm_annotated.h5ad');ob=a.obs.copy();X=a.layers['counts'].tocsr();genes=list(a.var_names)
tot=np.asarray(X.sum(1)).ravel(); cd=X[:,genes.index('CD163')].toarray().ravel();tg=X[:,genes.index('TGFBI')].toarray().ravel()
nonqc=ob.annotation.astype(str).to_numpy()!='Low-RNA (QC)';mac=ob.annotation.astype(str).to_numpy()=='macrophage-like';mal=ob['call'].astype(str).to_numpy()=='malignant';mes=ob.state.astype(str).to_numpy()=='MES-like'
def xr(ix):
    ma=ix[mac[ix]]; nq=ix[nonqc[ix]];tu=ix[mal[ix]];my=ix[ob.iloc[ix].annotation.astype(str).isin(['macrophage-like','microglia-like']).to_numpy()]
    out=dict(n_mac=len(ma),n_nonqc=len(nq),mes_share=mes[tu].mean() if len(tu) else 0,
             mac_frac=len(ma)/len(nq),mac_share_myeloid=len(ma)/len(my) if len(my) else np.nan)
    if len(ma)>=20:
        out.update(mac_CD163=np.log1p(cd[ma]/tot[ma]*1e4).mean(),mac_TGFBI=np.log1p(tg[ma]/tot[ma]*1e4).mean(),
                   cd163pos_mac_frac=(cd[ma]>0).sum()/len(nq),cd163pos_within_mac=(cd[ma]>0).mean())
    return out
rois=sorted(ob['sample'].astype(str).unique());rows=[]
for roi in rois:
    if roi.startswith('GBM8') or roi=='GBM2_Edge':continue
    ix=np.flatnonzero(ob['sample'].astype(str).to_numpy()==roi)
    rows.append(dict(roi=roi,patient=roi.split('_')[0],region=roi.split('_')[1],**xr(ix)))
R=pd.DataFrame(rows).set_index('roi')
nb=PIPE/'tgfbi_neighbour_de/output/v1/prepared';M=pd.read_csv(nb/'macrophages.tsv.gz',sep='\t');Z=np.load(nb/'exposures.npz',allow_pickle=True)
assert list(Z['genes'])==genes
E=Z['primary__MES-like'][:,genes.index('THBS1')]
R['mes_THBS1_exposure']=pd.Series(E,index=M['sample']).groupby(level=0).mean()
im=pd.read_csv(IROOT/'readouts.tsv',sep='\t').set_index('spot_id')
cols=['CD163_area','CD163_over_Iba1_area','P2Y12_over_Iba1_area','Iba1_area','P2Y12_area','CD163_mean']
T=R.join(im[cols],how='inner');T.to_csv(O/'independent_roi_table.tsv',sep='\t')
old=pd.read_csv(B/'output/v1/roi_table.tsv',sep='\t',index_col=0)
nc=old.select_dtypes(include='number').columns
checks={'roi_table_numeric_max_error':float(abs(T[nc]-old[nc]).max().max()),'missing_pattern_matches':bool(T[old.columns].isna().equals(old.isna()))}
TESTS=[('V1a','mac_CD163','CD163_over_Iba1_area',1),('V1b','cd163pos_mac_frac','CD163_area',1),('V2','mac_TGFBI','CD163_over_Iba1_area',1),('V3','mes_share','CD163_over_Iba1_area',1),('V4','mes_THBS1_exposure','CD163_over_Iba1_area',1),('V5','mac_TGFBI','P2Y12_over_Iba1_area',-1)]
def calc(D,x,y,sgn=1):
    d=D[[x,y,'patient','region']].dropna();r=stats.spearmanr(d[x],d[y]).statistic if len(d)>=4 else np.nan
    ds=[]
    for p,q in d.groupby('patient'):
        if set(q.region)!=set(['Core','Edge']):continue
        q=q.set_index('region');dx=q.at['Core',x]-q.at['Edge',x];dy=q.at['Core',y]-q.at['Edge',y]
        ds.append(dict(patient=p,dx=dx,dy=dy,concordant=np.sign(dx*dy)*sgn,core_x=q.at['Core',x],edge_x=q.at['Edge',x],core_y=q.at['Core',y],edge_y=q.at['Edge',y]))
    df=pd.DataFrame(ds);n=int((df.concordant!=0).sum()) if len(df) else 0;k=int((df.concordant>0).sum()) if len(df) else 0
    return dict(n_roi=len(d),rho=r,n=n,k=k,p=min(1,2*stats.binom.cdf(min(k,n-k),n,.5)) if n else np.nan),df
ss=[];dd=[]
for name,x,y,sgn in TESTS:
    s,d=calc(T,x,y,sgn);ss.append(dict(test=name,**s));d['test']=name;dd.append(d)
S=pd.DataFrame(ss);S['q_six_sign_tests']=stats.false_discovery_control(S.p)
S.to_csv(O/'independent_results.tsv',sep='\t',index=False);pd.concat(dd).to_csv(O/'patient_changes.tsv',sep='\t',index=False)
oldS=pd.read_csv(B/'output/v1/results.tsv',sep='\t');j=oldS.merge(S,on='test')
checks.update(rho_max_error=float(abs(j.spearman_rho-j.rho).max()),p_max_error=float(abs(j.sign_test_p-j.p).max()),paired_counts_match=bool(((j.n_patients_paired==j.n)&(j.n_concordant==j.k)).all()))
# Region / numerator / denominator / patient influence diagnostics; no inferential claims.
diag=[]
for subset,df in [('all',T),('Core',T[T.region=='Core']),('Edge',T[T.region=='Edge']),('exclude_GBM6_Core',T.drop('GBM6_Core'))]:
    for x in ['mac_TGFBI','mes_share','mac_CD163']:
        for y in ['CD163_over_Iba1_area','CD163_area','Iba1_area','P2Y12_over_Iba1_area','P2Y12_area']:
            d=df[[x,y]].dropna();diag.append(dict(subset=subset,x=x,y=y,n=len(d),rho=stats.spearmanr(d[x],d[y]).statistic))
pd.DataFrame(diag).to_csv(O/'region_and_component_diagnostics.tsv',sep='\t',index=False)
lopo=[]
for name,x,y,sgn in TESTS:
    for p in T.patient.unique():
        d=T[T.patient!=p][[x,y]].dropna();lopo.append(dict(test=name,excluded=p,n=len(d),rho=stats.spearmanr(d[x],d[y]).statistic))
pd.DataFrame(lopo).to_csv(O/'leave_patient_out_rho.tsv',sep='\t',index=False)
# Conditional mask measurements: NOT cell phenotype proportions.
THR=pd.read_csv(IROOT/'thresholds.tsv',sep='\t',index_col=0).iloc[:,0].to_dict()
cent=pd.read_csv(ROOT/'HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv',sep='\t').set_index('spot_id')
pixrows=[];comm=[]
for roi in T.index:
    z=np.load(IROOT/'roi'/f'{roi}.npz');tis=z['tissue'];ib=z['Iba1'].astype(np.float32);cc=z['CD163'].astype(np.float32);py=z['P2Y12'].astype(np.float32)
    ix=np.flatnonzero(ob['sample'].astype(str).to_numpy()==roi); xy=ob.iloc[ix][['x_centroid','y_centroid']].to_numpy()-cent.loc[roi,['x_center','y_center']].to_numpy(float)
    tf=json.loads((ROOT/'IMC_HE_Alignment/outputs/full_reproduction_tight_he/transforms'/f'{roi}_transforms.json').read_text());tr=tf['imc_methods'][tf['imc_best_method']]; L=np.array(tr['linear']);shift=np.array(tr['translation'])
    lo=xy.min(0)-300;hi=xy.max(0)+300;nx,ny=np.ceil((hi-lo)/5).astype(int);occ=np.zeros((ny,nx),bool);ji=((xy-lo)/5).astype(int);occ[ji[:,1],ji[:,0]]=True
    occ=ndimage.binary_dilation(occ,structure=np.hypot(*np.mgrid[-4:5,-4:5])<=4)
    yy,xx=np.nonzero(tis);pp=np.column_stack([xx+.5,yy+.5])@L.T+shift;ji=np.floor((pp-lo)/5).astype(int);valid=(ji[:,0]>=0)&(ji[:,0]<nx)&(ji[:,1]>=0)&(ji[:,1]<ny)
    ok=np.zeros(len(pp),bool);ok[valid]=occ[ji[valid,1],ji[valid,0]];cm=np.zeros_like(tis);cm[yy[ok],xx[ok]]=True
    pp=np.linalg.solve(L,(xy-shift).T).T;ji=np.floor(pp).astype(int);valid=(ji[:,0]>=0)&(ji[:,0]<tis.shape[1])&(ji[:,1]>=0)&(ji[:,1]<tis.shape[0]);ok=np.zeros(len(ix),bool);ok[valid]=tis[ji[valid,1],ji[valid,0]]
    comm.append(dict(roi=roi,patient=roi.split('_')[0],region=roi.split('_')[1],xenium_cell_coverage=ok.mean(),imc_tissue_coverage=cm.sum()/tis.sum(),**xr(ix[ok])))
    for scope,mask in [('whole',tis),('common',cm)]:
        b=(ib>=THR['Iba1'])&mask;c=(cc>=THR['CD163'])&mask;p=(py>=THR['P2Y12'])&mask
        pixrows.append(dict(roi=roi,scope=scope,CD163_area=c.sum()/mask.sum(),Iba1_area=b.sum()/mask.sum(),
                            CD163_ratio=c.sum()/b.sum() if b.sum() else np.nan,CD163_overlap=(c&b).sum()/b.sum() if b.sum() else np.nan,
                            CD163_mean_Iba1=cc[b].mean(),CD163_outside_Iba1_fraction=(c&~b).sum()/c.sum() if c.sum() else np.nan,
                            P2Y12_ratio=p.sum()/b.sum() if b.sum() else np.nan,P2Y12_overlap=(p&b).sum()/b.sum() if b.sum() else np.nan))
    print('pixel audit',roi,flush=True)
PI=pd.DataFrame(pixrows);PI.to_csv(O/'pixel_mask_readouts.tsv',sep='\t',index=False);CR=pd.DataFrame(comm).set_index('roi');CR.to_csv(O/'common_footprint_RNA.tsv',sep='\t')
pp=PI[PI.scope=='whole'].set_index('roi');checks['float16_cached_CD163_area_max_error']=float(abs(pp.CD163_area-im.CD163_area.reindex(pp.index)).max())
checks['float16_cached_Iba1_area_max_error']=float(abs(pp.Iba1_area-im.Iba1_area.reindex(pp.index)).max())
alt=[];ald=[]
for scope in ['whole','common']:
    rr=R if scope=='whole' else CR
    tb=rr.join(PI[PI.scope==scope].set_index('roi').drop(columns='scope'),how='inner')
    for x in ['mac_TGFBI','mac_CD163','mes_share']:
        for y in ['CD163_ratio','CD163_overlap','CD163_mean_Iba1','CD163_area','P2Y12_ratio','P2Y12_overlap']:
            s,d=calc(tb,x,y,-1 if y.startswith('P2Y12') else 1);alt.append(dict(scope=scope,x=x,y=y,**s));d['scope']=scope;d['x']=x;d['y']=y;ald.append(d)
pd.DataFrame(alt).to_csv(O/'alternative_readout_diagnostics.tsv',sep='\t',index=False);pd.concat(ald).to_csv(O/'alternative_patient_changes.tsv',sep='\t',index=False)
# Fixed-sign-margin null illustrates that binomial concordance is not a region-adjusted independence test.
v3=pd.concat(dd).query("test=='V3'");ct=pd.crosstab(v3.dx>0,v3.dy>0).reindex(index=[False,True],columns=[False,True],fill_value=0)
checks['V3_sign_table']=ct.to_numpy().tolist();checks['V3_fixed_margin_Fisher_p']=float(stats.fisher_exact(ct).pvalue)
# Input/file provenance, leave originals intact.
paths=[B/'01_validate.py',IROOT/'readouts.tsv',IROOT/'thresholds.tsv',nb/'exposures.npz',nb/'macrophages.tsv.gz',PIPE/'annotate/output/v1/gbm_annotated.h5ad']
(O/'input_hashes.json').write_text(json.dumps({str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in paths},indent=2))
(O/'checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2));print(S.to_string(index=False))
print(pd.DataFrame(alt).query("x=='mac_TGFBI' and y in ['CD163_ratio','CD163_overlap','CD163_mean_Iba1']").to_string(index=False))
