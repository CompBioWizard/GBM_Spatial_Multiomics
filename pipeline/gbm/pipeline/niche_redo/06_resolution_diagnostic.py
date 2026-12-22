"""Diagnostic check of whether the parsimony rule for the number of niches hid reproducible finer niches.

Exploratory follow-up; the v1 k-selection rule and results are left unchanged.  Refits the already-evaluated highest-silhouette state
resolution (k=7) with the same features, seed, weights and QC (via 03_resolution_checks.py) and reports its overlap with the k=5 parent
niches, patient recurrence and leave-one-patient-out recovery.  Output: output/v2_resolution_diagnostic/.
"""
from pathlib import Path
import importlib.util,json,datetime
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('res',HERE/'03_resolution_checks.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
OUT=HERE/'output/v2_resolution_diagnostic'

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'COMPLETE.json').exists():raise RuntimeError('Diagnostic already completed.')
    (OUT/'RULES.json').write_text(json.dumps(dict(date='2026-10-08',
        motivation='Checks whether the small number of reported niches reflects excessive coarsening rather than absent recurrence.',
        status='Exploratory follow-up. The original v1 k-selection rule and results remain untouched.',
        resolution='k=7 was already the highest-silhouette model in v1. Refit with the same features, seed, weights and QC; now inspect patient recurrence and leave-one-patient-out recovery.',
        recurrence='Same >=20 centers and >=5% of eligible ROI centers; count only adequate ROIs. Also report recovery on held-out patients with substantial reference presence, avoiding empty-patient averages.',
        caveat='Within-dataset recovery is not external replication. These features describe cell composition only, not functional transcriptional programs.'),indent=2))
    r.OUT=OUT
    G=pd.read_parquet(r.d.OUT/'grid_niches.parquet');counts=pd.read_parquet(r.d.OUT/'resolution_checks/state_counts.parquet')
    V=np.divide(counts.to_numpy(float),counts.sum(axis=1).to_numpy()[:,None],out=np.zeros(counts.shape),where=counts.sum(axis=1).to_numpy()[:,None]>0)
    r.run_view('state_k7',G,V,counts.columns.tolist(),k=7)
    old=pd.read_parquet(r.d.OUT/'resolution_checks/state_composition/grid_niches.parquet')
    new=pd.read_parquet(OUT/'state_k7/grid_niches.parquet')
    use=G.ok50&G.primary_adequate;w=r.d.weights(G[use])
    cross=pd.DataFrame(dict(old=old.loc[use,'niche'],new=new.loc[use,'niche'],weight=w))
    cross=cross.groupby(['old','new']).weight.sum().unstack(fill_value=0)
    cross.to_csv(OUT/'k5_to_k7_weighted_mass.tsv',sep='\t')
    summaries=[]
    for name,path in [('k5',r.d.OUT/'resolution_checks/state_composition'),('k7',OUT/'state_k7')]:
        shares=pd.read_csv(path/'ROI_niche_shares.tsv',sep='\t');defs=pd.read_csv(path/'niche_definitions.tsv',sep='\t')
        st=pd.read_csv(path/'leave_patient_out.tsv',sep='\t')
        for q in defs.itertuples():
            pts=shares.loc[(shares.niche==q.niche)&shares.substantial&shares.primary_adequate,'patient'].unique()
            z=st[(st.niche==q.niche)&st.held_patient.isin(pts)]
            summaries.append(dict(resolution=name,niche=q.niche,substantial_patients=len(pts),
                heldout_Jaccard_median=z.held_Jaccard.median(),heldout_Jaccard_min=z.held_Jaccard.min(),
                patients_recovered_Jaccard_ge_half=int(z.held_Jaccard.ge(.5).sum()),
                Jaccard_half_is='descriptive diagnostic cutoff, not prevalidated biological acceptance',
                patient_values='; '.join(f'{a.held_patient}:{a.held_Jaccard:.3f}' for a in z.itertuples())))
    result=pd.DataFrame(summaries);result.to_csv(OUT/'recurrence_and_recovery.tsv',sep='\t',index=False)
    # Descriptive check: how often is the cluster's named tumor state already
    # the most abundant malignant state? This is not independent validation.
    states=['AC-like','OPC-like','NPC-like','MES-like']
    dominant=np.argmax(counts.loc[use,states].to_numpy(),axis=1)
    labels=new.loc[use,'niche'].to_numpy();dominance=[]
    for j,st in {1:'OPC-like',2:'AC-like',3:'MES-like',4:'NPC-like'}.items():
        take=labels==j;match=dominant==states.index(st)
        dominance.append(dict(niche=j,name=st,weighted_fraction_same_dominant_state=float(w[take&match].sum()/w[take].sum())))
    pd.DataFrame(dominance).to_csv(OUT/'dominant_state_overlap.tsv',sep='\t',index=False)
    assert np.isclose(cross.to_numpy().sum(),1)
    original_ks=pd.read_csv(r.d.OUT/'resolution_checks/state_composition/k_selection.tsv',sep='\t')
    new_ks=pd.read_csv(OUT/'state_k7/k_selection.tsv',sep='\t')
    assert np.isclose(new_ks.silhouette.iloc[0],original_ks.loc[original_ks.k==7,'silhouette'].iloc[0])
    shares=pd.read_csv(OUT/'state_k7/ROI_niche_shares.tsv',sep='\t')
    np.testing.assert_allclose(shares.groupby('roi').share.sum(),1)
    for row in shares.itertuples():
        q=new[(new.roi==row.roi)&(new.niche>0)]
        assert len(q)==row.n_eligible and (q.niche==row.niche).sum()==row.n_centers
    (OUT/'VERIFIED.json').write_text(json.dumps(dict(status='PASS',same_k7_silhouette_as_v1=True,
        all_ROI_shares_recomputed=True,weighted_transition_mass=1),indent=2))
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(finished=datetime.datetime.now().isoformat(),status='complete'),indent=2))
    print(result.drop(columns='Jaccard_half_is').round(3).to_string(index=False))

if __name__=='__main__':main()
