#!/usr/bin/env python3
"""Five representative niche views -> macrophage environment -> expression, v6.

Reuse the frozen k=5 exploratory partition and existing expression estimates.
Add composition-ranked examples to the v5 geometric lookup; no DE refit.
"""
from pathlib import Path
import hashlib, json, os, re
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from scipy.ndimage import convolve
import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'cell_cell_interactions'
OUT = BASE / 'figures/design_v6'
OUT.mkdir(exist_ok=True)
N = ROOT / 'gbm/pipeline/niche_redo/output/v1'
S = N / 'resolution_checks/state_composition'
DE = ROOT / 'neighbour_de_redo/outer_environment/continuous/output/v1'
ANN = ROOT / 'gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad'
SOURCES = [ANN, S/'grid_niches.parquet', S/'niche_definitions.tsv',
           S/'ROI_niche_shares.tsv', S/'paired_Core_Edge.tsv', N/'ROI_quality.tsv',
           DE/'all_gene_results.csv', DE/'patient_slopes.csv', DE/'cells.csv',
           N/'resolution_checks/state_counts.parquet',
           ROOT/'gbm/pipeline/niche_redo/output/v2_resolution_diagnostic/recurrence_and_recovery.tsv']

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

hashes = {str(p.relative_to(ROOT)): sha(p) for p in SOURCES}
grid = pd.read_parquet(S/'grid_niches.parquet')
defs = pd.read_csv(S/'niche_definitions.tsv', sep='\t').set_index('niche')
shares = pd.read_csv(S/'ROI_niche_shares.tsv', sep='\t')
pairs = pd.read_csv(S/'paired_Core_Edge.tsv', sep='\t')
quality = pd.read_csv(N/'ROI_quality.tsv', sep='\t').set_index('roi')
recovery = pd.read_csv(SOURCES[-1], sep='\t')
a = ad.read_h5ad(ANN, backed='r'); obs = a.obs.copy(); a.file.close()
obs.index.name = 'cell'
obs = obs.reset_index().rename(columns={'sample': 'roi'})
assert not obs.cell.duplicated().any()
np.testing.assert_allclose(grid.x_um, grid.gx*25)
np.testing.assert_allclose(grid.y_um, grid.gy*25)
assert not grid.duplicated(['roi', 'gx', 'gy']).any()

# Assign only the containing 25-um square. Do not project across missing grids.
# The square's class was computed from a 50-um radius composition neighbourhood.
mac = obs[obs.annotation.eq('macrophage-like')].copy()
for xy, gc in [('x_centroid', 'gx'), ('y_centroid', 'gy')]:
    mac[gc] = np.floor(mac[xy].to_numpy(float)/25 + .5).astype(int)
mac = mac.merge(grid[['roi', 'gx', 'gy', 'niche']], on=['roi', 'gx', 'gy'],
                how='left', validate='many_to_one')
mac['niche'] = mac.niche.fillna(0).astype(int)
mac['primary_adequate'] = mac.roi.map(quality.primary_adequate)
mac['mapped'] = mac.niche.gt(0)
mac['context'] = mac.niche.map({0:'Unmapped', **{i:f'S{i}' for i in range(1,6)}})
assert len(mac) == obs.annotation.eq('macrophage-like').sum()
assert not mac.cell.duplicated().any()
# Independent coordinate-containment verification, including unmapped cells.
check = mac.sample(min(300, len(mac)), random_state=109)
for q in check.itertuples():
    z = grid[grid.roi.eq(q.roi)]
    inside = ((q.x_centroid >= z.x_um-12.5) & (q.x_centroid < z.x_um+12.5)
              & (q.y_centroid >= z.y_um-12.5) & (q.y_centroid < z.y_um+12.5))
    assert inside.sum() <= 1
    expected = int(z.loc[inside, 'niche'].iloc[0]) if inside.any() else 0
    assert expected == q.niche

rows = []
for roi, z in mac.groupby('roi', observed=True):
    q = quality.loc[roi]
    for k in range(6):
        n = int(z.niche.eq(k).sum())
        rows.append(dict(roi=roi, patient=q.patient, region=q.region, niche=k,
                         n_macrophages=n, total_macrophages=len(z),
                         share_all_macrophages=n/len(z), mapped_fraction=z.mapped.mean(),
                         primary_adequate=bool(q.primary_adequate)))
counts = pd.DataFrame(rows)
np.testing.assert_allclose(counts.groupby('roi').share_all_macrophages.sum(), 1)
mac[['cell','patient','roi','annotation','call_confidence','x_centroid','y_centroid',
     'gx','gy','niche','context','primary_adequate','mapped']].to_csv(OUT/'macrophage_niche_lookup.tsv.gz', sep='\t', index=False)
counts.to_csv(OUT/'macrophage_niche_by_ROI.tsv', sep='\t', index=False)
defs.to_csv(OUT/'displayed_niche_composition.tsv', sep='\t')
p4 = pairs[pairs.primary_pair & pairs.niche.eq(4)].copy()
assert len(p4)==6 and (p4.Core>p4.Edge).sum()==4
assert ((p4.Core==0)&(p4.Edge==0)).sum()==2
p4.to_csv(OUT/'displayed_S4_pairs.tsv', sep='\t', index=False)

res = pd.read_csv(DE/'all_gene_results.csv')
ps = pd.read_csv(DE/'patient_slopes.csv')
m = pd.read_csv(DE/'cells.csv')
assert len(m)==3666 and m.patient.nunique()==5
bridge = m[['cell','roi','patient','outer_tumour']].merge(
    mac[['cell','roi','niche','mapped','primary_adequate']],
    on=['cell','roi'], how='left', validate='one_to_one')
assert bridge.niche.notna().all()
bridge.to_csv(OUT/'DE_cells_niche_lookup.tsv.gz', sep='\t', index=False)
bridge.groupby(['patient','roi','niche','primary_adequate'], observed=True).agg(
    n_cells=('cell','size'), median_outer_tumour=('outer_tumour','median')).reset_index().to_csv(
    OUT/'DE_niche_coverage.tsv', sep='\t', index=False)
order = ['APOE','CD24','CCND1','ABCC9','COL1A1','MGP','TAGLN']
hits = res[res.q_model<.05].set_index('gene')
assert set(hits.index)==set(order)
hits = hits.loc[order].reset_index()
apoe = res.set_index('gene').loc['APOE']
ap = ps[ps.gene.eq('APOE')].copy()
hits.to_csv(OUT/'displayed_DE.csv', index=False)
ap.to_csv(OUT/'displayed_APOE_patients.csv', index=False)

PATIENTS = ['GBM1','GBM2','GBM3','GBM4','GBM5','GBM6','GBM7','GBM9','GBM10']
COLORS = ['#6295ce','#c87938','#72a668','#b95568','#8274a9']
NAMES = ['OPC-rich','AC-rich','NPC / microglia','MES / macrophage / stroma','Brain / vascular']
REG = {'Core':'#435d78','Edge':'#db9460'}
M_COL = '#353131'
W,H = 183,274
plt.rcParams.update({'font.family':'Arial','font.size':6.2,'axes.labelsize':6.2,
    'axes.titlesize':6.6,'xtick.labelsize':5.6,'ytick.labelsize':5.8,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.5,
    'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def nat(x): return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)',x)]
def axes(fig,x,y,w,h): return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(fig,x,y,s,**kw): return fig.text(x/W,1-y/H,s,va='top',**kw)
def panel(fig,x,y,letter,title):
    text(fig,x,y,letter,fontsize=9,weight='bold')
    text(fig,x+4,y+.25,title,fontsize=7.1,weight='bold')
def style(ax):
    ax.axvline(0,c='#a8afb3',lw=.65,zorder=0)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',color='#eeeeeb',lw=.5); ax.set_axisbelow(True)
def save(fig,name):
    for ext in ['png','pdf','svg']: fig.savefig(OUT/f'{name}.{ext}',dpi=350)
    plt.close(fig)

# Select before rendering: same geometry and composition-distance rule for all five.
FEATURES = ['AC-like','OPC-like','NPC-like','MES-like','macrophage','microglia','T','vascular','stromal','brain']
CELL_NAMES = ['AC','OPC','NPC','MES','Macrophage','Microglia','T','Vascular','Stroma','Other brain']
CELL_COLORS = ['#c87938','#477cba','#62a557','#b95568','#242424','#49bfae','#d86ca3','#825fb0','#b29a4a','#8b9aab']
CELL_MAP = {k:k for k in FEATURES[:4]}
CELL_MAP.update({'macrophage-like':'macrophage','microglia-like':'microglia','T-like':'T',
    'vascular':'vascular','fibroblast-like':'stromal', 'oligodendrocyte':'brain',
    'normal OPC':'brain','normal astrocyte':'brain','neuron':'brain','Low-RNA (QC)':'QC'})
obs['display_type'] = obs.annotation.astype(str).map(CELL_MAP)
assert obs.display_type.notna().all()
state_counts = pd.read_parquet(N/'resolution_checks/state_counts.parquet')
assert state_counts.index.equals(grid.index) and list(state_counts.columns)==FEATURES
candidate = grid.copy()
candidate['n50'] = state_counts.sum(axis=1)
candidate['patch_coverage'] = 0.
candidate['patch_class_fraction'] = 0.
candidate['profile_distance'] = np.nan
for roi,z in grid.groupby('roi', observed=True):
    xx=(z.gx-z.gx.min()).to_numpy(); yy=(z.gy-z.gy.min()).to_numpy()
    labels=np.zeros((yy.max()+1,xx.max()+1),int); labels[yy,xx]=z.niche
    valid=convolve((labels>0).astype(float),np.ones((7,7)),mode='constant')
    candidate.loc[z.index,'patch_coverage']=valid[yy,xx]/49
    for k in range(1,6):
        own=convolve((labels==k).astype(float),np.ones((7,7)),mode='constant')
        selected=z.niche.eq(k); ii=z.index[selected]
        candidate.loc[ii,'patch_class_fraction']=own[yy[selected],xx[selected]]/valid[yy[selected],xx[selected]]
        values=state_counts.loc[ii].to_numpy(float)
        values/=values.sum(axis=1,keepdims=True)
        candidate.loc[ii,'profile_distance']=((np.sqrt(values)-np.sqrt(defs.loc[k,FEATURES].to_numpy(float)))**2).sum(axis=1)
candidate['grid_index']=candidate.index
candidate=candidate.merge(shares[['roi','niche','substantial']],on=['roi','niche'],how='left',validate='many_to_one')
candidate['selectable']=(candidate.primary_adequate & candidate.substantial.eq(True)
    & candidate.n50.ge(20) & candidate.patch_coverage.ge(.90) & candidate.patch_class_fraction.ge(.50))
chosen=[]
for k in range(1,6):
    z=candidate[candidate.selectable & candidate.niche.eq(k)].sort_values(['profile_distance','roi','gx','gy'])
    assert len(z)>0
    q=z.iloc[0].copy(); q['eligible_candidates']=len(z); q['eligible_ROIs']=z.roi.nunique()
    chosen.append(q)
chosen=pd.DataFrame(chosen).set_index('niche',drop=False)
selected_cells=[]; local_composition=[]
for k,q in chosen.iterrows():
    z=obs[obs.roi.eq(q.roi)].copy()
    distance2=(z.x_centroid-q.x_um)**2+(z.y_centroid-q.y_um)**2
    core=z[distance2.le(50**2) & ~z.display_type.eq('QC')]
    direct=core.display_type.value_counts().reindex(FEATURES,fill_value=0)
    np.testing.assert_array_equal(direct,state_counts.loc[int(q.grid_index),FEATURES])
    cut=z[z.x_centroid.between(q.x_um-75,q.x_um+75) & z.y_centroid.between(q.y_um-75,q.y_um+75)].copy()
    cut['example_niche']=k;cut['in_50um_neighbourhood']=((cut.x_centroid-q.x_um)**2+(cut.y_centroid-q.y_um)**2).le(2500)
    selected_cells.append(cut)
    for typ,count in direct.items():
        local_composition.append(dict(niche=k,roi=q.roi,cell_type=typ,count=int(count),
            total=int(direct.sum()),fraction=count/direct.sum(),class_average=defs.loc[k,typ]))
local_composition=pd.DataFrame(local_composition)
chosen.to_csv(OUT/'selected_niche_examples.tsv',sep='\t',index=False)
candidate.to_csv(OUT/'example_selection_candidates.tsv.gz',sep='\t',index=False)
local_composition.to_csv(OUT/'example_local_composition.tsv',sep='\t',index=False)
pd.concat(selected_cells)[['cell','roi','x_centroid','y_centroid','annotation','display_type',
    'call_confidence','example_niche','in_50um_neighbourhood']].to_csv(OUT/'example_cells.tsv.gz',sep='\t',index=False)

def full_roi(ax,q):
    z=grid[grid.roi.eq(q.roi)]
    arr=np.full((z.gy.max()-z.gy.min()+1,z.gx.max()-z.gx.min()+1),np.nan)
    arr[(z.gy-z.gy.min()).to_numpy(),(z.gx-z.gx.min()).to_numpy()]=z.niche
    cm=ListedColormap(['#e3e3df']+COLORS);cm.set_bad('white')
    ax.imshow(arr,origin='lower',interpolation='nearest',cmap=cm,vmin=-.5,vmax=5.5,alpha=.65,
        extent=[z.gx.min()*25-12.5,z.gx.max()*25+12.5,z.gy.min()*25-12.5,z.gy.max()*25+12.5])
    ax.add_patch(Rectangle((q.x_um-75,q.y_um-75),150,150,fill=False,edgecolor='black',lw=.7))
    ext=max(z.x_um.max()-z.x_um.min(),z.y_um.max()-z.y_um.min())+50
    cx=(z.x_um.min()+z.x_um.max())/2;cy=(z.y_um.min()+z.y_um.max())/2
    ax.set(xlim=(cx-ext/2,cx+ext/2),ylim=(cy+ext/2,cy-ext/2),aspect='equal');ax.axis('off')

def local_view(ax,q,large=False):
    ax.set_facecolor('#fcfcfa')
    # Draw actual grid-footprint boundaries; not a synthetic biological cell boundary.
    z=grid[grid.roi.eq(q.roi) & grid.x_um.between(q.x_um-100,q.x_um+100)
           & grid.y_um.between(q.y_um-100,q.y_um+100)]
    own=set(zip(z.loc[z.niche.eq(q.niche),'gx'],z.loc[z.niche.eq(q.niche),'gy']))
    for gx,gy in own:
        x,y=gx*25,gy*25
        for dx,dy,edge in [(1,0,([x+12.5]*2,[y-12.5,y+12.5])),
                          (-1,0,([x-12.5]*2,[y-12.5,y+12.5])),
                          (0,1,([x-12.5,x+12.5],[y+12.5]*2)),
                          (0,-1,([x-12.5,x+12.5],[y-12.5]*2))]:
            if (gx+dx,gy+dy) not in own: ax.plot(*edge,c=COLORS[int(q.niche)-1],lw=.8,alpha=.7)
    cut=selected_cells[int(q.niche)-1]
    for typ,color in zip(FEATURES,CELL_COLORS):
        c=cut[cut.display_type.eq(typ)]
        ax.scatter(c.x_centroid,c.y_centroid,s=(13 if large else 6.5) if typ=='macrophage' else (10 if large else 5),
                   c=color,lw=.15 if typ=='macrophage' else .1,edgecolor='white',zorder=4,rasterized=True)
    qc=cut[cut.display_type.eq('QC')]
    ax.scatter(qc.x_centroid,qc.y_centroid,s=5 if large else 3,c='#bcbcbc',marker='x',lw=.4,zorder=3)
    ax.add_patch(Circle((q.x_um,q.y_um),50,fill=False,edgecolor='#50555a',lw=.7,ls=(0,(3,2)),zorder=5))
    ax.plot([q.x_um-66,q.x_um-16],[q.y_um+65]*2,c='black',lw=1.1,zorder=7)
    ax.text(q.x_um-41,q.y_um+58,'50 µm',ha='center',fontsize=6 if large else 4.8,zorder=7,
            bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.85))
    ax.set(xlim=(q.x_um-75,q.x_um+75),ylim=(q.y_um+75,q.y_um-75),aspect='equal',xticks=[],yticks=[])
    for sp in ax.spines.values(): sp.set_visible(True);sp.set_linewidth(.65);sp.set_edgecolor(COLORS[int(q.niche)-1])

def examples_row(fig):
    panel(fig,4,4,'a','What the five niches look like')
    text(fig,4,10,'Matched 150 × 150 µm views; dots show cell types; dashed circle = 50 µm neighbourhood',fontsize=5.6,color='#555555')
    titles=['OPC-rich','AC-rich','NPC / microglia','MES / macrophage\n/ stroma','Brain / vascular']
    for k,q in chosen.iterrows():
        x=4+(k-1)*35.2
        text(fig,x,18,f'S{k}  {titles[k-1]}',fontsize=5.8,weight='bold',color=COLORS[k-1],linespacing=1.15)
        text(fig,x,26,q.roi.replace('_',' '),fontsize=5.1,color='#555555')
        full_roi(axes(fig,x+24,17,9,11),q)
        local_view(axes(fig,x,32,33,33),q)
        d=local_composition[local_composition.niche.eq(k)].set_index('cell_type')
        dominant={'AC-like':'AC','OPC-like':'OPC','NPC-like':'NPC','MES-like':'MES','brain':'Brain'}
        main=['OPC-like','AC-like','NPC-like','MES-like','brain'][k-1]
        other=['microglia','macrophage','microglia','macrophage','vascular'][k-1]
        other_label={'microglia':'microglia','macrophage':'macrophages','vascular':'vascular'}[other]
        text(fig,x,67,f'{dominant[main]} {d.loc[main,"fraction"]:.0%}; {other_label} {d.loc[other,"fraction"]:.0%}',fontsize=4.9)
        text(fig,x,71,f'n = {int(q.n50)} within dashed circle',fontsize=4.9,color='#666666')
    for j,(label,color) in enumerate(zip(CELL_NAMES,CELL_COLORS)):
        x=4+(j%5)*35.2;y=77+(j//5)*4.5
        text(fig,x,y,'●',fontsize=6,color=color)
        text(fig,x+3,y+.2,label,fontsize=5.2)
    text(fig,145,86,'Grey ×: QC-labelled cells',fontsize=4.8,color='#888888')

def composition_panel(fig):
    panel(fig,4,93,'b','Composition across patients')
    ax=axes(fig,13,104,62,28)
    val=defs.loc[range(1,6),FEATURES].to_numpy()
    ax.imshow(val,vmin=0,vmax=.75,cmap='YlOrRd',aspect='auto')
    for i in range(5):
        for j in range(10):ax.text(j,i,f'{val[i,j]*100:.0f}',ha='center',va='center',fontsize=4.5,color='white' if val[i,j]>.42 else '#333333')
    ax.set_yticks(range(5),[f'S{k}' for k in range(1,6)])
    ax.set_xticks(range(10),['AC','OPC','NPC','MES','Mac.','Micro.','T','Vasc.','Stroma','Brain'],rotation=60,ha='right')
    ax.tick_params(length=0,pad=2)
    for sp in ax.spines.values():sp.set_visible(False)
    text(fig,79,100,'Patients',fontsize=4.8)
    for i,k in enumerate(range(1,6)):text(fig,81,104+28*(i+.5)/5-.8,f'{int(defs.loc[k,"substantial_patients"])}/9',fontsize=5.3)
    text(fig,4,145,'Weighted composition (%); exploratory k = 5',fontsize=5.2,color='#666666')

def regional_panel(fig):
    panel(fig,96,93,'c','Regional distribution of the S4 niche')
    ax=axes(fig,110,104,64,28)
    for i,p in enumerate(sorted(p4.patient,key=nat)):
        q=p4.set_index('patient').loc[p]
        ax.plot([q.Core,q.Edge],[i,i],c='#bcb9b5',lw=.75)
        ax.scatter(q.Core,i,s=20,c=REG['Core'],marker='o',edgecolor='white',lw=.3,zorder=3)
        ax.scatter(q.Edge,i,s=10,c=REG['Edge'],marker='s',edgecolor='white',lw=.2,zorder=4)
    ax.set(yticks=range(6),yticklabels=sorted(p4.patient,key=nat),ylim=(5.6,-.6),
        xlim=(-.025,.42),xticks=[0,.2,.4],xticklabels=['0%','20%','40%'])
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',color='#eee',lw=.5)
    ax.set_xlabel('S4 fraction of eligible grids',fontsize=5.4,labelpad=1)
    text(fig,97,144,'4 Core higher; 2 absent in both. Not Core-exclusive.',fontsize=5.1,color='#666666')
    fig.legend([Line2D([],[],color='none',marker=mk,markerfacecolor=REG[r],markeredgecolor='none',markersize=2.8)
        for r,mk in [('Core','o'),('Edge','s')]],['Core','Edge'],bbox_to_anchor=(99/W,1-98/H),loc='upper left',
        ncol=2,frameon=False,fontsize=5.1,handletextpad=.2,columnspacing=.7,borderaxespad=0)

def bridge_panel(fig):
    panel(fig,4,156,'d','Macrophages across niches and continuous environments')
    text(fig,4,163,'Niche membership (all macrophages)',fontsize=5.8,weight='bold')
    ax=axes(fig,12,171,77,26)
    for i,p in enumerate(PATIENTS):
        for j,r in enumerate(['Core','Edge']):
            x=i+(-.19 if j==0 else .19);roi=f'{p}_{r}'
            if roi not in quality.index:ax.text(x,.02,'×',ha='center',va='bottom',color='#777',fontsize=6);continue
            if not quality.loc[roi,'primary_adequate']:
                ax.bar(x,1,width=.30,facecolor='white',edgecolor='#bbb',hatch='////',lw=.4);continue
            z=counts[counts.roi.eq(roi)].set_index('niche');bottom=0
            for k in [1,2,3,4,5,0]:
                value=z.loc[k,'share_all_macrophages'];ax.bar(x,value,bottom=bottom,width=.3,color='#d4d4d1' if k==0 else COLORS[k-1],edgecolor='none');bottom+=value
    ax.set(xlim=(-.65,8.6),ylim=(0,1),xticks=range(9),xticklabels=[p[3:] for p in PATIENTS],
        yticks=[0,.5,1],yticklabels=['0%','50%','100%'])
    ax.tick_params(axis='x',length=0);ax.set_xlabel('GBM patient | each pair: Core, Edge',fontsize=5.1,labelpad=1.4)
    text(fig,4,205,'S1–S5: colours in a; grey: unmapped; hatch: limited coverage',fontsize=4.9,color='#666')
    text(fig,4,209,'×: RNA unavailable. n = 13–1,431/ROI; all counts in v5 companion.',fontsize=4.8,color='#666')
    text(fig,98,163,'Expression exposure: surrounding tumour fraction',fontsize=5.5,weight='bold')
    ax=axes(fig,98,173,24,23)
    ax.add_patch(Circle((0,0),100,facecolor='#e8ecf3',edgecolor='#6f8395',lw=.8))
    ax.add_patch(Circle((0,0),30,facecolor='white',edgecolor='#909090',lw=.7,ls='--'))
    ax.add_patch(Circle((0,0),8,facecolor=M_COL,edgecolor='none'))
    ax.plot([0,77],[0,-64],color='#718095',lw=.65)
    ax.text(45,-84,'100 µm',fontsize=4.8,ha='center');ax.text(-40,8,'30',fontsize=4.8,ha='center')
    ax.set(xlim=(-125,125),ylim=(-120,120),aspect='equal');ax.axis('off')
    ax=axes(fig,137,174,40,23)
    pats=sorted(m.patient.unique(),key=nat);values=[m.loc[m.patient.eq(p),'outer_tumour'].to_numpy() for p in pats]
    vp=ax.violinplot(values,positions=range(5),vert=False,widths=.7,showextrema=False,bw_method=.25)
    for i,(body,v) in enumerate(zip(vp['bodies'],values)):
        body.set_facecolor(plt.get_cmap('viridis')(np.median(v)));body.set_edgecolor('none');body.set_alpha(.65)
        q1,mid,q3=np.quantile(v,[.25,.5,.75]);ax.plot([q1,q3],[i,i],lw=1,c='#30383d');ax.scatter(mid,i,s=6,facecolor='white',edgecolor='#30383d',lw=.3,zorder=3)
    ax.set(yticks=range(5),yticklabels=pats,ylim=(4.6,-.6),xlim=(-.03,1.03),xticks=[0,.5,1],xticklabels=['0%','50%','100%'])
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_xlabel('30–100 µm tumour fraction',fontsize=5,labelpad=1.4)
    text(fig,98,205,'5 patients, 3,666 cells; inner 0–30 µm context adjusted.',fontsize=4.9,color='#666')
    text(fig,98,209,'The expression model tests this continuum, not S4 membership.',fontsize=4.8,color='#945271')

def expression_panels(fig):
    panel(fig,4,220,'e','Environment-associated expression')
    panel(fig,119,220,'f','APOE across patients')
    ax=axes(fig,21,232,72,23)
    for i,row in enumerate(hits.itertuples()):
        for col,color,mark,dy in [('log2_per20pct','#ab4569','o',-.20),('unit_log2_per20pct','#4b739a','s',0),('block200_log2_per20pct','#c19943','^',.20)]:
            ax.scatter(getattr(row,col),i+dy,s=8,c=color,marker=mark,lw=0,zorder=3)
        ax.text(1.035,i,f'{row.q_model:.3g}',transform=ax.get_yaxis_transform(),fontsize=5.2,va='center')
    ax.set(yticks=range(7),yticklabels=hits.gene,ylim=(6.6,-.6),xlim=(-.68,.53),xticks=[-.5,0,.5]);style(ax)
    ax.set_xlabel('Conditional log2 rate ratio / +20 percentage points',fontsize=5.3,labelpad=1.5)
    ax.text(1.035,1.03,'Main q',transform=ax.transAxes,fontsize=5.2)
    for label in ax.get_yticklabels():
        if label.get_text()=='APOE':label.set_weight('bold');label.set_color('#ab4569')
    fig.legend([Line2D([],[],color='none',marker=mk,markerfacecolor=c,markeredgecolor='none',markersize=2.5)
        for c,mk in [('#ab4569','o'),('#4b739a','s'),('#c19943','^')]],['Main','Add RNA unit','200 µm blocks'],
        bbox_to_anchor=(9/W,1-226/H),loc='upper left',ncol=3,frameon=False,fontsize=5.1,handletextpad=.2,columnspacing=.8,borderaxespad=0)
    ax=axes(fig,132,232,43,20)
    z=ap.set_index('patient').loc[sorted(ap.patient,key=nat)].reset_index()
    for i,q in enumerate(z.itertuples()):
        ax.plot([0,q.slope_log1pCP10K],[i,i],c='#e3d1d6',lw=1.1)
        ax.scatter(q.slope_log1pCP10K,i,s=12,c='#ab4569',edgecolor='white',lw=.3,zorder=3)
        ax.text(q.slope_log1pCP10K+.035,i,f'{q.slope_log1pCP10K:+.2f}',fontsize=5.1,va='center')
    ax.set(yticks=range(5),yticklabels=z.patient,ylim=(4.5,-.5),xlim=(-.1,1),xticks=[0,.4,.8]);style(ax)
    ax.set_xlabel('log2(1 + CP10K) slope / +20 pp',fontsize=5.1,labelpad=1.5)
    text(fig,120,264,f'4/5 positive; patient-slope BH q = {apoe.q_patient_slope:.3f}',fontsize=5,color='#666')
    text(fig,4,270,'e: exploratory GLMM; BH across 321 genes. f: patient-level sensitivity. No niche-specific DE test was performed.',fontsize=5,color='#666')

fig=plt.figure(figsize=(W/25.4,H/25.4))
examples_row(fig);composition_panel(fig);regional_panel(fig);bridge_panel(fig);expression_panels(fig)
save(fig,'neighborhood_five_niche_examples')

# Larger standalone example sheet for easy inspection and reuse.
fig=plt.figure(figsize=(12,5.1))
for k,q in chosen.iterrows():
    x=.02+(k-1)*.198
    fig.text(x,.97,f'S{k}  {NAMES[k-1]}',fontsize=9,weight='bold',color=COLORS[k-1],va='top')
    fig.text(x,.915,q.roi.replace('_',' '),fontsize=8,va='top')
    full_roi(fig.add_axes([x+.122,.745,.058,.14]),q)
    local_view(fig.add_axes([x,.285,.182,.43]),q,large=True)
    d=local_composition[local_composition.niche.eq(k)].sort_values('fraction',ascending=False).head(3)
    desc='; '.join(f'{CELL_NAMES[FEATURES.index(r.cell_type)]} {r.fraction:.0%}' for r in d.itertuples())
    fig.text(x,.265,desc.replace('; ','\n'),fontsize=7,va='top',linespacing=1.5)
    fig.text(x,.135,f'n = {int(q.n50)} within 50 µm',fontsize=7,va='top',color='#555')
handles=[Line2D([],[],marker='o',color='none',markerfacecolor=c,markeredgecolor='none',markersize=4) for c in CELL_COLORS]
fig.legend(handles,CELL_NAMES,loc='lower center',bbox_to_anchor=(.5,.035),ncol=10,frameon=False,fontsize=7,
    handletextpad=.3,columnspacing=.9)
fig.text(.5,.017,'Same 150 × 150 µm field size; dots = cell centroids; dashed circle = 50 µm analysis radius. Insets locate each crop in the full ROI.',
         ha='center',fontsize=7,color='#555')
save(fig,'five_niche_examples')

for p in SOURCES:assert sha(p)==hashes[str(p.relative_to(ROOT))]
manifest=dict(version='design_v6',size_mm=[W,H],source_sha256=hashes,
    reused_statistics_from='design_v5',new_significance_tests=False,
    selection=dict(adequate_ROI=True,substantial_niche_in_ROI=True,min_cells_in_50um=20,
        patch_window_grid='7x7 centres, 25 um pitch',min_valid_grid_fraction=.90,min_target_class_fraction=.50,
        ranking='minimum squared distance of sqrt 50um proportions to sqrt weighted class-average proportions',
        ties='roi lexicographic, gx, gy',number_per_niche=1,expression_not_used=True),
    crop_um=[150,150],analysis_radius_um=50,independent_direct_count_checks=5,
    chosen=chosen[['niche','roi','x_um','y_um','n50','profile_distance','eligible_candidates']].to_dict('records'),
    source_files_unchanged=True)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(chosen[['roi','x_um','y_um','n50','eligible_candidates','profile_distance']].to_string())
