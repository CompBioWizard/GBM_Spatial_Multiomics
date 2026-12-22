#!/usr/bin/env python3
"""Plot the five niche examples in tissue context, with niche recurrence across patients and ROIs.

Reuses the five example centres of cell_cell_interactions/figures/design_v6/selected_niche_examples.tsv and the
frozen RNA cell-type labels; niche assignments, clustering and DE are not recomputed (display only).
Each example is a 200 x 200 um window shown in three rows: the full-ROI niche grid (unsmoothed 25-um grid), the
raw same-section H&E mapped into the Xenium coordinate frame with the selected per-core affine (bilinear
interpolation, no colour adjustment), and the vendor Xenium nuclear polygons coloured by the frozen annotation
(nuclei outside the annotation set and Low-RNA (QC) nuclei in grey).
Occurrence of a niche in an ROI: >= 20 assigned grids and >= 5% of the ROI's eligible grids, over the 15 ROIs with
adequate coverage from 9 patients; counts are recomputed from ROI_niche_shares.tsv and checked against
niche_definitions.tsv.
Outputs (cell_cell_interactions/figures/design_v8/): five_niches_tissue_context.{png,pdf,svg},
registration_overlay_check.png, niche_occurrence_summary.tsv, display_windows.tsv, displayed_nuclei.tsv.gz,
manifest.json (SHA-256 of inputs) and a plain-text display note.
"""
from pathlib import Path
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import anndata as ad
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
import tifffile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'cell_cell_interactions/figures/design_v8'
OUT.mkdir(exist_ok=True)
V6 = ROOT / 'cell_cell_interactions/figures/design_v6'
N = ROOT / 'gbm/pipeline/niche_redo/output/v1/resolution_checks/state_composition'
HE = ROOT / 'HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff'
TR = ROOT / 'HE_Xenium_Dissections/Xenium_HE_alignment/alignment_results/transforms/per_core_affine_xenium_um_to_he_px_refit.json'
ANN = ROOT / 'gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad'
BOUND = ROOT / 'Xenium Dataset/nucleus_boundaries.parquet'
chosen = pd.read_csv(V6 / 'selected_niche_examples.tsv', sep='\t').sort_values('niche')
assert list(chosen.niche) == [1, 2, 3, 4, 5]
grid = pd.read_parquet(N / 'grid_niches.parquet')
shares = pd.read_csv(N / 'ROI_niche_shares.tsv', sep='\t')
eligible = shares[shares.primary_adequate].copy()
assert eligible.roi.nunique() == 15 and eligible.patient.nunique() == 9
assert (eligible.substantial == ((eligible.n_centers >= 20) & (eligible.share >= .05))).all()
occurrence = eligible[eligible.substantial].groupby('niche').agg(
    patients=('patient','nunique'), rois=('roi','nunique'),
    Core=('region', lambda x: int((x == 'Core').sum())),
    Edge=('region', lambda x: int((x == 'Edge').sum())),
    roi_list=('roi', lambda x: ';'.join(sorted(x))))
defs = pd.read_csv(N / 'niche_definitions.tsv', sep='\t').set_index('niche')
np.testing.assert_array_equal(occurrence.patients, defs.substantial_patients)
np.testing.assert_array_equal(occurrence.Core, defs.substantial_Core_ROIs)
np.testing.assert_array_equal(occurrence.Edge, defs.substantial_Edge_ROIs)
occurrence.to_csv(OUT / 'niche_occurrence_summary.tsv', sep='\t')
a = ad.read_h5ad(ANN, backed='r')
obs = a.obs.copy()
a.file.close()
assert obs.index.is_unique
polys = pd.read_parquet(BOUND)
tr = json.loads(TR.read_text())
assert tr['level0_mpp_um'] == .25

FEATURES = ['AC-like','OPC-like','NPC-like','MES-like','macrophage','microglia','T','vascular','stromal','brain']
LABELS = ['AC','OPC','NPC','MES','Macrophage','Microglia','T cell','Vascular','Stroma','Other brain']
COLORS = ['#c87938','#477cba','#62a557','#b95568','#242424','#49bfae','#d86ca3','#825fb0','#b29a4a','#8b9aab']
CELL_MAP = {k:k for k in FEATURES[:4]}
CELL_MAP.update({'macrophage-like':'macrophage','microglia-like':'microglia','T-like':'T',
    'vascular':'vascular','fibroblast-like':'stromal','oligodendrocyte':'brain',
    'normal OPC':'brain','normal astrocyte':'brain','neuron':'brain','Low-RNA (QC)':'Unclassified / QC'})
types = obs.annotation.astype(str).map(CELL_MAP)
assert types.notna().all()
palette = dict(zip(FEATURES, COLORS))
palette['Unclassified / QC'] = '#dddddd'
NC = ['#6295ce','#c87938','#72a668','#b95568','#8274a9']
NAMES = ['OPC-rich','AC-rich','NPC / microglia','MES / macrophage / stroma','Brain / vascular']
SIDE, HALF, PIX = 200., 100., 800
plt.rcParams.update({'font.family':'Arial','font.size':7,'pdf.fonttype':42,
                    'svg.fonttype':'none','savefig.facecolor':'white'})
records, displayed, scenes = [], [], []
for q in chosen.itertuples():
    x0,x1,y0,y1 = q.x_um-HALF,q.x_um+HALF,q.y_um-HALF,q.y_um+HALF
    t = tr['transforms'][q.roi]
    assert t['guard_pass'], q.roi
    m = t['affine_um_to_he_localpx_selected']
    hp = HE / f'{q.roi}_HE_tight_level0_0p25um.ome.tif'
    im = tifffile.imread(hp)
    # Preserve all RGB values apart from interpolation required for registration.
    xx, yy = np.meshgrid(x0+(np.arange(PIX)+.5)*SIDE/PIX, y0+(np.arange(PIX)+.5)*SIDE/PIX)
    hx,hy = m['a']*xx+m['b']*yy+m['c'], m['d']*xx+m['e']*yy+m['f']
    assert hx.min() >= 0 and hx.max() < im.shape[1]-1
    assert hy.min() >= 0 and hy.max() < im.shape[0]-1
    crop = np.stack([map_coordinates(im[:,:,c], [hy,hx], order=1, mode='constant', cval=255)
                     for c in range(3)], axis=-1)
    del im
    # Obtain complete polygons intersecting the viewport, including cells absent
    # from the frozen annotation set, which remain explicitly grey.
    hit = polys.vertex_x.between(x0,x1) & polys.vertex_y.between(y0,y1)
    ids = set(polys.loc[hit,'cell_id'])
    p = polys[polys.cell_id.isin(ids)]
    shapes, colors = [], []
    n_ann = n_qc = 0
    for cid, g in p.groupby('cell_id', sort=False):
        ct = types.get(cid, 'Unclassified / QC')
        if cid in obs.index:
            assert obs.loc[cid,'sample'] == q.roi, (cid, q.roi)
            n_ann += 1
        n_qc += ct == 'Unclassified / QC'
        v = g[['vertex_x','vertex_y']].to_numpy(float)
        shapes.append(v - [x0,y0]); colors.append(palette[ct])
        displayed.append(dict(niche=q.niche,roi=q.roi,cell=cid,display_type=ct,
                              frozen_annotation_available=cid in obs.index))
    scenes.append(dict(q=q,crop=crop,shapes=shapes,colors=colors))
    records.append(dict(niche=q.niche,roi=q.roi,center_x_um=q.x_um,center_y_um=q.y_um,
        display_width_um=SIDE,n_polygons_intersecting_view=len(shapes),
        n_frozen_annotated=n_ann,n_unclassified_or_qc=n_qc,
        transform=t['selected_transform'],roi_median_registration_distance_um=t['median_matched_distance_um']))
    print(q.roi, len(shapes), 'nuclei; unclassified / QC', n_qc, flush=True)

fig = plt.figure(figsize=(12.6,8.2))
fig.text(.052,.979,'Five niche examples in tissue context',fontsize=14,weight='bold',va='top')
fig.text(.052,.947,'Same selected locations; registered H&E and RNA-annotated nuclei shown at the same scale',fontsize=9,color='#555555',va='top')
width=.172; xs=[.052+i*.186 for i in range(5)]
height=width*12.6/8.2

def format_local(ax):
    ax.set(xlim=(0,SIDE),ylim=(SIDE,0),aspect='equal',xticks=[],yticks=[])
    for sp in ax.spines.values(): sp.set_visible(False)

def bar(ax,color='black'):
    ax.plot([142,192],[190,190],color=color,lw=2.3,solid_capstyle='butt')
    ax.text(167,184,'50 µm',ha='center',va='bottom',fontsize=7,color=color)

for i,s in enumerate(scenes):
    q=s['q']; x=xs[i]
    fig.text(x,.900,f'S{q.niche}  {NAMES[i]}',fontsize=8.3,weight='bold',va='top',color=NC[i])
    fig.text(x,.875,q.roi.replace('_',' '),fontsize=7.4,color='#666666',va='top')
    oc = occurrence.loc[q.niche]
    fig.text(x,.852,f'{oc.patients}/9 patients · {oc.rois}/15 ROIs',fontsize=7.4,weight='bold',va='top')
    fig.text(x,.834,f'Core {oc.Core}/7 · Edge {oc.Edge}/8',fontsize=7,color='#555555',va='top')
    # Full-ROI context: original unsmoothed 25-um grid assignments.
    ax=fig.add_axes([x+.0475,.699,.077,.118])
    g=grid[grid.roi.eq(q.roi)]
    mat=np.zeros((g.gy.max()-g.gy.min()+1,g.gx.max()-g.gx.min()+1),int)
    mat[g.gy-g.gy.min(),g.gx-g.gx.min()]=g.niche
    ext=[g.x_um.min()-12.5,g.x_um.max()+12.5,g.y_um.max()+12.5,g.y_um.min()-12.5]
    ax.imshow(mat,cmap=ListedColormap(['#eeeeee']+NC),vmin=0,vmax=5,interpolation='nearest',extent=ext)
    ax.add_patch(Rectangle((q.x_um-HALF,q.y_um-HALF),SIDE,SIDE,fill=False,ec='white',lw=2))
    ax.add_patch(Rectangle((q.x_um-HALF,q.y_um-HALF),SIDE,SIDE,fill=False,ec='#111111',lw=.8))
    ax.axis('off')
    ax=fig.add_axes([x,.425,width,height]); ax.imshow(s['crop'],extent=[0,SIDE,SIDE,0]);format_local(ax);bar(ax)
    ax=fig.add_axes([x,.139,width,height]);ax.set_facecolor('#fafafa')
    ax.add_collection(PolyCollection(s['shapes'],facecolors=s['colors'],edgecolors='white',linewidths=.22))
    format_local(ax);bar(ax)
fig.text(.025,.78,'Niche map',rotation=90,ha='center',va='center',fontsize=9,weight='bold')
fig.text(.025,.557,'H&E',rotation=90,ha='center',va='center',fontsize=9,weight='bold')
fig.text(.025,.271,'RNA cell types',rotation=90,ha='center',va='center',fontsize=9,weight='bold')
handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS,LABELS)]
handles.append(Patch(facecolor='#dddddd',label='Unclassified / QC'))
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.077),ncol=6,frameon=False,fontsize=8,
           columnspacing=1.4,handlelength=1.1,handletextpad=.4)
fig.text(.052,.053,'200 × 200 µm fields. Nuclear shapes: vendor Xenium polygons; colours: frozen RNA annotation.',fontsize=7.7,color='#555555')
fig.text(.052,.032,'Occurrence: ≥20 assigned grids AND ≥5% of eligible grids in an ROI; 15 adequate ROIs from 9 patients.',fontsize=7.7,color='#555555')
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'five_niches_tissue_context.{ext}',dpi=250)
plt.close(fig)

# Registration sanity-check sheet, not a substitute for quantitative matching QC.
fig,axs=plt.subplots(1,5,figsize=(13,3))
for ax,s in zip(axs,scenes):
    ax.imshow(s['crop'],extent=[0,SIDE,SIDE,0])
    ax.add_collection(PolyCollection(s['shapes'],facecolors='none',edgecolors='#00b6ff',linewidths=.4))
    format_local(ax);ax.set_title(s['q'].roi,fontsize=9)
fig.suptitle('Registration display check: Xenium nuclear polygons on registered H&E',fontsize=11)
fig.tight_layout();fig.savefig(OUT/'registration_overlay_check.png',dpi=180);plt.close(fig)
pd.DataFrame(records).to_csv(OUT/'display_windows.tsv',sep='\t',index=False)
pd.DataFrame(displayed).to_csv(OUT/'displayed_nuclei.tsv.gz',sep='\t',index=False)
sources=[Path(__file__),TR,ANN,BOUND,V6/'selected_niche_examples.tsv',N/'grid_niches.parquet',N/'ROI_niche_shares.tsv',N/'niche_definitions.tsv']
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(OUT/'DISPLAY_NOTES.txt').write_text('''Five niche examples in tissue context, literature-informed layout (design_v8)

Under each niche title, the number of patients and ROIs in which the niche occurs is shown; the five locations, display windows and images are the same as in design_v7.
Occurrence: at least 20 grids of the ROI are assigned to the niche, and these make up at least 5% of the ROI's eligible grids. Denominator: 9 patients and 15 ROIs with adequate coverage (7 Core, 8 Edge). GBM4_Core and GBM6_Core have insufficient coverage and are not counted; GBM2_Edge has no eligible RNA input.
Counts were recomputed independently from the per-ROI table and checked against niche_definitions.tsv for the number of patients, Core ROIs and Edge ROIs.
S1: 5 patients, 6 ROIs (3 Core + 3 Edge); S2: 6 patients, 8 ROIs (4 + 4); S3: 4 patients, 4 ROIs (1 + 3); S4: 5 patients, 5 ROIs (5 + 0); S5: 5 patients, 5 ROIs (1 + 4).
S4 makes up 4.25% of GBM1_Edge and 0.083% of GBM7_Edge, below the occurrence threshold; S4 is therefore not described as exclusive to Core.
Occurrence across ROIs is not an independent validation of the clustering; the leave-one-patient-out recovery stability is reported separately, and the five niches are not described as equally stable.

Only the display differs; clustering, labels, DE and statistical tests were not rerun. The five centres and the composition-distance selection rule of design_v6 are reused; locations were not chosen on the basis of H&E.
Display windows are a uniform 200 x 200 um and show tissue context; the 50 um analysis radius is unchanged.
Row 1: existing niche grid of the whole ROI; the black box marks the window shown in rows 2 and 3. Grids are not smoothed; grey = unassigned or missing.
Row 2: same-section H&E mapped into the Xenium coordinate frame with the selected affine transform (which passed the stability check), bilinear interpolation, without colour adjustment, enhancement or background removal.
Row 3: simplified nuclear polygons from the vendor Xenium nucleus_boundaries.parquet, coloured by the frozen RNA labels; these are not cell membranes, do not use expanded-nucleus segmentation and are not CellViT type predictions.
Nuclei outside the frozen annotation set and Low-RNA (QC) nuclei are shown in light grey. Nuclei visible only in the H&E image are not assigned an RNA type.
The H&E and the nuclear polygons retain the existing registration error and are not claimed to match pixel for pixel; registration_overlay_check.png shows the local overlay.
These examples show tissue context and cell composition; they do not demonstrate distinct histopathological morphology of the five niches and are not a new H&E validation.
Nuclei per window are counted as polygons intersecting the window; this is not the same denominator as the centroid counts within a 50 um radius used in design_v6.

Reference figures:
Schürch et al., Cell 2020, Figure 4: whole-section cellular neighbourhood map, cell-composition heatmap and corresponding CODEX/H&E images.
https://pmc.ncbi.nlm.nih.gov/articles/PMC7479520/figure/fig4/
Programs, origins and immunomodulatory functions of myeloid cells in glioma, Nature 2025, Figure 2: in-tissue niche map, local magnifications, cell programmes and spatial relationships.
https://www.nature.com/articles/s41586-025-08633-8/figures/2

Suggested main-figure order: tissue location -> five examples -> composition / recurrence across patients -> large-scale spatial or functional associations.
The dashed analysis circles are omitted from the examples; the analysis radius is illustrated in the methods figure, and computational neighbourhoods are not drawn as niche boundaries.
The complete design_v6 figure is not overwritten. This output is a stand-alone upper panel for layout selection and does not change the statistical definitions of the lower panel.
''')
print('Saved:',OUT/'five_niches_tissue_context.png')
