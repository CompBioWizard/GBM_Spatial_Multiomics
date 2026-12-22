#!/usr/bin/env python3
"""Step 0a: decode all MSI peak maps (metabolites 670, peptides 818, glycans 287; 40 cores) into relative ion-image signal.

Uses the LOCKED core mapping from 01; the procedure was fixed before the run.
Decoding is identical to imc_xenium_proliferation/10_gbm_msi_prep.py (viridis look-up, colours > 40 RGB units from viridis = missing,
4 x 4 JPG-pixel blocks ~ one MSI pixel, block value = mean of >= 4 decodable pixels), extended from GBM to all cores and modalities.  Values are RELATIVE ion-image signal, comparable across cores within one m/z image only; never
concentrations, never ratios between m/z.
Refuses to run unless output/MAPPING_LOCK.json has status LOCKED and the sha256 of msi_mapping.tsv matches.
Per modality and component: block centres (JPG px), distance of each block centre to the tissue edge (um), values (float16).
Core-interior mean per m/z: blocks >= 60 um from the edge (as imc_xenium_proliferation/14; MALDI rims are biased for many m/z).
Between-core reliability per m/z (as 14): blocks split by a 5 x 5-block checkerboard (~100 um), core-interior means of the two halves,
  Spearman over the LOCKED brain cores (GBM incl. GBM8, AA, Oligo; the two spleen controls excluded); reliable = rho >= 0.80.
Annotation: the provider workbook (sheets metabolites / glycans / peptides): name, formula, ion, ppm read by column header (the sheets
  differ: glycans have no formula, peptides only a name; absent fields stay NA), matched by the m/z string.
  2-HG = 147.0285 'L-2-Hydroxyglutaric acid' C5H8O5 [M-H]- (-9.4 ppm); MS1 cannot tell D- from L-2HG or isomers.
Output: output/msi/<modality>/<spot or uncertain_k>.npz, output/msi/<modality>_core_means.tsv, <modality>_annotation.tsv (with reliability)"""
import glob, json, os, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd, openpyxl
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import matplotlib
HERE = Path(__file__).resolve().parent; OUT = HERE / "output"; ROOT = Path(os.environ["GBM_ROOT"])
LOCK = json.loads((OUT / "MAPPING_LOCK.json").read_text()); assert LOCK["status"] == "LOCKED", "mapping not locked: manual review needed"
assert hashlib.sha256((OUT / "msi_mapping.tsv").read_bytes()).hexdigest() == LOCK["mapping_tsv_sha256"], "mapping file changed after locking"
assert not (OUT / "msi").exists()
MSI = ROOT / "TMA repeat results"; MOD = {"metabolite": ("met images", "metabolites"), "peptide": ("peptide images", "peptides"), "glycan": ("glycan images", "glycans")}
MAP = pd.read_csv(OUT / "msi_mapping.tsv", sep="\t"); UM = LOCK["msi_um_per_jpg_px"]; BLOCK, MAXDIST, EDGE_UM = 4, 40.0, 60.0
SC = pd.read_csv(ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv", sep="\t").set_index("spot_id")
vir = (np.asarray(matplotlib.colormaps["viridis"](np.linspace(0, 1, 256)))[:, :3] * 255); q = np.arange(2, 256, 4); QR, QG, QB = np.meshgrid(q, q, q, indexing="ij")
dd, ii = cKDTree(vir).query(np.column_stack((QR.ravel(), QG.ravel(), QB.ravel()))); LUT = np.where(dd <= MAXDIST, ii / 255.0, np.nan).reshape(64, 64, 64).astype(np.float32)
for mod, (folder, sheet) in MOD.items():
    files = sorted(glob.glob(str(MSI / folder / "*.jpg")), key=lambda f: float(re.match(r"([\d.]+) mz", os.path.basename(f)).group(1)))
    MZ = np.array([float(re.match(r"([\d.]+) mz", os.path.basename(f)).group(1)) for f in files])
    comp = np.load(OUT / f"msi_components_{mod}.npy"); M = MAP[MAP.modality == mod].set_index("component")
    blk = {}
    for k in sorted(M.index):
        mask = comp == k; edge = ndimage.distance_transform_edt(mask) * UM; yy, xx = np.nonzero(mask); by, bx = yy // BLOCK, xx // BLOCK
        u, inv = np.unique(by * 100000 + bx, return_inverse=True); cy, cx = (u // 100000 + 0.5) * BLOCK, (u % 100000 + 0.5) * BLOCK
        ey = edge[np.clip(np.rint(cy).astype(int), 0, mask.shape[0] - 1), np.clip(np.rint(cx).astype(int), 0, mask.shape[1] - 1)]
        name = M.loc[k, "spot_id"] if M.loc[k, "status"] == "LOCKED" else f"uncertain_{k}"
        blk[k] = dict(yy=yy, xx=xx, inv=inv, nb=len(u), cy=cy, cx=cx, edge=ey, name=name, bx=u % 100000, by=u // 100000)
    vals = {k: np.full((b["nb"], len(files)), np.nan, np.float32) for k, b in blk.items()}
    for j, f in enumerate(files):
        im = np.asarray(Image.open(f).convert("RGB")); v = LUT[im[..., 0] >> 2, im[..., 1] >> 2, im[..., 2] >> 2]
        for k, b in blk.items():
            x = v[b["yy"], b["xx"]]; ok = np.isfinite(x); sm = np.bincount(b["inv"][ok], x[ok], b["nb"]); ct = np.bincount(b["inv"][ok], minlength=b["nb"])
            vals[k][:, j] = np.where(ct >= 4, sm / np.maximum(ct, 1), np.nan)
        if j % 100 == 0: print(mod, "decoded", j, "/", len(files), flush=True)
    (OUT / "msi" / mod).mkdir(parents=True)
    means = {}
    for k, b in blk.items():
        np.savez_compressed(OUT / "msi" / mod / f"{b['name']}.npz", block_yx_px=np.column_stack([b["cy"], b["cx"]]).astype(np.float32), edge_um=b["edge"].astype(np.float32),
                            vals=vals[k].astype(np.float16), mz=MZ)
        inner = b["edge"] >= EDGE_UM; means[b["name"]] = np.nanmean(vals[k][inner], 0) if inner.any() else np.full(len(files), np.nan)
    CM = pd.DataFrame(means, index=MZ).T; CM.index.name = "spot"; CM.to_csv(OUT / "msi" / f"{mod}_core_means.tsv", sep="\t", float_format="%.5f")
    brain = [b["name"] for b in blk.values() if not b["name"].startswith(("uncertain", "Control"))]; h = {0: {}, 1: {}}
    for k, b in blk.items():
        if b["name"] not in brain: continue
        inner = b["edge"] >= EDGE_UM; half = ((b["bx"] // 5 + b["by"] // 5) % 2)
        for s in (0, 1): sel = inner & (half == s); h[s][b["name"]] = np.nanmean(vals[k][sel], 0) if sel.any() else np.full(len(files), np.nan)
    H0, H1 = pd.DataFrame(h[0], index=MZ).T.loc[brain], pd.DataFrame(h[1], index=MZ).T.loc[brain]
    rel = np.array([spearmanr(H0.iloc[:, j], H1.iloc[:, j], nan_policy="omit").statistic for j in range(len(files))])
    ws = openpyxl.load_workbook(MSI / "repeat analysis peak statistics with intensities.xlsx", read_only=True)[sheet]; rr = list(ws.iter_rows(values_only=True))
    hdr = [str(h).strip() if h is not None else "" for h in rr[0]]; col = {k: (hdr.index(h) if h in hdr else None) for k, h in
           (("name", "Name"), ("formula", "Formula"), ("ion", "Ion Notation"), ("ppm", "mzDev [ppm]"))}             # by header; absent fields stay NA
    ann = pd.DataFrame([{"mz": float(str(r[0]).split()[0]), **{k: (r[i] if i is not None else None) for k, i in col.items()}} for r in rr[1:] if r[0] is not None])
    A = pd.DataFrame({"j": range(len(files)), "mz": MZ, "file": [os.path.basename(f) for f in files], "reliability_split_half": rel, "reliable": rel >= 0.80,
                      "cores_with_interior": CM[CM.index.isin(brain)].notna().sum(0).values}).merge(ann, on="mz", how="left")
    A.to_csv(OUT / "msi" / f"{mod}_annotation.tsv", sep="\t", index=False, float_format="%.8g")   # %.8g: %.5g would truncate m/z
    print(mod, "m/z", len(files), "| reliable (>= 0.80 over", len(brain), "brain cores):", int(A.reliable.sum()), "| annotated:", int(A.name.notna().sum()), flush=True)
json.dump({"step": "0a MSI decoding, all cores and modalities", "mapping_lock_sha256": hashlib.sha256((OUT / "MAPPING_LOCK.json").read_bytes()).hexdigest(),
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "block_px": BLOCK, "max_colour_dist": MAXDIST, "edge_um": EDGE_UM, "um_per_px": UM},
          open(OUT / "msi" / "manifest.json", "w"), indent=1)
