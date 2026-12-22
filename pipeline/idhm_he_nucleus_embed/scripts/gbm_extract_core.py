#!/usr/bin/env python3
"""Extract nucleus-only UNI2-h embeddings for all GBM cells (tissue-colour fill outside the nucleus).

This applies the tile definition of the pilot gbm/pipeline/he_similarity/04a_nucleus_only_embed.py (7,928 sampled cells; evaluated in
04b-04d) to every GBM cell of the final labels that is in the H&E cell pool.
Reproducibility safeguards: arguments are validated before any processing; every input is frozen by hash (one source_hashes() used at the
start and at the end, covering pool, labels, script, weights, images and cells.json); the method fields are defined in one function shared
with 02; a run fingerprint (method + device + batch) is written into every DONE.json and checked; the per-cell QC table, including clipping,
is committed with each chunk and checked numerically (finite values, ranges, consistency between fields); existing chunks are validated on
resume; the device check uses exactly N cells and a criterion fixed in advance and records its sources and versions; the versions of all
image / tensor libraries are recorded.

Cells
  embeddings/cell_pool_16um.parquet (Xenium cells matched 1:1 to a CellViT nucleus <= 5 um; sha256 checked against
  embeddings/CELL_POOL_MANIFEST.json) intersected with the final GBM labels gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad (all
  annotations, Low-RNA included; GBM8 is not in the final labels).  53,194 cells, 17 ROIs, 218 chunks of <= 256 cells in pool order per ROI.
Tile (per cell)
  1  window: 64 x 64 px of the original 0.25 um/px H&E (16 um), centred on the matched CellViT nucleus centre rounded to the nearest pixel,
     white (255) outside the image: identical to embeddings/scripts/extract_three.py tile().
  2  nucleus mask: the CellViT contour of the matched detection (per-core CellViT run, cells.json; detection index = the number in
     matched_cellvit_detection_id, centroid asserted equal to the pool's cellvit_x/y_local_px); contour points [x, y] in local px, rasterised
     with skimage.draw.polygon (rows = y - y0, cols = x - x0, clipped to the window); dilated by a disk of radius 2 px (0.5 um) with
     scipy.ndimage.binary_dilation (verified pixel-identical to the pilot's skimage binary_dilation).
  3  every pixel outside the dilated mask is set to the fixed tissue colour RGB (191, 112, 172) (pilot manifest), the same for every cell.
Model (identical to extract_three.py UNI2-h): timm vit_giant_patch14_224 with the UNI2-h config; weights foundation_model/UNI2-h/pytorch_model.bin,
  sha256 checked against DOWNLOAD_MANIFEST.json, loaded strict; eval + inference_mode; 64 -> 224 bilinear, ToTensor, ImageNet mean / std;
  output model(image), 1536-d float32.
Frozen in PROTOCOL.json and compared on every resume (any difference stops the run; use a new --out): method_fields() (model, revision,
  tile, fill, dilation, preprocessing, chunk size, chunk plan sha256), source_hashes() (pool, labels, this script, weights checked against the
  download manifest, per-ROI H&E image and cells.json), device, batch, run fingerprint, library versions.  Each ROI's image and cells.json are
  re-hashed before use; source_hashes() is recomputed at the end and any change leaves the run incomplete (exit 4).
Output (default gbm/pipeline/he_nucleus_embed/output/UNI2-h_nucleus_tissue/):
  chunks/<ROI>/<start:06d>/emb.parquet   cell_id, spot_id, e0000..e1535 (float32)
                            qc.parquet    per cell: contour points, full contour px, in-window px, clipped fraction, dilated px, dilated
                                          mask touching the window border, dilated mask share of the window, window px outside the image,
                                          white padding px inside the mask
                            DONE.json     cell count, sha256 of the cell_id list and of both files
    a chunk directory is written as .tmp-* and renamed into place only when complete, so a chunk is either fully present or absent;
    existing chunks are validated against the plan and their DONE.json on every start (a failing chunk stops the run, never reused silently)
  PROTOCOL.json, PROGRESS.json; device_checks/*.json from --check-device
Run: python3 gbm/pipeline/he_nucleus_embed/01_extract_nucleus_tissue.py [--device auto|cpu|mps] [--batch 32] [--rois ROI ...]
     [--limit-chunks K] [--check-device N]
  --rois / --limit-chunks only limit what this invocation processes (tests, partial runs); the plan and the completion check always cover
  all 218 chunks.  --check-device N embeds N randomly drawn cells (seed 20261006) on CPU and on MPS with --batch, saves the report and passes
  if the minimum cosine >= 0.999 (criterion fixed before the first check).  --fail-after-chunks K is for testing the resume logic only.
Then: python3 gbm/pipeline/he_nucleus_embed/02_verify.py"""
from __future__ import annotations
import argparse, fcntl, gc, glob, hashlib, json, os, shutil, signal, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["GBM_ROOT"])
POOL = ROOT / "embeddings/cell_pool_16um.parquet"; POOL_MANIFEST = ROOT / "embeddings/CELL_POOL_MANIFEST.json"
LABELS = ROOT / "gbm/pipeline/annotate/output/v1/gbm_annotated.h5ad"
HE = ROOT / "HE_Xenium_Dissections/HE_Dissections/highres_ome_tiff"
CV = ROOT / "HE_Xenium_Dissections/Xenium_HE_alignment/cellvit_runs/per_core_20260729_215113/outputs"
WEIGHTS = ROOT / "foundation_model/UNI2-h/pytorch_model.bin"; WEIGHT_MANIFEST = ROOT / "foundation_model/UNI2-h/DOWNLOAD_MANIFEST.json"
DEFAULT_OUT = ROOT / "gbm/pipeline/he_nucleus_embed/output/UNI2-h_nucleus_tissue"
PATCH, CHUNK, DILATE_PX, SEED = 64, 256, 2, 20261006
FILL = (191, 112, 172)                          # gbm/pipeline/he_similarity/output/v4_nucleus_only_pilot/manifest.json
EXPECTED_CELLS, EXPECTED_ROIS, EXPECTED_CHUNKS = 53194, 17, 218
E_COLS = [f"e{i:04d}" for i in range(1536)]
QC_COLS = ["cell_id", "contour_points", "contour_px_full", "mask_px", "clipped_fraction", "mask_px_dilated", "mask_touches_border",
           "dilated_window_fraction", "window_px_outside_image", "white_pad_px_in_mask"]
DEVICE_COSINE_MIN = 0.999
STOP = False


class ChunkError(RuntimeError):
    pass


def now() -> str: return datetime.now(timezone.utc).isoformat()
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def sha256_text(s: str) -> str: return hashlib.sha256(s.encode()).hexdigest()
def atomic_json(p: Path, obj: dict) -> None:
    t = p.with_name(p.name + ".tmp"); t.write_text(json.dumps(obj, indent=2, default=str) + "\n"); os.replace(t, p)
def handle_term(signum, frame) -> None:
    global STOP; STOP = True


def image_path(roi: str) -> Path: return HE / f"{roi}_HE_tight_level0_0p25um.ome.tif"
def cellvit_path(roi: str) -> Path:
    p = sorted(glob.glob(str(CV / roi / "*" / "cells.json"))); assert len(p) == 1, p; return Path(p[0])


def cells_table() -> pd.DataFrame:
    import anndata as ad
    assert sha256(POOL) == json.loads(POOL_MANIFEST.read_text())["pool_sha256"], "cell pool changed"
    pool = pd.read_parquet(POOL); obs = ad.read_h5ad(LABELS, backed="r").obs[["sample"]].astype(str)
    pool = pool[pool.cell_id.isin(obs.index)].reset_index(drop=True)
    assert (pool.spot_id.values == obs.loc[pool.cell_id, "sample"].values).all(), "pool ROI differs from the label sample"
    assert pool.cell_id.is_unique and len(pool) == EXPECTED_CELLS and pool.spot_id.nunique() == EXPECTED_ROIS, (len(pool), pool.spot_id.nunique())
    return pool


def chunk_plan(pool: pd.DataFrame) -> list[dict]:
    plan = []
    for roi, g in pool.groupby("spot_id", sort=False):
        ids = g.cell_id.tolist()
        for s in range(0, len(ids), CHUNK): plan.append({"roi": roi, "start": s, "cell_ids": ids[s:s + CHUNK]})
    assert len(plan) == EXPECTED_CHUNKS, len(plan)
    return plan
def plan_sha(plan: list[dict]) -> str: return sha256_text("\n".join(f"{c['roi']}\t{c['start']}\t{','.join(c['cell_ids'])}" for c in plan))


def input_hashes(rois: list[str]) -> dict:
    return {r: {"image_sha256": sha256(image_path(r)), "cellvit_sha256": sha256(cellvit_path(r))} for r in rois}


def weights_sha_checked() -> str:
    s = sha256(WEIGHTS); assert s == json.loads(WEIGHT_MANIFEST.read_text())["files"]["pytorch_model.bin"]["sha256"], "UNI2-h weights differ from the manifest"
    return s


def method_fields(pool: pd.DataFrame, plan: list[dict]) -> dict:
    """fixed method definition (compared on resume, by 02, and fingerprinted into every DONE.json)"""
    return {"model": "UNI2-h", "revision": json.loads(WEIGHT_MANIFEST.read_text())["revision"],
            "tile": "64 x 64 px (16 um) centred on the matched CellViT nucleus; outside the 2-px-dilated CellViT contour set to the fill colour",
            "fill_rgb": list(FILL), "dilation_px": DILATE_PX, "preprocess": "bilinear 224, ImageNet mean/std, model(image) 1536-d float32",
            "chunk": CHUNK, "cells": len(pool), "rois": int(pool.spot_id.nunique()), "chunks": len(plan), "plan_sha256": plan_sha(plan)}


def source_hashes(rois: list[str]) -> dict:
    """hashes of every input file; computed at the start, stored in PROTOCOL.json, recomputed at the end of the run and by 02"""
    return {"pool_sha256": sha256(POOL), "labels_sha256": sha256(LABELS), "script_sha256": sha256(Path(__file__)), "weights_sha256": weights_sha_checked(),
            "inputs": input_hashes(rois)}


def run_fingerprint(method: dict, device: str, batch: int) -> str:
    return sha256_text(json.dumps({**method, "device": device, "batch": batch}, sort_keys=True))


def versions() -> dict:
    import importlib.metadata as im
    return {"python": sys.version.split()[0], **{p: im.version(p) for p in ("torch", "timm", "torchvision", "pillow", "numpy", "scipy", "scikit-image", "tifffile", "pandas", "pyarrow")}}


def check_qc(q: pd.DataFrame) -> None:
    """numeric validity of the QC table (not a filter on clipping)"""
    num = [c for c in QC_COLS if c not in ("cell_id", "mask_touches_border")]
    if not np.isfinite(q[num].to_numpy(np.float64)).all(): raise ChunkError("QC values not finite")
    ints = ["contour_points", "contour_px_full", "mask_px", "mask_px_dilated", "window_px_outside_image", "white_pad_px_in_mask"]
    if not all(pd.api.types.is_integer_dtype(q[c]) for c in ints) or q.mask_touches_border.dtype != bool: raise ChunkError("QC dtypes")
    W = PATCH * PATCH
    ok = ((q.contour_points >= 3) & q.mask_px.between(1, W) & q.mask_px_dilated.between(1, W) & (q.mask_px_dilated >= q.mask_px)
          & (q.contour_px_full >= q.mask_px) & q.window_px_outside_image.between(0, W) & (q.white_pad_px_in_mask >= 0)
          & (q.white_pad_px_in_mask <= np.minimum(q.window_px_outside_image, q.mask_px_dilated))
          & q.clipped_fraction.between(0, 1) & q.dilated_window_fraction.between(0, 1)
          & (np.abs(q.clipped_fraction - (1 - q.mask_px / q.contour_px_full)) < 1e-9) & (np.abs(q.dilated_window_fraction - q.mask_px_dilated / W) < 1e-12))
    if not ok.all(): raise ChunkError(f"QC values out of range or inconsistent ({int((~ok).sum())} rows)")


def load_model(device: str):
    import torch, timm
    model = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                              embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    rep = model.load_state_dict(state, strict=True, assign=True); assert not rep.missing_keys and not rep.unexpected_keys; del state
    for p in model.parameters(): p.requires_grad_(False)
    return model.eval().to(device)


def transform():
    from torchvision import transforms as T
    return T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])


def nucleus_tile(image: np.ndarray, cell: dict, x: float, y: float) -> tuple[np.ndarray, dict]:
    """tissue-filled nucleus-only 64 x 64 window and per-cell QC"""
    from scipy.ndimage import binary_dilation
    from skimage.draw import polygon as skpoly
    from skimage.morphology import disk
    h, w = image.shape[:2]; cx, cy = int(np.rint(x)), int(np.rint(y)); x0, y0 = cx - PATCH // 2, cy - PATCH // 2
    win = np.full((PATCH, PATCH, 3), 255, np.uint8)
    ix0, ix1, iy0, iy1 = max(x0, 0), min(x0 + PATCH, w), max(y0, 0), min(y0 + PATCH, h)
    if ix1 > ix0 and iy1 > iy0: win[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = image[iy0:iy1, ix0:ix1]
    inside = np.zeros((PATCH, PATCH), bool)
    if ix1 > ix0 and iy1 > iy0: inside[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = True
    ct = np.asarray(cell["contour"], float); m = np.zeros((PATCH, PATCH), bool)
    rr, cc = skpoly(ct[:, 1] - y0, ct[:, 0] - x0, (PATCH, PATCH)); m[rr, cc] = True
    xm, ym = int(np.floor(ct[:, 0].min())), int(np.floor(ct[:, 1].min()))          # same rasteriser, integer shift: full (unclipped) contour
    hh, ww = int(np.ceil(ct[:, 1].max())) - ym + 2, int(np.ceil(ct[:, 0].max())) - xm + 2
    full = len(skpoly(ct[:, 1] - ym, ct[:, 0] - xm, (hh, ww))[0])
    md = binary_dilation(m, structure=disk(DILATE_PX))
    out = np.empty_like(win); out[:] = FILL; out[md] = win[md]
    qc = {"contour_points": len(ct), "contour_px_full": int(full), "mask_px": int(m.sum()), "clipped_fraction": float(1 - m.sum() / full) if full else np.nan,
          "mask_px_dilated": int(md.sum()), "mask_touches_border": bool(md[0].any() or md[-1].any() or md[:, 0].any() or md[:, -1].any()),
          "dilated_window_fraction": float(md.mean()), "window_px_outside_image": int((~inside).sum()), "white_pad_px_in_mask": int((md & ~inside).sum())}
    return out, qc


def tiles_for(rows: pd.DataFrame, image, cv_cells):
    from PIL import Image
    ims, qcs = [], []
    for r in rows.itertuples():
        cell = cv_cells[int(r.matched_cellvit_detection_id.split("_")[-1])]
        assert abs(cell["centroid"][0] - r.cellvit_x_local_px) < 1e-6 and abs(cell["centroid"][1] - r.cellvit_y_local_px) < 1e-6, r.cell_id
        t, q = nucleus_tile(image, cell, r.cellvit_x_local_px, r.cellvit_y_local_px); ims.append(Image.fromarray(t, mode="RGB")); qcs.append({"cell_id": r.cell_id, **q})
    return ims, qcs


def read_roi(roi: str, frozen: dict):
    import tifffile
    ip, cp = image_path(roi), cellvit_path(roi)
    if sha256(ip) != frozen[roi]["image_sha256"] or sha256(cp) != frozen[roi]["cellvit_sha256"]: raise RuntimeError(f"{roi}: input changed since PROTOCOL.json")
    image = tifffile.imread(ip); assert image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8
    return image, json.loads(cp.read_text())["cells"]


def validate_chunk(d: Path, chunk: dict, fingerprint: str) -> None:
    """raise ChunkError unless the committed chunk directory matches the plan, the run fingerprint and its DONE.json"""
    try:
        done = json.loads((d / "DONE.json").read_text())
        if done.get("run_fingerprint") != fingerprint: raise ChunkError("written under a different method / device / batch")
        if done["n"] != len(chunk["cell_ids"]) or done["cells_sha256"] != sha256_text(",".join(chunk["cell_ids"])): raise ChunkError("cell list differs from the plan")
        for f in ("emb", "qc"):
            if sha256(d / f"{f}.parquet") != done[f"{f}_sha256"]: raise ChunkError(f"{f}.parquet hash differs from DONE.json")
        e = pd.read_parquet(d / "emb.parquet"); q = pd.read_parquet(d / "qc.parquet")
        if list(e.columns) != ["cell_id", "spot_id"] + E_COLS: raise ChunkError("embedding columns")
        if not all(e[c].dtype == np.float32 for c in E_COLS): raise ChunkError("embedding dtype")
        if e.cell_id.tolist() != chunk["cell_ids"] or (e.spot_id != chunk["roi"]).any(): raise ChunkError("embedding cells / ROI")
        X = e[E_COLS].to_numpy()
        if not np.isfinite(X).all() or (np.abs(X).sum(1) == 0).any(): raise ChunkError("non-finite or zero vectors")
        if list(q.columns) != QC_COLS or q.cell_id.tolist() != chunk["cell_ids"]: raise ChunkError("QC columns / cells")
        check_qc(q)
    except ChunkError as err: raise ChunkError(f"{d}: {err}") from None
    except Exception as err: raise ChunkError(f"{d}: unreadable ({err!r})") from None


def parse_args():
    ap = argparse.ArgumentParser()
    pos = lambda v: (int(v) if int(v) > 0 else (_ for _ in ()).throw(argparse.ArgumentTypeError("must be a positive integer")))
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto"); ap.add_argument("--batch", type=pos, default=32)
    ap.add_argument("--limit-chunks", type=pos); ap.add_argument("--check-device", type=pos); ap.add_argument("--fail-after-chunks", type=pos)
    ap.add_argument("--rois", nargs="+"); ap.add_argument("--out", default=str(DEFAULT_OUT))
    return ap.parse_args()


def check_device(pool: pd.DataFrame, n: int, batch: int, out: Path) -> int:
    import torch
    if not torch.backends.mps.is_available(): print("MPS not available"); return 1
    sub = pool.iloc[np.sort(np.random.default_rng(SEED).choice(len(pool), n, replace=False))]
    sources = source_hashes(sorted(sub.spot_id.unique())); frozen = sources["inputs"]; ims = []
    for roi, g in sub.groupby("spot_id", sort=False): image, cv_cells = read_roi(roi, frozen); ims += tiles_for(g, image, cv_cells)[0]
    tf = transform(); x = torch.stack([tf(im) for im in ims]); res = {}
    for dev in ("cpu", "mps"):
        m = load_model(dev)
        with torch.inference_mode(): res[dev] = torch.cat([m(x[i:i + batch].to(dev)).float().cpu() for i in range(0, len(x), batch)]).numpy()
        del m; gc.collect()
    a, b = res["cpu"], res["mps"]; cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)
    rep = {"written_utc": now(), "n": n, "batch": batch, "seed": SEED, "criterion": f"min cosine >= {DEVICE_COSINE_MIN}", "cosine_min": float(cos.min()),
           "cosine_median": float(np.median(cos)), "max_abs_diff": float(np.abs(a - b).max()), "max_relative_l2_diff": float(rel.max()),
           "passed": bool(cos.min() >= DEVICE_COSINE_MIN), "sources": sources, "versions": versions(), "per_cell": [{"cell_id": c, "roi": r, "cosine": float(v)} for c, r, v in zip(sub.cell_id, sub.spot_id, cos)]}
    (out / "device_checks").mkdir(parents=True, exist_ok=True); p = out / "device_checks" / f"check_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"; atomic_json(p, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_cell"}), "->", p); return 0 if rep["passed"] else 1


def main() -> int:
    global STOP
    a = parse_args(); signal.signal(signal.SIGTERM, handle_term); signal.signal(signal.SIGINT, handle_term)
    pool = cells_table(); plan = chunk_plan(pool); rois = list(dict.fromkeys(c["roi"] for c in plan))
    if a.rois and not set(a.rois) <= set(rois): print("unknown ROI in --rois:", sorted(set(a.rois) - set(rois))); return 2
    out = Path(a.out)
    if a.check_device: return check_device(pool, a.check_device, a.batch, out)
    import torch
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device
    method = method_fields(pool, plan); sources = source_hashes(rois); fp = run_fingerprint(method, device, a.batch)
    protocol = {**method, **sources, "device": device, "batch": a.batch, "run_fingerprint": fp, "versions": versions()}
    out.mkdir(parents=True, exist_ok=True); (out / "chunks").mkdir(exist_ok=True)
    lock = (out / ".worker.lock").open("a+"); fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    pp = out / "PROTOCOL.json"
    if pp.exists():
        old = json.loads(pp.read_text()); diff = [k for k in protocol if old.get(k) != protocol[k]]
        if diff: print("PROTOCOL.json differs on:", diff, "- use a new --out"); return 3
    else: atomic_json(pp, {**protocol, "created_utc": now()})
    for t in (out / "chunks").glob("*/.tmp-*"): shutil.rmtree(t)                    # uncommitted chunks of an interrupted run
    done = set()
    for c in plan:
        d = out / "chunks" / c["roi"] / f"{c['start']:06d}"
        if d.exists(): validate_chunk(d, c, fp); done.add((c["roi"], c["start"]))   # raises on any mismatch
    pending = [c for c in plan if (c["roi"], c["start"]) not in done and (not a.rois or c["roi"] in a.rois)]
    print(f"chunks validated {len(done)}/{len(plan)}, pending in this run {len(pending)}", flush=True)
    frozen = protocol["inputs"]; tf = transform(); model = load_model(device) if pending else None; t0 = time.time(); new = 0
    with torch.inference_mode():
        for roi in rois:
            todo = [c for c in pending if c["roi"] == roi]
            if not todo or STOP: continue
            image, cv_cells = read_roi(roi, frozen); g = pool[pool.spot_id == roi].set_index("cell_id")
            for c in todo:
                if STOP: break
                rows = g.loc[c["cell_ids"]].reset_index(); ims, qcs = tiles_for(rows, image, cv_cells); vec = []
                for b in range(0, len(ims), a.batch):
                    x = torch.stack([tf(im) for im in ims[b:b + a.batch]]); assert x.shape[1:] == (3, 224, 224) and torch.isfinite(x).all()
                    z = model(x.to(device)).float().cpu().numpy(); assert z.shape == (len(x), 1536) and np.isfinite(z).all(); vec.append(z)
                e = pd.DataFrame(np.concatenate(vec).astype(np.float32), columns=E_COLS); e.insert(0, "cell_id", c["cell_ids"]); e.insert(1, "spot_id", roi)
                q = pd.DataFrame(qcs)[QC_COLS]
                final = out / "chunks" / roi / f"{c['start']:06d}"; tmp = out / "chunks" / roi / f".tmp-{c['start']:06d}-{os.getpid()}"
                tmp.mkdir(parents=True); e.to_parquet(tmp / "emb.parquet", index=False, compression="zstd"); q.to_parquet(tmp / "qc.parquet", index=False)
                atomic_json(tmp / "DONE.json", {"roi": roi, "start": c["start"], "n": len(c["cell_ids"]), "cells_sha256": sha256_text(",".join(c["cell_ids"])),
                                                "emb_sha256": sha256(tmp / "emb.parquet"), "qc_sha256": sha256(tmp / "qc.parquet"), "device": device,
                                                "batch": a.batch, "run_fingerprint": fp, "written_utc": now()})
                os.rename(tmp, final); validate_chunk(final, c, fp); done.add((roi, c["start"])); new += 1
                atomic_json(out / "PROGRESS.json", {"running": True, "chunks_done": len(done), "chunks_total": len(plan), "last": f"{roi}:{c['start']}",
                                                    "elapsed_s": round(time.time() - t0, 1), "updated_utc": now()})
                print(f"{roi} {c['start']} chunks {len(done)}/{len(plan)} {round(time.time() - t0)}s", flush=True)
                if a.fail_after_chunks and new >= a.fail_after_chunks: raise RuntimeError("simulated failure (--fail-after-chunks)")
                if a.limit_chunks and new >= a.limit_chunks: STOP = True
            del image, cv_cells; gc.collect()
    complete = len(done) == len(plan)
    if complete:                                                                    # final re-validation and re-hash of every source
        for c in plan: validate_chunk(out / "chunks" / c["roi"] / f"{c['start']:06d}", c, fp)
        if source_hashes(rois) != sources:
            atomic_json(out / "PROGRESS.json", {"running": False, "complete": False, "error": "a source file changed during the run", "updated_utc": now()})
            print("a source file changed during the run (pool / labels / script / weights / image / cells.json): not complete"); return 4
    atomic_json(out / "PROGRESS.json", {"running": False, "complete": complete, "chunks_done": len(done), "chunks_total": len(plan), "elapsed_s": round(time.time() - t0, 1), "updated_utc": now()})
    print("complete" if complete else f"incomplete: {len(done)}/{len(plan)} chunks", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
