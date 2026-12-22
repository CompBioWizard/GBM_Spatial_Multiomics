#!/usr/bin/env python3
"""Reproducible IMC -> H&E/Xenium alignment and Ki67 regional projection.

This pipeline is intentionally self-contained.  It reads biological inputs only
from Chiba_Data and Wrap_Up, and writes all results beneath
Wrap_Up/IMC_HE_Alignment/outputs.  It does not read Trial_pair, historical IMC
transforms, CellViT results, or historical H&E crops.

The registration is geometry anchored and structure preserving:

1. Fit a 40-core MCD-slide -> Xenium-slide projective map.
2. Refine each IMC core locally against Xenium nuclei/cell density under tight
   affine bounds and bidirectional unmatched-tissue penalties.
3. Read the validated per-core tight H&E OME-TIFFs and their frozen same-slice
   Xenium -> H&E affine transforms.  Never substitute a generic fixed-size crop.
4. Validate IMC-Xenium, H&E-Xenium, and IMC-H&E independently.
5. Build triple-joint-tissue masks and optional 10/20/40 um safe margins.
6. Project IMC Ki67 to current Xenium annotations only inside joint tissue and
   generate IMC-first regional20/P90 hotspot summaries with boundary and
   spatial-shift sensitivity controls.

No cell type or Ki67 signal is used to fit alignment transforms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import anndata as ad
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from readimc import MCDFile
from scipy import ndimage, stats
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import (
    binary_closing,
    binary_erosion,
    binary_opening,
    disk,
    remove_small_holes,
    remove_small_objects,
)
from skimage.segmentation import watershed
import skimage
import tifffile


SEED = 20260806
np.random.seed(SEED)

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parents[1]
CHIBA_ROOT = PROJECT_ROOT / "Chiba_Data"
WRAP_ROOT = PROJECT_ROOT / "Wrap_Up"

MCD_PATH = CHIBA_ROOT / "Imaging_Mass_Cytometry_Proteomics/TMA xenium.mcd"
HE_QPTIFF = (
    CHIBA_ROOT
    / "High Resolution H&E staining/TMA_slide0006234_HE_post-Xenium.qptiff"   # deposited at Zenodo under this name
)
CENTER_PATH = WRAP_ROOT / "HE_Xenium_Dissections/Xenium_Dissections/xenium_40core_spot_centers.tsv"
TIGHT_HE_ROOT = WRAP_ROOT / "HE_Xenium_Dissections/HE_Dissections"
TIGHT_HE_MANIFEST = TIGHT_HE_ROOT / "he_40core_tight_crop_manifest.tsv"
HE_XENIUM_TRANSFORMS = (
    WRAP_ROOT
    / "HE_Xenium_Dissections/Xenium_HE_alignment/alignment_results/transforms/per_core_affine_xenium_um_to_he_px_refit.json"
)
H5AD_PATHS = {
    cancer: WRAP_ROOT
    / f"Xenium_Annotations/Annotation_Final/{cancer}/outputs/{cancer}_final_annotated.h5ad"
    for cancer in ("GBM", "AA", "Oligo")
}

RESOLUTION_UM = 8.0
HALF_CANVAS_UM = 1600.0
CANVAS_SIZE = int(round(2 * HALF_CANVAS_UM / RESOLUTION_UM))
HE_DETECTION_LEVEL = 6  # 16 um / pixel
HE_ANALYSIS_LEVEL = 4   # 4 um / pixel
HE_LEVEL_SCALE = 2 ** (HE_DETECTION_LEVEL - HE_ANALYSIS_LEVEL)
HE_CROP_HALF_SIZE_PX = 240  # 960 um at analysis level
TIGHT_HE_BLOCK_SIZE = 16  # 0.25 um level-0 pixels -> 4 um analysis pixels
SAFE_MARGINS_UM = (0, 10, 20, 40)
WRONG_SHIFT_CONTROLS_UM = (
    (-160, 0),
    (-80, 0),
    (80, 0),
    (160, 0),
    (0, -160),
    (0, -80),
    (0, 80),
    (0, 160),
)

CHANNELS = {
    "VIM": 9,
    "EGFR": 10,
    "CD163": 13,
    "PTPRC": 16,
    "CD4": 17,
    "CD68": 19,
    "CX3CR1": 21,
    "Ki67": 25,
    "AIF1": 26,
    "CD3": 27,
    "P2RY12": 29,
    "DNA191": 30,
    "DNA193": 31,
}
EXPECTED_CHANNEL_LABEL_TOKENS = {
    "VIM": "Vimentin",
    "EGFR": "EGFR",
    "CD163": "CD163",
    "PTPRC": "CD45",
    "CD4": "CD4",
    "CD68": "CD68",
    "CX3CR1": "CX3CR1",
    "Ki67": "Ki67",
    "AIF1": "lba1",
    "CD3": "CD3",
    "P2RY12": "P2Y12",
    "DNA191": "191Ir",
    "DNA193": "193Ir",
}
FIT_MARKERS = ("VIM", "EGFR", "PTPRC")
HELDOUT_MARKERS = ("CD163", "CD4", "CD68", "CX3CR1", "AIF1", "CD3", "P2RY12")
XENIUM_MARKER_GENES = {
    "VIM": ("VIM",),
    "EGFR": ("EGFR",),
    "CD163": ("CD163",),
    "PTPRC": ("PTPRC",),
    "CD4": ("CD4",),
    "CD68": ("CD68",),
    "CX3CR1": ("CX3CR1",),
    "AIF1": ("AIF1",),
    "CD3": ("CD3G", "TRAC"),
    "P2RY12": ("P2RY12",),
}

D4_ORIENTATIONS = {
    "R0": np.array([[1.0, 0.0], [0.0, 1.0]]),
    "R90": np.array([[0.0, -1.0], [1.0, 0.0]]),
    "R180": np.array([[-1.0, 0.0], [0.0, -1.0]]),
    "R270": np.array([[0.0, 1.0], [-1.0, 0.0]]),
    "MR0": np.array([[-1.0, 0.0], [0.0, 1.0]]),
    "MR90": np.array([[0.0, -1.0], [-1.0, 0.0]]),
    "MR180": np.array([[1.0, 0.0], [0.0, -1.0]]),
    "MR270": np.array([[0.0, 1.0], [1.0, 0.0]]),
}

STRICT_THRESHOLDS = {
    "density_multiscale_ncc_min": 0.25,
    "fixed_tissue_coverage_min": 0.65,
    "moving_tissue_coverage_min": 0.65,
    "fixed_soft_coverage_min": 0.45,
    "moving_soft_coverage_min": 0.45,
    "boundary_p90_um_max": 120.0,
}


def require_allowed_input(path: Path) -> None:
    resolved = path.resolve()
    allowed = (CHIBA_ROOT.resolve(), WRAP_ROOT.resolve())
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise RuntimeError(f"Input outside Chiba_Data/Wrap_Up is forbidden: {resolved}")
    if not resolved.exists():
        raise FileNotFoundError(resolved)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_record(path: Path, hash_file: bool = False) -> dict:
    require_allowed_input(path)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": int(stat.st_size),
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": sha256_file(path) if hash_file else "not_computed",
    }


def normalize_spot_name(description: str) -> str:
    value = str(description).strip().replace("–", "-")
    value = re.sub(r"\s+", "", value).replace("-", "_")
    if value.startswith("Control") and "_" not in value:
        value = value.replace("Control", "Control_")
    return value


def robust01(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    finite = array[np.isfinite(array)]
    positive = finite[finite > 0]
    reference = positive if positive.size >= 100 else finite
    if reference.size == 0:
        return np.zeros_like(array)
    low, high = np.quantile(reference, [0.02, 0.995])
    if not np.isfinite(high) or high <= low:
        return np.zeros_like(array)
    return np.clip((array - low) / (high - low), 0, 1)


def normalized_cross_correlation(a: np.ndarray, b: np.ndarray) -> float:
    aa = robust01(a)
    bb = robust01(b)
    mask = (aa > 0.02) | (bb > 0.02)
    if mask.sum() < 200:
        return np.nan
    x = aa[mask].astype(float)
    y = bb[mask].astype(float)
    x -= x.mean()
    y -= y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denominator) if denominator > 0 else np.nan


def multiscale_ncc(fixed: np.ndarray, moving: np.ndarray) -> float:
    values = []
    for sigma in (0.0, 1.0, 2.0):
        aa = fixed if sigma == 0 else ndimage.gaussian_filter(fixed, sigma)
        bb = moving if sigma == 0 else ndimage.gaussian_filter(moving, sigma)
        values.append(normalized_cross_correlation(aa, bb))
    return float(np.nanmean(values))


def structure_mask(image: np.ndarray) -> np.ndarray:
    """Conservative mask: retain fissures and all but tiny internal holes."""
    scaled = robust01(image)
    values = scaled[scaled > 0]
    if values.size < 100:
        return np.zeros_like(scaled, dtype=bool)
    threshold = max(float(np.quantile(values, 0.18)), 0.035)
    mask = ndimage.gaussian_filter(scaled, 0.6) > threshold
    mask = binary_closing(mask, disk(1))
    mask = remove_small_objects(mask, min_size=20)
    mask = remove_small_holes(mask, area_threshold=16)
    return np.asarray(mask, dtype=bool)


def he_rgb_tissue_mask(rgb: np.ndarray) -> np.ndarray:
    values = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    saturation = (maximum - minimum) / (maximum + 1e-4)
    darkness = 1.0 - values.mean(axis=2)
    mask = (saturation > 0.075) & (darkness > 0.055)
    mask = binary_closing(mask, disk(1))
    mask = remove_small_objects(mask, min_size=100)
    mask = remove_small_holes(mask, area_threshold=36)
    return np.asarray(mask, dtype=bool)


def directional_metrics(
    fixed: np.ndarray,
    moving: np.ndarray,
    fixed_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
) -> dict:
    fixed_mask = structure_mask(fixed) if fixed_mask is None else np.asarray(fixed_mask, bool)
    moving_mask = structure_mask(moving) if moving_mask is None else np.asarray(moving_mask, bool)
    intersection = fixed_mask & moving_mask
    fixed_area = int(fixed_mask.sum())
    moving_area = int(moving_mask.sum())
    intersection_area = int(intersection.sum())
    fixed_cov = intersection_area / fixed_area if fixed_area else 0.0
    moving_cov = intersection_area / moving_area if moving_area else 0.0
    denominator = fixed_area + moving_area
    dice_value = 2 * intersection_area / denominator if denominator else 0.0

    fixed_soft = ndimage.gaussian_filter(robust01(fixed), 1.0)
    moving_soft = ndimage.gaussian_filter(robust01(moving), 1.0)
    support = fixed_mask | moving_mask
    fixed_soft = np.where(support, fixed_soft, 0.0)
    moving_soft = np.where(support, moving_soft, 0.0)
    soft_intersection = float(np.minimum(fixed_soft, moving_soft).sum())
    fixed_soft_sum = float(fixed_soft.sum())
    moving_soft_sum = float(moving_soft.sum())
    fixed_soft_cov = soft_intersection / fixed_soft_sum if fixed_soft_sum else 0.0
    moving_soft_cov = soft_intersection / moving_soft_sum if moving_soft_sum else 0.0

    fixed_edge = fixed_mask ^ binary_erosion(fixed_mask, disk(1))
    moving_edge = moving_mask ^ binary_erosion(moving_mask, disk(1))
    if fixed_edge.any() and moving_edge.any():
        distance_to_moving = ndimage.distance_transform_edt(~moving_edge)
        distance_to_fixed = ndimage.distance_transform_edt(~fixed_edge)
        distances = np.concatenate(
            [distance_to_moving[fixed_edge], distance_to_fixed[moving_edge]]
        )
        boundary_median = float(np.median(distances) * RESOLUTION_UM)
        boundary_p90 = float(np.quantile(distances, 0.90) * RESOLUTION_UM)
    else:
        boundary_median = np.inf
        boundary_p90 = np.inf
    return {
        "structure_dice": float(dice_value),
        "fixed_tissue_coverage": float(fixed_cov),
        "moving_tissue_coverage": float(moving_cov),
        "fixed_unmatched_fraction": float(1 - fixed_cov),
        "moving_unmatched_fraction": float(1 - moving_cov),
        "fixed_soft_coverage": float(fixed_soft_cov),
        "moving_soft_coverage": float(moving_soft_cov),
        "fixed_soft_unmatched_fraction": float(1 - fixed_soft_cov),
        "moving_soft_unmatched_fraction": float(1 - moving_soft_cov),
        "boundary_median_um": boundary_median,
        "boundary_p90_um": boundary_p90,
    }


def morphology_objective(fixed: np.ndarray, moving: np.ndarray) -> float:
    metrics = directional_metrics(fixed, moving)
    ncc = multiscale_ncc(fixed, moving)
    min_hard = min(metrics["fixed_tissue_coverage"], metrics["moving_tissue_coverage"])
    min_soft = min(metrics["fixed_soft_coverage"], metrics["moving_soft_coverage"])
    return float(0.40 * ncc + 0.30 * min_hard + 0.30 * min_soft)


def pair_pass(metrics: dict) -> bool:
    return bool(
        metrics["density_multiscale_ncc"] >= STRICT_THRESHOLDS["density_multiscale_ncc_min"]
        and metrics["fixed_tissue_coverage"] >= STRICT_THRESHOLDS["fixed_tissue_coverage_min"]
        and metrics["moving_tissue_coverage"] >= STRICT_THRESHOLDS["moving_tissue_coverage_min"]
        and metrics["fixed_soft_coverage"] >= STRICT_THRESHOLDS["fixed_soft_coverage_min"]
        and metrics["moving_soft_coverage"] >= STRICT_THRESHOLDS["moving_soft_coverage_min"]
        and metrics["boundary_p90_um"] <= STRICT_THRESHOLDS["boundary_p90_um_max"]
    )


def pair_metrics(
    fixed: np.ndarray,
    moving: np.ndarray,
    fixed_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
) -> dict:
    fixed_mask = structure_mask(fixed) if fixed_mask is None else np.asarray(fixed_mask, bool)
    moving_mask = structure_mask(moving) if moving_mask is None else np.asarray(moving_mask, bool)
    result = directional_metrics(fixed, moving, fixed_mask, moving_mask)
    support = fixed_mask | moving_mask
    ncc_values = []
    for sigma in (0.0, 1.0, 2.0):
        aa = fixed if sigma == 0 else ndimage.gaussian_filter(fixed, sigma)
        bb = moving if sigma == 0 else ndimage.gaussian_filter(moving, sigma)
        x = robust01(aa)[support].astype(float)
        y = robust01(bb)[support].astype(float)
        if len(x) < 200:
            ncc_values.append(np.nan)
            continue
        x -= x.mean()
        y -= y.mean()
        denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
        ncc_values.append(float(np.dot(x, y) / denominator) if denominator > 0 else np.nan)
    result["density_multiscale_ncc"] = float(np.nanmean(ncc_values))
    min_hard = min(result["fixed_tissue_coverage"], result["moving_tissue_coverage"])
    min_soft = min(result["fixed_soft_coverage"], result["moving_soft_coverage"])
    result["objective_score"] = float(
        0.40 * result["density_multiscale_ncc"] + 0.30 * min_hard + 0.30 * min_soft
    )
    return result


def marker_correlation(fixed: np.ndarray, moving: np.ndarray, overlap: np.ndarray) -> float:
    aa = robust01(fixed)
    bb = robust01(moving)
    mask = overlap & np.isfinite(aa) & np.isfinite(bb)
    if mask.sum() < 300 or np.std(aa[mask]) < 0.01 or np.std(bb[mask]) < 0.01:
        return np.nan
    return float(stats.spearmanr(aa[mask], bb[mask]).statistic)


def scatter_grid(x: np.ndarray, y: np.ndarray, weights=None, sigma_px: float = 2.2) -> np.ndarray:
    edges = np.linspace(-HALF_CANVAS_UM, HALF_CANVAS_UM, CANVAS_SIZE + 1)
    histogram, _, _ = np.histogram2d(y, x, bins=(edges, edges), weights=weights)
    return ndimage.gaussian_filter(histogram.astype(np.float32), sigma=sigma_px)


def segment_imc_nuclei(dna_raw: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    dna = np.arcsinh(np.maximum(dna_raw, 0) / 5.0).astype(np.float32)
    enhanced = ndimage.gaussian_filter(dna, 1.0) - ndimage.gaussian_filter(dna, 14.0)
    enhanced = np.maximum(enhanced, 0)
    positive = enhanced[enhanced > 0]
    if positive.size < 100:
        return np.zeros_like(dna), pd.DataFrame(columns=["label", "x_px", "y_px", "area_px"])
    try:
        threshold = threshold_otsu(positive)
    except ValueError:
        threshold = float(np.quantile(positive, 0.65))
    threshold = max(float(threshold) * 0.75, float(np.quantile(positive, 0.45)))
    mask = enhanced > threshold
    mask = binary_opening(mask, disk(1))
    mask = binary_closing(mask, disk(1))
    mask = remove_small_objects(mask, min_size=7)
    distance = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=3, threshold_abs=1.0, labels=mask)
    seeds = np.zeros(mask.shape, dtype=np.int32)
    if peaks.size:
        seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-distance, seeds, mask=mask)
    rows = []
    for region in regionprops(labels):
        if 8 <= region.area <= 350 and region.solidity >= 0.35:
            y, x = region.centroid
            rows.append({"label": len(rows) + 1, "x_px": x, "y_px": y, "area_px": region.area})
    nuclei = pd.DataFrame(rows)
    point_image = np.zeros_like(dna, dtype=np.float32)
    if not nuclei.empty:
        yy = np.clip(np.rint(nuclei["y_px"]).astype(int), 0, dna.shape[0] - 1)
        xx = np.clip(np.rint(nuclei["x_px"]).astype(int), 0, dna.shape[1] - 1)
        np.add.at(point_image, (yy, xx), 1.0)
    return ndimage.gaussian_filter(point_image, sigma=7.0), nuclei


class ProjectiveMap:
    def __init__(self):
        self.matrix: np.ndarray | None = None

    def fit(self, source: np.ndarray, target: np.ndarray) -> "ProjectiveMap":
        self.matrix, _ = cv2.findHomography(
            source.astype(np.float64), target.astype(np.float64), method=0
        )
        if self.matrix is None:
            raise RuntimeError("Projective fit failed")
        return self

    def predict(self, source: np.ndarray) -> np.ndarray:
        homogeneous = np.column_stack([source, np.ones(len(source))]) @ self.matrix.T
        return homogeneous[:, :2] / homogeneous[:, 2:3]

    def jacobian(self, point: np.ndarray, delta: float = 1.0) -> np.ndarray:
        point = np.asarray(point, dtype=float)
        px = self.predict(np.array([point + [delta, 0], point - [delta, 0]]))
        py = self.predict(np.array([point + [0, delta], point - [0, delta]]))
        return np.column_stack(((px[0] - px[1]) / (2 * delta), (py[0] - py[1]) / (2 * delta)))


def direct_imc_transform(acquisition, model: ProjectiveMap) -> dict:
    corners = np.asarray(acquisition.roi_points_um, dtype=float)
    width = int(acquisition.metadata["MaxX"])
    height = int(acquisition.metadata["MaxY"])
    source_center = np.array([(width - 1) / 2, (height - 1) / 2])
    slide_center = corners.mean(axis=0)
    pixel_to_slide = np.column_stack(
        (
            (corners[1] - corners[0]) / max(width - 1, 1),
            (corners[3] - corners[0]) / max(height - 1, 1),
        )
    )
    linear = model.jacobian(slide_center) @ pixel_to_slide
    return {
        "linear": linear,
        "translation": -linear @ source_center,
        "delta_angle_deg": 0.0,
        "delta_sx": 1.0,
        "delta_sy": 1.0,
        "delta_shear": 0.0,
        "delta_tx_um": 0.0,
        "delta_ty_um": 0.0,
        "source_center_px": source_center,
        "mcd_slide_center_um": slide_center,
        "pixel_to_mcd_slide_linear": pixel_to_slide,
    }


def direct_he_transform(model: ProjectiveMap, global_center: np.ndarray, local_center: np.ndarray) -> dict:
    linear = model.jacobian(global_center)
    return {
        "linear": linear,
        "translation": -linear @ local_center,
        "delta_angle_deg": 0.0,
        "delta_sx": 1.0,
        "delta_sy": 1.0,
        "delta_shear": 0.0,
        "delta_tx_um": 0.0,
        "delta_ty_um": 0.0,
    }


def compose_delta(direct: dict, values: np.ndarray, similarity: bool) -> dict:
    if similarity:
        angle, sx, tx, ty = values
        sy, shear = sx, 0.0
    else:
        angle, sx, sy, shear, tx, ty = values
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    deformation = np.array([[sx, shear], [0.0, sy]])
    delta = rotation @ deformation
    result = dict(direct)
    result.update(
        {
            "linear": delta @ direct["linear"],
            "translation": delta @ direct["translation"] + np.array([tx, ty]),
            "delta_angle_deg": float(angle),
            "delta_sx": float(sx),
            "delta_sy": float(sy),
            "delta_shear": float(shear),
            "delta_tx_um": float(tx),
            "delta_ty_um": float(ty),
        }
    )
    return result


def refine_transform(direct: dict, objective, similarity: bool, maxiter: int) -> dict:
    if similarity:
        x0 = np.array([0.0, 1.0, 0.0, 0.0])
        bounds = [(-5, 5), (0.92, 1.08), (-100, 100), (-100, 100)]
    else:
        x0 = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        bounds = [(-5, 5), (0.90, 1.10), (0.90, 1.10), (-0.08, 0.08), (-100, 100), (-100, 100)]

    def loss(values):
        transform = compose_delta(direct, values, similarity)
        value = objective(transform)
        return -float(value) if np.isfinite(value) else 2.0

    fit = minimize(
        loss,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": maxiter, "xtol": 0.005, "ftol": 1e-5},
    )
    transform = compose_delta(direct, fit.x, similarity)
    transform["optimizer_success"] = bool(fit.success)
    transform["optimizer_nfev"] = int(fit.nfev)
    return transform


def warp_to_canvas(source: np.ndarray, transform: dict, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    matrix = np.column_stack(
        (
            transform["linear"] / RESOLUTION_UM,
            (transform["translation"] + HALF_CANVAS_UM) / RESOLUTION_UM,
        )
    ).astype(np.float32)
    return cv2.warpAffine(
        np.asarray(source, dtype=np.float32),
        matrix,
        (CANVAS_SIZE, CANVAS_SIZE),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def transform_displacement(a: dict, b: dict, width: int, height: int) -> float:
    xs = np.linspace(0.15 * width, 0.85 * width, 3)
    ys = np.linspace(0.15 * height, 0.85 * height, 3)
    points = np.array([(x, y) for y in ys for x in xs])
    pa = points @ a["linear"].T + a["translation"]
    pb = points @ b["linear"].T + b["translation"]
    return float(np.median(np.linalg.norm(pa - pb, axis=1)))


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def fit_mcd_global_geometry(acquisitions, centers: pd.DataFrame) -> tuple[ProjectiveMap, pd.DataFrame]:
    rows = []
    for acquisition in acquisitions:
        corners = np.asarray(acquisition.roi_points_um, dtype=float)
        rows.append(
            {
                "spot_id": normalize_spot_name(acquisition.description),
                "mcd_center_x": corners[:, 0].mean(),
                "mcd_center_y": corners[:, 1].mean(),
            }
        )
    frame = centers.merge(pd.DataFrame(rows), on="spot_id", how="inner")
    if len(frame) != 40:
        raise RuntimeError(f"Expected 40 named MCD/Xenium center pairs, found {len(frame)}")
    source = frame[["mcd_center_x", "mcd_center_y"]].to_numpy(float)
    target = frame[["x_center", "y_center"]].to_numpy(float)
    model = ProjectiveMap().fit(source, target)
    frame[["global_pred_x", "global_pred_y"]] = model.predict(source)
    frame["global_center_residual_um"] = np.linalg.norm(
        frame[["global_pred_x", "global_pred_y"]].to_numpy() - target, axis=1
    )
    return model, frame


def detect_he_grid(image: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    rgb = image.astype(np.float32) / 255.0
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    saturation = (maximum - minimum) / (maximum + 1e-4)
    darkness = 1.0 - rgb.mean(axis=2)
    tissue = (saturation > 0.12) & (darkness > 0.08)
    yy, xx = np.where(tissue)
    keep = (yy > 120) & (yy < 1400) & (xx > 120) & (xx < 850)
    xx, yy = xx[keep], yy[keep]
    columns = np.sort(KMeans(4, random_state=SEED, n_init=20).fit(xx[:, None]).cluster_centers_.ravel())
    rows = np.sort(KMeans(10, random_state=SEED, n_init=20).fit(yy[:, None]).cluster_centers_.ravel())
    weight = np.clip(saturation - 0.07, 0, None) * np.clip(darkness - 0.04, 0, None)
    output = []
    for row_index, cy in enumerate(rows):
        y0 = 0 if row_index == 0 else int((rows[row_index - 1] + cy) / 2)
        y1 = image.shape[0] if row_index == len(rows) - 1 else int((cy + rows[row_index + 1]) / 2)
        for col_index, cx in enumerate(columns):
            x0 = 0 if col_index == 0 else int((columns[col_index - 1] + cx) / 2)
            x1 = image.shape[1] if col_index == len(columns) - 1 else int((cx + columns[col_index + 1]) / 2)
            local = weight[y0:y1, x0:x1]
            local_y, local_x = np.indices(local.shape)
            total = local.sum()
            weighted_x = cx if total <= 0 else x0 + float((local * local_x).sum() / total)
            weighted_y = cy if total <= 0 else y0 + float((local * local_y).sum() / total)
            output.append(
                {
                    "he_row": row_index,
                    "he_col": col_index,
                    "he_center_x_detection_level": weighted_x,
                    "he_center_y_detection_level": weighted_y,
                    "he_center_x_analysis_level": weighted_x * HE_LEVEL_SCALE,
                    "he_center_y_analysis_level": weighted_y * HE_LEVEL_SCALE,
                }
            )
    return pd.DataFrame(output), tissue


def fit_he_global_geometry(he_grid: pd.DataFrame, centers: pd.DataFrame) -> tuple[ProjectiveMap, pd.DataFrame]:
    frame = centers.merge(he_grid, on=("he_row", "he_col"), how="inner")
    if len(frame) != 40:
        raise RuntimeError(f"Expected 40 H&E/Xenium grid pairs, found {len(frame)}")
    source = frame[["he_center_x_analysis_level", "he_center_y_analysis_level"]].to_numpy(float)
    target = frame[["x_center", "y_center"]].to_numpy(float)
    model = ProjectiveMap().fit(source, target)
    frame[["global_pred_x", "global_pred_y"]] = model.predict(source)
    frame["global_center_residual_um"] = np.linalg.norm(
        frame[["global_pred_x", "global_pred_y"]].to_numpy() - target, axis=1
    )
    return model, frame


def crop_he(image: np.ndarray, center_x: float, center_y: float):
    x0 = max(0, int(round(center_x)) - HE_CROP_HALF_SIZE_PX)
    y0 = max(0, int(round(center_y)) - HE_CROP_HALF_SIZE_PX)
    x1 = min(image.shape[1], x0 + 2 * HE_CROP_HALF_SIZE_PX)
    y1 = min(image.shape[0], y0 + 2 * HE_CROP_HALF_SIZE_PX)
    x0 = max(0, x1 - 2 * HE_CROP_HALF_SIZE_PX)
    y0 = max(0, y1 - 2 * HE_CROP_HALF_SIZE_PX)
    crop = image[y0:y1, x0:x1]
    local_center = np.array([center_x - x0, center_y - y0])
    return crop, local_center, (x0, y0, x1, y1)


def load_tight_he_resources() -> tuple[pd.DataFrame, dict]:
    """Load the validated per-core H&E dissections and same-slice affines."""
    manifest = pd.read_csv(TIGHT_HE_MANIFEST, sep="\t")
    if len(manifest) != 40 or manifest["spot_id"].nunique() != 40:
        raise RuntimeError("Tight H&E manifest must contain exactly 40 unique spots")
    if not manifest["validation_status"].astype(str).eq("PASS").all():
        failed = manifest.loc[
            ~manifest["validation_status"].astype(str).eq("PASS"), "spot_id"
        ].tolist()
        raise RuntimeError(f"Tight H&E validation failed for: {failed}")
    manifest = manifest.set_index("spot_id", drop=False)
    payload = json.loads(HE_XENIUM_TRANSFORMS.read_text())
    transforms = payload.get("transforms", {})
    if len(transforms) != 40:
        raise RuntimeError("Expected 40 validated per-core Xenium/H&E transforms")
    for spot_name, row in manifest.iterrows():
        path = Path(row["output_ome_tiff"])
        require_allowed_input(path)
        if spot_name not in transforms:
            raise RuntimeError(f"Missing validated Xenium/H&E transform for {spot_name}")
        record = transforms[spot_name]
        if not bool(record.get("guard_pass", False)):
            raise RuntimeError(f"Validated Xenium/H&E transform guard failed for {spot_name}")
        expected_offset = (int(row["tight_x0_level0"]), int(row["tight_y0_level0"]))
        observed_offset = record.get("crop_offset_fullpx", {})
        if expected_offset != (
            int(observed_offset.get("x0", -1)),
            int(observed_offset.get("y0", -1)),
        ):
            raise RuntimeError(f"Tight crop/transform offset mismatch for {spot_name}")
    return manifest, payload


def read_tight_he(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Read one tight H&E OME and block-average level 0 from 0.25 to 4 um."""
    path = Path(row["output_ome_tiff"])
    require_allowed_input(path)
    image = tifffile.imread(path)
    if image.ndim != 3 or image.shape[2] < 3:
        raise RuntimeError(f"Expected RGB tight H&E OME, observed {image.shape}: {path}")
    image = np.asarray(image[..., :3], dtype=np.float32)
    block = TIGHT_HE_BLOCK_SIZE
    height = (image.shape[0] // block) * block
    width = (image.shape[1] // block) * block
    if height < block or width < block:
        raise RuntimeError(f"Tight H&E is too small: {path}")
    image = image[:height, :width]
    reduced = image.reshape(
        height // block,
        block,
        width // block,
        block,
        3,
    ).mean(axis=(1, 3))
    # Each block-averaged source pixel represents the center of a 16x16
    # level-0 block, hence the +7.5 level-0-pixel center offset.
    full_pixel_origin = np.array(
        [float(row["tight_x0_level0"]) + 7.5, float(row["tight_y0_level0"]) + 7.5]
    )
    return np.clip(np.rint(reduced), 0, 255).astype(np.uint8), full_pixel_origin


def tight_he_to_xenium_local_transform(
    spot_name: str,
    row: pd.Series,
    payload: dict,
    center_row: pd.Series,
) -> dict:
    """Invert the validated global-Xenium-um -> H&E-level0 affine."""
    record = payload["transforms"][spot_name]
    coefficients = record["affine_um_to_he_fullpx_selected"]
    xenium_to_he = np.array(
        [
            [float(coefficients["a"]), float(coefficients["b"])],
            [float(coefficients["d"]), float(coefficients["e"])],
        ]
    )
    offset = np.array([float(coefficients["c"]), float(coefficients["f"])])
    inverse = np.linalg.inv(xenium_to_he)
    source_origin = np.array(
        [float(row["tight_x0_level0"]) + 7.5, float(row["tight_y0_level0"]) + 7.5]
    )
    xenium_center = np.array([float(center_row["x_center"]), float(center_row["y_center"])])
    return {
        "linear": inverse @ (np.eye(2) * TIGHT_HE_BLOCK_SIZE),
        "translation": inverse @ (source_origin - offset) - xenium_center,
        "source": "validated_per_core_tight_affine",
        "transform_guard_pass": bool(record["guard_pass"]),
        "tight_ome_tiff": str(Path(row["output_ome_tiff"]).resolve()),
        "tight_crop_bounds_level0": [
            int(row["tight_x0_level0"]),
            int(row["tight_y0_level0"]),
            int(row["tight_x1_level0_exclusive"]),
            int(row["tight_y1_level0_exclusive"]),
        ],
        "xenium_to_he_fullpx_selected": coefficients,
        "median_nucleus_match_distance_um": float(record["median_matched_distance_um"]),
        "xenium_nucleus_matched_fraction": float(record["xenium_matched_fraction"]),
    }


def hematoxylin_density(rgb: np.ndarray) -> np.ndarray:
    hed = rgb2hed(np.clip(rgb.astype(np.float32) / 255.0, 1e-4, 1.0))
    return ndimage.gaussian_filter(robust01(np.maximum(hed[..., 0], 0)), 1.5).astype(np.float32)


def read_xenium_inputs(require_expression: bool = True):
    centers = pd.read_csv(CENTER_PATH, sep="\t").set_index("spot_id")
    requested = sorted({gene for genes in XENIUM_MARKER_GENES.values() for gene in genes})
    spots = {}
    input_rows = []
    for cancer, path in H5AD_PATHS.items():
        data = ad.read_h5ad(path)
        obs_columns = [
            column
            for column in (
                "spot_id",
                "x_centroid",
                "y_centroid",
                "final_celltype",
                "final_detail",
                "annotation_source",
                "annotation_confidence",
                "final_biological_summary_include",
                "analysis_include",
                "tumor_status",
            )
            if column in data.obs
        ]
        frame = data.obs[obs_columns].copy()
        frame.insert(0, "cell_id", frame.index.astype(str))
        frame["cancer"] = cancer
        if "final_biological_summary_include" not in frame:
            frame["final_biological_summary_include"] = ~frame["final_celltype"].astype(str).eq("Exclude")
        expression_matrix = None
        gene_index = {}
        if require_expression:
            missing = sorted(set(requested) - set(data.var_names))
            if missing:
                raise RuntimeError(f"{cancer} final H5AD lacks shared marker genes: {missing}")
            expression_matrix = data[:, requested].X
            if scipy.sparse.issparse(expression_matrix):
                expression_matrix = expression_matrix.toarray()
            expression_matrix = np.asarray(expression_matrix, dtype=np.float32)
            gene_index = {gene: index for index, gene in enumerate(requested)}
        for spot_name, indices in frame.groupby(frame["spot_id"].astype(str), sort=True).groups.items():
            if spot_name not in centers.index:
                raise RuntimeError(f"Missing center for annotated spot {spot_name}")
            positions = frame.index.get_indexer(indices)
            cells = frame.loc[indices].copy()
            cells["spot_id"] = spot_name
            cells["x_local"] = cells["x_centroid"].astype(float) - centers.loc[spot_name, "x_center"]
            cells["y_local"] = cells["y_centroid"].astype(float) - centers.loc[spot_name, "y_center"]
            expressions = {}
            if require_expression:
                for marker, genes in XENIUM_MARKER_GENES.items():
                    columns = [gene_index[gene] for gene in genes]
                    expressions[marker] = expression_matrix[positions][:, columns].mean(axis=1)
            spots[spot_name] = {"cancer": cancer, "cells": cells.reset_index(drop=True), "expressions": expressions}
        input_rows.append({"cancer": cancer, "path": str(path), "n_cells": int(data.n_obs), "n_spots": int(frame["spot_id"].nunique())})
        del data, expression_matrix
    return spots, input_rows


def build_xenium_maps(spot: dict) -> dict:
    cells = spot["cells"]
    x = cells["x_local"].to_numpy(float)
    y = cells["y_local"].to_numpy(float)
    maps = {"density": scatter_grid(x, y)}
    for marker, expression in spot["expressions"].items():
        maps[marker] = scatter_grid(x, y, np.asarray(expression))
    maps["fit_composite"] = np.mean([robust01(maps[name]) for name in FIT_MARKERS], axis=0).astype(np.float32)
    return maps


def build_imc_maps(raw_by_name: dict) -> tuple[dict, pd.DataFrame]:
    dna_raw = raw_by_name["DNA191"] + raw_by_name["DNA193"]
    nuclei_density, nuclei = segment_imc_nuclei(dna_raw)
    maps = {
        "dna": ndimage.gaussian_filter(robust01(np.arcsinh(np.maximum(dna_raw, 0) / 5)), 2.0),
        "nuclei_density": nuclei_density,
    }
    for marker in FIT_MARKERS + HELDOUT_MARKERS:
        maps[marker] = ndimage.gaussian_filter(
            robust01(np.arcsinh(np.maximum(raw_by_name[marker], 0) / 5)), 3.0
        )
    maps["fit_composite"] = np.mean([maps[name] for name in FIT_MARKERS], axis=0).astype(np.float32)
    return maps, nuclei


def evaluate_imc_transform(method: str, transform: dict, xenium_maps: dict, imc_maps: dict) -> dict:
    warped_nuclei = warp_to_canvas(imc_maps["nuclei_density"], transform)
    warped_dna = warp_to_canvas(imc_maps["dna"], transform)
    direction = directional_metrics(xenium_maps["density"], warped_nuclei)
    overlap = structure_mask(xenium_maps["density"]) & structure_mask(warped_nuclei)
    marker_values = {
        marker: marker_correlation(
            xenium_maps[marker], warp_to_canvas(imc_maps[marker], transform), overlap
        )
        for marker in HELDOUT_MARKERS
    }
    finite = [value for value in marker_values.values() if np.isfinite(value)]
    heldout = float(np.median(finite)) if finite else np.nan
    density_ncc = normalized_cross_correlation(xenium_maps["density"], warped_nuclei)
    density_ms = multiscale_ncc(xenium_maps["density"], warped_nuclei)
    dna_ncc = normalized_cross_correlation(xenium_maps["density"], warped_dna)
    min_hard = min(direction["fixed_tissue_coverage"], direction["moving_tissue_coverage"])
    min_soft = min(direction["fixed_soft_coverage"], direction["moving_soft_coverage"])
    quality = 0.25 * np.nan_to_num(density_ms, nan=-1) + 0.15 * np.nan_to_num(dna_ncc, nan=-1) + 0.20 * min_hard + 0.20 * min_soft + 0.20 * np.nan_to_num(heldout, nan=-0.5)
    row = {
        "modality_pair": "IMC_Xenium",
        "method": method,
        "density_ncc": density_ncc,
        "density_multiscale_ncc": density_ms,
        "dna_ncc": dna_ncc,
        **direction,
        "heldout_marker_median_spearman": heldout,
        "heldout_marker_n_valid": len(finite),
        "quality_score": float(quality),
        "determinant_scale": float(np.sqrt(abs(np.linalg.det(transform["linear"])))),
        "delta_angle_deg": transform["delta_angle_deg"],
        "delta_sx": transform["delta_sx"],
        "delta_sy": transform["delta_sy"],
        "delta_shear": transform["delta_shear"],
        "delta_tx_um": transform["delta_tx_um"],
        "delta_ty_um": transform["delta_ty_um"],
    }
    row.update({f"heldout_spearman__{key}": value for key, value in marker_values.items()})
    return row


def strict_imc_method_pass(row: pd.Series) -> bool:
    return bool(
        pair_pass(row)
        and row["heldout_marker_n_valid"] >= 2
        and row["heldout_marker_median_spearman"] >= 0.02
        and 0.70 <= row["determinant_scale"] <= 1.35
        and row["displacement_from_direct_um"] <= 150
    )


def overlay(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*fixed.shape, 3), dtype=np.float32)
    rgb[..., 0] = robust01(moving)
    rgb[..., 1:] = robust01(fixed)[..., None]
    return rgb


def mask_overlay(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*fixed.shape, 3), dtype=np.float32)
    rgb[..., 0] = moving.astype(float)
    rgb[..., 1:] = fixed.astype(float)[..., None]
    return rgb


def plot_he_grid(image: np.ndarray, geometry: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 13))
    axis.imshow(image)
    axis.scatter(geometry["he_center_x_detection_level"], geometry["he_center_y_detection_level"], s=28, facecolors="none", edgecolors="lime")
    for _, row in geometry.iterrows():
        axis.text(row.he_center_x_detection_level, row.he_center_y_detection_level, str(row.spot_id), fontsize=5)
    axis.set_title("Fresh 10 x 4 grid detection on raw H&E QPTIFF")
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_alignment_qc(
    path: Path,
    spot_name: str,
    crop_rgb: np.ndarray,
    xenium_density: np.ndarray,
    imc_density_raw: np.ndarray,
    warped_imc: np.ndarray,
    warped_he: np.ndarray,
    x_mask: np.ndarray,
    imc_mask: np.ndarray,
    he_mask: np.ndarray,
    qc: dict,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    axes[0, 0].imshow(crop_rgb)
    axes[0, 0].set_title("Validated per-core tight H&E crop")
    axes[0, 1].imshow(robust01(xenium_density), cmap="gray")
    axes[0, 1].set_title("Current Xenium cell density")
    axes[0, 2].imshow(overlay(xenium_density, warped_he))
    axes[0, 2].set_title(f"H&E(red) vs Xenium(cyan)\npass={qc['he_xenium_pass']}")
    axes[0, 3].imshow(mask_overlay(x_mask, he_mask))
    axes[0, 3].set_title(f"H&E-X unmatched\ncoverage X/H={qc['he_x_fixed_cov']:.2f}/{qc['he_x_moving_cov']:.2f}")
    axes[1, 0].imshow(robust01(imc_density_raw), cmap="gray")
    axes[1, 0].set_title("Fresh raw-MCD segmented nuclei")
    axes[1, 1].imshow(overlay(xenium_density, warped_imc))
    axes[1, 1].set_title(f"IMC(red) vs Xenium(cyan)\npass={qc['imc_xenium_pass']}")
    axes[1, 2].imshow(overlay(warped_he, warped_imc))
    axes[1, 2].set_title(f"IMC(red) vs H&E(cyan)\npass={qc['imc_he_pass']}")
    axes[1, 3].imshow(mask_overlay(he_mask, imc_mask))
    axes[1, 3].set_title(f"IMC-H&E unmatched\ncoverage H/I={qc['imc_he_fixed_cov']:.2f}/{qc['imc_he_moving_cov']:.2f}")
    for axis in axes.ravel():
        axis.axis("off")
    fig.suptitle(f"Structure-preserving three-way QC | {spot_name} | {qc['qc_tier']}", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_joint_tissue(path: Path, spot_name: str, x_mask: np.ndarray, imc_mask: np.ndarray, he_mask: np.ndarray, safe_masks: dict) -> None:
    rgb = np.zeros((*x_mask.shape, 3), dtype=np.float32)
    rgb[..., 0] = imc_mask.astype(float)
    rgb[..., 1] = he_mask.astype(float)
    rgb[..., 2] = x_mask.astype(float)
    fig, axes = plt.subplots(1, 5, figsize=(21, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Blue=X, red=IMC, green=H&E\nwhite=triple overlap")
    for axis, margin in zip(axes[1:], SAFE_MARGINS_UM):
        panel = np.zeros((*x_mask.shape, 3), dtype=np.float32)
        panel[safe_masks[0]] = (0.25, 0.25, 0.25)
        panel[safe_masks[margin]] = (0.05, 0.90, 0.20)
        axis.imshow(panel)
        area = safe_masks[margin].sum() * RESOLUTION_UM**2 / 1e6
        axis.set_title(f"safe margin {margin} um\narea={area:.3f} mm2")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(spot_name)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def qc_tier(imc_x: bool, he_x: bool, imc_he: bool) -> tuple[int, str]:
    count = int(imc_x) + int(he_x) + int(imc_he)
    labels = {3: "qc_3of3_strict", 2: "qc_2of3_partial", 1: "qc_1of3_exploratory", 0: "qc_0of3_fail"}
    return count, labels[count]


def validate_channels(acquisition) -> None:
    labels = acquisition.channel_labels
    problems = []
    for name, index in CHANNELS.items():
        observed = labels[index]
        token = EXPECTED_CHANNEL_LABEL_TOKENS[name]
        if token.lower() not in observed.lower():
            problems.append(f"{name}: expected token {token!r} at {index}, observed {observed!r}")
    if problems:
        raise RuntimeError("IMC channel-index validation failed:\n" + "\n".join(problems))


def alignment_stage(run_dir: Path, requested_spots: set[str] | None) -> pd.DataFrame:
    table_dir = run_dir / "tables"
    transform_dir = run_dir / "transforms"
    mask_dir = run_dir / "masks"
    alignment_fig_dir = run_dir / "figures/alignment_qc"
    joint_fig_dir = run_dir / "figures/joint_tissue"
    for directory in (table_dir, transform_dir, mask_dir, alignment_fig_dir, joint_fig_dir, run_dir / "figures"):
        directory.mkdir(parents=True, exist_ok=True)

    centers = pd.read_csv(CENTER_PATH, sep="\t")
    spots, xenium_inputs = read_xenium_inputs(require_expression=True)
    selected = set(spots)
    if requested_spots is not None:
        missing = requested_spots - selected
        if missing:
            raise ValueError(f"Requested spots absent from final H5ADs: {sorted(missing)}")
        selected = requested_spots

    tight_he_manifest, he_xenium_payload = load_tight_he_resources()
    centers_by_spot = centers.set_index("spot_id")
    tight_he_manifest.reset_index(drop=True).to_csv(
        table_dir / "validated_tight_he_inputs.tsv", sep="\t", index=False
    )

    all_method_rows = []
    summary_rows = []
    with MCDFile(MCD_PATH) as mcd:
        acquisitions = [acquisition for slide in mcd.slides for acquisition in slide.acquisitions]
        acquisition_by_spot = {normalize_spot_name(a.description): a for a in acquisitions}
        validate_channels(acquisitions[0])
        mcd_model, mcd_geometry = fit_mcd_global_geometry(acquisitions, centers)
        mcd_geometry.to_csv(table_dir / "global_mcd_xenium_40core_geometry.tsv", sep="\t", index=False)
        mcd_by_spot = mcd_geometry.set_index("spot_id")

        for index, spot_name in enumerate(sorted(selected), start=1):
            print(f"[alignment {index}/{len(selected)}] {spot_name}", flush=True)
            spot = spots[spot_name]
            acquisition = acquisition_by_spot[spot_name]
            raw = mcd.read_acquisition(acquisition, channels=[CHANNELS[name] for name in CHANNELS])
            raw_by_name = {name: raw[i] for i, name in enumerate(CHANNELS)}
            imc_maps, nuclei = build_imc_maps(raw_by_name)
            xenium_maps = build_xenium_maps(spot)
            x_density = xenium_maps["density"]

            imc_direct = direct_imc_transform(acquisition, mcd_model)

            def imc_morph_objective(transform):
                return morphology_objective(x_density, warp_to_canvas(imc_maps["nuclei_density"], transform))

            imc_similarity = refine_transform(imc_direct, imc_morph_objective, True, 65)
            imc_affine = refine_transform(imc_direct, imc_morph_objective, False, 80)

            def imc_hybrid_objective(transform):
                morphology = morphology_objective(x_density, warp_to_canvas(imc_maps["nuclei_density"], transform))
                dna = normalized_cross_correlation(x_density, warp_to_canvas(imc_maps["dna"], transform))
                marker = normalized_cross_correlation(xenium_maps["fit_composite"], warp_to_canvas(imc_maps["fit_composite"], transform))
                return 0.60 * morphology + 0.15 * dna + 0.25 * marker

            imc_hybrid = refine_transform(imc_direct, imc_hybrid_objective, False, 90)
            imc_transforms = {
                "geometry_direct": imc_direct,
                "geometry_similarity": imc_similarity,
                "geometry_morph_affine": imc_affine,
                "geometry_hybrid_affine": imc_hybrid,
            }
            imc_rows = []
            width = int(acquisition.metadata["MaxX"])
            height = int(acquisition.metadata["MaxY"])
            for method, transform in imc_transforms.items():
                row = evaluate_imc_transform(method, transform, xenium_maps, imc_maps)
                row["spot_id"] = spot_name
                row["cancer"] = spot["cancer"]
                row["n_xenium_cells"] = len(spot["cells"])
                row["n_imc_segmented_nuclei"] = len(nuclei)
                row["global_center_residual_um"] = float(mcd_by_spot.loc[spot_name, "global_center_residual_um"])
                row["displacement_from_direct_um"] = transform_displacement(transform, imc_direct, width, height)
                imc_rows.append(row)
            imc_metrics = pd.DataFrame(imc_rows)
            imc_best_index = imc_metrics["quality_score"].idxmax()
            imc_best_method = str(imc_metrics.loc[imc_best_index, "method"])
            imc_best = imc_transforms[imc_best_method]
            imc_metrics["method_qc_pass"] = imc_metrics.apply(strict_imc_method_pass, axis=1)
            accepted_imc = imc_metrics.loc[imc_metrics["method_qc_pass"], "method"].astype(str).tolist()
            imc_x_pass = len(accepted_imc) >= 2 and imc_best_method in accepted_imc
            imc_metrics["best_method"] = imc_metrics["method"].eq(imc_best_method)
            imc_metrics["pair_qc_pass"] = imc_x_pass
            all_method_rows.extend(imc_metrics.to_dict("records"))

            he_record = tight_he_manifest.loc[spot_name]
            crop_rgb, _ = read_tight_he(he_record)
            he_density = hematoxylin_density(crop_rgb)
            he_source_mask = he_rgb_tissue_mask(crop_rgb)
            x_mask = structure_mask(x_density)
            he_validated = tight_he_to_xenium_local_transform(
                spot_name,
                he_record,
                he_xenium_payload,
                centers_by_spot.loc[spot_name],
            )
            he_transforms = {
                "validated_per_core_tight_affine": he_validated,
            }
            he_rows = []
            for method, transform in he_transforms.items():
                warped = warp_to_canvas(he_density, transform)
                warped_mask = warp_to_canvas(he_source_mask.astype(np.float32), transform) > 0.5
                row = pair_metrics(x_density, warped, x_mask, warped_mask)
                row.update({"modality_pair": "HE_Xenium", "method": method, "spot_id": spot_name, "cancer": spot["cancer"], "quality_score": row["objective_score"]})
                he_rows.append(row)
            he_metrics = pd.DataFrame(he_rows)
            he_best_index = he_metrics["quality_score"].idxmax()
            he_best_method = str(he_metrics.loc[he_best_index, "method"])
            he_best = he_transforms[he_best_method]
            he_method_consensus = 1
            wrong_scores = []
            for name, matrix in D4_ORIENTATIONS.items():
                if name == "R0":
                    continue
                wrong = dict(he_best)
                wrong["linear"] = matrix @ he_best["linear"]
                wrong["translation"] = matrix @ he_best["translation"]
                warped = warp_to_canvas(he_density, wrong)
                warped_mask = warp_to_canvas(he_source_mask.astype(np.float32), wrong) > 0.5
                wrong_scores.append(pair_metrics(x_density, warped, x_mask, warped_mask)["objective_score"])
            he_best_metrics = he_metrics.loc[he_best_index].to_dict()
            orientation_margin = float(he_best_metrics["objective_score"] - np.nanmax(wrong_scores))
            he_transform_guard_pass = bool(he_best.get("transform_guard_pass", False))
            he_x_pass = pair_pass(he_best_metrics) and orientation_margin >= 0.03 and he_transform_guard_pass
            he_metrics["best_method"] = he_metrics["method"].eq(he_best_method)
            he_metrics["method_qc_pass"] = he_metrics.apply(pair_pass, axis=1)
            he_metrics["pair_qc_pass"] = he_x_pass
            he_metrics["orientation_margin_vs_wrong_d4"] = orientation_margin
            he_metrics["method_consensus_n"] = he_method_consensus
            he_metrics["validated_transform_guard_pass"] = he_transform_guard_pass
            all_method_rows.extend(he_metrics.to_dict("records"))

            warped_imc = warp_to_canvas(imc_maps["nuclei_density"], imc_best)
            warped_he = warp_to_canvas(he_density, he_best)
            imc_mask = structure_mask(warped_imc)
            he_mask = warp_to_canvas(he_source_mask.astype(np.float32), he_best) > 0.5
            imc_he = pair_metrics(warped_he, warped_imc, he_mask, imc_mask)
            imc_he_pass = pair_pass(imc_he)
            pass_count, tier = qc_tier(imc_x_pass, he_x_pass, imc_he_pass)

            triple = x_mask & imc_mask & he_mask
            distance_um = ndimage.distance_transform_edt(triple) * RESOLUTION_UM
            safe_masks = {margin: triple if margin == 0 else triple & (distance_um > margin) for margin in SAFE_MARGINS_UM}
            np.savez_compressed(
                mask_dir / f"{spot_name}_joint_tissue_masks.npz",
                xenium_mask=x_mask,
                transformed_imc_mask=imc_mask,
                transformed_he_mask=he_mask,
                triple_overlap=triple,
                distance_inside_overlap_um=distance_um.astype(np.float32),
                **{f"safe_margin_{margin}um": mask for margin, mask in safe_masks.items()},
            )

            imc_to_he_linear = np.linalg.inv(he_best["linear"]) @ imc_best["linear"]
            imc_to_he_translation = np.linalg.inv(he_best["linear"]) @ (imc_best["translation"] - he_best["translation"])
            summary = {
                "spot_id": spot_name,
                "cancer": spot["cancer"],
                "n_xenium_cells": len(spot["cells"]),
                "n_imc_segmented_nuclei": len(nuclei),
                "imc_best_method": imc_best_method,
                "imc_accepted_methods": ",".join(accepted_imc),
                "imc_xenium_pass": bool(imc_x_pass),
                "he_best_method": he_best_method,
                "he_orientation_margin_vs_wrong_d4": orientation_margin,
                "he_method_consensus_n": he_method_consensus,
                "he_validated_transform_guard_pass": he_transform_guard_pass,
                "he_xenium_pass": bool(he_x_pass),
                "imc_he_pass": bool(imc_he_pass),
                "qc_pass_count": pass_count,
                "qc_tier": tier,
                "strict_three_way_pass": pass_count == 3,
                "imc_he_density_multiscale_ncc": imc_he["density_multiscale_ncc"],
                "imc_he_fixed_tissue_coverage": imc_he["fixed_tissue_coverage"],
                "imc_he_moving_tissue_coverage": imc_he["moving_tissue_coverage"],
                "imc_he_fixed_soft_coverage": imc_he["fixed_soft_coverage"],
                "imc_he_moving_soft_coverage": imc_he["moving_soft_coverage"],
                "imc_he_boundary_p90_um": imc_he["boundary_p90_um"],
                **{f"joint_area_safe_{margin}um_mm2": float(mask.sum() * RESOLUTION_UM**2 / 1e6) for margin, mask in safe_masks.items()},
            }
            summary_rows.append(summary)

            transform_payload = {
                "spot_id": spot_name,
                "cancer": spot["cancer"],
                "coordinate_convention": "source pixel -> Xenium-local micrometers",
                "fresh_original_mcd": str(MCD_PATH.resolve()),
                "validated_tight_he_ome_tiff": str(Path(he_record["output_ome_tiff"]).resolve()),
                "validated_he_xenium_transform_source": str(HE_XENIUM_TRANSFORMS.resolve()),
                "historical_alignment_outputs_read": False,
                "cellvit_read": False,
                "ki67_or_celltype_used_for_alignment": False,
                "he_tight_crop_bounds_level0": he_best["tight_crop_bounds_level0"],
                "imc_methods": imc_transforms,
                "imc_best_method": imc_best_method,
                "imc_accepted_methods": accepted_imc,
                "he_methods": he_transforms,
                "he_best_method": he_best_method,
                "derived_imc_pixel_to_he_crop_pixel": {"linear": imc_to_he_linear, "translation": imc_to_he_translation},
                "qc": summary,
            }
            (transform_dir / f"{spot_name}_transforms.json").write_text(json.dumps(serializable(transform_payload), indent=2) + "\n")

            qc_plot_values = {
                "he_xenium_pass": he_x_pass,
                "imc_xenium_pass": imc_x_pass,
                "imc_he_pass": imc_he_pass,
                "qc_tier": tier,
                "he_x_fixed_cov": he_best_metrics["fixed_tissue_coverage"],
                "he_x_moving_cov": he_best_metrics["moving_tissue_coverage"],
                "imc_he_fixed_cov": imc_he["fixed_tissue_coverage"],
                "imc_he_moving_cov": imc_he["moving_tissue_coverage"],
            }
            plot_alignment_qc(
                alignment_fig_dir / f"{spot_name}_three_way_alignment_qc.png",
                spot_name,
                crop_rgb,
                x_density,
                imc_maps["nuclei_density"],
                warped_imc,
                warped_he,
                x_mask,
                imc_mask,
                he_mask,
                qc_plot_values,
            )
            plot_joint_tissue(joint_fig_dir / f"{spot_name}_joint_tissue.png", spot_name, x_mask, imc_mask, he_mask, safe_masks)

    method_frame = pd.DataFrame(all_method_rows)
    summary_frame = pd.DataFrame(summary_rows).sort_values(["cancer", "spot_id"])
    method_frame.to_csv(table_dir / "alignment_method_metrics.tsv", sep="\t", index=False)
    summary_frame.to_csv(table_dir / "core_alignment_qc.tsv", sep="\t", index=False)
    pd.DataFrame(xenium_inputs).to_csv(table_dir / "current_xenium_inputs.tsv", sep="\t", index=False)
    return summary_frame


def load_transform(path: Path) -> tuple[dict, dict]:
    payload = json.loads(path.read_text())
    imc = payload["imc_methods"][payload["imc_best_method"]]
    he = payload["he_methods"][payload["he_best_method"]]
    for transform in (imc, he):
        transform["linear"] = np.asarray(transform["linear"], float)
        transform["translation"] = np.asarray(transform["translation"], float)
    return imc, payload["qc"]


def mask_membership(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    xx = np.rint((x + HALF_CANVAS_UM) / RESOLUTION_UM).astype(int)
    yy = np.rint((y + HALF_CANVAS_UM) / RESOLUTION_UM).astype(int)
    valid = (xx >= 0) & (xx < mask.shape[1]) & (yy >= 0) & (yy < mask.shape[0])
    result = np.zeros(len(x), bool)
    result[valid] = mask[yy[valid], xx[valid]]
    return result


def inverse_source_coordinates(target: np.ndarray, transform: dict) -> np.ndarray:
    return (target - transform["translation"]) @ np.linalg.inv(transform["linear"]).T


def sample_image(image: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = source[:, 0], source[:, 1]
    valid = (x >= 0) & (x <= image.shape[1] - 1) & (y >= 0) & (y <= image.shape[0] - 1)
    values = np.full(len(source), np.nan, np.float32)
    if valid.any():
        values[valid] = ndimage.map_coordinates(image, (y[valid], x[valid]), order=1, mode="nearest")
    return values, valid


def empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    result = np.full(len(values), np.nan, np.float32)
    reference = np.sort(reference[np.isfinite(reference)])
    if len(reference) < 20:
        return result
    valid = np.isfinite(values)
    result[valid] = np.searchsorted(reference, values[valid], side="right") / len(reference)
    return result


def canvas_points() -> np.ndarray:
    yy, xx = np.indices((CANVAS_SIZE, CANVAS_SIZE))
    return np.column_stack((xx.ravel() * RESOLUTION_UM - HALF_CANVAS_UM, yy.ravel() * RESOLUTION_UM - HALF_CANVAS_UM))


def odds_ratio(group_high: int, group_total: int, other_high: int, other_total: int) -> float:
    a, b = group_high + 0.5, group_total - group_high + 0.5
    c, d = other_high + 0.5, other_total - other_high + 0.5
    return float((a * d) / (b * c))


def plot_ki67_hotspot(path: Path, spot: str, regional: np.ndarray, joint: np.ndarray, high: np.ndarray, cells: pd.DataFrame, high_cells: np.ndarray) -> None:
    extent = (-HALF_CANVAS_UM, HALF_CANVAS_UM, HALF_CANVAS_UM, -HALF_CANVAS_UM)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    display = regional.copy()
    display[~joint] = np.nan
    axes[0].imshow(display, cmap="magma", extent=extent)
    axes[0].contour(high.astype(float), levels=[0.5], colors="cyan", linewidths=0.8, extent=extent)
    axes[0].set_title("IMC regional20 Ki67; cyan=within-core P90")
    axes[1].scatter(cells.loc[~high_cells, "x_local"], cells.loc[~high_cells, "y_local"], s=1, c="lightgray", rasterized=True)
    axes[1].scatter(cells.loc[high_cells, "x_local"], cells.loc[high_cells, "y_local"], s=2, c="red", rasterized=True)
    axes[1].set_xlim(-HALF_CANVAS_UM, HALF_CANVAS_UM)
    axes[1].set_ylim(HALF_CANVAS_UM, -HALF_CANVAS_UM)
    axes[1].set_aspect("equal")
    axes[1].set_title("Current Xenium cells in projected hotspot")
    fig.suptitle(spot)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ki67_stage(run_dir: Path, requested_spots: set[str] | None) -> None:
    table_dir = run_dir / "tables"
    cell_dir = run_dir / "cells"
    figure_dir = run_dir / "figures/ki67_hotspots"
    for directory in (table_dir, cell_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    qc_path = table_dir / "core_alignment_qc.tsv"
    if not qc_path.exists():
        raise FileNotFoundError(f"Run alignment stage first: {qc_path}")
    qc = pd.read_csv(qc_path, sep="\t").set_index("spot_id")
    spots, _ = read_xenium_inputs(require_expression=False)
    selected = set(spots) & set(qc.index)
    if requested_spots is not None:
        selected &= requested_spots
    all_cells = []
    core_celltype_rows = []
    hotspot_rows = []
    wrong_shift_rows = []
    grid_target = canvas_points()

    with MCDFile(MCD_PATH) as mcd:
        acquisitions = [acquisition for slide in mcd.slides for acquisition in slide.acquisitions]
        acquisition_by_spot = {normalize_spot_name(a.description): a for a in acquisitions}
        for index, spot_name in enumerate(sorted(selected), start=1):
            print(f"[Ki67 {index}/{len(selected)}] {spot_name}", flush=True)
            cells = spots[spot_name]["cells"].copy()
            transform, transform_qc = load_transform(run_dir / "transforms" / f"{spot_name}_transforms.json")
            masks = np.load(run_dir / "masks" / f"{spot_name}_joint_tissue_masks.npz")
            joint0 = np.asarray(masks["safe_margin_0um"], bool)
            safe20 = np.asarray(masks["safe_margin_20um"], bool)
            target_cells = cells[["x_local", "y_local"]].to_numpy(float)
            in_joint0 = mask_membership(target_cells[:, 0], target_cells[:, 1], joint0)
            in_safe20 = mask_membership(target_cells[:, 0], target_cells[:, 1], safe20)

            raw = mcd.read_acquisition(
                acquisition_by_spot[spot_name],
                channels=(CHANNELS["Ki67"], CHANNELS["DNA191"], CHANNELS["DNA193"]),
            )
            ki67 = np.arcsinh(np.maximum(raw[0], 0) / 5).astype(np.float32)
            _, nuclei = segment_imc_nuclei(raw[1] + raw[2])
            um_per_source_pixel = float(np.sqrt(abs(np.linalg.det(transform["linear"]))))
            images = {
                "point": ki67,
                "local20": ndimage.gaussian_filter(ki67, 20 / max(um_per_source_pixel, 1e-6)),
                "local40": ndimage.gaussian_filter(ki67, 40 / max(um_per_source_pixel, 1e-6)),
            }
            source_cells = inverse_source_coordinates(target_cells, transform)
            source_domain_valid = (
                (source_cells[:, 0] >= 0)
                & (source_cells[:, 0] <= ki67.shape[1] - 1)
                & (source_cells[:, 1] >= 0)
                & (source_cells[:, 1] <= ki67.shape[0] - 1)
            )
            # The raster joint mask is sampled on an 8-um grid. At its outermost
            # pixel a cell centroid can round into the mask while its continuous
            # inverse coordinate lies just beyond the raw IMC field. Treat those
            # edge cases as outside joint tissue so that membership and NA status
            # remain logically identical.
            in_joint0 &= source_domain_valid
            in_safe20 &= source_domain_valid
            if nuclei.empty:
                nucleus_target = np.empty((0, 2))
            else:
                nucleus_source = nuclei[["x_px", "y_px"]].to_numpy(float)
                nucleus_target = nucleus_source @ transform["linear"].T + transform["translation"]
            nucleus_joint0 = mask_membership(nucleus_target[:, 0], nucleus_target[:, 1], joint0) if len(nucleus_target) else np.zeros(0, bool)
            nucleus_safe20 = mask_membership(nucleus_target[:, 0], nucleus_target[:, 1], safe20) if len(nucleus_target) else np.zeros(0, bool)

            for method, image in images.items():
                values, in_source = sample_image(image, source_cells)
                values[~(in_source & in_joint0)] = np.nan
                if nuclei.empty:
                    reference0 = np.array([])
                    reference20 = np.array([])
                else:
                    nucleus_values, _ = sample_image(image, nuclei[["x_px", "y_px"]].to_numpy(float))
                    reference0 = nucleus_values[nucleus_joint0]
                    reference20 = nucleus_values[nucleus_safe20]
                cells[f"imc_ki67_{method}_asinh"] = values
                cells[f"imc_ki67_{method}_core_percentile"] = empirical_percentile(values, reference0)
                safe_values = values.copy()
                safe_values[~in_safe20] = np.nan
                cells[f"imc_ki67_{method}_asinh_safe20"] = safe_values
                cells[f"imc_ki67_{method}_core_percentile_safe20"] = empirical_percentile(safe_values, reference20)

            source_grid = inverse_source_coordinates(grid_target, transform)
            regional20, _ = sample_image(images["local20"], source_grid)
            regional20 = regional20.reshape((CANVAS_SIZE, CANVAS_SIZE))
            cells["in_joint_tissue_0um"] = in_joint0
            cells["in_joint_tissue_20um"] = in_safe20
            cells["alignment_qc_pass_count"] = int(transform_qc["qc_pass_count"])
            cells["alignment_qc_tier"] = str(transform_qc["qc_tier"])
            cells["alignment_strict_three_way_pass"] = bool(transform_qc["strict_three_way_pass"])

            boundary_results = {}
            for boundary_margin_um, boundary_mask, boundary_cells, percentile_column in (
                (0, joint0, in_joint0, "imc_ki67_local20_core_percentile"),
                (20, safe20, in_safe20, "imc_ki67_local20_core_percentile_safe20"),
            ):
                valid_regional = regional20[boundary_mask & np.isfinite(regional20)]
                threshold = float(np.quantile(valid_regional, 0.90)) if len(valid_regional) else np.nan
                high_mask = boundary_mask & np.isfinite(regional20) & (regional20 >= threshold)
                high_cells = (
                    mask_membership(target_cells[:, 0], target_cells[:, 1], high_mask)
                    & boundary_cells
                )
                boundary_results[boundary_margin_um] = (threshold, high_mask, high_cells)
                hotspot_column = "in_imc_regional20_p90_hotspot"
                if boundary_margin_um:
                    hotspot_column += f"_safe{boundary_margin_um}"
                cells[hotspot_column] = high_cells

                eligible_cells = cells.loc[boundary_cells]
                for celltype, group in eligible_cells.groupby("final_celltype", observed=True):
                    group_indices = group.index.to_numpy()
                    group_high = int(high_cells[group_indices].sum())
                    group_total = len(group)
                    other_total = int(boundary_cells.sum()) - group_total
                    other_high = int(high_cells.sum()) - group_high
                    common = {
                        "spot_id": spot_name,
                        "cancer": spots[spot_name]["cancer"],
                        "final_celltype": str(celltype),
                        "alignment_qc_pass_count": int(transform_qc["qc_pass_count"]),
                        "alignment_qc_tier": str(transform_qc["qc_tier"]),
                        "strict_three_way_pass": bool(transform_qc["strict_three_way_pass"]),
                        "joint_boundary_margin_um": boundary_margin_um,
                    }
                    hotspot_rows.append(
                        {
                            **common,
                            "regional_radius_um": 20,
                            "within_core_quantile": 0.90,
                            "regional_ki67_threshold_asinh": threshold,
                            "n_group_joint_cells": group_total,
                            "n_group_hotspot_cells": group_high,
                            "group_hotspot_fraction": group_high / group_total if group_total else np.nan,
                            "log2_odds_ratio_hotspot": np.log2(
                                odds_ratio(group_high, group_total, other_high, other_total)
                            ),
                        }
                    )
                    core_celltype_rows.append(
                        {
                            **common,
                            "n_joint_cells": group_total,
                            "mean_imc_ki67_local20_core_percentile": group[percentile_column].mean(),
                            "fraction_imc_ki67_local20_ge_p90": (group[percentile_column] >= 0.90).mean(),
                        }
                    )

            threshold, high_mask, high_cells = boundary_results[0]
            for shift_dx_um, shift_dy_um in WRONG_SHIFT_CONTROLS_UM:
                pixel_shift = (shift_dy_um / RESOLUTION_UM, shift_dx_um / RESOLUTION_UM)
                shifted_high = ndimage.shift(
                    high_mask.astype(np.uint8), pixel_shift, order=0, mode="constant", cval=0
                ).astype(bool)
                shifted_support = ndimage.shift(
                    joint0.astype(np.uint8), pixel_shift, order=0, mode="constant", cval=0
                ).astype(bool)
                common_support = joint0 & shifted_support
                common_cells = mask_membership(
                    target_cells[:, 0], target_cells[:, 1], common_support
                )
                correct_high_cells = (
                    mask_membership(target_cells[:, 0], target_cells[:, 1], high_mask)
                    & common_cells
                )
                shifted_high_cells = (
                    mask_membership(target_cells[:, 0], target_cells[:, 1], shifted_high)
                    & common_cells
                )
                eligible_cells = cells.loc[common_cells]
                for celltype, group in eligible_cells.groupby("final_celltype", observed=True):
                    group_indices = group.index.to_numpy()
                    group_total = len(group)
                    other_total = int(common_cells.sum()) - group_total
                    correct_group_high = int(correct_high_cells[group_indices].sum())
                    correct_other_high = int(correct_high_cells.sum()) - correct_group_high
                    shifted_group_high = int(shifted_high_cells[group_indices].sum())
                    shifted_other_high = int(shifted_high_cells.sum()) - shifted_group_high
                    wrong_shift_rows.append(
                        {
                            "spot_id": spot_name,
                            "cancer": spots[spot_name]["cancer"],
                            "final_celltype": str(celltype),
                            "alignment_qc_pass_count": int(transform_qc["qc_pass_count"]),
                            "alignment_qc_tier": str(transform_qc["qc_tier"]),
                            "strict_three_way_pass": bool(transform_qc["strict_three_way_pass"]),
                            "shift_dx_um": shift_dx_um,
                            "shift_dy_um": shift_dy_um,
                            "n_common_support_cells": int(common_cells.sum()),
                            "n_group_common_support_cells": group_total,
                            "correct_log2_odds_ratio_hotspot": np.log2(
                                odds_ratio(correct_group_high, group_total, correct_other_high, other_total)
                            ),
                            "shifted_log2_odds_ratio_hotspot": np.log2(
                                odds_ratio(shifted_group_high, group_total, shifted_other_high, other_total)
                            ),
                        }
                    )

            all_cells.append(cells)
            plot_ki67_hotspot(
                figure_dir / f"{spot_name}_imc_regional20_p90_to_xenium.png",
                spot_name,
                regional20,
                joint0,
                high_mask,
                cells.loc[in_joint0].reset_index(drop=True),
                high_cells[in_joint0],
            )

    cell_frame = pd.concat(all_cells, ignore_index=True)
    cell_frame.to_csv(cell_dir / "xenium_cells_with_imc_ki67_joint_tissue.tsv.gz", sep="\t", index=False, compression="gzip")
    core_frame = pd.DataFrame(core_celltype_rows)
    hotspot_frame = pd.DataFrame(hotspot_rows)
    wrong_shift_frame = pd.DataFrame(wrong_shift_rows)
    core_frame.to_csv(table_dir / "core_celltype_ki67_summary.tsv", sep="\t", index=False)
    hotspot_frame.to_csv(table_dir / "core_celltype_imc_hotspot_enrichment.tsv", sep="\t", index=False)
    wrong_shift_frame.to_csv(
        table_dir / "core_celltype_hotspot_wrong_shift_controls.tsv", sep="\t", index=False
    )
    if not core_frame.empty:
        cancer_summary = (
            core_frame.groupby(
                ["cancer", "final_celltype", "alignment_qc_tier", "joint_boundary_margin_um"],
                observed=True,
            )
            .agg(
                n_cores=("spot_id", "nunique"),
                n_joint_cells=("n_joint_cells", "sum"),
                core_mean_ki67_percentile=("mean_imc_ki67_local20_core_percentile", "mean"),
                core_mean_high_p90_fraction=("fraction_imc_ki67_local20_ge_p90", "mean"),
            )
            .reset_index()
        )
        cancer_summary.to_csv(table_dir / "cancer_celltype_ki67_core_stratified_summary.tsv", sep="\t", index=False)
        quality_scopes = {
            "all_annotated_cores": 0,
            "at_least_1of3": 1,
            "at_least_2of3": 2,
            "strict_3of3": 3,
        }
        sensitivity_rows = []
        hotspot_sensitivity_rows = []
        shift_robustness_rows = []
        for scope, minimum_passes in quality_scopes.items():
            selected_core = core_frame.loc[core_frame["alignment_qc_pass_count"] >= minimum_passes]
            for keys, group in selected_core.groupby(
                ["cancer", "final_celltype", "joint_boundary_margin_um"], observed=True
            ):
                sensitivity_rows.append(
                    {
                        "quality_scope": scope,
                        "minimum_alignment_qc_passes": minimum_passes,
                        "cancer": keys[0],
                        "final_celltype": keys[1],
                        "joint_boundary_margin_um": keys[2],
                        "n_cores": group["spot_id"].nunique(),
                        "n_joint_cells": int(group["n_joint_cells"].sum()),
                        "mean_of_core_mean_ki67_percentiles": group[
                            "mean_imc_ki67_local20_core_percentile"
                        ].mean(),
                        "median_of_core_mean_ki67_percentiles": group[
                            "mean_imc_ki67_local20_core_percentile"
                        ].median(),
                        "mean_of_core_high_p90_fractions": group[
                            "fraction_imc_ki67_local20_ge_p90"
                        ].mean(),
                    }
                )
            selected_hotspot = hotspot_frame.loc[
                hotspot_frame["alignment_qc_pass_count"] >= minimum_passes
            ]
            for keys, group in selected_hotspot.groupby(
                ["cancer", "final_celltype", "joint_boundary_margin_um"], observed=True
            ):
                hotspot_sensitivity_rows.append(
                    {
                        "quality_scope": scope,
                        "minimum_alignment_qc_passes": minimum_passes,
                        "cancer": keys[0],
                        "final_celltype": keys[1],
                        "joint_boundary_margin_um": keys[2],
                        "n_cores": group["spot_id"].nunique(),
                        "n_group_joint_cells": int(group["n_group_joint_cells"].sum()),
                        "mean_core_log2_odds_ratio_hotspot": group[
                            "log2_odds_ratio_hotspot"
                        ].mean(),
                        "median_core_log2_odds_ratio_hotspot": group[
                            "log2_odds_ratio_hotspot"
                        ].median(),
                        "fraction_cores_positive_log2_odds": (
                            group["log2_odds_ratio_hotspot"] > 0
                        ).mean(),
                    }
                )
            selected_shift = wrong_shift_frame.loc[
                wrong_shift_frame["alignment_qc_pass_count"] >= minimum_passes
            ].copy()
            if not selected_shift.empty:
                selected_shift["correct_minus_shifted_log2_odds"] = (
                    selected_shift["correct_log2_odds_ratio_hotspot"]
                    - selected_shift["shifted_log2_odds_ratio_hotspot"]
                )
                for keys, group in selected_shift.groupby(
                    ["cancer", "final_celltype"], observed=True
                ):
                    shift_robustness_rows.append(
                        {
                            "quality_scope": scope,
                            "minimum_alignment_qc_passes": minimum_passes,
                            "cancer": keys[0],
                            "final_celltype": keys[1],
                            "n_cores": group["spot_id"].nunique(),
                            "n_wrong_shift_comparisons": len(group),
                            "mean_correct_minus_shifted_log2_odds": group[
                                "correct_minus_shifted_log2_odds"
                            ].mean(),
                            "median_correct_minus_shifted_log2_odds": group[
                                "correct_minus_shifted_log2_odds"
                            ].median(),
                            "fraction_wrong_shifts_beaten_by_correct": (
                                group["correct_minus_shifted_log2_odds"] > 0
                            ).mean(),
                        }
                    )
        pd.DataFrame(sensitivity_rows).to_csv(
            table_dir / "cancer_celltype_ki67_quality_sensitivity.tsv", sep="\t", index=False
        )
        pd.DataFrame(hotspot_sensitivity_rows).to_csv(
            table_dir / "cancer_celltype_hotspot_quality_sensitivity.tsv", sep="\t", index=False
        )
        pd.DataFrame(shift_robustness_rows).to_csv(
            table_dir / "cancer_celltype_hotspot_shift_robustness.tsv", sep="\t", index=False
        )


def write_manifest(run_dir: Path, args, alignment_summary: pd.DataFrame | None) -> None:
    inputs = [
        input_record(MCD_PATH, args.hash_large_inputs),
        input_record(CENTER_PATH, True),
        input_record(TIGHT_HE_MANIFEST, True),
        input_record(HE_XENIUM_TRANSFORMS, True),
    ]
    inputs.extend(input_record(path, True) for path in H5AD_PATHS.values())
    manifest = {
        "pipeline": "IMC_HE_complete_structure_preserving_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "stage": args.stage,
        "completed_stages": [
            stage
            for stage, evidence in (
                ("align", run_dir / "tables/core_alignment_qc.tsv"),
                ("ki67", run_dir / "cells/xenium_cells_with_imc_ki67_joint_tissue.tsv.gz"),
            )
            if evidence.exists()
        ],
        "run_name": args.run_name,
        "requested_spots": sorted(args.spot_set) if args.spot_set else "all_current_annotated_spots",
        "allowed_read_roots": [str(CHIBA_ROOT.resolve()), str(WRAP_ROOT.resolve())],
        "forbidden_historical_input": "Trial_pair is never read",
        "historical_alignment_outputs_read": False,
        "cellvit_read": False,
        "cellvit_phenotype_or_class_used": False,
        "he_xenium_geometry": (
            "validated same-slice per-core nucleus affine from Wrap_Up; "
            "CellViT phenotype/classes are not used"
        ),
        "generic_fixed_size_he_crop_used": False,
        "ki67_or_celltype_used_for_alignment": False,
        "analysis_resolution_um": RESOLUTION_UM,
        "canvas_half_width_um": HALF_CANVAS_UM,
        "structure_mask": {"unrestricted_hole_filling": False, "small_hole_area_threshold_pixels": 16},
        "local_refinement_bounds": {
            "angle_deg": [-5, 5],
            "similarity_scale": [0.92, 1.08],
            "affine_scale_xy": [0.90, 1.10],
            "shear": [-0.08, 0.08],
            "translation_um": [-100, 100],
        },
        "strict_pair_thresholds": STRICT_THRESHOLDS,
        "quality_tier_rule": "qc_Nof3 from independently passing IMC-Xenium, H&E-Xenium, and IMC-H&E; no hard-coded spot lists",
        "outside_joint_tissue_ki67": "NA",
        "ki67_primary_hotspot": "within-core triple-joint-tissue regional20 P90",
        "ki67_boundary_sensitivity_um": [0, 20],
        "ki67_wrong_shift_controls_um": [list(shift) for shift in WRONG_SHIFT_CONTROLS_UM],
        "inputs": inputs,
        "pipeline_code": input_record(Path(__file__), True),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2.__version__,
            "skimage": skimage.__version__,
            "anndata": ad.__version__,
            "tifffile": tifffile.__version__,
        },
    }
    if alignment_summary is not None and not alignment_summary.empty:
        manifest["alignment_result"] = {
            "n_spots": int(len(alignment_summary)),
            "qc_tier_counts": alignment_summary["qc_tier"].value_counts().to_dict(),
            "n_strict_three_way_pass": int(alignment_summary["strict_three_way_pass"].sum()),
            "strict_three_way_spots": alignment_summary.loc[alignment_summary["strict_three_way_pass"], "spot_id"].tolist(),
        }
    (run_dir / "RUN_MANIFEST.json").write_text(json.dumps(serializable(manifest), indent=2) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stage", choices=("align", "ki67", "all"), default="all")
    parser.add_argument("--run-name", default="full_reproduction")
    parser.add_argument("--spots", default="", help="Comma-separated annotated spot IDs; empty means all 37")
    parser.add_argument("--hash-large-inputs", action="store_true", help="Also SHA256 the 6.7 GB MCD and 885 MB QPTIFF")
    args = parser.parse_args()
    args.spot_set = {value.strip() for value in args.spots.split(",") if value.strip()} or None
    return args


def main() -> None:
    args = parse_args()
    for path in (
        MCD_PATH,
        CENTER_PATH,
        TIGHT_HE_MANIFEST,
        HE_XENIUM_TRANSFORMS,
        *H5AD_PATHS.values(),
    ):
        require_allowed_input(path)
    run_dir = PIPELINE_DIR / "outputs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    alignment_summary = None
    if args.stage in ("align", "all"):
        alignment_summary = alignment_stage(run_dir, args.spot_set)
    elif (run_dir / "tables/core_alignment_qc.tsv").exists():
        alignment_summary = pd.read_csv(run_dir / "tables/core_alignment_qc.tsv", sep="\t")
    if args.stage in ("ki67", "all"):
        ki67_stage(run_dir, args.spot_set)
    write_manifest(run_dir, args, alignment_summary)
    print(f"Completed: {run_dir}")


if __name__ == "__main__":
    main()
