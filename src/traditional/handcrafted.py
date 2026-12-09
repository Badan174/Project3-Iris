"""Mask-aware Uniform LBP and spatial HOG handcrafted feature extractors."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional dependency fallback
    def tqdm(iterable: Iterable, **_: object) -> Iterable:
        return iterable

from src.evaluation.io import rel_path_to_processed_rel

DEFAULT_HANDCRAFTED_CONFIG: dict[str, Any] = {
    "radial_crop": [2, 58],
    "lbp": {
        "grid_rows": 4,
        "grid_cols": 16,
        "min_valid_pixels": 8,
        "root_normalize": True,
    },
    "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 16],
        "cells_per_block": [2, 2],
        "clip_val": 0.2,
    },
}


def merge_handcrafted_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deep-merge handcrafted feature extraction overrides with defaults."""
    merged = copy.deepcopy(DEFAULT_HANDCRAFTED_CONFIG)
    if cfg:
        for k, v in cfg.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = copy.deepcopy(v)
    return merged


def _build_uniform_lbp_lut() -> np.ndarray:
    """Build 256->59 lookup table mapping 8-bit circular uniform LBP patterns to 0..57 and others to 58."""
    lut = np.full(256, 58, dtype=np.uint8)
    uniform_idx = 0
    for val in range(256):
        bits = [(val >> b) & 1 for b in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[val] = uniform_idx
            uniform_idx += 1
    assert uniform_idx == 58
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()

# 8 neighbor offsets around center (dy, dx) in clockwise order starting top-left
_LBP_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
)


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _crop_polar(
    polar_img: np.ndarray,
    valid_mask: np.ndarray | None,
    radial_crop: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if polar_img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale polar_img, got shape {polar_img.shape}.")
    h, _ = polar_img.shape
    r0 = max(0, min(int(radial_crop[0]), h - 1))
    r1 = max(r0 + 1, min(int(radial_crop[1]), h))
    img_crop = polar_img[r0:r1, :]
    if valid_mask is None:
        mask_crop = np.ones_like(img_crop, dtype=bool)
    else:
        mask_crop = valid_mask[r0:r1, :] > 0
    return img_crop, mask_crop


def extract_lbp_features(
    polar_img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    radial_crop: tuple[int, int] = (2, 58),
    grid_rows: int = 4,
    grid_cols: int = 16,
    min_valid_pixels: int = 8,
    root_normalize: bool = True,
) -> np.ndarray:
    """Extract mask-aware spatial Uniform LBP histogram descriptor (float32, L2-normalized)."""
    img_crop, mask_crop = _crop_polar(polar_img, valid_mask, radial_crop)
    ch, cw = img_crop.shape

    # Circular wrap horizontally (theta=0 and theta=2pi connect), edge-replicate vertically
    padded = np.pad(img_crop, pad_width=((1, 1), (0, 0)), mode="edge")
    padded = np.pad(padded, pad_width=((0, 0), (1, 1)), mode="wrap")

    center = padded[1 : 1 + ch, 1 : 1 + cw]
    codes = np.zeros((ch, cw), dtype=np.uint8)
    for bit_idx, (dy, dx) in enumerate(_LBP_OFFSETS):
        nbr = padded[1 + dy : 1 + dy + ch, 1 + dx : 1 + dx + cw]
        codes |= ((nbr >= center).astype(np.uint8) << bit_idx)

    lbp_bins = _UNIFORM_LBP_LUT[codes]

    if valid_mask is not None:
        # Exclude pixels whose 3x3 neighborhood touches occluded pixels (with circular horizontal wrap)
        m_pad = np.pad(mask_crop.astype(np.uint8), pad_width=((1, 1), (0, 0)), mode="edge")
        m_pad = np.pad(m_pad, pad_width=((0, 0), (1, 1)), mode="wrap")
        eff_mask = cv2.erode(m_pad, np.ones((3, 3), np.uint8))[1 : 1 + ch, 1 : 1 + cw] > 0
    else:
        eff_mask = mask_crop

    row_splits = np.array_split(np.arange(ch), int(grid_rows))
    col_splits = np.array_split(np.arange(cw), int(grid_cols))
    blocks: list[np.ndarray] = []

    for r_idx in row_splits:
        for c_idx in col_splits:
            sub_mask = eff_mask[np.ix_(r_idx, c_idx)]
            n_val = int(np.count_nonzero(sub_mask))
            if n_val < int(min_valid_pixels):
                blocks.append(np.zeros(59, dtype=np.float32))
                continue
            sub_bins = lbp_bins[np.ix_(r_idx, c_idx)][sub_mask]
            hist = np.bincount(sub_bins, minlength=59).astype(np.float32)
            hist /= float(hist.sum() + 1e-8)
            if root_normalize:
                hist = np.sqrt(hist)
            blocks.append(hist)

    feat = np.concatenate(blocks, axis=0)
    return _l2_normalize(feat)


def extract_hog_features(
    polar_img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    radial_crop: tuple[int, int] = (2, 58),
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    clip_val: float = 0.2,
) -> np.ndarray:
    """Extract mask-aware spatial HOG descriptor with circular angular padding and L2-Hys."""
    img_crop, mask_crop = _crop_polar(polar_img, valid_mask, radial_crop)
    ch, cw = img_crop.shape

    # Zero-mean / float gradients with horizontal circular wrap-around
    img_f = img_crop.astype(np.float32)
    padded = np.pad(img_f, pad_width=((0, 0), (1, 1)), mode="wrap")
    gx = cv2.Sobel(padded, cv2.CV_32F, 1, 0, ksize=3)[:, 1 : 1 + cw]
    gy = cv2.Sobel(padded, cv2.CV_32F, 0, 1, ksize=3)[:, 1 : 1 + cw]

    mag = np.hypot(gx, gy)
    # Zero out gradients whose immediate pixel or 8-neighbors lie outside valid_mask (circular horizontal wrap)
    if valid_mask is not None:
        m_pad = np.pad(mask_crop.astype(np.uint8), pad_width=((1, 1), (0, 0)), mode="edge")
        m_pad = np.pad(m_pad, pad_width=((0, 0), (1, 1)), mode="wrap")
        mask_eroded = cv2.erode(m_pad, np.ones((3, 3), np.uint8))[1 : 1 + ch, 1 : 1 + cw] > 0
        mag = np.where(mask_eroded, mag, 0.0)

    angle = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)
    n_bins = int(orientations)
    bin_width = 180.0 / float(n_bins)
    bin_float = angle / bin_width
    bin0 = np.floor(bin_float).astype(np.int32) % n_bins
    bin1 = (bin0 + 1) % n_bins
    w1 = bin_float - np.floor(bin_float)
    w0 = 1.0 - w1

    cell_h, cell_w = int(pixels_per_cell[0]), int(pixels_per_cell[1])
    n_cy = ch // cell_h
    n_cx = cw // cell_w
    if n_cy < 1 or n_cx < 1:
        raise ValueError(
            f"Cropped image ({ch}x{cw}) is smaller than pixels_per_cell ({cell_h}x{cell_w})."
        )

    used_h = n_cy * cell_h
    used_w = n_cx * cell_w

    orient_maps = np.zeros((n_bins, used_h, used_w), dtype=np.float32)
    mag_u = mag[:used_h, :used_w]
    b0_u = bin0[:used_h, :used_w]
    b1_u = bin1[:used_h, :used_w]
    w0_u = w0[:used_h, :used_w]
    w1_u = w1[:used_h, :used_w]

    for b in range(n_bins):
        orient_maps[b] = (b0_u == b) * (mag_u * w0_u) + (b1_u == b) * (mag_u * w1_u)

    # Sum over each cell: shape -> (n_cy, n_cx, n_bins)
    cells = (
        orient_maps.reshape(n_bins, n_cy, cell_h, n_cx, cell_w)
        .sum(axis=(2, 4))
        .transpose(1, 2, 0)
    )

    by, bx = int(cells_per_block[0]), int(cells_per_block[1])
    by = min(by, n_cy)
    bx = min(bx, n_cx)

    eps = 1e-5
    blocks: list[np.ndarray] = []
    for iy in range(n_cy - by + 1):
        for ix in range(n_cx - bx + 1):
            blk = cells[iy : iy + by, ix : ix + bx, :].ravel().astype(np.float32)
            blk = blk / np.sqrt(float(np.dot(blk, blk)) + eps * eps)
            blk = np.minimum(blk, float(clip_val))
            blk = blk / np.sqrt(float(np.dot(blk, blk)) + eps * eps)
            blocks.append(blk)

    feat = np.concatenate(blocks, axis=0)
    return _l2_normalize(feat)


def extract_handcrafted_features(
    polar_img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    method: str = "lbp_hog",
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Extract 'lbp', 'hog', or fused 'lbp_hog' descriptor from a Rubber Sheet image."""
    merged = merge_handcrafted_config(cfg)
    rc = (int(merged["radial_crop"][0]), int(merged["radial_crop"][1]))
    lbp_cfg = merged["lbp"]
    hog_cfg = merged["hog"]

    if method == "lbp":
        return extract_lbp_features(
            polar_img,
            valid_mask=valid_mask,
            radial_crop=rc,
            grid_rows=int(lbp_cfg["grid_rows"]),
            grid_cols=int(lbp_cfg["grid_cols"]),
            min_valid_pixels=int(lbp_cfg["min_valid_pixels"]),
            root_normalize=bool(lbp_cfg["root_normalize"]),
        )
    if method == "hog":
        return extract_hog_features(
            polar_img,
            valid_mask=valid_mask,
            radial_crop=rc,
            orientations=int(hog_cfg["orientations"]),
            pixels_per_cell=(int(hog_cfg["pixels_per_cell"][0]), int(hog_cfg["pixels_per_cell"][1])),
            cells_per_block=(int(hog_cfg["cells_per_block"][0]), int(hog_cfg["cells_per_block"][1])),
            clip_val=float(hog_cfg["clip_val"]),
        )
    if method == "lbp_hog":
        lbp_vec = extract_lbp_features(
            polar_img,
            valid_mask=valid_mask,
            radial_crop=rc,
            grid_rows=int(lbp_cfg["grid_rows"]),
            grid_cols=int(lbp_cfg["grid_cols"]),
            min_valid_pixels=int(lbp_cfg["min_valid_pixels"]),
            root_normalize=bool(lbp_cfg["root_normalize"]),
        )
        hog_vec = extract_hog_features(
            polar_img,
            valid_mask=valid_mask,
            radial_crop=rc,
            orientations=int(hog_cfg["orientations"]),
            pixels_per_cell=(int(hog_cfg["pixels_per_cell"][0]), int(hog_cfg["pixels_per_cell"][1])),
            cells_per_block=(int(hog_cfg["cells_per_block"][0]), int(hog_cfg["cells_per_block"][1])),
            clip_val=float(hog_cfg["clip_val"]),
        )
        return _l2_normalize(np.concatenate([lbp_vec, hog_vec], axis=0))

    raise ValueError(f"Unsupported handcrafted method '{method}'. Expected 'lbp', 'hog', or 'lbp_hog'.")


def extract_feature_matrix(
    rel_paths: Sequence[str | Path],
    processed_dir: str | Path,
    method: str = "lbp_hog",
    cfg: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Batch-extract (N, D) float32 handcrafted feature matrix for a list of rel_paths."""
    if len(rel_paths) == 0:
        raise ValueError("rel_paths must be non-empty.")

    proc_root = Path(processed_dir)
    feats: list[np.ndarray] = []

    t0 = time.perf_counter()
    iterator: Iterable[str | Path] = rel_paths
    if show_progress:
        iterator = tqdm(rel_paths, total=len(rel_paths), desc=f"Extracting {method.upper()} features")

    for rp in iterator:
        rub_path = proc_root / rel_path_to_processed_rel(rp, "rubber_sheet")
        msk_path = proc_root / rel_path_to_processed_rel(rp, "mask")
        polar_img = cv2.imread(str(rub_path), cv2.IMREAD_GRAYSCALE)
        if polar_img is None:
            raise FileNotFoundError(f"Missing rubber sheet image: {rub_path}")
        valid_mask = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        if valid_mask is None:
            raise FileNotFoundError(f"Missing valid mask image: {msk_path}")

        feats.append(
            extract_handcrafted_features(
                polar_img=polar_img,
                valid_mask=valid_mask,
                method=method,
                cfg=cfg,
            )
        )

    elapsed = time.perf_counter() - t0
    mat = np.vstack(feats).astype(np.float32)
    timing = {
        "total_sec": float(elapsed),
        "encode_time_per_image_ms": float(1000.0 * elapsed / len(rel_paths)),
    }
    return mat, timing
