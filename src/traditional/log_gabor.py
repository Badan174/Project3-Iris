"""1D Log-Gabor IrisCode encoding and Shifted Masked Hamming Distance matching."""

from __future__ import annotations

import copy
import math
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

DEFAULT_LOG_GABOR_CONFIG: dict[str, Any] = {
    "radial_crop": [2, 58],
    "radial_bands": 14,
    "angular_res": 256,
    "wavelengths": [18.0],
    "sigma_on_f": 0.5,
    "fragile_bit_ratio": 0.15,
    "max_shift": 12,
    "min_valid_bits": 256,
    "batch_size": 256,
    "full_gallery_mode": "prototype",
}


def merge_log_gabor_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge user overrides with DEFAULT_LOG_GABOR_CONFIG."""
    merged = copy.deepcopy(DEFAULT_LOG_GABOR_CONFIG)
    if cfg:
        for k, v in cfg.items():
            merged[k] = copy.deepcopy(v)
    return merged


def build_1d_log_gabor_filter(
    length: int,
    wavelength: float,
    sigma_on_f: float = 0.5,
) -> np.ndarray:
    """Build an analytic 1D Log-Gabor frequency-domain filter of size `length`."""
    if length < 4:
        raise ValueError("Filter length must be at least 4.")
    if wavelength <= 0.0:
        raise ValueError("wavelength must be positive.")
    if sigma_on_f <= 0.0:
        raise ValueError("sigma_on_f must be positive.")

    freqs = np.fft.fftfreq(length)  # cycles per sample in [-0.5, 0.5)
    f0 = 1.0 / float(wavelength)
    log_sigma = math.log(float(sigma_on_f))

    filt = np.zeros(length, dtype=np.float64)
    pos_mask = freqs > 0.0
    pos_freqs = freqs[pos_mask]
    filt[pos_mask] = np.exp(-((np.log(pos_freqs / f0)) ** 2) / (2.0 * (log_sigma ** 2)))

    # Double strictly positive frequencies (excluding Nyquist when even) so IFFT forms analytic signal
    strict_pos = (freqs > 0.0) & (freqs < 0.5)
    filt[strict_pos] *= 2.0
    return filt


def encode_iris_code(
    polar_img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    radial_crop: tuple[int, int] = (2, 58),
    radial_bands: int = 14,
    angular_res: int = 256,
    wavelengths: Sequence[float] = (18.0,),
    sigma_on_f: float = 0.5,
    fragile_bit_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a Daugman Rubber Sheet iris image into boolean (IrisCode, ValidMask)."""
    if polar_img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale polar_img, got shape {polar_img.shape}.")

    h, w = polar_img.shape
    r0, r1 = int(radial_crop[0]), int(radial_crop[1])
    r0 = max(0, min(r0, h - 1))
    r1 = max(r0 + 1, min(r1, h))

    img_crop = polar_img[r0:r1, :].astype(np.float32)
    if valid_mask is None:
        mask_crop = np.ones_like(img_crop, dtype=bool)
    else:
        mask_crop = valid_mask[r0:r1, :] > 0

    if int(angular_res) != w:
        img_crop = cv2.resize(img_crop, (int(angular_res), img_crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        mask_crop = (
            cv2.resize(
                mask_crop.astype(np.uint8) * 255,
                (int(angular_res), mask_crop.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    eff_bands = max(1, min(int(radial_bands), img_crop.shape[0]))
    row_splits = np.array_split(np.arange(img_crop.shape[0]), eff_bands)

    band_signals = np.zeros((eff_bands, int(angular_res)), dtype=np.float64)
    band_valid = np.zeros((eff_bands, int(angular_res)), dtype=bool)

    for b_idx, rows in enumerate(row_splits):
        sub_img = img_crop[rows, :]
        sub_mask = mask_crop[rows, :]
        valid_counts = sub_mask.sum(axis=0)
        min_rows = math.ceil(0.5 * len(rows))
        col_valid = valid_counts >= min_rows

        weighted_sum = (sub_img * sub_mask.astype(np.float32)).sum(axis=0)
        band_vals = np.zeros(int(angular_res), dtype=np.float64)
        nz = valid_counts > 0
        band_vals[nz] = weighted_sum[nz] / valid_counts[nz]

        if np.any(col_valid):
            fill_mean = float(np.mean(band_vals[col_valid]))
        elif np.any(nz):
            fill_mean = float(np.mean(band_vals[nz]))
        else:
            fill_mean = float(np.mean(sub_img))

        band_vals[~col_valid] = fill_mean
        band_signals[b_idx] = band_vals - fill_mean
        band_valid[b_idx] = col_valid

    fft_signals = np.fft.fft(band_signals, axis=-1)

    code_channels: list[np.ndarray] = []
    mask_channels: list[np.ndarray] = []
    fragile_ratio = float(np.clip(fragile_bit_ratio, 0.0, 0.49))

    for wl in wavelengths:
        filt = build_1d_log_gabor_filter(int(angular_res), float(wl), float(sigma_on_f))
        resp = np.fft.ifft(fft_signals * filt[None, :], axis=-1)

        for comp in (resp.real, resp.imag):
            bits = comp >= 0.0
            ch_mask = band_valid.copy()
            if fragile_ratio > 0.0 and np.any(ch_mask):
                mags = np.abs(comp[ch_mask])
                cutoff = float(np.quantile(mags, fragile_ratio))
                ch_mask &= np.abs(comp) > cutoff
            code_channels.append(bits)
            mask_channels.append(ch_mask)

    code = np.concatenate(code_channels, axis=0).astype(bool)
    mask = np.concatenate(mask_channels, axis=0).astype(bool)
    return code, mask


def encode_dataset_iris_codes(
    rel_paths: Sequence[str | Path],
    processed_dir: str | Path,
    cfg: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Load Rubber Sheet + mask PNGs for all rel_paths and encode contiguous IrisCode arrays."""
    merged = merge_log_gabor_config(cfg)
    proc_root = Path(processed_dir)
    radial_crop = (int(merged["radial_crop"][0]), int(merged["radial_crop"][1]))
    radial_bands = int(merged["radial_bands"])
    angular_res = int(merged["angular_res"])
    wavelengths = tuple(float(w) for w in merged["wavelengths"])
    sigma_on_f = float(merged["sigma_on_f"])
    fragile_bit_ratio = float(merged["fragile_bit_ratio"])

    num_samples = len(rel_paths)
    if num_samples == 0:
        raise ValueError("rel_paths must be non-empty.")

    num_channels = radial_bands * len(wavelengths) * 2
    codes = np.zeros((num_samples, num_channels, angular_res), dtype=bool)
    masks = np.zeros((num_samples, num_channels, angular_res), dtype=bool)

    t0 = time.perf_counter()
    iterator: Iterable[tuple[int, str | Path]] = enumerate(rel_paths)
    if show_progress:
        iterator = tqdm(iterator, total=num_samples, desc="Encoding Log-Gabor IrisCodes")

    for idx, rp in iterator:
        rub_path = proc_root / rel_path_to_processed_rel(rp, "rubber_sheet")
        msk_path = proc_root / rel_path_to_processed_rel(rp, "mask")
        polar_img = cv2.imread(str(rub_path), cv2.IMREAD_GRAYSCALE)
        if polar_img is None:
            raise FileNotFoundError(f"Missing rubber sheet image: {rub_path}")
        valid_mask = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        if valid_mask is None:
            raise FileNotFoundError(f"Missing valid mask image: {msk_path}")

        c_arr, m_arr = encode_iris_code(
            polar_img,
            valid_mask=valid_mask,
            radial_crop=radial_crop,
            radial_bands=radial_bands,
            angular_res=angular_res,
            wavelengths=wavelengths,
            sigma_on_f=sigma_on_f,
            fragile_bit_ratio=fragile_bit_ratio,
        )
        codes[idx] = c_arr
        masks[idx] = m_arr

    elapsed = time.perf_counter() - t0
    timing = {
        "total_sec": float(elapsed),
        "encode_time_per_image_ms": float(1000.0 * elapsed / num_samples),
    }
    return codes, masks, timing


def compute_shifted_hamming_distance(
    code1: np.ndarray,
    mask1: np.ndarray,
    code2: np.ndarray,
    mask2: np.ndarray,
    max_shift: int = 12,
    min_valid_bits: int = 64,
) -> tuple[float, int]:
    """Compute exact minimum Masked Hamming Distance between two IrisCodes over circular shifts."""
    best_hd = 1.0
    best_shift = 0
    found_valid = False

    for shift in range(-int(max_shift), int(max_shift) + 1):
        c2_s = np.roll(code2, shift=shift, axis=-1)
        m2_s = np.roll(mask2, shift=shift, axis=-1)
        both_valid = mask1 & m2_s
        n_valid = int(np.count_nonzero(both_valid))
        if n_valid < int(min_valid_bits):
            continue
        found_valid = True
        diff = np.count_nonzero((code1 ^ c2_s) & both_valid)
        hd = float(diff / n_valid)
        if hd < best_hd:
            best_hd = hd
            best_shift = shift

    if not found_valid:
        return 0.5, 0
    return best_hd, best_shift


def match_iris_pairs(
    codes: np.ndarray,
    masks: np.ndarray,
    idx1: Sequence[int] | np.ndarray,
    idx2: Sequence[int] | np.ndarray,
    max_shift: int = 12,
    min_valid_bits: int = 256,
    batch_size: int = 512,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-compute Shifted Masked Hamming Distance for a list of (idx1, idx2) pairs."""
    i1 = np.asarray(idx1, dtype=np.int64)
    i2 = np.asarray(idx2, dtype=np.int64)
    if i1.shape != i2.shape or i1.ndim != 1:
        raise ValueError("idx1 and idx2 must be 1D arrays of equal length.")

    n_pairs = i1.shape[0]
    min_hds = np.full(n_pairs, 0.5, dtype=np.float64)
    best_shifts = np.zeros(n_pairs, dtype=np.int32)
    shifts = list(range(-int(max_shift), int(max_shift) + 1))

    starts = range(0, n_pairs, max(1, int(batch_size)))
    if show_progress:
        starts = tqdm(starts, desc="Matching IrisCode pairs")

    for start in starts:
        end = min(n_pairs, start + max(1, int(batch_size)))
        c1 = codes[i1[start:end]]
        m1 = masks[i1[start:end]]
        c2 = codes[i2[start:end]]
        m2 = masks[i2[start:end]]

        batch_best_hd = np.full(end - start, np.inf, dtype=np.float64)
        batch_best_shift = np.zeros(end - start, dtype=np.int32)

        for shift in shifts:
            c2_s = np.roll(c2, shift=shift, axis=-1)
            m2_s = np.roll(m2, shift=shift, axis=-1)
            both_valid = m1 & m2_s
            n_valid = both_valid.sum(axis=(1, 2), dtype=np.int64)
            n_diff = ((c1 ^ c2_s) & both_valid).sum(axis=(1, 2), dtype=np.int64)

            ok = n_valid >= int(min_valid_bits)
            if not np.any(ok):
                continue
            hd = np.full(end - start, np.inf, dtype=np.float64)
            hd[ok] = n_diff[ok] / n_valid[ok]

            better = hd < batch_best_hd
            batch_best_hd[better] = hd[better]
            batch_best_shift[better] = shift

        no_valid = ~np.isfinite(batch_best_hd)
        batch_best_hd[no_valid] = 0.5
        min_hds[start:end] = batch_best_hd
        best_shifts[start:end] = batch_best_shift

    return min_hds, best_shifts


def build_eye_prototype_templates(
    codes: np.ndarray,
    masks: np.ndarray,
    class_ids: Sequence[int] | np.ndarray,
    max_shift: int = 12,
    min_valid_bits: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift-align gallery IrisCodes per eye to the cleanest reference, then fuse via masked majority vote."""
    labels = np.asarray(class_ids)
    unique_classes = np.unique(labels)
    _, num_ch, ang_res = codes.shape

    proto_codes = np.zeros((len(unique_classes), num_ch, ang_res), dtype=bool)
    proto_masks = np.zeros((len(unique_classes), num_ch, ang_res), dtype=bool)

    valid_bit_counts = masks.reshape(codes.shape[0], -1).sum(axis=1)
    class_groups: list[tuple[int, np.ndarray]] = []
    ref_indices: list[int] = []
    sample_indices: list[int] = []

    for c_idx, cls_val in enumerate(unique_classes):
        cls_pos = np.flatnonzero(labels == cls_val)
        if len(cls_pos) == 1:
            idx0 = int(cls_pos[0])
            proto_codes[c_idx] = codes[idx0]
            proto_masks[c_idx] = masks[idx0]
            continue

        best_local = int(np.argmax(valid_bit_counts[cls_pos]))
        ref_idx = int(cls_pos[best_local])
        class_groups.append((c_idx, cls_pos))
        if int(max_shift) > 0:
            for pos in cls_pos:
                pos_int = int(pos)
                if pos_int != ref_idx:
                    ref_indices.append(ref_idx)
                    sample_indices.append(pos_int)

    shift_by_sample: dict[int, int] = {}
    if sample_indices:
        _, best_shifts = match_iris_pairs(
            codes=codes,
            masks=masks,
            idx1=ref_indices,
            idx2=sample_indices,
            max_shift=int(max_shift),
            min_valid_bits=int(min_valid_bits),
            batch_size=512,
            show_progress=False,
        )
        shift_by_sample = {
            s_idx: int(sh) for s_idx, sh in zip(sample_indices, best_shifts)
        }

    for c_idx, cls_pos in class_groups:
        n_samples = len(cls_pos)
        aligned_c = np.empty((n_samples, num_ch, ang_res), dtype=bool)
        aligned_m = np.empty((n_samples, num_ch, ang_res), dtype=bool)
        for i, pos in enumerate(cls_pos):
            pos_int = int(pos)
            sh = shift_by_sample.get(pos_int, 0)
            if sh != 0:
                aligned_c[i] = np.roll(codes[pos_int], shift=sh, axis=-1)
                aligned_m[i] = np.roll(masks[pos_int], shift=sh, axis=-1)
            else:
                aligned_c[i] = codes[pos_int]
                aligned_m[i] = masks[pos_int]

        signed = (2 * aligned_c.astype(np.int16) - 1) * aligned_m.astype(np.int16)
        vote_sum = signed.sum(axis=0)
        valid_sum = aligned_m.sum(axis=0)
        min_req = max(1, math.ceil(0.4 * n_samples))

        proto_codes[c_idx] = vote_sum >= 0
        proto_masks[c_idx] = valid_sum >= min_req

    return proto_codes, proto_masks, unique_classes


def _prepare_bipolar_flat(codes: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert boolean (N, C, W) codes/masks into float32 (N, C*W) matrices for BLAS matching."""
    n = codes.shape[0]
    m_f = masks.astype(np.float32).reshape(n, -1)
    u_f = ((2.0 * codes.astype(np.float32) - 1.0) * masks.astype(np.float32)).reshape(n, -1)
    return m_f, u_f


def compute_shifted_hamming_distance_matrix(
    probe_codes: np.ndarray,
    probe_masks: np.ndarray,
    gallery_codes: np.ndarray,
    gallery_masks: np.ndarray,
    max_shift: int = 12,
    min_valid_bits: int = 256,
    batch_size: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """Compute exact (N_probe, N_gallery) Shifted Masked Hamming Distance via BLAS matmul."""
    n_probe = probe_codes.shape[0]
    n_gallery = gallery_codes.shape[0]
    dist_matrix = np.full((n_probe, n_gallery), 0.5, dtype=np.float32)

    m_p_all, u_p_all = _prepare_bipolar_flat(probe_codes, probe_masks)
    shifts = list(range(-int(max_shift), int(max_shift) + 1))

    # Pre-roll gallery bipolar representations once if gallery fits comfortably; otherwise roll per shift
    best_dist = np.full((n_probe, n_gallery), np.inf, dtype=np.float32)
    starts = list(range(0, n_probe, max(1, int(batch_size))))

    shift_iter: Iterable[int] = shifts
    if show_progress:
        shift_iter = tqdm(shifts, desc="Shifted Hamming Matrix")

    for shift in shift_iter:
        g_c_s = np.roll(gallery_codes, shift=shift, axis=-1)
        g_m_s = np.roll(gallery_masks, shift=shift, axis=-1)
        m_g, u_g = _prepare_bipolar_flat(g_c_s, g_m_s)
        m_g_t = m_g.T
        u_g_t = u_g.T

        for start in starts:
            end = min(n_probe, start + max(1, int(batch_size)))
            valid = m_p_all[start:end] @ m_g_t
            agree_diff = u_p_all[start:end] @ u_g_t

            ok = valid >= float(min_valid_bits)
            hd = np.full_like(valid, np.inf, dtype=np.float32)
            hd[ok] = 0.5 * (1.0 - agree_diff[ok] / valid[ok])
            np.minimum(best_dist[start:end], hd, out=best_dist[start:end])

    invalid = ~np.isfinite(best_dist)
    best_dist[invalid] = 0.5
    np.clip(best_dist, 0.0, 1.0, out=dist_matrix)
    return dist_matrix


def identify_with_iris_codes(
    probe_codes: np.ndarray,
    probe_masks: np.ndarray,
    gallery_codes: np.ndarray,
    gallery_masks: np.ndarray,
    gallery_labels: Sequence[int] | np.ndarray,
    max_shift: int = 12,
    min_valid_bits: int = 256,
    gallery_mode: str = "all",
    batch_size: int = 256,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify probes against gallery templates and return (class_scores, unique_classes)."""
    g_labels = np.asarray(gallery_labels)
    if gallery_mode == "prototype":
        g_codes, g_masks, unique_classes = build_eye_prototype_templates(
            gallery_codes,
            gallery_masks,
            g_labels,
            max_shift=max_shift,
            min_valid_bits=min_valid_bits,
        )
        dist_mat = compute_shifted_hamming_distance_matrix(
            probe_codes=probe_codes,
            probe_masks=probe_masks,
            gallery_codes=g_codes,
            gallery_masks=g_masks,
            max_shift=max_shift,
            min_valid_bits=min_valid_bits,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        return (1.0 - dist_mat).astype(np.float64), unique_classes

    if gallery_mode != "all":
        raise ValueError(f"Unsupported gallery_mode '{gallery_mode}'. Expected 'all' or 'prototype'.")

    unique_classes = np.unique(g_labels)
    dist_mat = compute_shifted_hamming_distance_matrix(
        probe_codes=probe_codes,
        probe_masks=probe_masks,
        gallery_codes=gallery_codes,
        gallery_masks=gallery_masks,
        max_shift=max_shift,
        min_valid_bits=min_valid_bits,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    class_min_hd = np.full((probe_codes.shape[0], len(unique_classes)), 0.5, dtype=np.float64)
    for c_idx, cls_val in enumerate(unique_classes):
        cols = g_labels == cls_val
        class_min_hd[:, c_idx] = dist_mat[:, cols].min(axis=1)

    return 1.0 - class_min_hd, unique_classes
