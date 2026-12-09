"""Unit tests for Stage 3 traditional iris recognition (Log-Gabor, LBP/HOG, PCA+ML)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.traditional import (  # noqa: E402
    build_eye_prototype_templates,
    compute_shifted_hamming_distance,
    compute_shifted_hamming_distance_matrix,
    encode_dataset_iris_codes,
    encode_iris_code,
    evaluate_open_set_handcrafted_verification,
    extract_feature_matrix,
    extract_handcrafted_features,
    extract_hog_features,
    extract_lbp_features,
    fit_pca_projector,
    identify_with_iris_codes,
    match_iris_pairs,
    train_and_evaluate_closed_set,
)


def _make_synthetic_polar_iris(
    seed: int,
    height: int = 64,
    width: int = 256,
    add_occlusions: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic polar Rubber Sheet iris texture and valid_mask."""
    rng = np.random.default_rng(seed)
    rr = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    theta = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False, dtype=np.float32)[None, :]

    # Random multi-frequency iris texture unique to seed
    freqs = rng.uniform(4.0, 18.0, size=5)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=5)
    radial_freqs = rng.uniform(1.0, 5.0, size=5)
    signal = np.zeros((height, width), dtype=np.float32)
    for f, ph, rf in zip(freqs, phases, radial_freqs):
        signal += np.sin(round(float(f)) * theta + ph) * np.cos(float(rf) * np.pi * rr + ph)

    img = np.clip(128.0 + 26.0 * signal, 0, 255).astype(np.uint8)
    mask = np.full((height, width), 255, dtype=np.uint8)

    if add_occlusions:
        # Simulate top/bottom eyelid occlusion and small specular hotspot
        mask[:3, :] = 0
        mask[-4:, :] = 0
        mask[20:26, 50:58] = 0
        img[mask == 0] = 240

    return img, mask


class TestTraditionalIris(unittest.TestCase):
    """Test suite for Log-Gabor IrisCode, mask-aware LBP/HOG, and PCA+ML classifiers."""

    def test_log_gabor_encoding_and_rotational_invariance(self) -> None:
        polar, mask = _make_synthetic_polar_iris(seed=101, add_occlusions=True)
        code1, mask1 = encode_iris_code(
            polar,
            valid_mask=mask,
            radial_crop=(2, 58),
            radial_bands=14,
            angular_res=256,
            wavelengths=(18.0,),
            fragile_bit_ratio=0.0,
        )
        self.assertEqual(code1.shape, (28, 256))
        self.assertEqual(mask1.shape, (28, 256))
        self.assertEqual(code1.dtype, bool)
        self.assertEqual(mask1.dtype, bool)

        # Fragile-bit masking should strictly reduce valid bits
        _, mask_frag = encode_iris_code(
            polar,
            valid_mask=mask,
            radial_crop=(2, 58),
            radial_bands=14,
            angular_res=256,
            wavelengths=(18.0,),
            fragile_bit_ratio=0.15,
        )
        self.assertLess(int(mask_frag.sum()), int(mask1.sum()))

        # Circular horizontal shift by +7 columns should match with exact 0.0 HD
        polar_shift = np.roll(polar, shift=7, axis=1)
        mask_shift = np.roll(mask, shift=7, axis=1)
        code2, mask2 = encode_iris_code(
            polar_shift,
            valid_mask=mask_shift,
            radial_crop=(2, 58),
            radial_bands=14,
            angular_res=256,
            wavelengths=(18.0,),
            fragile_bit_ratio=0.0,
        )
        hd, best_shift = compute_shifted_hamming_distance(
            code1, mask1, code2, mask2, max_shift=10, min_valid_bits=64
        )
        self.assertAlmostEqual(hd, 0.0, places=6)
        self.assertEqual(best_shift, -7)

    def test_blas_hamming_matrix_matches_pairwise_bitwise(self) -> None:
        rng = np.random.default_rng(12)
        n_probe, n_gal, n_ch, width = 5, 7, 12, 64
        p_c = rng.random((n_probe, n_ch, width)) > 0.5
        p_m = rng.random((n_probe, n_ch, width)) > 0.2
        g_c = rng.random((n_gal, n_ch, width)) > 0.5
        g_m = rng.random((n_gal, n_ch, width)) > 0.2

        mat = compute_shifted_hamming_distance_matrix(
            p_c, p_m, g_c, g_m, max_shift=4, min_valid_bits=64, batch_size=2, show_progress=False
        )
        self.assertEqual(mat.shape, (n_probe, n_gal))

        for i in range(n_probe):
            for j in range(n_gal):
                hd_ref, _ = compute_shifted_hamming_distance(
                    p_c[i], p_m[i], g_c[j], g_m[j], max_shift=4, min_valid_bits=64
                )
                self.assertAlmostEqual(float(mat[i, j]), hd_ref, places=5)

    def test_pair_matching_prototypes_and_identification(self) -> None:
        # 6 synthetic eyes, 3 gallery + 1 probe per eye with random angular shifts
        rng = np.random.default_rng(202)
        gal_codes, gal_masks, gal_labels = [], [], []
        prb_codes, prb_masks, prb_labels = [], [], []

        for cls_id in range(6):
            base_img, base_msk = _make_synthetic_polar_iris(seed=1000 + cls_id, add_occlusions=True)
            for s in range(4):
                sh = int(rng.integers(-6, 7))
                noisy = np.clip(
                    np.roll(base_img, sh, axis=1).astype(np.float32) + rng.normal(0, 3.0, base_img.shape),
                    0,
                    255,
                ).astype(np.uint8)
                msk_s = np.roll(base_msk, sh, axis=1)
                c, m = encode_iris_code(noisy, valid_mask=msk_s, fragile_bit_ratio=0.10)
                if s < 3:
                    gal_codes.append(c)
                    gal_masks.append(m)
                    gal_labels.append(cls_id)
                else:
                    prb_codes.append(c)
                    prb_masks.append(m)
                    prb_labels.append(cls_id)

        gal_codes_arr = np.stack(gal_codes)
        gal_masks_arr = np.stack(gal_masks)
        prb_codes_arr = np.stack(prb_codes)
        prb_masks_arr = np.stack(prb_masks)

        # Pair matching: genuine (same eye) < impostor (different eyes)
        all_c = np.concatenate([gal_codes_arr, prb_codes_arr], axis=0)
        all_m = np.concatenate([gal_masks_arr, prb_masks_arr], axis=0)
        hds, _ = match_iris_pairs(
            all_c, all_m, idx1=[0, 0], idx2=[18, 19], max_shift=8, min_valid_bits=128
        )
        self.assertLess(hds[0], 0.15)
        self.assertGreater(hds[1], 0.30)

        for mode in ("all", "prototype"):
            scores, cls_labels = identify_with_iris_codes(
                prb_codes_arr,
                prb_masks_arr,
                gal_codes_arr,
                gal_masks_arr,
                gal_labels,
                max_shift=8,
                min_valid_bits=128,
                gallery_mode=mode,
            )
            preds = cls_labels[np.argmax(scores, axis=1)]
            self.assertEqual(list(preds), prb_labels)

        proto_c, proto_m, u_cls = build_eye_prototype_templates(gal_codes_arr, gal_masks_arr, gal_labels)
        self.assertEqual(proto_c.shape[0], 6)
        self.assertEqual(proto_m.shape[0], 6)
        self.assertEqual(list(u_cls), list(range(6)))

    def test_mask_aware_lbp_hog_invariance_to_masked_pixels(self) -> None:
        polar, mask = _make_synthetic_polar_iris(seed=77, add_occlusions=True)
        polar_corrupt = polar.copy()
        # Corrupt masked-out pixels drastically; mask-aware descriptors must stay invariant (LBP exact, HOG nearly exact)
        polar_corrupt[mask == 0] = 10

        lbp1 = extract_lbp_features(polar, valid_mask=mask)
        lbp2 = extract_lbp_features(polar_corrupt, valid_mask=mask)
        self.assertEqual(lbp1.shape, (4 * 16 * 59,))
        self.assertAlmostEqual(float(np.linalg.norm(lbp1)), 1.0, places=5)
        self.assertTrue(np.allclose(lbp1, lbp2, atol=1e-6))

        hog1 = extract_hog_features(polar, valid_mask=mask)
        hog2 = extract_hog_features(polar_corrupt, valid_mask=mask)
        self.assertEqual(hog1.ndim, 1)
        self.assertGreater(hog1.shape[0], 100)
        self.assertAlmostEqual(float(np.linalg.norm(hog1)), 1.0, places=5)
        self.assertTrue(np.allclose(hog1, hog2, atol=1e-5))

        fused = extract_handcrafted_features(polar, valid_mask=mask, method="lbp_hog")
        self.assertEqual(fused.shape[0], lbp1.shape[0] + hog1.shape[0])
        self.assertAlmostEqual(float(np.linalg.norm(fused)), 1.0, places=5)

    def test_batch_io_closed_set_classifiers_and_open_set_verification(self) -> None:
        rng = np.random.default_rng(55)
        # Create temporary processed folder with 8 classes x 5 samples
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = Path(tmp)
            rel_paths = []
            labels = []
            for cls_id in range(8):
                base_img, base_msk = _make_synthetic_polar_iris(seed=200 + cls_id, add_occlusions=True)
                for s in range(5):
                    rp = f"{cls_id:03d}/L/S5{cls_id:03d}L{s:02d}.jpg"
                    rub_p = proc_dir / "rubber_sheet" / f"{cls_id:03d}/L/S5{cls_id:03d}L{s:02d}.png"
                    msk_p = proc_dir / "masks" / f"{cls_id:03d}/L/S5{cls_id:03d}L{s:02d}.png"
                    rub_p.parent.mkdir(parents=True, exist_ok=True)
                    msk_p.parent.mkdir(parents=True, exist_ok=True)
                    noisy = np.clip(
                        base_img.astype(np.float32) + rng.normal(0, 4.0, base_img.shape), 0, 255
                    ).astype(np.uint8)
                    cv2.imwrite(str(rub_p), noisy)
                    cv2.imwrite(str(msk_p), base_msk)
                    rel_paths.append(rp)
                    labels.append(cls_id)

            codes, masks, lg_t = encode_dataset_iris_codes(rel_paths, proc_dir, show_progress=False)
            self.assertEqual(codes.shape[0], 40)
            self.assertEqual(masks.shape[0], 40)
            self.assertGreater(lg_t["total_sec"], 0.0)

            X, hc_t = extract_feature_matrix(rel_paths, proc_dir, method="lbp_hog", show_progress=False)
            self.assertEqual(X.shape[0], 40)
            self.assertGreater(hc_t["total_sec"], 0.0)

            y = np.asarray(labels)
            tr_idx = [i for i in range(40) if (i % 5) < 3]
            va_idx = [i for i in range(40) if (i % 5) == 3]
            te_idx = [i for i in range(40) if (i % 5) == 4]

            for clf_type, grid in (("knn_cosine", [1, 3]), ("linear_svc", [1.0]), ("rbf_svc", [1.0])):
                res = train_and_evaluate_closed_set(
                    X[tr_idx], y[tr_idx],
                    X[va_idx], y[va_idx],
                    X[te_idx], y[te_idx],
                    classifier_type=clf_type,
                    pca_components=12,
                    param_grid=grid,
                    seed=42,
                )
                self.assertEqual(res["test"]["rank1_acc"], 1.0)
                self.assertEqual(res["test"]["rank5_acc"], 1.0)
                # Ensure CMC ranks > 1 are populated and strictly non-degenerate
                self.assertGreater(len(res["test"]["cmc_curve"]), 5)

            # Open-set verification check (train on first 4 classes, eval pairs on last 4 classes)
            open_tr_idx = [i for i in range(20)]
            pair_rows_val = []
            pair_rows_test = []
            for idx_base, target in ((20, pair_rows_val), (30, pair_rows_test)):
                # 4 genuine + 4 impostor pairs
                for c_off in range(2):
                    p0 = rel_paths[idx_base + c_off * 5]
                    p1 = rel_paths[idx_base + c_off * 5 + 1]
                    p2 = rel_paths[idx_base + c_off * 5 + 2]
                    target.append({"pair_id": len(target), "img1_path": p0, "img2_path": p1, "label": 1, "pair_type": "genuine"})
                    target.append({"pair_id": len(target), "img1_path": p1, "img2_path": p2, "label": 1, "pair_type": "genuine"})
                # Impostors across different classes
                for c_off in range(4):
                    p_a = rel_paths[idx_base + (c_off % 2) * 5]
                    p_b = rel_paths[idx_base + ((c_off + 1) % 2) * 5 + c_off]
                    target.append({"pair_id": len(target), "img1_path": p_a, "img2_path": p_b, "label": 0, "pair_type": "impostor_diff_subject"})

            ver_res = evaluate_open_set_handcrafted_verification(
                X_train=X[open_tr_idx],
                rel_paths_all=rel_paths,
                X_all=X,
                val_pairs_df=pd.DataFrame(pair_rows_val),
                test_pairs_df=pd.DataFrame(pair_rows_test),
                pca_components=12,
                seed=42,
            )
            self.assertAlmostEqual(ver_res["verification"]["test"]["roc_auc"], 1.0, places=6)
            self.assertAlmostEqual(ver_res["verification"]["test"]["eer"], 0.0, places=6)

    def test_prototype_shift_alignment_and_hog_wrap_and_pca_reuse(self) -> None:
        # 1) Prototype alignment across large angular shifts (-8, 0, +7 cols)
        rng = np.random.default_rng(99)
        gal_c, gal_m, gal_y = [], [], []
        prb_c, prb_m, prb_y = [], [], []
        for cls_id in range(4):
            base_img, base_msk = _make_synthetic_polar_iris(seed=700 + cls_id, add_occlusions=True)
            for s, sh in enumerate((-8, 0, 7, 3)):
                noisy = np.clip(
                    np.roll(base_img, sh, axis=1).astype(np.float32) + rng.normal(0, 2.0, base_img.shape),
                    0,
                    255,
                ).astype(np.uint8)
                msk_s = np.roll(base_msk, sh, axis=1)
                c, m = encode_iris_code(noisy, valid_mask=msk_s, fragile_bit_ratio=0.10)
                if s < 3:
                    gal_c.append(c)
                    gal_m.append(m)
                    gal_y.append(cls_id)
                else:
                    prb_c.append(c)
                    prb_m.append(m)
                    prb_y.append(cls_id)

        gal_c_arr = np.stack(gal_c)
        gal_m_arr = np.stack(gal_m)
        prb_c_arr = np.stack(prb_c)
        prb_m_arr = np.stack(prb_m)

        scores, cls_labels = identify_with_iris_codes(
            prb_c_arr,
            prb_m_arr,
            gal_c_arr,
            gal_m_arr,
            gal_y,
            max_shift=12,
            min_valid_bits=128,
            gallery_mode="prototype",
        )
        preds = cls_labels[np.argmax(scores, axis=1)]
        self.assertEqual(list(preds), prb_y)
        genuine_hd = 1.0 - scores[np.arange(len(prb_y)), prb_y]
        self.assertLess(float(genuine_hd.max()), 0.05)

        # 2) HOG circular wrap: corrupting occluded col 255 must not leak across boundary into col 0
        polar, mask = _make_synthetic_polar_iris(seed=88, add_occlusions=False)
        mask[:, 255] = 0
        polar_a = polar.copy()
        polar_b = polar.copy()
        polar_a[:, 255] = 0
        polar_b[:, 255] = 255
        hog_a = extract_hog_features(polar_a, valid_mask=mask)
        hog_b = extract_hog_features(polar_b, valid_mask=mask)
        self.assertTrue(np.allclose(hog_a, hog_b, atol=1e-6))

        # 3) Pre-fitted PCA projector reuse and parallel OneVsRestClassifier branch
        X_tr = rng.standard_normal((24, 20)).astype(np.float32)
        y_tr = np.repeat(np.arange(4), 6)
        X_va = rng.standard_normal((8, 20)).astype(np.float32)
        y_va = np.repeat(np.arange(4), 2)
        X_te = rng.standard_normal((8, 20)).astype(np.float32)
        y_te = np.repeat(np.arange(4), 2)

        proj = fit_pca_projector(X_tr, n_components=8, l2_normalize=True, seed=42)
        res_fresh = train_and_evaluate_closed_set(
            X_tr, y_tr, X_va, y_va, X_te, y_te,
            classifier_type="linear_svc",
            pca_components=8,
            param_grid=[1.0],
            seed=42,
            linear_parallel_min_classes=2,
            linear_n_jobs=2,
        )
        res_reused = train_and_evaluate_closed_set(
            X_tr, y_tr, X_va, y_va, X_te, y_te,
            classifier_type="linear_svc",
            pca_components=8,
            param_grid=[1.0],
            seed=42,
            projector=proj,
            linear_parallel_min_classes=2,
            linear_n_jobs=2,
        )
        self.assertTrue(np.allclose(res_fresh["test_scores"], res_reused["test_scores"], atol=1e-5))
        self.assertAlmostEqual(res_fresh["test"]["rank1_acc"], res_reused["test"]["rank1_acc"], places=6)


if __name__ == "__main__":
    unittest.main()
