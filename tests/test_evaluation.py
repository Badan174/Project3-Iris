"""Unit tests for Stage 3 shared evaluation metrics, standardized I/O, and plotting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import (  # noqa: E402
    SCHEMA_VERSION,
    build_experiment_record,
    compute_cmc_curve,
    compute_decidability,
    compute_eer,
    compute_identification_metrics,
    compute_tar_at_far,
    evaluate_verification_with_val_threshold,
    load_experiment_results,
    plot_cmc_curves,
    plot_det_curves,
    plot_roc_curves,
    plot_score_distributions,
    rel_path_to_processed_rel,
    resolve_processed_paths,
    results_to_comparison_tables,
    save_experiment_result,
    save_pair_scores_csv,
    to_json_safe,
)


class TestEvaluation(unittest.TestCase):
    """Test suite for biometric identification/verification metrics, I/O, and plots."""

    def test_identification_metrics_and_cmc_with_custom_labels(self) -> None:
        class_labels = np.array([10, 20, 30, 40])
        y_true = np.array([10, 20, 30, 40])
        # Sample 0 -> rank-1 hit (10); Sample 1 -> rank-2 hit (20); Sample 2 -> rank-1 hit; Sample 3 -> rank-3 hit
        scores = np.array(
            [
                [0.9, 0.2, 0.1, 0.0],
                [0.8, 0.7, 0.1, 0.0],
                [0.1, 0.2, 0.9, 0.0],
                [0.9, 0.8, 0.1, 0.5],
            ],
            dtype=np.float64,
        )
        metrics = compute_identification_metrics(
            y_true=y_true,
            scores=scores,
            class_labels=class_labels,
            top_k=(1, 2, 5),
            max_cmc_rank=4,
        )
        self.assertAlmostEqual(metrics["rank1_acc"], 0.5, places=6)
        self.assertAlmostEqual(metrics["rank2_acc"], 0.75, places=6)
        # top_k=5 capped to num_classes=4
        self.assertAlmostEqual(metrics["rank5_acc"], 1.0, places=6)
        self.assertEqual(metrics["num_samples"], 4)
        self.assertEqual(metrics["num_classes"], 4)
        self.assertEqual(metrics["cmc_ranks"], [1, 2, 3, 4])
        self.assertAlmostEqual(metrics["cmc_curve"][0], 0.5, places=6)
        self.assertAlmostEqual(metrics["cmc_curve"][2], 1.0, places=6)

        ranks, accs = compute_cmc_curve(y_true, scores, class_labels=class_labels, max_rank=4)
        self.assertEqual(list(ranks), [1, 2, 3, 4])
        self.assertAlmostEqual(float(accs[1]), 0.75, places=6)

        # y_pred-only fallback
        pred_only = compute_identification_metrics(y_true=y_true, y_pred=np.array([10, 10, 30, 10]))
        self.assertAlmostEqual(pred_only["rank1_acc"], 0.5, places=6)
        self.assertNotIn("cmc_curve", pred_only)

    def test_verification_eer_tar_decidability_and_val_threshold(self) -> None:
        # Perfectly separated scores
        labels_perf = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        scores_perf = np.array([0.95, 0.90, 0.88, 0.85, 0.20, 0.15, 0.10, 0.05])
        eer_perf, _ = compute_eer(labels_perf, scores_perf)
        self.assertAlmostEqual(eer_perf, 0.0, places=6)
        self.assertGreater(compute_decidability(labels_perf, scores_perf), 10.0)

        tar_ops = compute_tar_at_far(labels_perf, scores_perf, target_fars=(0.001, 0.01))
        self.assertAlmostEqual(tar_ops["0.001"]["tar"], 1.0, places=6)
        self.assertLessEqual(tar_ops["0.001"]["achieved_far"], 0.001 + 1e-12)

        # Tie-breaking in compute_tar_at_far: pick the last index sharing max TPR within target FAR
        scores_dup_tpr = np.array([0.9, 0.5, 0.2])
        labels_dup_tpr = np.array([1, 0, 0])
        tar_dup = compute_tar_at_far(labels_dup_tpr, scores_dup_tpr, target_fars=(1.0,))
        self.assertAlmostEqual(tar_dup["1"]["tar"], 1.0, places=6)
        self.assertTrue(np.isfinite(tar_dup["1"]["threshold"]))
        self.assertAlmostEqual(tar_dup["1"]["threshold"], 0.2, places=6)

        # Identical distributions -> EER = 0.5
        labels_tie = np.array([1, 1, 0, 0])
        scores_tie = np.array([0.5, 0.5, 0.5, 0.5])
        eer_tie, _ = compute_eer(labels_tie, scores_tie)
        self.assertAlmostEqual(eer_tie, 0.5, places=6)
        self.assertAlmostEqual(compute_decidability(labels_tie, scores_tie), 0.0, places=6)

        # Realistic overlapping distributions with pair types
        rng = np.random.default_rng(42)
        n_half = 400
        val_labels = np.concatenate([np.ones(n_half, dtype=int), np.zeros(n_half, dtype=int)])
        val_scores = np.concatenate([
            rng.normal(0.75, 0.12, size=n_half),
            rng.normal(0.35, 0.12, size=n_half),
        ])
        val_types = np.array(
            ["genuine"] * n_half
            + ["impostor_same_subject"] * (n_half // 4)
            + ["impostor_diff_subject"] * (n_half - n_half // 4),
            dtype=object,
        )

        test_labels = np.concatenate([np.ones(n_half, dtype=int), np.zeros(n_half, dtype=int)])
        test_scores = np.concatenate([
            rng.normal(0.74, 0.12, size=n_half),
            rng.normal(0.36, 0.12, size=n_half),
        ])
        test_types = val_types.copy()

        ver = evaluate_verification_with_val_threshold(
            val_labels=val_labels,
            val_scores=val_scores,
            test_labels=test_labels,
            test_scores=test_scores,
            val_pair_types=val_types,
            test_pair_types=test_types,
        )
        t_ver = ver["test"]
        self.assertGreater(t_ver["eer"], 0.0)
        self.assertLess(t_ver["eer"], 0.25)
        self.assertGreater(t_ver["roc_auc"], 0.90)
        self.assertIn("impostor_same_subject", t_ver["pair_type_breakdown"])
        self.assertIn("impostor_diff_subject", t_ver["pair_type_breakdown"])
        self.assertIn("at_fixed_threshold", t_ver)
        self.assertIn("0.001", t_ver["val_operating_points_on_test"])

    def test_io_schema_paths_and_comparison_tables(self) -> None:
        self.assertEqual(rel_path_to_processed_rel("000/L/S5000L00.jpg", "rubber_sheet"), "rubber_sheet/000/L/S5000L00.png")
        self.assertEqual(rel_path_to_processed_rel("000/L/S5000L00.jpg", "mask"), "masks/000/L/S5000L00.png")
        self.assertEqual(rel_path_to_processed_rel("000/L/S5000L00.jpg", "roi"), "roi/000/L/S5000L00.jpg")

        safe = to_json_safe({
            "a": np.int64(5),
            "b": np.float32(1.5),
            "c": float("nan"),
            "d": np.array([1, 2]),
            "e": Path("foo/bar"),
        })
        self.assertEqual(safe["a"], 5)
        self.assertIsNone(safe["c"])
        self.assertEqual(safe["d"], [1, 2])
        self.assertEqual(safe["e"], "foo/bar")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_dir = root / "processed"
            proc_dir.mkdir()
            pd.DataFrame(
                [
                    {
                        "rel_path": "000/L/S5000L00.jpg",
                        "seg_success": True,
                        "valid_pixel_ratio": 0.97,
                        "seg_method": "contour_ido",
                    }
                ]
            ).to_csv(proc_dir / "segmentation_metadata.csv", index=False)

            split_df = pd.DataFrame([{"rel_path": "000/L/S5000L00.jpg", "class_idx": 0}])
            resolved = resolve_processed_paths(split_df, processed_dir=proc_dir)
            self.assertEqual(resolved.loc[0, "rubber_sheet_path"], "rubber_sheet/000/L/S5000L00.png")
            self.assertEqual(resolved.loc[0, "seg_method"], "contour_ido")

            rec = build_experiment_record(
                experiment_id="dummy_exp",
                model_name="Dummy Model",
                paradigm="traditional",
                input_modality="rubber_sheet",
                task="both",
                identification_200={"val": {"rank1_acc": 0.9}, "test": {"rank1_acc": 0.88, "rank5_acc": 0.95, "macro_f1": 0.87}},
                verification={
                    "val": {"eer": 0.05},
                    "test": {
                        "eer": 0.06,
                        "roc_auc": 0.98,
                        "tar_at_far_0_1pct": 0.85,
                        "tar_at_far_1pct": 0.92,
                        "decidability_d_prime": 3.2,
                        "pair_type_breakdown": {
                            "impostor_same_subject": {"far_at_eer_threshold": 0.07},
                            "impostor_diff_subject": {"far_at_eer_threshold": 0.05},
                        },
                        "at_fixed_threshold": {"far": 0.055, "frr": 0.062},
                    },
                },
                efficiency={"train_time_sec": np.float64(1.23), "infer_time_per_image_ms": np.float64(0.45)},
            )
            self.assertEqual(rec["schema_version"], SCHEMA_VERSION)
            metrics_dir = root / "metrics"
            saved_json = save_experiment_result(rec, metrics_dir)
            self.assertTrue(saved_json.is_file())

            loaded = load_experiment_results(metrics_dir)
            self.assertEqual(len(loaded), 1)
            id_df, ver_df = results_to_comparison_tables(loaded)
            self.assertEqual(len(id_df), 1)
            self.assertEqual(len(ver_df), 1)
            self.assertAlmostEqual(float(ver_df.loc[0, "test_eer"]), 0.06, places=6)

            pairs_df = pd.DataFrame({"pair_id": [0, 1], "label": [1, 0], "pair_type": ["genuine", "impostor_same_subject"]})
            csv_path = save_pair_scores_csv(pairs_df, np.array([0.9, 0.2]), root / "scores.csv")
            loaded_scores = pd.read_csv(csv_path)
            self.assertEqual(list(loaded_scores.columns), ["pair_id", "label", "pair_type", "score"])
            self.assertEqual(len(loaded_scores), 2)

    def test_plotting_smoke_tests(self) -> None:
        rng = np.random.default_rng(7)
        labels = np.array([1] * 100 + [0] * 100)
        scores = np.concatenate([rng.normal(0.8, 0.1, 100), rng.normal(0.3, 0.1, 100)])
        pair_types = np.array(["genuine"] * 100 + ["impostor_same_subject"] * 25 + ["impostor_diff_subject"] * 75)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fig_roc = plot_roc_curves({"ModelA": (labels, scores)}, save_path=root / "roc.png")
            fig_det = plot_det_curves({"ModelA": (labels, scores)}, save_path=root / "det.png")
            fig_dist = plot_score_distributions(
                labels, scores, pair_types=pair_types, threshold=0.55, save_path=root / "dist.png"
            )
            fig_cmc = plot_cmc_curves(
                {"ModelA": (np.arange(1, 6), np.array([0.8, 0.9, 0.94, 0.97, 0.99]))},
                save_path=root / "cmc.png",
            )
            for p in (root / "roc.png", root / "det.png", root / "dist.png", root / "cmc.png"):
                self.assertTrue(p.is_file())
            for fig in (fig_roc, fig_det, fig_dist, fig_cmc):
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
