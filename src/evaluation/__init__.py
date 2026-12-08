"""Biometric evaluation metrics, standardized experiment I/O, and comparison plots."""

from .io import (
    SCHEMA_VERSION,
    build_experiment_record,
    load_experiment_results,
    rel_path_to_processed_rel,
    resolve_processed_paths,
    results_to_comparison_tables,
    save_experiment_result,
    save_pair_scores_csv,
    to_json_safe,
)
from .metrics import (
    compute_cmc_curve,
    compute_decidability,
    compute_eer,
    compute_identification_metrics,
    compute_tar_at_far,
    compute_verification_metrics,
    evaluate_at_threshold,
    evaluate_verification_with_val_threshold,
)
from .plots import (
    plot_cmc_curves,
    plot_det_curves,
    plot_roc_curves,
    plot_score_distributions,
)

__all__ = [
    "SCHEMA_VERSION",
    "build_experiment_record",
    "compute_cmc_curve",
    "compute_decidability",
    "compute_eer",
    "compute_identification_metrics",
    "compute_tar_at_far",
    "compute_verification_metrics",
    "evaluate_at_threshold",
    "evaluate_verification_with_val_threshold",
    "load_experiment_results",
    "plot_cmc_curves",
    "plot_det_curves",
    "plot_roc_curves",
    "plot_score_distributions",
    "rel_path_to_processed_rel",
    "resolve_processed_paths",
    "results_to_comparison_tables",
    "save_experiment_result",
    "save_pair_scores_csv",
    "to_json_safe",
]
