"""Biometric identification (1:N) and verification (1:1) evaluation metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def _validate_identification_inputs(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int] | None,
    scores: np.ndarray | None,
    class_labels: np.ndarray | Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim != 1 or y_true_arr.size == 0:
        raise ValueError("y_true must be a non-empty 1D array.")

    scores_arr: np.ndarray | None = None
    labels_arr: np.ndarray | None = None

    if scores is not None:
        scores_arr = np.asarray(scores, dtype=np.float64)
        if scores_arr.ndim != 2:
            raise ValueError("scores must be a 2D array of shape (N, C).")
        if scores_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"scores row count ({scores_arr.shape[0]}) does not match y_true ({y_true_arr.shape[0]})."
            )
        if scores_arr.shape[1] == 0:
            raise ValueError("scores must have at least 1 class column.")
        if not np.all(np.isfinite(scores_arr)):
            raise ValueError("scores contains NaN or Inf values.")

        num_cols = scores_arr.shape[1]
        if class_labels is None:
            labels_arr = np.arange(num_cols)
        else:
            labels_arr = np.asarray(class_labels)
            if labels_arr.ndim != 1 or labels_arr.shape[0] != num_cols:
                raise ValueError(
                    f"class_labels length ({labels_arr.shape[0]}) must match scores columns ({num_cols})."
                )

    if y_pred is None:
        if scores_arr is None or labels_arr is None:
            raise ValueError("Either y_pred or scores must be provided.")
        best_idx = np.argmax(scores_arr, axis=1)
        y_pred_arr = labels_arr[best_idx]
    else:
        y_pred_arr = np.asarray(y_pred)
        if y_pred_arr.ndim != 1 or y_pred_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError(
                f"y_pred length ({y_pred_arr.shape[0]}) must match y_true ({y_true_arr.shape[0]})."
            )

    return y_true_arr, y_pred_arr, scores_arr, labels_arr


def compute_cmc_curve(
    y_true: np.ndarray | Sequence[int],
    scores: np.ndarray,
    class_labels: np.ndarray | Sequence[int] | None = None,
    max_rank: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Cumulative Match Characteristic (CMC) ranks and accuracies from score matrix."""
    y_true_arr, _, scores_arr, labels_arr = _validate_identification_inputs(
        y_true=y_true,
        y_pred=None,
        scores=scores,
        class_labels=class_labels,
    )
    assert scores_arr is not None and labels_arr is not None

    num_classes = scores_arr.shape[1]
    effective_max_rank = max(1, min(int(max_rank), num_classes))

    # Deterministic descending sort: higher score = better match
    ranked_indices = np.argsort(-scores_arr, axis=1, kind="mergesort")[:, :effective_max_rank]
    ranked_labels = labels_arr[ranked_indices]
    matches = ranked_labels == y_true_arr[:, None]
    cumulative_hits = np.maximum.accumulate(matches, axis=1)

    ranks = np.arange(1, effective_max_rank + 1, dtype=int)
    accuracies = cumulative_hits.mean(axis=0, dtype=np.float64)
    return ranks, accuracies


def compute_identification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int] | None = None,
    scores: np.ndarray | None = None,
    class_labels: np.ndarray | Sequence[int] | None = None,
    top_k: tuple[int, ...] = (1, 5),
    max_cmc_rank: int = 20,
) -> dict[str, Any]:
    """Compute closed-set 1:N identification metrics (Rank-k, Macro/Weighted F1, CMC)."""
    y_true_arr, y_pred_arr, scores_arr, labels_arr = _validate_identification_inputs(
        y_true=y_true,
        y_pred=y_pred,
        scores=scores,
        class_labels=class_labels,
    )

    num_samples = int(y_true_arr.shape[0])
    num_classes = (
        int(scores_arr.shape[1])
        if scores_arr is not None
        else int(np.unique(y_true_arr).shape[0])
    )
    rank1_acc = float(np.mean(y_true_arr == y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))

    metrics: dict[str, Any] = {
        "num_samples": num_samples,
        "num_classes": num_classes,
        "rank1_acc": rank1_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    if scores_arr is not None and labels_arr is not None:
        max_k_needed = max([int(k) for k in top_k if int(k) >= 1] + [int(max_cmc_rank), 1])
        ranks, cmc_acc = compute_cmc_curve(
            y_true=y_true_arr,
            scores=scores_arr,
            class_labels=labels_arr,
            max_rank=max_k_needed,
        )
        # Keep rank1_acc aligned with argmax prediction (cmc_acc[0] is identical unless ties exist)
        for k in top_k:
            k_int = int(k)
            if k_int < 1:
                continue
            if k_int == 1:
                metrics["rank1_acc"] = rank1_acc
            else:
                eff_k = min(k_int, len(cmc_acc))
                metrics[f"rank{k_int}_acc"] = float(cmc_acc[eff_k - 1])

        cmc_limit = min(int(max_cmc_rank), len(ranks))
        metrics["cmc_ranks"] = [int(r) for r in ranks[:cmc_limit]]
        metrics["cmc_curve"] = [float(v) for v in cmc_acc[:cmc_limit]]

    return metrics


def _validate_verification_inputs(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("labels and scores must be 1D arrays.")
    if y_true.shape[0] == 0 or y_true.shape[0] != y_score.shape[0]:
        raise ValueError("labels and scores must be non-empty and have the same length.")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("scores contains NaN or Inf values.")

    unique_labels = set(np.unique(y_true).tolist())
    if not unique_labels.issubset({0, 1}) or len(unique_labels) < 2:
        raise ValueError("labels must contain both binary classes 0 (impostor) and 1 (genuine).")

    return y_true, y_score


def compute_decidability(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
) -> float:
    """Compute Daugman's decidability index d' between genuine and impostor scores."""
    y_true, y_score = _validate_verification_inputs(labels, scores)
    gen = y_score[y_true == 1]
    imp = y_score[y_true == 0]

    mu_gen = float(np.mean(gen))
    mu_imp = float(np.mean(imp))
    var_gen = float(np.var(gen))
    var_imp = float(np.var(imp))

    denom = np.sqrt(0.5 * (var_gen + var_imp))
    if denom <= 0.0:
        return 0.0
    return float(abs(mu_gen - mu_imp) / denom)


def _finite_threshold(thresholds: np.ndarray, idx: int, scores: np.ndarray) -> float:
    """Resolve an infinite ROC starting threshold cleanly to a finite boundary."""
    thr = float(thresholds[idx])
    if np.isfinite(thr):
        return thr
    if idx + 1 < len(thresholds) and np.isfinite(thresholds[idx + 1]):
        return float(thresholds[idx + 1])
    if idx - 1 >= 0 and np.isfinite(thresholds[idx - 1]):
        return float(thresholds[idx - 1])
    return float(np.max(scores)) + 1e-6


def compute_eer(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and threshold via exact ROC FAR==FRR crossing."""
    y_true, y_score = _validate_verification_inputs(labels, scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    far = fpr
    frr = 1.0 - tpr

    # Exact hit
    diff = far - frr
    zero_idx = np.where(diff == 0.0)[0]
    if len(zero_idx) > 0:
        idx = int(zero_idx[0])
        return float(far[idx]), _finite_threshold(thresholds, idx, y_score)

    # First crossing where far <= frr transitions to far >= frr
    for i in range(len(far) - 1):
        if far[i] <= frr[i] and far[i + 1] >= frr[i + 1]:
            denom = (far[i + 1] - far[i]) + (frr[i] - frr[i + 1])
            alpha = float((frr[i] - far[i]) / denom) if denom > 0.0 else 0.5
            eer = float(far[i] + alpha * (far[i + 1] - far[i]))
            t0 = _finite_threshold(thresholds, i, y_score)
            t1 = _finite_threshold(thresholds, i + 1, y_score)
            eer_thr = float(t0 + alpha * (t1 - t0))
            return eer, eer_thr

    # Fallback: minimum |FAR - FRR|
    best_idx = int(np.argmin(np.abs(diff)))
    return float(0.5 * (far[best_idx] + frr[best_idx])), _finite_threshold(thresholds, best_idx, y_score)


def compute_tar_at_far(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
    target_fars: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.05),
) -> dict[str, dict[str, float]]:
    """Compute conservative TAR operating points at target FAR thresholds."""
    y_true, y_score = _validate_verification_inputs(labels, scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)

    results: dict[str, dict[str, float]] = {}
    for tfar in target_fars:
        tfar_f = float(tfar)
        valid_idx = np.where(fpr <= tfar_f + 1e-12)[0]
        if len(valid_idx) == 0:
            idx = 0
        else:
            # Largest TPR within FPR <= target_far (break ties by last index = highest TPR / lowest threshold)
            best_tpr = np.max(tpr[valid_idx])
            best_candidates = valid_idx[tpr[valid_idx] == best_tpr]
            idx = int(best_candidates[-1])

        results[f"{tfar_f:g}"] = {
            "target_far": tfar_f,
            "tar": float(tpr[idx]),
            "achieved_far": float(fpr[idx]),
            "threshold": _finite_threshold(thresholds, idx, y_score),
        }
    return results


def evaluate_at_threshold(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
    threshold: float,
    pair_types: np.ndarray | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate FAR, FRR, TAR, accuracy, and optional per-impostor-type FAR at a fixed threshold."""
    y_true, y_score = _validate_verification_inputs(labels, scores)
    thr = float(threshold)
    pred = y_score >= thr

    gen_mask = y_true == 1
    imp_mask = y_true == 0

    tar = float(np.mean(pred[gen_mask]))
    frr = 1.0 - tar
    far = float(np.mean(pred[imp_mask]))
    accuracy = float(np.mean(pred == y_true))

    out: dict[str, Any] = {
        "threshold": thr,
        "far": far,
        "frr": frr,
        "tar": tar,
        "accuracy": accuracy,
    }

    if pair_types is not None:
        pt_arr = np.asarray(pair_types, dtype=object)
        if pt_arr.shape[0] != y_true.shape[0]:
            raise ValueError("pair_types length must match labels length.")
        impostor_far_by_type: dict[str, float] = {}
        for ptype in sorted(set(pt_arr[imp_mask].tolist())):
            sub_mask = imp_mask & (pt_arr == ptype)
            if np.any(sub_mask):
                impostor_far_by_type[str(ptype)] = float(np.mean(pred[sub_mask]))
        out["impostor_far_by_type"] = impostor_far_by_type

    return out


def _distribution_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
    }


def compute_verification_metrics(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
    pair_types: np.ndarray | Sequence[str] | None = None,
    target_fars: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.05),
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute complete 1:1 biometric verification metrics on a pair dataset."""
    y_true, y_score = _validate_verification_inputs(labels, scores)
    gen_scores = y_score[y_true == 1]
    imp_scores = y_score[y_true == 0]

    eer, eer_thr = compute_eer(y_true, y_score)
    roc_auc = float(roc_auc_score(y_true, y_score))
    d_prime = compute_decidability(y_true, y_score)
    op_points = compute_tar_at_far(y_true, y_score, target_fars=target_fars)

    def _op_tar(key: str) -> float | None:
        return float(op_points[key]["tar"]) if key in op_points else None

    metrics: dict[str, Any] = {
        "num_pairs": int(y_true.shape[0]),
        "num_genuine": int(gen_scores.shape[0]),
        "num_impostor": int(imp_scores.shape[0]),
        "eer": eer,
        "eer_threshold": eer_thr,
        "roc_auc": roc_auc,
        "decidability_d_prime": d_prime,
        "operating_points": op_points,
        "tar_at_far_0_01pct": _op_tar("0.0001"),
        "tar_at_far_0_1pct": _op_tar("0.001"),
        "tar_at_far_1pct": _op_tar("0.01"),
        "tar_at_far_5pct": _op_tar("0.05"),
        "score_stats": {
            "genuine": _distribution_stats(gen_scores),
            "impostor": _distribution_stats(imp_scores),
        },
    }

    if pair_types is not None:
        pt_arr = np.asarray(pair_types, dtype=object)
        if pt_arr.shape[0] != y_true.shape[0]:
            raise ValueError("pair_types length must match labels length.")
        breakdown: dict[str, dict[str, Any]] = {}
        for ptype in sorted(set(pt_arr.tolist())):
            mask = pt_arr == ptype
            sub_scores = y_score[mask]
            sub_labels = y_true[mask]
            entry: dict[str, Any] = {
                "count": int(np.sum(mask)),
                "mean_score": float(np.mean(sub_scores)),
                "std_score": float(np.std(sub_scores)),
            }
            if np.all(sub_labels == 0):
                entry["far_at_eer_threshold"] = float(np.mean(sub_scores >= eer_thr))
            elif np.all(sub_labels == 1):
                entry["tar_at_eer_threshold"] = float(np.mean(sub_scores >= eer_thr))
            breakdown[str(ptype)] = entry
        metrics["pair_type_breakdown"] = breakdown

    if fixed_threshold is not None:
        metrics["at_fixed_threshold"] = evaluate_at_threshold(
            y_true,
            y_score,
            threshold=float(fixed_threshold),
            pair_types=pair_types,
        )

    return metrics


def evaluate_verification_with_val_threshold(
    val_labels: np.ndarray | Sequence[int],
    val_scores: np.ndarray | Sequence[float],
    test_labels: np.ndarray | Sequence[int],
    test_scores: np.ndarray | Sequence[float],
    val_pair_types: np.ndarray | Sequence[str] | None = None,
    test_pair_types: np.ndarray | Sequence[str] | None = None,
    target_fars: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.05),
) -> dict[str, Any]:
    """Evaluate Val & Test verification, applying Val-calibrated thresholds to Test."""
    val_metrics = compute_verification_metrics(
        labels=val_labels,
        scores=val_scores,
        pair_types=val_pair_types,
        target_fars=target_fars,
    )
    test_metrics = compute_verification_metrics(
        labels=test_labels,
        scores=test_scores,
        pair_types=test_pair_types,
        target_fars=target_fars,
        fixed_threshold=val_metrics["eer_threshold"],
    )

    val_ops_on_test: dict[str, Any] = {}
    for key in ("0.001", "0.01"):
        if key in val_metrics["operating_points"]:
            val_thr = val_metrics["operating_points"][key]["threshold"]
            val_ops_on_test[key] = evaluate_at_threshold(
                labels=test_labels,
                scores=test_scores,
                threshold=val_thr,
                pair_types=test_pair_types,
            )
    test_metrics["val_operating_points_on_test"] = val_ops_on_test

    return {"val": val_metrics, "test": test_metrics}
