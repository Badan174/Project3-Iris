"""Leakage-free PCA projection, classical ML closed-set classifiers, and open-set verification."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC, SVC

from src.evaluation.metrics import (
    compute_identification_metrics,
    evaluate_verification_with_val_threshold,
)


def fit_pca_projector(
    X_train: np.ndarray,
    n_components: int,
    l2_normalize: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit StandardScaler + PCA strictly on training data."""
    t0 = time.perf_counter()
    n_samples, n_features = X_train.shape
    max_comp = min(int(n_components), max(1, n_samples - 1), n_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca = PCA(n_components=max_comp, svd_solver="auto", random_state=int(seed))
    pca.fit(X_scaled)
    fit_time_sec = time.perf_counter() - t0
    return {
        "scaler": scaler,
        "pca": pca,
        "n_components": int(max_comp),
        "l2_normalize": bool(l2_normalize),
        "explained_variance_ratio": float(np.sum(pca.explained_variance_ratio_)),
        "fit_time_sec": float(fit_time_sec),
    }


def transform_with_projector(projector: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Transform features using a fitted StandardScaler + PCA + optional L2 normalization."""
    Z = projector["pca"].transform(projector["scaler"].transform(X))
    if projector.get("l2_normalize", True):
        Z = normalize(Z, norm="l2", axis=1)
    return Z.astype(np.float32)


def _knn_cosine_class_scores(
    Z_eval: np.ndarray,
    Z_train: np.ndarray,
    y_train: np.ndarray,
    unique_classes: np.ndarray,
    n_neighbors: int,
) -> np.ndarray:
    """Compute per-class similarity scores for k-NN cosine matching with smooth multi-rank support."""
    Z_e = normalize(Z_eval, norm="l2", axis=1)
    Z_t = normalize(Z_train, norm="l2", axis=1)
    sim = Z_e @ Z_t.T  # (N_eval, N_train) in [-1, 1]

    n_eval = Z_e.shape[0]
    n_cls = len(unique_classes)
    cls_to_col = {int(c): i for i, c in enumerate(unique_classes)}
    y_train_cols = np.array([cls_to_col[int(c)] for c in y_train], dtype=np.int64)

    # Per-class maximum cosine similarity provides exact 1-NN and smooth tie-breaking beyond top-k
    max_cls_sim = np.full((n_eval, n_cls), -1.0, dtype=np.float64)
    for col_idx in range(n_cls):
        mask = y_train_cols == col_idx
        max_cls_sim[:, col_idx] = sim[:, mask].max(axis=1)

    k = max(1, min(int(n_neighbors), Z_t.shape[0]))
    if k == 1:
        return max_cls_sim

    # Distance-weighted votes among top-k cosine neighbors + small tie-breaker for lower ranks
    top_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(n_eval)[:, None]
    top_sims = sim[rows, top_idx]
    top_dists = np.maximum(1.0 - top_sims, 1e-6)
    weights = 1.0 / top_dists
    weights /= weights.sum(axis=1, keepdims=True)
    top_cols = y_train_cols[top_idx]

    votes = np.zeros((n_eval, n_cls), dtype=np.float64)
    for j in range(k):
        np.add.at(votes, (np.arange(n_eval), top_cols[:, j]), weights[:, j])

    # Keep vote order primary while breaking zero-vote ties with max_cls_sim
    return votes + 1e-4 * (max_cls_sim + 1.0)


def _svm_decision_scores(clf: Any, Z_eval: np.ndarray) -> np.ndarray:
    scores = clf.decision_function(Z_eval)
    if scores.ndim == 1:
        # Binary classifier returns signed distance for class 1
        return np.column_stack([-scores, scores]).astype(np.float64)
    return np.asarray(scores, dtype=np.float64)


def train_and_evaluate_closed_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classifier_type: str = "knn_cosine",
    pca_components: int = 150,
    l2_normalize_after_pca: bool = True,
    param_grid: Sequence[Any] | None = None,
    seed: int = 42,
    linear_max_iter: int = 3000,
    projector: dict[str, Any] | None = None,
    linear_tol: float = 1e-3,
    linear_n_jobs: int = -1,
    linear_parallel_min_classes: int = 50,
) -> dict[str, Any]:
    """Fit or reuse PCA on X_train, tune classifier strictly on Val, and evaluate Val & Test."""
    t_start = time.perf_counter()
    if projector is None:
        projector = fit_pca_projector(
            X_train=X_train,
            n_components=pca_components,
            l2_normalize=l2_normalize_after_pca,
            seed=seed,
        )
        proj_fit_offset = 0.0
    else:
        proj_fit_offset = float(projector.get("fit_time_sec", 0.0))

    Z_train = transform_with_projector(projector, X_train)
    Z_val = transform_with_projector(projector, X_val)
    Z_test = transform_with_projector(projector, X_test)

    unique_classes = np.unique(y_train)
    best_params: dict[str, Any] = {}
    best_val_rank1 = -1.0
    best_val_scores: np.ndarray | None = None
    best_model: Any = None

    if classifier_type == "knn_cosine":
        grid = list(param_grid) if param_grid is not None else [1, 3, 5]
        for k in grid:
            val_scores = _knn_cosine_class_scores(
                Z_val, Z_train, y_train, unique_classes, n_neighbors=int(k)
            )
            val_pred = unique_classes[np.argmax(val_scores, axis=1)]
            acc = float(np.mean(val_pred == y_val))
            if acc > best_val_rank1:
                best_val_rank1 = acc
                best_params = {"n_neighbors": int(k)}
                best_val_scores = val_scores
        train_time_sec = proj_fit_offset + (time.perf_counter() - t_start)

        t_inf = time.perf_counter()
        test_scores = _knn_cosine_class_scores(
            Z_test, Z_train, y_train, unique_classes, n_neighbors=best_params["n_neighbors"]
        )
        infer_sec = time.perf_counter() - t_inf

    elif classifier_type in {"linear_svc", "rbf_svc"}:
        grid = list(param_grid) if param_grid is not None else [1.0]
        use_parallel_ovr = (
            classifier_type == "linear_svc"
            and len(unique_classes) >= int(linear_parallel_min_classes)
            and int(linear_n_jobs) != 1
        )
        for c_val in grid:
            if classifier_type == "linear_svc":
                if use_parallel_ovr:
                    clf: Any = OneVsRestClassifier(
                        LinearSVC(
                            C=float(c_val),
                            dual=False,
                            tol=float(linear_tol),
                            max_iter=int(linear_max_iter),
                            random_state=int(seed),
                        ),
                        n_jobs=int(linear_n_jobs),
                    )
                else:
                    clf = LinearSVC(
                        C=float(c_val),
                        dual="auto",
                        tol=float(linear_tol),
                        max_iter=int(linear_max_iter),
                        random_state=int(seed),
                    )
            else:
                clf = SVC(
                    C=float(c_val),
                    kernel="rbf",
                    gamma="scale",
                    decision_function_shape="ovr",
                    random_state=int(seed),
                )
            clf.fit(Z_train, y_train)
            val_scores = _svm_decision_scores(clf, Z_val)
            val_pred = clf.classes_[np.argmax(val_scores, axis=1)]
            acc = float(np.mean(val_pred == y_val))
            if acc > best_val_rank1:
                best_val_rank1 = acc
                best_params = {"C": float(c_val)}
                best_val_scores = val_scores
                best_model = clf
                unique_classes = np.asarray(clf.classes_)
        train_time_sec = proj_fit_offset + (time.perf_counter() - t_start)

        t_inf = time.perf_counter()
        test_scores = _svm_decision_scores(best_model, Z_test)
        infer_sec = time.perf_counter() - t_inf

    else:
        raise ValueError(
            f"Unsupported classifier_type '{classifier_type}'. "
            "Expected 'knn_cosine', 'linear_svc', or 'rbf_svc'."
        )

    assert best_val_scores is not None
    val_metrics = compute_identification_metrics(
        y_true=y_val,
        scores=best_val_scores,
        class_labels=unique_classes,
    )
    test_metrics = compute_identification_metrics(
        y_true=y_test,
        scores=test_scores,
        class_labels=unique_classes,
    )

    return {
        "best_params": best_params,
        "pca_n_components": projector["n_components"],
        "pca_explained_variance_ratio": projector["explained_variance_ratio"],
        "val": val_metrics,
        "test": test_metrics,
        "efficiency": {
            "train_time_sec": float(train_time_sec),
            "infer_time_per_image_ms": float(1000.0 * infer_sec / max(1, len(y_test))),
        },
        "class_labels": unique_classes,
        "val_scores": best_val_scores,
        "test_scores": test_scores,
        "projector": projector,
        "model": best_model,
    }


def _score_pairs_cosine(
    pairs_df: pd.DataFrame,
    rel_to_emb: dict[str, np.ndarray],
) -> np.ndarray:
    e1 = np.vstack([rel_to_emb[str(p)] for p in pairs_df["img1_path"]])
    e2 = np.vstack([rel_to_emb[str(p)] for p in pairs_df["img2_path"]])
    return np.sum(e1 * e2, axis=1, dtype=np.float64)


def evaluate_open_set_handcrafted_verification(
    X_train: np.ndarray,
    rel_paths_all: Sequence[str],
    X_all: np.ndarray,
    val_pairs_df: pd.DataFrame,
    test_pairs_df: pd.DataFrame,
    pca_components: int = 256,
    l2_normalize_after_pca: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit PCA on Open-set Train subjects only, then evaluate Val & Test cosine verification."""
    t_fit = time.perf_counter()
    projector = fit_pca_projector(
        X_train=X_train,
        n_components=pca_components,
        l2_normalize=l2_normalize_after_pca,
        seed=seed,
    )
    fit_sec = time.perf_counter() - t_fit

    rel_to_row = {str(rp): idx for idx, rp in enumerate(rel_paths_all)}
    needed_paths = sorted(
        set(val_pairs_df["img1_path"].astype(str))
        | set(val_pairs_df["img2_path"].astype(str))
        | set(test_pairs_df["img1_path"].astype(str))
        | set(test_pairs_df["img2_path"].astype(str))
    )
    needed_idx = [rel_to_row[p] for p in needed_paths]

    t_inf = time.perf_counter()
    Z_needed = transform_with_projector(projector, X_all[needed_idx])
    Z_needed = normalize(Z_needed, norm="l2", axis=1)
    rel_to_emb = {rp: Z_needed[i] for i, rp in enumerate(needed_paths)}

    val_scores = _score_pairs_cosine(val_pairs_df, rel_to_emb)
    test_scores = _score_pairs_cosine(test_pairs_df, rel_to_emb)
    infer_sec = time.perf_counter() - t_inf

    verification = evaluate_verification_with_val_threshold(
        val_labels=val_pairs_df["label"].to_numpy(),
        val_scores=val_scores,
        test_labels=test_pairs_df["label"].to_numpy(),
        test_scores=test_scores,
        val_pair_types=val_pairs_df["pair_type"].to_numpy() if "pair_type" in val_pairs_df.columns else None,
        test_pair_types=test_pairs_df["pair_type"].to_numpy() if "pair_type" in test_pairs_df.columns else None,
    )

    return {
        "pca_n_components": projector["n_components"],
        "pca_explained_variance_ratio": projector["explained_variance_ratio"],
        "verification": verification,
        "val_scores": val_scores,
        "test_scores": test_scores,
        "efficiency": {
            "pca_fit_sec": float(fit_sec),
            "pair_scoring_sec": float(infer_sec),
        },
    }
