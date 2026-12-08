"""Publication-ready plotting utilities for ROC, DET, CMC, and score distributions."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

from .metrics import compute_eer

_PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]


def _maybe_save(fig: Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        dst = Path(save_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=180, bbox_inches="tight")


def plot_roc_curves(
    curves: Mapping[str, tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[float]]],
    save_path: str | Path | None = None,
    log_far: bool = True,
    title: str = "ROC Curve Comparison",
) -> Figure:
    """Plot TAR vs FAR (ROC) curves for one or more verification models."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    for idx, (label, (y_true, y_score)) in enumerate(curves.items()):
        y_t = np.asarray(y_true, dtype=np.int64)
        y_s = np.asarray(y_score, dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_t, y_s, pos_label=1)
        auc_val = float(roc_auc_score(y_t, y_s))
        eer_val, _ = compute_eer(y_t, y_s)
        color = _PALETTE[idx % len(_PALETTE)]

        if log_far:
            x_vals = np.maximum(fpr, 1e-4)
        else:
            x_vals = fpr
        ax.plot(
            x_vals,
            tpr,
            lw=2.0,
            color=color,
            label=f"{label} (AUC={auc_val:.4f}, EER={eer_val * 100:.2f}%)",
        )

    if log_far:
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1.0)
        ax.set_xlabel("False Accept Rate (FAR, log scale)")
    else:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.0, alpha=0.6)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("False Accept Rate (FAR)")

    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("True Accept Rate (TAR)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_det_curves(
    curves: Mapping[str, tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[float]]],
    save_path: str | Path | None = None,
    title: str = "DET Curve Comparison",
) -> Figure:
    """Plot Detection Error Tradeoff (DET) curves on normal-deviate (probit) axes."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    eps = 1e-4

    for idx, (label, (y_true, y_score)) in enumerate(curves.items()):
        y_t = np.asarray(y_true, dtype=np.int64)
        y_s = np.asarray(y_score, dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_t, y_s, pos_label=1)
        fnr = 1.0 - tpr
        eer_val, _ = compute_eer(y_t, y_s)

        x = norm.ppf(np.clip(fpr, eps, 1.0 - eps))
        y = norm.ppf(np.clip(fnr, eps, 1.0 - eps))
        color = _PALETTE[idx % len(_PALETTE)]
        ax.plot(x, y, lw=2.0, color=color, label=f"{label} (EER={eer_val * 100:.2f}%)")

    # Reference diagonal (FAR == FRR)
    diag = np.linspace(norm.ppf(eps), norm.ppf(0.5), 100)
    ax.plot(diag, diag, linestyle=":", color="gray", lw=1.1, label="FAR = FRR")

    ticks_pct = [0.1, 0.5, 1, 2, 5, 10, 20, 40]
    tick_pos = norm.ppf([p / 100.0 for p in ticks_pct])
    tick_labels = [f"{p}%" for p in ticks_pct]

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(norm.ppf(0.0005), norm.ppf(0.45))
    ax.set_ylim(norm.ppf(0.0005), norm.ppf(0.45))
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("False Reject Rate (FRR)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_score_distributions(
    labels: np.ndarray | Sequence[int],
    scores: np.ndarray | Sequence[float],
    pair_types: np.ndarray | Sequence[str] | None = None,
    threshold: float | None = None,
    save_path: str | Path | None = None,
    title: str = "Genuine vs Impostor Score Distribution",
) -> Figure:
    """Plot density histograms of genuine vs impostor (and same-subject hard impostor) scores."""
    y_t = np.asarray(labels, dtype=np.int64)
    y_s = np.asarray(scores, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bins = np.linspace(float(np.min(y_s)), float(np.max(y_s)), 55)

    if pair_types is not None:
        pt = np.asarray(pair_types, dtype=object)
        gen = y_s[y_t == 1]
        imp_diff = y_s[(y_t == 0) & (pt == "impostor_diff_subject")]
        imp_same = y_s[(y_t == 0) & (pt == "impostor_same_subject")]
        imp_other = y_s[(y_t == 0) & (pt != "impostor_diff_subject") & (pt != "impostor_same_subject")]

        if len(imp_diff) > 0:
            ax.hist(imp_diff, bins=bins, density=True, alpha=0.50, color="#d62728", label="Impostor (Diff Subject)")
        if len(imp_same) > 0:
            ax.hist(imp_same, bins=bins, density=True, alpha=0.45, color="#ff7f0e", label="Impostor (Same Subject L vs R)")
        if len(imp_other) > 0:
            ax.hist(imp_other, bins=bins, density=True, alpha=0.45, color="#8c564b", label="Impostor (Other)")
        if len(gen) > 0:
            ax.hist(gen, bins=bins, density=True, alpha=0.55, color="#1f77b4", label="Genuine")
    else:
        ax.hist(y_s[y_t == 0], bins=bins, density=True, alpha=0.55, color="#d62728", label="Impostor")
        ax.hist(y_s[y_t == 1], bins=bins, density=True, alpha=0.55, color="#1f77b4", label="Genuine")

    if threshold is not None:
        ax.axvline(float(threshold), color="black", linestyle="--", lw=1.6, label=f"Threshold = {threshold:.4f}")

    ax.set_xlabel("Similarity Score (higher = more similar)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_cmc_curves(
    cmc_dict: Mapping[str, tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[float]]],
    save_path: str | Path | None = None,
    title: str = "CMC Curve Comparison",
) -> Figure:
    """Plot Cumulative Match Characteristic (Rank-k identification accuracy) curves."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for idx, (label, (ranks, accs)) in enumerate(cmc_dict.items()):
        r_arr = np.asarray(ranks, dtype=int)
        a_arr = np.asarray(accs, dtype=np.float64) * 100.0
        color = _PALETTE[idx % len(_PALETTE)]
        ax.plot(
            r_arr,
            a_arr,
            marker="o",
            markersize=3.5,
            lw=2.0,
            color=color,
            label=f"{label} (Rank-1={a_arr[0]:.2f}%)",
        )

    ax.set_xlabel("Rank (k)")
    ax.set_ylabel("Identification Accuracy (%)")
    ax.set_ylim(0.0, 102.0)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
