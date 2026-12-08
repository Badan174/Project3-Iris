"""PyTorch training, validation-only checkpoint selection and biometric scoring."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation import (compute_eer, compute_identification_metrics,
                            evaluate_verification_with_val_threshold)


def seed_everything(seed: int = 42) -> None:
    """Seed model initialization, augmentation and loader shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclass
class Predictions:
    """Rows in actual loader order, keyed by rel_path even if shuffled."""

    values: np.ndarray
    labels: np.ndarray
    paths: list[str]
    infer_time_per_image_ms: float


@torch.inference_mode()
def extract_embeddings(model: nn.Module, dataloader: DataLoader,
                       device: str | torch.device) -> Predictions:
    """Collect unit embeddings (or class logits for a classifier) without augmentation.

    Time the float32 model forward only, with input transfers and disk I/O excluded.
    """
    device = torch.device(device)
    model.to(device).eval()
    outputs, labels, paths = [], [], []
    elapsed = 0.0
    for x, y, rel in dataloader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += perf_counter() - start
        outputs.append(out.float().cpu())
        labels.append(y.cpu())
        paths.extend(rel)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Evaluation requires non-empty, unique image paths.")
    return Predictions(torch.cat(outputs).numpy(), torch.cat(labels).numpy(),
                       paths, elapsed * 1000 / len(paths))


def score_pairs(pred: Predictions, pairs: pd.DataFrame) -> np.ndarray:
    """Cosine scores for unit embeddings in the exact order of the supplied pairs."""
    index = pd.Index(pred.paths)
    left = index.get_indexer(pairs["img1_path"])
    right = index.get_indexer(pairs["img2_path"])
    if (left < 0).any() or (right < 0).any():
        raise ValueError("A verification pair references an image outside its split.")
    return np.einsum("ij,ij->i", pred.values[left], pred.values[right]).clip(-1, 1)


def evaluate_pairs(val: Predictions, val_pairs: pd.DataFrame, test: Predictions,
                   test_pairs: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    """Calibrate on Val and return metrics plus the two ordered similarity vectors."""
    vs, ts = score_pairs(val, val_pairs), score_pairs(test, test_pairs)
    metrics = evaluate_verification_with_val_threshold(
        val_pairs.label, vs, test_pairs.label, ts, val_pairs.pair_type, test_pairs.pair_type)
    return metrics, vs, ts


def identify(gallery: Predictions, probe: Predictions) -> dict:
    """Match probes to unit-normalized per-eye means from closed-set train only."""
    if set(gallery.paths).intersection(probe.paths):
        raise ValueError("Gallery and probe paths overlap.")
    classes, inverse = np.unique(gallery.labels, return_inverse=True)
    if not np.isin(probe.labels, classes).all():
        raise ValueError("Probe eye missing from gallery.")
    means = np.zeros((len(classes), gallery.values.shape[1]), dtype=np.float32)
    np.add.at(means, inverse, gallery.values)
    means /= np.linalg.norm(means, axis=1, keepdims=True).clip(1e-12)
    return compute_identification_metrics(probe.labels, scores=probe.values @ means.T,
                                          class_labels=classes)


def _fit(model: nn.Module, train: DataLoader, validate: Callable[[], tuple[float, float]],
         metric: str, checkpoint: str | Path, device: str | torch.device, *, arcface: bool,
         epochs: int = 25, lr: float = 3e-4, weight_decay: float = 0.01, patience: int = 6,
         use_amp: bool = True, label_smoothing: float = 0.0) -> dict[str, Any]:
    device = torch.device(device)
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    if epochs < 1 or patience < 1 or not len(train):
        raise ValueError("Training requires at least one batch, epoch and patience step.")
    model.to(device)
    amp = use_amp and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:  # PyTorch 2.2
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    minimize = metric == "val_eer"
    best, best_epoch, best_ms = (math.inf if minimize else -math.inf), 0, 0.0
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for x, y, _ in train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=amp):
                logits = model(x, y)[1] if arcface else model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
            count += len(y)
        score, infer_ms = validate()
        if not math.isfinite(score) or not math.isfinite(loss_sum):
            raise FloatingPointError(f"Non-finite loss or {metric} at epoch {epoch}")
        history.append({"epoch": epoch, "loss": loss_sum / count, metric: score,
                        "lr": optimizer.param_groups[0]["lr"]})
        scheduler.step()
        if (score < best if minimize else score > best):
            best, best_epoch, best_ms = score, epoch, infer_ms
            torch.save({"model": model.state_dict(), "epoch": epoch, metric: score,
                        "class_to_idx": getattr(train.dataset, "class_to_idx", {})}, path)
        path.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Epoch {epoch:02d}/{epochs}  loss={loss_sum/count:.4f}  {metric}={score:.4f}")
        if epoch - best_epoch >= patience:
            break
    elapsed = perf_counter() - start
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    model.eval()
    return {"best_epoch": best_epoch, metric: best, "history": history, "train_time_sec": elapsed,
            "infer_time_per_image_ms": best_ms}


def train_classifier(model: nn.Module, train: DataLoader, val: DataLoader, device: str | torch.device,
                     checkpoint: str | Path, **options: Any) -> dict:
    """Train a classifier and restore its highest validation Rank-1 checkpoint."""
    def validate() -> tuple[float, float]:
        p = extract_embeddings(model, val, device)
        return float((p.values.argmax(axis=1) == p.labels).mean()), p.infer_time_per_image_ms

    return _fit(model, train, validate, "val_rank1", checkpoint, device, arcface=False, **options)


def train_arcface(model: nn.Module, train: DataLoader, val: DataLoader, val_pairs: pd.DataFrame,
                  device: str | torch.device, checkpoint: str | Path, **options: Any) -> dict:
    """Train on open-set eyes and restore the checkpoint with lowest Val pair EER."""
    def validate() -> tuple[float, float]:
        p = extract_embeddings(model, val, device)
        eer, _ = compute_eer(val_pairs.label, score_pairs(p, val_pairs))
        return eer, p.infer_time_per_image_ms

    return _fit(model, train, validate, "val_eer", checkpoint, device, arcface=True, **options)


def train_closed_arcface(model: nn.Module, train: DataLoader, gallery: DataLoader, val: DataLoader,
                         device: str | torch.device, checkpoint: str | Path, **options: Any) -> dict:
    """Separate closed-set fit, selected by Val Rank-1 against the train-only gallery."""
    def validate() -> tuple[float, float]:
        g = extract_embeddings(model, gallery, device)
        p = extract_embeddings(model, val, device)
        return identify(g, p)["rank1_acc"], p.infer_time_per_image_ms

    return _fit(model, train, validate, "val_rank1", checkpoint, device, arcface=True, **options)
