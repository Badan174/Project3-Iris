"""Run the fixed CSV protocols without sharing fitted weights across protocols."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.evaluation import compute_identification_metrics, save_pair_scores_csv
from .datasets import IrisROIDataset, IrisRubberSheetDataset
from .models import IrisArcFaceNet, IrisClassifierNet
from .trainer import (Predictions, evaluate_pairs, extract_embeddings, identify, seed_everything,
                      train_arcface, train_classifier, train_closed_arcface)


def _partition(frame: pd.DataFrame, open_set: bool) -> dict[str, pd.DataFrame]:
    if frame.rel_path.duplicated().any() or set(frame.split) != {"train", "val", "test"}:
        raise ValueError("Each image must occur exactly once across train, val and test.")
    if open_set and frame.groupby("subject_id").split.nunique().max() != 1:
        raise ValueError("Open-set subjects overlap across splits.")
    return {str(k): v for k, v in frame.groupby("split")}


def _loader(frame: pd.DataFrame, root: Path, modality: str, train: bool, batch: int,
            config: dict, device: torch.device, *, label_col: str = "class_idx",
            mapping: Mapping | None = None, arcface: bool = False) -> DataLoader:
    cls = {"roi": IrisROIDataset, "rubber_sheet": IrisRubberSheetDataset}[modality]
    dataset = cls(frame, root, augment=train, rgb=(modality == "roi"), label_col=label_col,
                  class_to_idx=mapping)
    if train and arcface and (batch < 2 or len(dataset) < 2):
        raise ValueError("Training the ArcFace projection BatchNorm requires batches of >= 2.")
    return DataLoader(dataset, batch_size=batch, shuffle=train,
                      num_workers=config["dataloader"]["num_workers"],
                      pin_memory=config["dataloader"]["pin_memory"] and device.type == "cuda",
                      drop_last=train and arcface and len(dataset) % batch == 1,
                      generator=torch.Generator().manual_seed(config["seed"]))


def _arc_model(config: dict, num_classes: int, modality: str) -> IrisArcFaceNet:
    spec = config["arcface"]
    return IrisArcFaceNet(num_classes, spec["backbone"], in_chans=3 if modality == "roi" else 2,
                          embedding_dim=spec["embedding_dim"], scale=spec["scale"],
                          margin=spec["margin"], pretrained=config["pretrained"])


def _summary(fit: dict, test_ms: float, device: torch.device, batch: int) -> dict:
    return {"best_epoch": fit["best_epoch"], "train_time_sec": fit["train_time_sec"],
            "infer_time_per_image_ms": test_ms, "batch_size": batch, "precision": "float32",
            "device": (torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)),
            "latency_scope": "batched forward only; excludes loading, transfers and matching"}


def run_closed_set(frame: pd.DataFrame, root: Path, config: dict, size: str, device: torch.device,
                   checkpoint: Path, *, modality: str = "roi", classifier: str | None = None
                   ) -> tuple[dict, dict]:
    """Fit a fresh model on closed train, restore by Val Rank-1, then score Val and Test.

    classifier is a timm backbone name. Passing None selects ArcFace with enrollment
    prototypes from the same train images, read without augmentation.
    """
    seed_everything(config["seed"])
    if size == "subset_200_eyes":
        frame = frame.loc[frame.in_subset_200_eyes.eq(True)]
    elif size != "full_2000_eyes":
        raise ValueError(f"Unknown closed-set protocol: {size}")
    parts = _partition(frame, open_set=False)
    track = config["classification" if classifier else "arcface"]
    options = dict(track[size])
    batch = options.pop("batch_size")
    options["use_amp"] = config["use_amp"]

    def loader(split: str, train: bool = False, mapping: Mapping | None = None) -> DataLoader:
        return _loader(parts[split], root, modality, train, batch, config, device,
                       mapping=mapping, arcface=classifier is None)

    train = loader("train", train=True)
    mapping = train.dataset.class_to_idx
    val = loader("val", mapping=mapping)
    if classifier:
        if modality != "roi":
            raise ValueError("The classification protocol uses ROI inputs.")
        model = IrisClassifierNet(len(mapping), classifier, dropout=track["dropout"],
                                  pretrained=config["pretrained"])
        fit = train_classifier(model, train, val, device, checkpoint,
                               label_smoothing=track["label_smoothing"], **options)
        gallery = None
    else:
        model = _arc_model(config, len(mapping), modality)
        enrollment = loader("train", mapping=mapping)
        fit = train_closed_arcface(model, train, enrollment, val, device, checkpoint, **options)
        gallery = extract_embeddings(model, enrollment, device)
    metrics = {}
    for name, dl in [("val", val), ("test", loader("test", mapping=mapping))]:
        pred = extract_embeddings(model, dl, device)
        metrics[name] = (identify(gallery, pred) if gallery is not None
                         else compute_identification_metrics(pred.labels, scores=pred.values))
    return metrics, _summary(fit, pred.infer_time_per_image_ms, device, batch)


def identify_heldout_eyes(open_test: Predictions, closed_splits: pd.DataFrame) -> dict:
    """Evaluate the frozen open-set encoder on enrolled eyes of unseen Test subjects.

    Only embeddings from open Test enter the gallery/probes. Closed train/val/test
    assignments provide the enrollment and two disjoint probe sets within those eyes.
    """
    rows = closed_splits.set_index("rel_path", verify_integrity=True).loc[open_test.paths]

    def select(split: str) -> Predictions:
        take = rows.split.eq(split).to_numpy(dtype=bool)
        part = rows.loc[take]
        return Predictions(open_test.values[take], part.class_idx.to_numpy(),
                           part.index.tolist(), open_test.infer_time_per_image_ms)

    gallery = select("train")
    return {split: identify(gallery, select(split)) for split in ("val", "test")}


def run_open_set(frame: pd.DataFrame, root: Path, config: dict, modality: str, device: torch.device,
                 checkpoint: Path, pairs: dict[str, pd.DataFrame], scores_dir: Path,
                 experiment_id: str) -> tuple[dict, dict, Predictions]:
    """Select by Val EER and return verification, timing and frozen open-Test embeddings."""
    seed_everything(config["seed"])
    parts = _partition(frame, open_set=True)
    options = dict(config["arcface"]["open_set"])
    batch = options.pop("batch_size")

    def loader(split: str) -> DataLoader:
        return _loader(parts[split], root, modality, split == "train", batch, config,
                       device, label_col="eye_id", arcface=True)

    train, val = loader("train"), loader("val")
    model = _arc_model(config, len(train.dataset.class_to_idx), modality)
    fit = train_arcface(model, train, val, pairs["val"], device, checkpoint,
                        use_amp=config["use_amp"], **options)
    vp = extract_embeddings(model, val, device)
    tp = extract_embeddings(model, loader("test"), device)
    verification, vs, ts = evaluate_pairs(vp, pairs["val"], tp, pairs["test"])
    for name, scores in [("val", vs), ("test", ts)]:
        save_pair_scores_csv(pairs[name], scores, scores_dir / f"{experiment_id}_{name}_pairs.csv")
    return verification, _summary(fit, tp.infer_time_per_image_ms, device, batch), tp
