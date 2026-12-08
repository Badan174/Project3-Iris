"""CNN classification and ArcFace protocols for processed CASIA iris images."""

from .datasets import IrisROIDataset, IrisRubberSheetDataset
from .experiments import identify_heldout_eyes, run_closed_set, run_open_set
from .models import ArcFaceHead, IrisArcFaceNet, IrisClassifierNet
from .trainer import (Predictions, evaluate_pairs, extract_embeddings, identify, score_pairs,
                      seed_everything, train_arcface, train_classifier, train_closed_arcface)

__all__ = [
    "ArcFaceHead", "IrisArcFaceNet", "IrisClassifierNet", "IrisROIDataset",
    "IrisRubberSheetDataset", "Predictions", "evaluate_pairs", "extract_embeddings",
    "identify", "identify_heldout_eyes", "run_closed_set", "run_open_set", "score_pairs", "seed_everything",
    "train_arcface", "train_classifier", "train_closed_arcface",
]
