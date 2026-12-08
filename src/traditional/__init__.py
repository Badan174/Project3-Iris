"""Traditional iris recognition methods: Log-Gabor IrisCode, LBP/HOG, and PCA+ML classifiers."""

from .classifiers import (
    evaluate_open_set_handcrafted_verification,
    fit_pca_projector,
    train_and_evaluate_closed_set,
    transform_with_projector,
)
from .handcrafted import (
    DEFAULT_HANDCRAFTED_CONFIG,
    extract_feature_matrix,
    extract_handcrafted_features,
    extract_hog_features,
    extract_lbp_features,
    merge_handcrafted_config,
)
from .log_gabor import (
    DEFAULT_LOG_GABOR_CONFIG,
    build_1d_log_gabor_filter,
    build_eye_prototype_templates,
    compute_shifted_hamming_distance,
    compute_shifted_hamming_distance_matrix,
    encode_dataset_iris_codes,
    encode_iris_code,
    identify_with_iris_codes,
    match_iris_pairs,
    merge_log_gabor_config,
)

__all__ = [
    "DEFAULT_HANDCRAFTED_CONFIG",
    "DEFAULT_LOG_GABOR_CONFIG",
    "build_1d_log_gabor_filter",
    "build_eye_prototype_templates",
    "compute_shifted_hamming_distance",
    "compute_shifted_hamming_distance_matrix",
    "encode_dataset_iris_codes",
    "encode_iris_code",
    "evaluate_open_set_handcrafted_verification",
    "extract_feature_matrix",
    "extract_handcrafted_features",
    "extract_hog_features",
    "extract_lbp_features",
    "fit_pca_projector",
    "identify_with_iris_codes",
    "match_iris_pairs",
    "merge_handcrafted_config",
    "merge_log_gabor_config",
    "train_and_evaluate_closed_set",
    "transform_with_projector",
]
