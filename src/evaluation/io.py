"""Standardized experiment result I/O, processed-path mapping, and comparison tables."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"

_MODALITY_SPECS = {
    "rubber_sheet": ("rubber_sheet", ".png"),
    "mask": ("masks", ".png"),
    "roi": ("roi", ".jpg"),
}


def rel_path_to_processed_rel(rel_path: str | Path, modality: str) -> str:
    """Map a raw image relative path (e.g. '000/L/S5000L00.jpg') to processed relative POSIX path."""
    if modality not in _MODALITY_SPECS:
        raise ValueError(
            f"Unsupported modality '{modality}'. Expected one of {sorted(_MODALITY_SPECS)}."
        )
    prefix, ext = _MODALITY_SPECS[modality]
    rel_no_ext = Path(str(rel_path)).with_suffix("")
    return (Path(prefix) / rel_no_ext).with_suffix(ext).as_posix()


def resolve_processed_paths(
    df: pd.DataFrame,
    processed_dir: str | Path | None = None,
    merge_seg_metadata: bool = True,
) -> pd.DataFrame:
    """Attach processed file relative paths and optional segmentation metadata to a split DataFrame."""
    if "rel_path" not in df.columns:
        raise ValueError("DataFrame must contain 'rel_path' column.")

    out = df.copy()
    rel_series = out["rel_path"].astype(str)
    out["rubber_sheet_path"] = [rel_path_to_processed_rel(p, "rubber_sheet") for p in rel_series]
    out["mask_path"] = [rel_path_to_processed_rel(p, "mask") for p in rel_series]
    out["roi_path"] = [rel_path_to_processed_rel(p, "roi") for p in rel_series]

    if processed_dir is not None and merge_seg_metadata:
        seg_meta_path = Path(processed_dir) / "segmentation_metadata.csv"
        if seg_meta_path.is_file():
            seg_cols = ["rel_path", "seg_success", "valid_pixel_ratio", "seg_method"]
            seg_df = pd.read_csv(seg_meta_path, usecols=lambda c: c in seg_cols)
            seg_df = seg_df.drop_duplicates(subset=["rel_path"], keep="first")
            existing = [c for c in seg_df.columns if c != "rel_path" and c in out.columns]
            if existing:
                out = out.drop(columns=existing)
            out = out.merge(seg_df, on="rel_path", how="left")

    return out


def to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path/NaN/Inf objects into strict JSON-serializable values."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return [to_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(item) for item in obj]
    return str(obj)


def build_experiment_record(
    experiment_id: str,
    model_name: str,
    paradigm: str,
    input_modality: str,
    task: str,
    split_protocol: str = "",
    config: dict[str, Any] | None = None,
    identification_200: dict[str, Any] | None = None,
    identification_2000: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
    efficiency: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Construct a standardized experiment result record following schema v1.0."""
    return to_json_safe(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": str(experiment_id),
            "model_name": str(model_name),
            "paradigm": str(paradigm),
            "input_modality": str(input_modality),
            "task": str(task),
            "split_protocol": str(split_protocol),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": config or {},
            "identification_200": identification_200,
            "identification_2000": identification_2000,
            "verification": verification,
            "efficiency": efficiency or {},
            "artifacts": artifacts or {},
            "notes": str(notes),
        }
    )


def save_experiment_result(
    record: dict[str, Any],
    output_dir: str | Path,
    filename: str | None = None,
) -> Path:
    """Save an experiment record to a formatted JSON file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = filename or f"{record['experiment_id']}.json"
    if not fname.endswith(".json"):
        fname = f"{fname}.json"
    dst = out_dir / fname
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(to_json_safe(record), f, indent=2, ensure_ascii=False)
    return dst


def save_pair_scores_csv(
    pairs_df: pd.DataFrame,
    scores: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save standardized verification pair scores CSV (pair_id, label, pair_type, score)."""
    scores_arr = np.asarray(scores, dtype=np.float64).ravel()
    if len(pairs_df) != len(scores_arr):
        raise ValueError(
            f"pairs_df rows ({len(pairs_df)}) must match scores length ({len(scores_arr)})."
        )

    out_df = pd.DataFrame(
        {
            "pair_id": pairs_df["pair_id"].values if "pair_id" in pairs_df.columns else np.arange(len(pairs_df)),
            "label": pairs_df["label"].astype(int).values,
            "pair_type": pairs_df["pair_type"].astype(str).values
            if "pair_type" in pairs_df.columns
            else ["genuine" if int(x) == 1 else "impostor" for x in pairs_df["label"]],
            "score": scores_arr,
        }
    )
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dst, index=False)
    return dst


def load_experiment_results(metrics_dir: str | Path) -> list[dict[str, Any]]:
    """Load all valid standardized experiment JSON records from a directory."""
    root = Path(metrics_dir)
    if not root.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "schema_version" in data and "experiment_id" in data:
            records.append(data)
    return records


def results_to_comparison_tables(
    records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert standardized experiment records into Identification and Verification DataFrames."""
    id_rows: list[dict[str, Any]] = []
    ver_rows: list[dict[str, Any]] = []

    for rec in records:
        base = {
            "experiment_id": rec.get("experiment_id"),
            "model_name": rec.get("model_name"),
            "paradigm": rec.get("paradigm"),
            "input_modality": rec.get("input_modality"),
        }
        eff = rec.get("efficiency") or {}

        id200 = rec.get("identification_200")
        id2000 = rec.get("identification_2000")
        if id200 or id2000:
            t200 = (id200 or {}).get("test") or {}
            t2000 = (id2000 or {}).get("test") or {}
            id_rows.append(
                {
                    **base,
                    "rank1_200": t200.get("rank1_acc"),
                    "rank5_200": t200.get("rank5_acc"),
                    "macro_f1_200": t200.get("macro_f1"),
                    "rank1_2000": t2000.get("rank1_acc"),
                    "rank5_2000": t2000.get("rank5_acc"),
                    "macro_f1_2000": t2000.get("macro_f1"),
                    "train_time_sec": eff.get("train_time_sec"),
                    "infer_ms_per_img": eff.get("infer_time_per_image_ms"),
                }
            )

        ver = rec.get("verification")
        if ver:
            t_ver = ver.get("test") or {}
            v_ver = ver.get("val") or {}
            breakdown = t_ver.get("pair_type_breakdown") or {}
            same_sub_far = (breakdown.get("impostor_same_subject") or {}).get("far_at_eer_threshold")
            diff_sub_far = (breakdown.get("impostor_diff_subject") or {}).get("far_at_eer_threshold")
            fixed = t_ver.get("at_fixed_threshold") or {}
            ver_rows.append(
                {
                    **base,
                    "val_eer": v_ver.get("eer"),
                    "test_eer": t_ver.get("eer"),
                    "test_auc": t_ver.get("roc_auc"),
                    "tar_far_0_1pct": t_ver.get("tar_at_far_0_1pct"),
                    "tar_far_1pct": t_ver.get("tar_at_far_1pct"),
                    "d_prime": t_ver.get("decidability_d_prime"),
                    "same_subj_imp_far": same_sub_far,
                    "diff_subj_imp_far": diff_sub_far,
                    "test_far_at_val_eer": fixed.get("far"),
                    "test_frr_at_val_eer": fixed.get("frr"),
                    "infer_ms_per_img": eff.get("infer_time_per_image_ms"),
                }
            )

    id_df = pd.DataFrame(id_rows)
    if not id_df.empty:
        id_df = id_df.sort_values(
            by=["rank1_2000", "rank1_200"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)

    ver_df = pd.DataFrame(ver_rows)
    if not ver_df.empty:
        ver_df = ver_df.sort_values(
            by=["test_eer", "test_auc"],
            ascending=[True, False],
            na_position="last",
        ).reset_index(drop=True)

    return id_df, ver_df
