from __future__ import annotations

import json
import os
import pickle
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from src.data_manager import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    SESSION_COLUMN,
    validate_dataset_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "gesture_model.pkl"
METADATA_PATH = PROJECT_ROOT / "model" / "metadata.json"


def session_coverage(data: pd.DataFrame) -> pd.Series:
    """Count distinct, recorded capture sessions for each gesture."""
    if data.empty or SESSION_COLUMN not in data.columns:
        return pd.Series(dtype="int64", name="recorded_sessions")
    return (
        data.groupby("label")[SESSION_COLUMN]
        .nunique(dropna=True)
        .sort_index()
        .rename("recorded_sessions")
    )


def _session_split(
    data: pd.DataFrame, test_size: float, random_state: int
) -> tuple[np.ndarray, np.ndarray] | None:
    labels = data["label"].astype(str)
    groups = data[SESSION_COLUMN].fillna("__legacy_unrecorded__").astype(str)
    class_groups = session_coverage(data)
    if class_groups.empty or class_groups.min() < 2:
        return None

    n_splits = min(5, int(class_groups.min()))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    all_classes = set(labels.unique())
    best_split = None
    best_score = float("inf")
    for train_indices, test_indices in splitter.split(
        data[FEATURE_COLUMNS], labels, groups
    ):
        if (
            set(labels.iloc[train_indices]) != all_classes
            or set(labels.iloc[test_indices]) != all_classes
        ):
            continue
        score = abs(len(test_indices) / len(data) - test_size)
        if score < best_score:
            best_split = (train_indices, test_indices)
            best_score = score
    return best_split


def train_random_forest(
    data: pd.DataFrame,
    n_estimators: int = 150,
    test_size: float = 0.2,
    random_state: int = 42,
    fit_without_evaluation: bool = False,
) -> dict:
    validation = validate_dataset_frame(data)
    if validation.issues:
        raise ValueError("; ".join(validation.issues))
    if validation.invalid_rows:
        raise ValueError(
            f"Fix {len(validation.invalid_rows)} invalid dataset row(s) before training."
        )
    clean = validation.data
    if clean.empty:
        raise ValueError("Add training samples before training a model.")
    counts = clean["label"].value_counts()
    if len(counts) < 2:
        raise ValueError("At least two gesture classes are required.")
    if n_estimators < 10 or n_estimators > 2000:
        raise ValueError("Number of estimators must be between 10 and 2000.")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("Test split must be between 10% and 50%.")

    features = clean[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    labels = clean["label"].astype(str)
    split = _session_split(clean, test_size, random_state)
    evaluation = None
    split_strategy = "session_holdout"

    if split is None:
        if not fit_without_evaluation:
            insufficient_coverage = session_coverage(clean)
            insufficient_coverage = insufficient_coverage[insufficient_coverage < 2]
            if insufficient_coverage.empty:
                details = (
                    "Each gesture has at least two recorded sessions, but no "
                    "grouped split could place every class in both partitions."
                )
            else:
                missing = ", ".join(
                    f"{label} ({count} recorded session"
                    f"{'' if count == 1 else 's'})"
                    for label, count in insufficient_coverage.items()
                )
                details = (
                    "At least two recorded sessions are needed for every gesture. "
                    f"Collect more sessions for: {missing}."
                )
            raise ValueError(
                "Session-held-out evaluation is unavailable. "
                f"{details} Legacy rows without session IDs cannot be split safely. "
                "Choose full-data training without evaluation or collect/import more "
                "session-tagged samples."
            )
        split_strategy = "full_data_no_evaluation"
    else:
        train_indices, test_indices = split
        evaluation_model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        evaluation_model.fit(features[train_indices], labels.iloc[train_indices])
        predictions = evaluation_model.predict(features[test_indices])
        class_names = sorted(labels.unique())
        report = classification_report(
            labels.iloc[test_indices],
            predictions,
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )
        evaluation = {
            "accuracy": float(report["accuracy"]),
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(
                labels.iloc[test_indices], predictions, labels=class_names
            ).tolist(),
            "class_names": class_names,
            "train_samples": int(len(train_indices)),
            "test_samples": int(len(test_indices)),
        }

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(features, labels)
    metadata = {
        "algorithm": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_samples": int(len(clean)),
        "class_names": sorted(labels.unique()),
        "feature_count": len(FEATURE_COLUMNS),
        "split_strategy": split_strategy,
        "evaluation": evaluation,
    }
    return {"model": model, "metadata": metadata}


def save_model_artifacts(
    model,
    metadata: dict,
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
) -> None:
    model_destination = Path(model_path)
    metadata_destination = Path(metadata_path)
    model_destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_model = None
    temporary_metadata = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=model_destination.parent, suffix=".pkl", delete=False
        ) as file:
            temporary_model = Path(file.name)
        joblib.dump(model, temporary_model)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=metadata_destination.parent,
            suffix=".json",
            delete=False,
        ) as file:
            temporary_metadata = Path(file.name)
            json.dump(metadata, file, indent=2, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_model, model_destination)
        temporary_model = None
        os.replace(temporary_metadata, metadata_destination)
        temporary_metadata = None
    finally:
        for temporary in (temporary_model, temporary_metadata):
            if temporary is not None and temporary.exists():
                temporary.unlink()


def load_model(model_path: Path | str = MODEL_PATH):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        model = joblib.load(path)
    except (
        OSError,
        EOFError,
        ImportError,
        AttributeError,
        ValueError,
        pickle.UnpicklingError,
    ) as error:
        raise ValueError(f"Could not load serialized model at {path}: {error}") from error
    if getattr(model, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Model expects {getattr(model, 'n_features_in_', 'an unknown number of')} "
            f"features; this application requires {len(FEATURE_COLUMNS)}."
        )
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("Model must support predict_proba and expose trained classes.")
    return model


def load_metadata(metadata_path: Path | str = METADATA_PATH) -> dict | None:
    path = Path(metadata_path)
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read model metadata at {path}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"Model metadata at {path} must contain a JSON object.")
    return metadata


def last_training_summary(metadata: dict | None) -> str:
    if not metadata:
        return "Not recorded"
    evaluation = metadata.get("evaluation")
    if not evaluation:
        return "Not evaluated"
    accuracy = evaluation.get("accuracy")
    return f"{accuracy:.1%}" if isinstance(accuracy, (int, float)) else "Not recorded"
