from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "gestures.csv"
FEATURE_COLUMNS = [f"f{index}" for index in range(63)]
LABEL_COLUMN = "label"
SESSION_COLUMN = "session_id"
DATA_COLUMNS = [LABEL_COLUMN, *FEATURE_COLUMNS, SESSION_COLUMN]
REQUIRED_COLUMNS = [LABEL_COLUMN, *FEATURE_COLUMNS]


@dataclass
class DatasetValidation:
    data: pd.DataFrame
    invalid_rows: list[str]
    issues: list[str]

    @property
    def valid(self) -> bool:
        return not self.issues and not self.invalid_rows


def empty_dataset() -> pd.DataFrame:
    return pd.DataFrame(columns=DATA_COLUMNS)


def validate_dataset_frame(frame: pd.DataFrame) -> DatasetValidation:
    """Normalize supported CSV input and report invalid rows without silently hiding them."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if frame.columns.duplicated().any():
        return DatasetValidation(empty_dataset(), [], ["Duplicate column names are not allowed."])

    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    if len(set(normalized.columns)) != len(normalized.columns):
        return DatasetValidation(empty_dataset(), [], ["Column names are duplicated after normalization."])

    columns = set(normalized.columns)
    missing = sorted(set(REQUIRED_COLUMNS) - columns)
    extra = sorted(columns - set(DATA_COLUMNS))
    if missing or extra:
        details = []
        if missing:
            details.append("Missing required columns: " + ", ".join(missing))
        if extra:
            details.append("Unsupported columns: " + ", ".join(extra))
        return DatasetValidation(empty_dataset(), [], details)

    normalized = normalized.reindex(columns=DATA_COLUMNS)
    labels = normalized[LABEL_COLUMN].astype("string").str.strip()
    values = normalized[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    numeric_array = values.to_numpy(dtype=np.float64, na_value=np.nan)
    finite_rows = np.isfinite(numeric_array).all(axis=1)
    valid_labels = labels.notna() & labels.ne("")
    valid_mask = finite_rows & valid_labels.to_numpy()

    invalid_rows: list[str] = []
    for offset, valid in enumerate(valid_mask):
        if valid:
            continue
        excel_row = offset + 2
        reasons = []
        if not valid_labels.iloc[offset]:
            reasons.append("blank label")
        if not finite_rows[offset]:
            reasons.append("missing or non-numeric feature")
        invalid_rows.append(f"row {excel_row}: {', '.join(reasons)}")

    clean = normalized.loc[valid_mask].copy()
    clean[LABEL_COLUMN] = labels.loc[valid_mask].astype(str)
    clean[FEATURE_COLUMNS] = values.loc[valid_mask].astype(np.float32)
    clean[SESSION_COLUMN] = (
        clean[SESSION_COLUMN].astype("string").str.strip().replace("", pd.NA)
    )
    clean = clean.reset_index(drop=True)
    return DatasetValidation(clean, invalid_rows, [])


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        return empty_dataset()
    try:
        raw = pd.read_csv(dataset_path)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as error:
        raise ValueError(f"Could not read dataset at {dataset_path}: {error}") from error
    validation = validate_dataset_frame(raw)
    if validation.issues:
        raise ValueError("; ".join(validation.issues))
    if validation.invalid_rows:
        sample = "; ".join(validation.invalid_rows[:5])
        raise ValueError(
            f"Dataset contains {len(validation.invalid_rows)} invalid row(s): {sample}"
        )
    return validation.data


def save_dataset(frame: pd.DataFrame, path: Path | str = DATASET_PATH) -> None:
    validation = validate_dataset_frame(frame)
    if validation.issues:
        raise ValueError("; ".join(validation.issues))
    if validation.invalid_rows:
        raise ValueError(
            "Refusing to save invalid rows: " + "; ".join(validation.invalid_rows[:5])
        )

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".csv",
            prefix=f".{destination.stem}-",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            validation.data.to_csv(temporary, index=False, columns=DATA_COLUMNS)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def merge_datasets(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    current = validate_dataset_frame(existing)
    addition = validate_dataset_frame(incoming)
    for result in (current, addition):
        if result.issues:
            raise ValueError("; ".join(result.issues))
        if result.invalid_rows:
            raise ValueError("Both datasets must contain only valid rows.")
    return pd.concat([current.data, addition.data], ignore_index=True)


def class_distribution(frame: pd.DataFrame) -> pd.Series:
    if frame.empty or LABEL_COLUMN not in frame.columns:
        return pd.Series(dtype="int64")
    return frame[LABEL_COLUMN].value_counts().sort_index()


def add_samples(
    label: str,
    feature_rows: Iterable[Iterable[float]],
    session_id: str,
    path: Path | str = DATASET_PATH,
) -> int:
    clean_label = str(label).strip()
    if not clean_label:
        raise ValueError("Gesture label cannot be empty.")
    rows = np.asarray(list(feature_rows), dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"Each sample must contain exactly {len(FEATURE_COLUMNS)} features.")
    if not np.isfinite(rows).all():
        raise ValueError("Samples must contain only finite numbers.")

    new_rows = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    new_rows.insert(0, LABEL_COLUMN, clean_label)
    new_rows[SESSION_COLUMN] = str(session_id)
    existing = load_dataset(path)
    save_dataset(pd.concat([existing, new_rows], ignore_index=True), path)
    return len(new_rows)


def delete_dataset_rows(
    frame: pd.DataFrame, row_positions: Iterable[int], path: Path | str = DATASET_PATH
) -> pd.DataFrame:
    selected = {int(position) for position in row_positions}
    if any(position < 0 or position >= len(frame) for position in selected):
        raise ValueError("Selected row is no longer present in the dataset.")
    updated = frame.drop(index=list(selected)).reset_index(drop=True)
    save_dataset(updated, path)
    return updated


def delete_dataset_label(
    frame: pd.DataFrame, label: str, path: Path | str = DATASET_PATH
) -> tuple[pd.DataFrame, int]:
    """Delete rows whose stored label exactly matches ``label``."""
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"Dataset is missing the {LABEL_COLUMN!r} column.")
    selected = np.flatnonzero(frame[LABEL_COLUMN].eq(label).to_numpy()).tolist()
    if not selected:
        return frame.copy().reset_index(drop=True), 0
    return delete_dataset_rows(frame.reset_index(drop=True), selected, path), len(selected)
