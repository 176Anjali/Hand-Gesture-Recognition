from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data_manager import (
    DATA_COLUMNS,
    FEATURE_COLUMNS,
    add_samples,
    delete_dataset_label,
    load_dataset,
    merge_datasets,
    delete_dataset_rows,
    save_dataset,
    validate_dataset_frame,
)
from src.feature_extraction import extract_features
from src.hand_detection import HandCamera
from src.model_trainer import (
    load_model,
    save_model_artifacts,
    session_coverage,
    train_random_forest,
)
from src.prediction import predict_features


def make_dataset(rows_per_class: int = 6, sessions: int = 3) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for session in range(sessions):
        for class_index, label in enumerate(("Open_Palm", "Fist", "Peace")):
            center = np.full(63, class_index * 2.0, dtype=np.float32)
            for _ in range(rows_per_class):
                row = {
                    "label": label,
                    **dict(zip(FEATURE_COLUMNS, center + rng.normal(0, 0.1, 63))),
                    "session_id": f"session-{session}",
                }
                rows.append(row)
    return pd.DataFrame(rows, columns=DATA_COLUMNS)


class DatasetTests(unittest.TestCase):
    def test_validation_reorders_features_and_reports_invalid_rows(self):
        frame = make_dataset(rows_per_class=1, sessions=1)
        frame = frame[["label", *reversed(FEATURE_COLUMNS), "session_id"]]
        frame["f0"] = frame["f0"].astype(object)
        frame.loc[0, "f0"] = "not-a-number"

        validation = validate_dataset_frame(frame)

        self.assertEqual(len(validation.data), len(frame) - 1)
        self.assertEqual(validation.data.columns.tolist(), DATA_COLUMNS)
        self.assertEqual(len(validation.invalid_rows), 1)
        self.assertIn("non-numeric", validation.invalid_rows[0])

    def test_merge_and_atomic_dataset_roundtrip_preserve_samples(self):
        first = make_dataset(rows_per_class=1, sessions=1)
        second = make_dataset(rows_per_class=1, sessions=1)
        second["session_id"] = "session-new"
        merged = merge_datasets(first, second)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.csv"
            save_dataset(merged, path)
            loaded = load_dataset(path)

        self.assertEqual(len(loaded), len(first) + len(second))
        self.assertEqual(loaded.columns.tolist(), DATA_COLUMNS)
        self.assertEqual(set(loaded["session_id"]), {"session-0", "session-new"})

    def test_selected_rows_are_deleted_and_saved(self):
        data = make_dataset(rows_per_class=1, sessions=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.csv"
            save_dataset(data, path)
            updated = delete_dataset_rows(data, [1], path)
            loaded = load_dataset(path)

        self.assertEqual(len(updated), len(data) - 1)
        self.assertEqual(len(loaded), len(data) - 1)

    def test_exact_label_deletion_preserves_other_classes_and_saves(self):
        data = make_dataset(rows_per_class=2, sessions=1)
        data.loc[data["label"] == "Fist", "label"] = "Crossed_Fingers"
        data.loc[data["label"] == "Peace", "label"] = "Crossed_Fingers_Extra"
        data.index = range(100, 100 + len(data))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.csv"
            save_dataset(data, path)
            updated, deleted_count = delete_dataset_label(
                data, "Crossed_Fingers", path
            )
            loaded = load_dataset(path)

        self.assertEqual(deleted_count, 2)
        self.assertNotIn("Crossed_Fingers", set(updated["label"]))
        self.assertEqual(
            set(updated["label"]),
            {"Open_Palm", "Crossed_Fingers_Extra"},
        )
        pd.testing.assert_frame_equal(updated, loaded, check_dtype=False)

    def test_collection_adds_new_labels_without_dropping_existing_samples(self):
        existing = make_dataset(rows_per_class=1, sessions=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.csv"
            save_dataset(existing, path)
            added = add_samples("New_Gesture", [np.zeros(63)], "new-session", path)
            loaded = load_dataset(path)

        self.assertEqual(added, 1)
        self.assertEqual(len(loaded), len(existing) + 1)
        self.assertIn("New_Gesture", set(loaded["label"]))
        self.assertEqual(loaded.iloc[-1]["session_id"], "new-session")

    def test_bad_schema_is_rejected(self):
        result = validate_dataset_frame(pd.DataFrame({"label": ["Fist"], "f0": [1]}))
        self.assertTrue(result.issues)
        self.assertTrue(result.data.empty)


class ModelTests(unittest.TestCase):
    def test_grouped_training_saves_and_reloads_predictable_model(self):
        data = make_dataset(rows_per_class=4, sessions=4)
        result = train_random_forest(data, n_estimators=10, test_size=0.25)
        self.assertEqual(result["metadata"]["split_strategy"], "session_holdout")
        self.assertIsNotNone(result["metadata"]["evaluation"])

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "gesture_model.pkl"
            metadata_path = Path(directory) / "metadata.json"
            save_model_artifacts(
                result["model"],
                result["metadata"],
                model_path,
                metadata_path,
            )
            model = load_model(model_path)
            prediction = predict_features(model, data[FEATURE_COLUMNS].iloc[0].to_numpy())
            self.assertTrue(metadata_path.is_file())

        self.assertIn(prediction["label"], {"Open_Palm", "Fist", "Peace", "Unknown"})
        self.assertEqual(len(prediction["probabilities"]), 3)

    def test_legacy_rows_can_train_but_do_not_get_leakage_prone_metrics(self):
        data = make_dataset(rows_per_class=4, sessions=1).drop(columns="session_id")
        with self.assertRaisesRegex(ValueError, "Session-held-out evaluation is unavailable"):
            train_random_forest(data, n_estimators=10)

        result = train_random_forest(
            data,
            n_estimators=10,
            fit_without_evaluation=True,
        )
        self.assertIsNone(result["metadata"]["evaluation"])
        self.assertEqual(result["metadata"]["split_strategy"], "full_data_no_evaluation")

    def test_session_coverage_counts_distinct_nonempty_sessions_by_class(self):
        data = make_dataset(rows_per_class=2, sessions=2)
        data.loc[data["label"] == "Fist", "session_id"] = "only-fist-session"
        data.loc[data["label"] == "Peace", "session_id"] = None

        coverage = session_coverage(data)

        self.assertEqual(coverage["Open_Palm"], 2)
        self.assertEqual(coverage["Fist"], 1)
        self.assertEqual(coverage["Peace"], 0)


class FeatureTests(unittest.TestCase):
    def test_landmark_preprocessing_keeps_63_values_and_normalizes(self):
        landmarks = [
            type("Landmark", (), {"x": float(index), "y": 2.0, "z": -1.0})()
            for index in range(21)
        ]

        features = extract_features(landmarks)

        self.assertEqual(features.shape, (63,))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features[0:3].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(float(np.max(np.abs(features))), 1.0)


class CameraCleanupTests(unittest.TestCase):
    def test_camera_is_released_when_frame_read_fails(self):
        class FakeCapture:
            released = 0

            def isOpened(self):
                return True

            def read(self):
                return False, None

            def release(self):
                self.released += 1

        class FakeHands:
            closed = 0

            def close(self):
                self.closed += 1

        capture = FakeCapture()
        hands = FakeHands()
        cv2_module = SimpleNamespace(
            CAP_DSHOW=700,
            VideoCapture=lambda *_args: capture,
        )
        mp_module = SimpleNamespace(
            solutions=SimpleNamespace(
                hands=SimpleNamespace(Hands=lambda **_kwargs: hands),
                drawing_utils=object(),
            )
        )

        with patch.dict(sys.modules, {"cv2": cv2_module, "mediapipe": mp_module}):
            camera = HandCamera()
            self.assertEqual(camera.read(), (False, None, None))

        self.assertEqual(capture.released, 1)
        self.assertEqual(hands.closed, 1)


if __name__ == "__main__":
    unittest.main()
