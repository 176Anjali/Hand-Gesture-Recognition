from __future__ import annotations

import numpy as np

from src.data_manager import FEATURE_COLUMNS


def predict_features(model, features, confidence_threshold: float = 0.5) -> dict:
    vector = np.asarray(features, dtype=np.float32).reshape(-1)
    if vector.shape != (len(FEATURE_COLUMNS),):
        raise ValueError(f"Prediction requires exactly {len(FEATURE_COLUMNS)} features.")
    if not np.isfinite(vector).all():
        raise ValueError("Prediction features must contain only finite numbers.")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    probabilities = model.predict_proba(vector.reshape(1, -1))[0]
    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])
    predicted = str(model.classes_[best_index])
    return {
        "label": predicted if confidence >= confidence_threshold else "Unknown",
        "candidate": predicted,
        "confidence": confidence,
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        },
    }
