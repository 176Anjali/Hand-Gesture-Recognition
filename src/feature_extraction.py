from __future__ import annotations

import numpy as np


FEATURE_COUNT = 63


def extract_features(hand_landmarks) -> np.ndarray:
    """Return the same wrist-relative, scale-normalized 63 values used by legacy scripts."""
    landmarks = getattr(hand_landmarks, "landmark", hand_landmarks)
    points = np.asarray(
        [[landmark.x, landmark.y, landmark.z] for landmark in landmarks],
        dtype=np.float32,
    )
    if points.shape != (21, 3):
        raise ValueError(f"Expected 21 hand landmarks, got shape {points.shape}.")

    points -= points[0]
    scale = np.max(np.abs(points))
    if scale > 0:
        points /= scale
    return points.reshape(FEATURE_COUNT)
