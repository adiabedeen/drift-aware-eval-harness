from __future__ import annotations
import numpy as np


def energy_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Computes two-sample 1D energy distance E|X-Y| - 0.5 E|X-X'| - 0.5 E|Y-Y'|."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    xy = np.mean(np.abs(x_arr[:, None] - y_arr[None, :]))
    xx = np.mean(np.abs(x_arr[:, None] - x_arr[None, :]))
    yy = np.mean(np.abs(y_arr[:, None] - y_arr[None, :]))
    return float(max(0.0, 2.0 * xy - xx - yy))


def detect_feature_drift(
    reference_scores: np.ndarray,
    window_scores: np.ndarray,
    threshold: float = 0.08,
) -> tuple[bool, float]:
    dist = energy_distance_1d(reference_scores, window_scores)
    return (dist > threshold), dist
