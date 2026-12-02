from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MonitorStatus:
    window_size: int
    ece: float
    empirical_risk: float
    recalibration_triggered: bool


class SlidingCalibrationMonitor:
    """Tracks rolling Expected Calibration Error (ECE) and empirical risk bounds."""

    def __init__(
        self,
        window_size: int = 200,
        ece_limit: float = 0.08,
        risk_limit: float = 0.10,
        n_bins: int = 10,
    ) -> None:
        self.window_size = window_size
        self.ece_limit = ece_limit
        self.risk_limit = risk_limit
        self.n_bins = n_bins
        self._confidences: deque[float] = deque(maxlen=window_size)
        self._correctness: deque[float] = deque(maxlen=window_size)

    def update(self, confidence: float, is_correct: float) -> None:
        self._confidences.append(float(np.clip(confidence, 0.0, 1.0)))
        self._correctness.append(float(np.clip(is_correct, 0.0, 1.0)))

    def evaluate(self) -> MonitorStatus:
        n = len(self._confidences)
        if n == 0:
            return MonitorStatus(0, 0.0, 0.0, False)

        confs = np.asarray(self._confidences)
        accs = np.asarray(self._correctness)
        bins = np.linspace(0.0, 1.0, self.n_bins + 1)
        ece = 0.0

        for idx in range(self.n_bins):
            lo, hi = bins[idx], bins[idx + 1]
            mask = (confs >= lo) & (confs <= hi if idx == self.n_bins - 1 else confs < hi)
            if np.any(mask):
                ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))

        emp_risk = 1.0 - float(np.mean(accs))
        triggered = (n >= max(20, self.window_size // 4)) and (
            ece > self.ece_limit or emp_risk > self.risk_limit
        )
        return MonitorStatus(
            window_size=n,
            ece=float(ece),
            empirical_risk=emp_risk,
            recalibration_triggered=triggered,
        )
