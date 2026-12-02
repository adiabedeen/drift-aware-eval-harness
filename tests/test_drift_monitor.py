import numpy as np
from drift_monitor import SlidingCalibrationMonitor, detect_feature_drift


def test_detects_shifted_distribution() -> None:
    rng = np.random.default_rng(5)
    ref = rng.normal(0.2, 0.05, size=100)
    shifted = rng.normal(0.7, 0.05, size=100)
    drifted, dist = detect_feature_drift(ref, shifted, threshold=0.1)
    assert drifted is True
    assert dist > 0.5


def test_calibration_monitor_triggers_on_overconfidence() -> None:
    mon = SlidingCalibrationMonitor(window_size=80, ece_limit=0.05, risk_limit=0.10)
    for _ in range(80):
        mon.update(confidence=0.95, is_correct=0.50)
    status = mon.evaluate()
    assert status.recalibration_triggered is True
    assert status.ece > 0.40
