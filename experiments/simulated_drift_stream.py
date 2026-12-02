from __future__ import annotations
import numpy as np
from drift_monitor.calibration_tracker import SlidingCalibrationMonitor
from drift_monitor.covariate_shift import detect_feature_drift


def main() -> None:
    rng = np.random.default_rng(31)
    ref_difficulty = rng.beta(2.0, 4.0, size=250)
    monitor = SlidingCalibrationMonitor(window_size=120, ece_limit=0.07, risk_limit=0.12)

    # Phase 1: In-distribution stream; Phase 2: Sudden shift toward harder queries
    stream_diff = np.concatenate([rng.beta(2.0, 4.0, size=150), rng.beta(4.5, 2.0, size=150)])
    first_alert_step = None

    for step, diff in enumerate(stream_diff, start=1):
        # Surrogate stays overconfident despite true accuracy dropping under shift
        pred_conf = float(np.clip(0.92 - 0.15 * diff, 0.5, 0.99))
        true_prob = float(np.clip(0.94 - 0.45 * diff, 0.1, 0.99))
        monitor.update(pred_conf, float(rng.binomial(1, true_prob)))

        if step >= 120 and first_alert_step is None:
            status = monitor.evaluate()
            if status.recalibration_triggered:
                first_alert_step = step

    shifted_window = stream_diff[-120:]
    drifted, dist = detect_feature_drift(ref_difficulty, shifted_window, threshold=0.08)
    final_status = monitor.evaluate()

    print(f"Covariate drift detected: {drifted} (energy_distance={dist:.4f})")
    print(f"Calibration alert step:   {first_alert_step}")
    print(f"Final window status:      {final_status}")


if __name__ == "__main__":
    main()
