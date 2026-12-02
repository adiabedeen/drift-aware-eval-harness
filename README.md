# drift-aware-eval-harness

Online covariate-shift and calibration-drift monitor for production LLM pipelines. Combines two-sample energy distance on query difficulty/embedding features with sliding-window Expected Calibration Error (ECE) tracking to trigger automatic threshold recalibration.

## Quickstart
```bash
pip install -e ".[dev]"
pytest -v
python experiments/simulated_drift_stream.py
```
