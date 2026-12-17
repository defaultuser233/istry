# Model Card — Yield Prediction Advanced Baseline (HistGradientBoosting)

## Version and provenance

- Model: `HistGradientBoostingRegressor` (200 iterations, learning rate 0.05, 31 leaves, max_features 0.5, l2 regularization 1.0).
- Run: `experiments/yield-ord-full-local-hgb` (`run_id=7ec7696256484b66b6db2c32f2d78fb4`).
- Data: ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, `ord-full-v1`, fixed reservoir sample up to 10,000 valid yield measurements per split (train/validation/test), same features and splits as the Random Forest baseline.
- Features: 2048-bit Morgan fingerprint of input+product concatenated with temperature (°C), pressure (bar), reaction time (seconds) and missingness flags.
- Target: percent yield in [0, 100], predictions clipped to that range.

## Metrics (fixed evaluation samples)

| Split | MAE | RMSE | R² | Spearman | 95% CI for MAE |
|---|---:|---:|---:|---:|---|
| validation | 20.86 | 25.17 | 0.180 | 0.384 | see `metrics.json` |
| test | 20.77 | 24.98 | 0.200 | 0.393 | [20.50, 21.02] |

- Unified reports: `experiments/yield-ord-full-local-hgb/report_validation.json`, `report_test.json` (10,000 prediction records each).
- Constraint checks on test: 10,000 checked, 0 violations (finite and within [0, 100]).

## Intended use and limitations

- Research baseline comparing a gradient-boosting regressor against Morgan + Random Forest (test MAE 21.11, R² 0.187, Spearman 0.399).
- Does not provide calibrated prediction intervals; see the Random Forest baseline and `evaluation/yield_analysis.py` for tree-interval calibration.
- Labels mix yield measurement types; do not treat the point prediction as a separation yield for a specific protocol.
- Not validated for laboratory decision-making.
