# Model Card — Yield Prediction Baseline

## Version and provenance

- Model: Morgan fingerprint (2048 bits) + temperature/pressure/time features, Random Forest (100 trees, seed 42).
- Run: `experiments/yield-ord-full-local` (`run_id=1a9e07a1917248a69c3f0a77cc2b76a0`).
- Training data: ORD `ord-full-v1` fixed reservoir sample per split (10,000 valid yield measurements per split), revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0.
- Targets: yield values in [0, 100] percent, retaining measurement `details` metadata separately.

## Intended use

Research baseline for estimating reaction yield from reaction components and available condition fields.

## Metrics (fixed evaluation samples)

- Test (10,000 rows): MAE 21.11, RMSE 25.18, R² 0.187, Spearman 0.399.
- Validation (10,000 rows): MAE 21.19, RMSE 25.42, R² 0.164, Spearman 0.380.
- Tree ensemble 10%–90% interval on 10,000 test rows: coverage 63.5%, mean width 52.90 percentage points.
- Validation-calibrated interval scale 1.2538 (width scaling around point prediction) gives test 10%–90% coverage 80.34% with mean width 66.23 points.
- Constraint checks on test: 10,000 predictions checked, 0 violations (finite predictions/intervals within [0, 100]).
- Measurement groups: `CALCULATEDPERCENTYIELD` MAE 20.67, `PERCENTYIELD` MAE 20.05, `UPLC` MAE 24.04, `unknown` MAE 32.70 (group counts 4,271 / 4,451 / 957 / 316).
- Unified reports with bootstrap 95% CIs and 10,000 traceable prediction records per split: `experiments/yield-ord-full-local/report_validation.json`, `experiments/yield-ord-full-local/report_test.json`; analysis: `analysis.json`, `predictions.csv`.
- Advanced baseline: `HistGradientBoostingRegressor` in `experiments/yield-ord-full-local-hgb` (test MAE 20.77, R² 0.200, Spearman 0.393); see `model_cards/yield_advanced.md`.

## Known limitations and failure modes

- Mixes yield measurement definitions in one regression target; grouped metrics are reported, but a single unified label is not chemically interchangeable.
- Prediction intervals are approximate tree-quantile intervals, not calibrated coverage guarantees.
- Training uses a 10k-per-split reservoir sample; extreme errors and source-distribution shifts are present.
- Yield values from patent extraction and measured experiments have different evidence strength; source grouping is recorded but not used as a training weight yet.
