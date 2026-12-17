# Model Card — Condition Recommendation Advanced Baseline (HistGradientBoosting)

## Version and provenance

- Model: per-label `HistGradientBoostingClassifier` for solvents and reagents/catalysts, `HistGradientBoostingRegressor` for temperature and time (80 iterations, learning rate 0.08, 15 leaves, max_features 0.5).
- Run: `experiments/condition-pfizer-hte-local-hgb` (`run_id=59ecb4e118f64ebfb0286a9798210010`).
- Data: ORD Pfizer 39k HTE dataset (`ord_dataset-d92976309c3a48a3a64a4cf5e7048086`), 20,000-record reservoir sample with the same substrate+product split as the condition baseline: train 15,761 / validation 2,133 / test 2,106.
- Features: 1024-bit Morgan fingerprints of reactant-role substrates and target product only; input excludes solvents/reagents/catalysts.
- Labels: top-10 solvents and top-10 reagents/catalysts (minimum count 20 in train), temperature (°C), time (h).

## Metrics (test split)

| Task | Metric | Random Forest baseline | HistGradientBoosting |
|---|---|---:|---:|
| Solvent | micro-F1 / macro-F1 | 0.102 / 0.106 | 0.091 / 0.096 |
| Solvent | Top-5 hit (95% CI) | 0.637 | 0.622 [0.600, 0.641] |
| Solvent | probability ECE before → after Platt | - | 0.043 → 0.013 |
| Reagent/catalyst | micro-F1 / macro-F1 | 0.040 / 0.042 | 0.274 / 0.173 |
| Reagent/catalyst | Top-5 hit (95% CI) | 0.349 | 0.334 [0.312, 0.353] |
| Reagent/catalyst | probability ECE before → after Platt | - | 0.032 → 0.025 |
| Temperature | MAE / R² | 22.38°C / 0.353 | 22.63°C / 0.364 |
| Time | MAE / R² | 0.431 h / 0.000 | 0.602 h / 0.000 |

- Constraint checks on test: 2,106 checked, 0 violations.
- Unified reports: `experiments/condition-pfizer-hte-local-hgb/report_validation.json`, `report_test.json`.
- Platt calibration uses validation split probabilities only; test metrics are reported before and after calibration.

## Intended use and limitations

- Advanced baseline comparison for condition recommendation; single-dataset (Pfizer HTE), top-10 label truncation.
- Solvent Top-5 and temperature/time performance remain close to the RF baseline; catalyst/reagent micro-F1 improves but top-5 hit does not.
- Predictions are research candidates and require chemistry review before any experiment.
