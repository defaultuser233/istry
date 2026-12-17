# Model Card — Condition Recommendation Baseline

## Version and provenance

- Model: MultiOutput Random Forest (50 trees) for solvent and reagent/catalyst multi-label prediction plus temperature/time regression.
- Run: `experiments/condition-pfizer-hte-local` (`run_id=63cb087ad85b4af597fb69fecac72c0e`).
- Data: ORD Pfizer 39k HTE dataset (`ord_dataset-d92976309c3a48a3a64a4cf5e7048086`), 38,883 accepted condition examples; revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0.
- Split: grouped by substrate+product reaction pair, seed 42: train 15,761 / validation 2,133 / test 2,106 loaded examples.
- Features: 1024-bit Morgan fingerprints of reactant-role substrates and target product only; held-out solvents/reagents/catalysts excluded from features.

## Intended use

Research baseline for choosing solvents and reagent/catalyst labels and estimating temperature (°C) and reaction time (h) for a given substrate-product pair.

## Metrics (fixed evaluation samples)

- Test solvent: 2,095 rows with labels; micro-F1 0.102, macro-F1 0.106, Top-5 hit 0.637.
- Test reagent/catalyst: 2,062 rows with labels; micro-F1 0.040, macro-F1 0.042, Top-5 hit 0.349.
- Test temperature: count 2,106, MAE 22.38°C, R² 0.353.
- Test time: count 2,106, MAE 0.431 h, R² 0.000.
- Bootstrap 95% CIs for Top-5 hits and numeric errors are stored in unified reports `experiments/condition-pfizer-hte-local/report_validation.json` and `report_test.json` (with per-row candidates and truth).
- Probability calibration (Platt on validation): test solvent ECE 0.0274 → 0.0188; reagent/catalyst ECE 0.0172 → 0.0200 (slight degradation on this split).
- Constraint checks on test: 2,106 rows checked, 0 violations.
- Artifacts: `experiments/condition-pfizer-hte-local/metrics.json`, `report_*.json` and model joblib files.
- Advanced baseline: HistGradientBoosting in `experiments/condition-pfizer-hte-local-hgb` (`run_id=59ecb4e118f64ebfb0286a9798210010`); see `model_cards/condition_advanced.md`.

## Known limitations and failure modes

- Single-dataset baseline with top-10 label truncation; poor single-label generalization and weak reagent/catalyst F1.
- Constant-condition datasets (for example AIChemEco DMF/25°C/2h) are not useful evaluation targets for condition ranking.
- Not a validated experimental procedure; no safety review, constraint satisfaction, or NDCG/recommendation calibration is implemented.
- Non-finite time labels present in source data are excluded from numeric training.
