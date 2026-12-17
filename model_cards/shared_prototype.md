# Model Card — Shared Multi-Task Chemistry Prototype

## Version and provenance

- Model: `SharedChemistryModel` with SMILES Transformer encoder, molecular graph message-passing encoder, condition encoder, cross-attention fusion, and four task heads.
- Smoke run: `experiments/multitask-smoke-v1` (`run_id=69f4451b27864132a5ba64b8331099c8`), synthetic batches only.
- Configuration: `d_model=128`, layers 2, heads 4, 1,197,992 parameters; BF16 autocast and gradient accumulation 2; RTX 5060 Laptop GPU.

## Intended use

Architecture and interface validation for a shared chemistry representation feeding product, condition, yield, and discovery heads. Not a trained production model.

## Smoke results

- Product, condition, yield, and discovery losses all finite.
- Checkpoint save/load roundtrip max absolute difference `5.96e-8`.
- 9 sequence/batch configurations measured peak reserved GPU memory 100–318 MiB (seq lengths 32/64/128, batch sizes 8/16/32).
- Artifacts: `experiments/multitask-smoke-v1/metrics.json`, `reports/architecture_v1.md`.

## Real-data single-head experiments

`src/chem_ai/training/foundation_real.py` trains one head at a time on real ORD data (about 1.24M parameters, 2 layers, d_model=128, BF16, RTX 5060 Laptop 8GB):

- Product head (`experiments/shared-product-ord-v1/`): ORD 20,000/split reservoir, 4 epochs; validation loss 1.270 → 1.190 (best epoch 2), then worsened; 100 test generations: 13% valid, Top-1 0/100; peak reserved 290 MiB.
- Condition head (`experiments/shared-condition-ord-v1/`): Pfizer HTE 30,683/4,148/4,052, 6 epochs; validation loss 0.412 → 0.389; test micro-F1 0.241 / macro-F1 0.193 at validation-selected threshold 0.2; solvent Top-5 0.728, catalyst/reagent Top-5 0.844; temperature MAE 27.08°C (R² -0.034), time MAE 0.588 h; peak reserved 194 MiB.
- Yield head (`experiments/shared-yield-ord-v1/`): ORD 20,000/2,000/2,000 yield measurements, 8 epochs; validation loss 0.107 → 0.099; test MAE 22.45, RMSE 26.33, R² 0.112, Spearman 0.339, 10%–90% interval coverage 77.1%; peak reserved 342 MiB.

## Known limitations and failure modes

- The real-data runs validate convergence of individual heads only; product generation accuracy is very low, condition numeric regression is close to a constant predictor, and yield performance is slightly below the Morgan + Random Forest baseline.
- Condition head loads all available HTE records while the condition baseline used a 20,000-record reservoir sample; their metrics are not directly comparable.
- Does not establish 300M–1B foundation model performance; planned scale requires cloud GPU training and strict evaluation.
- No multi-modal pretraining losses, text encoder, calibration, or OOD integration are implemented yet.
