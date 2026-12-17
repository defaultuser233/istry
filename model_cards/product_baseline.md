# Model Card — Product Prediction Baseline

## Version and provenance

- Model: char-level SMILES encoder-decoder Transformer, ~1.46M parameters (`ProductTransformer`).
- Run: `experiments/product-ord-full-local` (`run_id=d383fcec58f145c2bd91317b4cbf6abb`, epoch 10).
- Training data: ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, `ord-full-v1` train split, reservoir sample 100,000 rows; CC-BY-SA-4.0.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU, BF16 autocast.

## Intended use

Research baseline for single-product, single-step reaction outcome prediction from canonical reactant/agent/product strings. Inputs and outputs are SMILES strings.

## Metrics (fixed evaluation samples)

- Validation: 500 rows, greedy loss 0.6483, structure validity 76.6%, Top-1 0/500.
- Test: 500 rows, greedy loss 0.6369, structure validity 71.0% (355/500), Top-1 0.2% (1/500).
- Beam-5: 100 validation rows validity 94%, Top-5 0/100; 100 test rows validity 96%, Top-5 2/100 (2%).
- Evaluation artifact: `experiments/product-ord-full-local/evaluation.json`; beam artifact: `experiments/product-ord-full-local-beam5/evaluation.json`.
- Unified evaluation reports with bootstrap 95% CIs, grouped source-dataset metrics and 500 traceable prediction records per split: `experiments/product-ord-full-local/report_test.json` and `report_validation.json` (test valid rate 0.710, 95% CI [0.670, 0.747]; Top-1 0.002, 95% CI [0.000, 0.006]).
- OOD/refusal artifacts: `experiments/product-ord-full-local/ood_detector/` (Tanimoto reference from 2,000 training inputs, threshold 0.2430 at alpha 0.05), `refusal_policy.json` (min mean token log-probability -0.4750 calibrated for 90% confidence coverage), `confidence_calibration.json`. On 500 validation rows the policy refused 34.4% (172/500; invalid structure 117 + low confidence/OOD).
- Product diagnostics (`experiments/product-ord-full-local/product_diagnostics.json`): multi-component truth 48/500, predicted multi-component 1/500; truth stereochemistry 131/500, stereo subset valid 82/131, connectivity match 1/131; failure categories: exact 1, stereo mismatch 0, multi-component prediction 1, wrong connectivity 353, invalid structure 145; dataset rejected 45,650 multi/ambiguous-product reactions.
- Split comparison protocol and results: `reports/split_comparison_v1.md`.

## Known limitations and failure modes

- Product accuracy is near zero on the sampled test set; outputs are frequently invalid or chemically incorrect.
- Trained on a 100k subsample of raw-message-filtered records, not the full 982k training split.
- Multi-product and stereochemistry-focused evaluation are not implemented; cross-source and scaffold test metrics are not reported here.
- It is a retrospective predictor, not an experimentally validated synthesis planner. Do not use for laboratory procedures or claims of discovered reactions.

## Data and training notes

- Raw ORD corpus is retained; normalization v3 removes atom map numbers, groups input components canonically, and isolates cross-split inputs by source group.
- Evaluation samples are reservoir samples with fixed seed 42; metrics are sample estimates rather than full-test-set measurements.
