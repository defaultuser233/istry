# Model Card — Reaction Candidate Discovery Baseline

## Version and provenance

- Run: `experiments/discovery-ord-full-local` (`run_id=cab46e7f4d1244a79dae5f2d82865b7e`).
- Data: ORD `ord-full-v1` revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0; fixed sample 3,000 training reactions and 10 test queries (seed 42).
- Candidate generators: nearest-neighbor reaction template retrieval (Morgan Tanimoto) and product Transformer beam-3 (`experiments/product-ord-full-local/best.pt`, weight removed during cleanup; reports retained).

## Intended use and screening protocol

Generate, rank, and export candidate products for chemistry-expert review. Each row records:
- `generation_status` (`model_generated` or `retrieval_generated`),
- `review_status` (`pending`),
- `experiment_status` (`not_tested`),
- novelty score (`1 - max Tanimoto to training products`), nearest-neighbor similarity, RDKit validity, element/charge/duplicate constraint checks.

## Metrics (fixed 10-query sample)

- 76 deduplicated candidates reviewed; 4 invalid model-generated candidates rejected before queueing.
- Valid structure rate 100% (95% CI [1.000, 1.000]); basic chemistry constraint pass rate 80.3% (95% CI [0.711, 0.895]); novel candidate rate 34.2% (95% CI [0.250, 0.461]); mean pairwise product diversity 0.211; mean nearest-training similarity 0.358.
- OOD/confidence screening: input OOD threshold 0.2519 (alpha 0.05), candidate product OOD threshold 0.2381; 19/76 candidates (25.0%, 95% CI [0.151, 0.355]) flagged `low_confidence` when query input is OOD or constraint check fails. Review queue records `input_ood_score`, `input_ood`, `candidate_ood_score`, `low_confidence`, `refusal_reasons`.
- Accepting a flagged candidate through `chem-ai-review` requires an explicit `--override-low-confidence` after manual chemistry review.
- Artifacts: `experiments/discovery-ord-full-local/metrics.json`, `review_queue.csv`, `report_test.json` (unified evaluation report with bootstrap CIs and prediction records).

## Known limitations and failure modes

- "Novel" is a computational fingerprint-distance flag, not evidence of an experimentally feasible or genuinely new reaction.
- Test sample is only 10 queries; metrics are not population estimates.
- No active-learning loop, chemist review completion, or experimental validation has occurred.
- Candidate constraints are basic heuristics; models may generate structurally valid but chemically implausible molecules.
