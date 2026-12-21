# Model Card — Single-Step Retrosynthesis v4 (44M, ChEMBL Pretraining + ORD/USPTO)

## Version and provenance

- Model: character-level SMILES encoder-decoder Transformer (`ProductTransformer`), 44,377,159 parameters, width 512, 6 encoder/decoder layers, 8 heads, Pre-LN (`norm_first=True`), max source 128, max target 192, vocabulary 71 tokens.
- Checkpoint: `experiments/retro-ord-uspto-pretrain-v2/best.pt` (fine-tuning epoch 6).
- Pretraining run: `experiments/molecule-pretrain-44m-v1` (`run_id=b05b62f0aea24cd5804881081b7f27db`, epoch 3).
- Fine-tuning runs: `experiments/retro-ord-uspto-pretrain-v1` (`run_id=466bd93c477c47a18acdadd11b05dc04`, epochs 1-4) and `experiments/retro-ord-uspto-pretrain-v2` (`run_id=b54ddaece5cf4325aa8e0bef5ccdb9d0`, epochs 5-6).
- Pretraining data: `data/splits/molecules-chembl-v1`, derived from ChEMBL 37 `chembl_37_chemreps.txt.gz` (CC-BY-SA-3.0; attribution required by ChEMBL).
  - 2,668,711 unique canonical SMILES with length <= 126 (2,135,102 train / 266,725 validation / 266,884 test); 131,130 molecules overlapping ORD validation/test products or reactant fragments were excluded to avoid downstream evaluation leakage.
  - Rejections: 97,819 over length, 15 invalid SMILES, 144 duplicate SMILES.
- Fine-tuning data: `data/splits/ord-uspto-retro-v1`.
  - ORD base: `data/splits/ord-retro-v3` train 1,012,101 / validation 60,080 / test 58,828.
  - USPTO Lowe Figshare article 5104873: added 420,912 unique training rows (USPTO grants 80,056 + applications 340,856) after organic-reactant curation, single-component product filtering, deduplication, and exclusion of products/source groups present in ORD validation/test.
  - Final splits: train 1,433,013 / validation 60,080 / test 58,828; source-group leakage 0; cross-split product overlap 0. Validation/test are byte-identical to the ORD v3 benchmark for direct comparison.
  - USPTO Lowe license metadata in Figshare is still null; the project owner confirmed local research use on 2026-12-20. Redistribution still requires license review. ORD is CC-BY-SA-4.0.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU 8GB, BF16 autocast, batch 48 for fine-tuning, batch 64 for pretraining, AdamW, gradient clipping 1.0.

## Molecular pretraining

- Objective: masked SMILES denoising autoencoder — 15% of internal character tokens are replaced with `<unk>` and the model reconstructs the canonical SMILES.
- 3 epochs over all 2,135,102 ChEMBL training molecules; lr=3e-4, 1000-step linear warmup + cosine decay to 10%, length-bucketed batches. Throughput ~900 molecules/s; 7,147 s (~2.0 h).
- Validation loss: 0.0456 → 0.0246 → 0.0202; test loss 0.0205. Peak allocated 3,329.2 MiB / reserved 4,174.0 MiB.
- Artifacts: `experiments/molecule-pretrain-44m-v1/{run.json,epochs.jsonl,metrics.json}`; the `best.pt` and `init.pt` weight files were removed during the final workspace weight cleanup (the default retrosynthesis checkpoint is retained).

## Retrosynthesis fine-tuning

- Stage 1: 4 epochs over the full 1,433,013-row train split from the pretraining `init.pt`; lr=3e-4, 500-step warmup + cosine decay, vocab size 71. Validation loss: 0.1806 → 0.1527 → 0.1387 → 0.1338.
- Stage 2: 2 resumed epochs with lr=5e-5, 200-step warmup + cosine decay. Validation loss: 0.1317 → 0.1308.
- Training-loop greedy test on first 500 rows: loss 0.1233, structure validity 496/500 (99.2%), Top-1 exact 60/500 (12.0%).
- Fine-tuning took 20,237 s (~5.62 h, ~429 examples/s); peak allocated 3,226.1 MiB / reserved 3,576.0 MiB.
- Artifacts: `experiments/retro-ord-uspto-pretrain-v2/{best.pt,run.json,epochs.jsonl,epochs_full.jsonl,metrics.json,training_summary.json}` plus the stage-1 directory `experiments/retro-ord-uspto-pretrain-v1/` (stage-1 weight removed during cleanup; metrics, run and epochs retained).

## Evaluation

Beam-5, 100 validation / 100 test rows on the unchanged ORD benchmark (`experiments/retro-ord-uspto-pretrain-v2/retro_evaluation.json`; reports `report_retro_{validation,test}.json`):

| Split | Valid structure | Top-1 exact | Top-5 exact | Top-1 fragment recall | Top-5 fragment recall | Self-included |
|---|---:|---:|---:|---:|---:|---:|
| validation | 100/100（100%） | 17/100（17%） | 29/100（29%） | 0.365 | 0.512 | 0% |
| test | 99/100（99%） | 13/100（13%） | 28/100（28%） | 0.238 | 0.438 | 1% |

Comparison with the previous default (`experiments/retro-ord-v3`, 44M ORD-only epoch 10):

- Validation loss: 0.1474 → 0.1308; validation beam-5 Top-1 13% → 17%, Top-5 25% → 29%, Top-5 fragment recall 46.1% → 51.2%.
- Test beam-5 Top-5 26% → 28%, Top-5 fragment recall 40.0% → 43.8%; test beam-5 Top-1 is 16% → 13% on the 100-row sample (small-sample fluctuation), while the 500-row greedy test Top-1 improves 11.2% → 12.0% and validity 98.6% → 99.2%.
- OOD/refusal artifacts: `experiments/retro-ord-uspto-pretrain-v2/ood_detector/` (Tanimoto threshold 0.2115, alpha 0.05), `refusal_policy.json` (min mean token log-prob -0.1014, 90% coverage, 99 calibration points), `confidence_calibration.json`. On 100 validation rows: valid 99%, refused 14%. Predictions containing the target product itself remain refused via `input_product_in_reactants`.
- Unified reports: `report_retro_{validation,test}.json` (beam-5), `retro_evaluation.json`.

## Condition suggestions and template candidates

- `experiments/condition-retro-v1/condition_model.joblib` (copied into `experiments/retro-ord-uspto-pretrain-v2/`) predicts solvents, reagents/catalysts, temperature, and time from product + candidate reactants (Morgan fingerprints, 1024 bits each). Every valid candidate gets its own condition block in the WebUI; top-level `conditions` keeps the top-candidate copy for API compatibility.
- Template candidates for ester/amide hydrolysis remain prepended (`source="template"`) before model candidates (`source="model"`).

## Usage

```bash
# CLI inference (template candidates + per-candidate conditions)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-uspto-pretrain-v2/best.pt \
  --input "CC(=O)Oc1ccccc1" --beam-size 5 --device cuda

# WebUI (default checkpoint is experiments/retro-ord-uspto-pretrain-v2/best.pt)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.serving.webui \
  --checkpoint experiments/retro-ord-uspto-pretrain-v2/best.pt --device cuda --port 8765
```

For input `CC(=O)Oc1ccccc1` the top candidate remains template `CC(=O)O.Oc1ccccc1` (acetic acid + phenol), followed by model candidate `CC(=O)OC(C)=O.Oc1ccccc1`.

## Known limitations and failure modes

- Beam-5 test Top-1 exact recovery is 13% (Top-5 28%) on the fixed 100-row ORD benchmark; this is a research baseline, not a reliable synthesis planner.
- Validation/test evaluation sets are ORD-only; USPTO-derived gains are not separately benchmarked on a held-out USPTO split because all usable USPTO rows are added to training after removing ORD-evaluation overlaps.
- Template coverage is limited to acyclic ester and amide hydrolysis.
- Condition prediction remains a data-driven ORD statistical suggestion, weak for time, and requires chemistry review; no experimental validation has been performed.
