# Model Card — Product Prediction (149M Local Model)

## Version and provenance

- Model: char-level SMILES encoder-decoder Transformer, 149,260,869 parameters (`ProductTransformer`, width 768, 9 encoder/decoder layers, 12 heads, Pre-LN).
- Final checkpoint: `experiments/product-ord-full-150m-resume2/best.pt` (`run_id=add44e44c9b542558995b95232ab53cf`, epoch 10); this weight file (~597MB) was removed during the workspace weight cleanup, while `metrics.json`, `evaluation.json`, `run.json` and logs are retained. The current default local retrosynthesis weight is `experiments/retro-ord-uspto-pretrain-v2/best.pt` (44M retrosynthesis model, see `model_cards/retro_v4.md`); the previous ORD-only 44M weight remains at `experiments/retro-ord-v3/best.pt`.
- Training lineage:
  1. `experiments/product-ord-full-150m` — 100k reservoir sample, epochs 1–5, lr=3e-4, 500-step warmup + cosine; validation loss 0.5012 at epoch 5.
  2. `experiments/product-ord-full-150m-resume1` — resumed from epoch 5 on the full 982,307-row train split, lr=2e-4, 500-step warmup + cosine; completed epochs 6–8 (validation loss 0.4426 → 0.3721 → 0.2470), interrupted during epoch 9.
  3. `experiments/product-ord-full-150m-resume2` — resumed from epoch 8 on the full train split, lr=1e-4, 200-step warmup + cosine; completed epochs 9–10 (validation loss 0.1768 → 0.1477).
- Training data: ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, `ord-full-v1` split (train 982,307 / validation 60,863 / test 58,563); CC-BY-SA-4.0.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU (8GB), BF16 autocast, batch=24, AdamW, gradient clipping 1.0. Peak allocated 5,379.7 MiB / reserved 5,700.0 MiB in the final stage. Total training time across the three stages was about 13.9 hours (interrupted partial epoch excluded).

## Intended use

Research model for single-product, single-step reaction outcome prediction from canonical reactant/agent/product strings. Inputs and outputs are SMILES strings. It is the strongest local product-prediction baseline in this repository and is not an experimentally validated synthesis planner.

## Metrics

Fixed reservoir-sample evaluation (`experiments/product-ord-full-150m-resume2/evaluation.json`, seed 42, 500 validation / 500 test rows, same sampling protocol as the 1.46M baseline, greedy decoding):

| split | loss | structure validity | Top-1 exact |
|---|---:|---:|---:|
| validation | 0.1644 | 494/500（98.8%） | 146/500（29.2%） |
| test | 0.1636 | 490/500（98.0%） | 154/500（30.8%） |

- Per-epoch validation loss on the 5,000-row validation subset during full-data training: epoch 6 0.4426 → epoch 7 0.3721 → epoch 8 0.2470 → epoch 9 0.1768 → epoch 10 0.1477.
- Training-loop evaluation (`experiments/product-ord-full-150m-resume2/metrics.json`, first 500 test rows): loss 0.2388, validity 494/500 (98.8%), Top-1 81/500 (16.2%).
- Evaluation peak memory: allocated 923.2 MiB, reserved 1,640.0 MiB.
- Artifacts: `experiments/product-ord-full-150m-resume2/{run.json,epochs.jsonl,metrics.json,evaluation.json}` (weights cleaned); logs `experiments/product-ord-full-150m-resume2.log` and `experiments/product-ord-full-150m-resume1.log`.

## Comparison

Same fixed 500-row evaluation protocol:

| model | validation loss | test loss | test validity | test Top-1 |
|---|---:|---:|---:|---:|
| 1.46M baseline (100k, 10 epochs) | 0.6483 | 0.6369 | 355/500（71.0%） | 1/500（0.2%） |
| 149M epoch 5 (100k, 5 epochs) | 0.5406 | 0.5419 | 460/500（92.0%） | 4/500（0.8%） |
| 149M epoch 10 (100k + full data, 10 epochs) | 0.1644 | 0.1636 | 490/500（98.0%） | 154/500（30.8%） |

## Training stability notes

- The first attempt (same 149M architecture with default Post-LN, no warmup, lr 3e-4 on the 100k sample) collapsed to a near-constant output distribution: validation loss stuck at ~2.52, greedy generation emitted repeated `c` characters and 0/500 valid structures. The failed run is preserved at `experiments/product-ord-full-150m-postnorm-collapsed/`.
- A short 250-step comparison confirmed Pre-LN (`norm_first=True`) with warmup and cosine decay restores normal learning; the training script supports `--norm-first`, `--warmup-steps`, `--lr-schedule`, `--min-lr-ratio`, `--validation-examples`, `--resume`, and compact row loading for full-split training within 16GB system RAM.
- Full-data continuation uses the vocabulary built from the 100k sample (69 tokens); the rare full-split characters `D`, `X`, `y` are encoded as UNK.

## Known limitations and failure modes

- Test Top-1 exact product accuracy is 30.8% on the fixed 500-row sample; about 69% of products are still wrong or structurally invalid, and high structural validity (98.0%) mostly reflects learned SMILES syntax.
- Evaluation uses the random `ord-full-v1` split only; scaffold/source/temporal robustness has not been measured for this checkpoint.
- Multi-product, stereochemistry, and atom-mapping diagnostics have not been run for this checkpoint; beam search / Top-k has not been evaluated.
- No OOD detector, refusal policy, or unified `report_{validation,test}.json` has been calibrated for this checkpoint.
- Retrospective research baseline; not validated experimentally and not for laboratory procedures or claims of discovered reactions.

## Reproduction

Stage 1 (100k sample, 5 epochs):

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --data data/splits/ord-full-v1 \
  --output experiments/product-ord-full-150m --device cuda \
  --epochs 5 --batch-size 24 --width 768 --layers 9 --heads 12 \
  --learning-rate 0.0003 --max-examples 100000 --validation-examples 5000 \
  --eval-examples 500 --report-examples 0 \
  --norm-first --warmup-steps 500 --lr-schedule cosine --min-lr-ratio 0.1
```

Stage 2 (full split, epochs 6–8):

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --resume experiments/product-ord-full-150m/best.pt \
  --data data/splits/ord-full-v1 --max-examples 0 \
  --output experiments/product-ord-full-150m-resume1 --device cuda \
  --epochs 3 --batch-size 24 --learning-rate 0.0002 \
  --validation-examples 5000 --eval-examples 500 --report-examples 0 \
  --warmup-steps 500 --lr-schedule cosine --min-lr-ratio 0.1
```

Stage 3 (full split, epochs 9–10):

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --resume experiments/product-ord-full-150m-resume1/best.pt \
  --data data/splits/ord-full-v1 --max-examples 0 \
  --output experiments/product-ord-full-150m-resume2 --device cuda \
  --epochs 2 --batch-size 24 --learning-rate 0.0001 \
  --validation-examples 5000 --eval-examples 500 --report-examples 0 \
  --warmup-steps 200 --lr-schedule cosine --min-lr-ratio 0.1
```

Fixed-sample evaluation for the baseline comparison:

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --checkpoint experiments/product-ord-full-150m-resume2/best.pt \
  --data data/splits/ord-full-v1 --max-examples 500 --batch-size 32 \
  --report-examples 0 --output experiments/product-ord-full-150m-resume2 --device cuda
```

Inference:

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --checkpoint experiments/product-ord-full-150m-resume2/best.pt \
  --input 'CC(=O)Oc1ccccc1C(=O)O' --device cuda
```
