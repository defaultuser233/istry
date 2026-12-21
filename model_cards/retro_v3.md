# Model Card — Single-Step Retrosynthesis v3 (44M, Full ORD)

> Superseded by `model_cards/retro_v4.md` (ChEMBL molecular pretraining + ORD/USPTO fine-tuning).

## Version and provenance

- Model: character-level SMILES encoder-decoder Transformer (`ProductTransformer`), 44,374,084 parameters, width 512, 6 encoder/decoder layers, 8 heads, Pre-LN (`norm_first=True`), max source 128, max target 192.
- Run: `experiments/retro-ord-v3` (final checkpoint epoch 10; initial 4-epoch run `run_id=95576ad487b247f0879567c3482ed943`, resumed in `experiments/retro-ord-v3-resume1/2/3/` with run IDs `669c98e46a2d4ead9640ce19a38e0188`, `f7a14c03eb184bfea9552ce6a6d2d41e`, `a37ff8511c4349319f4912920fa5a243`).
- Data: `data/splits/ord-retro-v3`, derived from ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0.
  - Built from all 94 ORD source files: 2,429,275 raw reactions scanned; 2,360,657 pairs accepted before splitting; raw retro-v3 splits 1,123,567 / 62,563 / 61,125.
  - Curated with `--keep-common-reactants`: organic fragments only (carbon, ≥2 heavy atoms), at most 4 reactants; common organic compounds listed as ORD REACTANT (including acetic acid `CC(=O)O`, methanol, ethanol) are retained rather than globally excluded.
  - Final splits: train 1,012,101 / validation 60,080 / test 58,828; source-group leakage 0; cross-split product overlap 0; 719,242 rows carry condition variants.
- Input: single canonical product SMILES. Target: canonical sorted dot-separated curated organic reactant SMILES.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU 8GB, BF16 autocast, batch 48, AdamW, gradient clipping 1.0. Initial 4 epochs: peak allocated 3,215.0 MiB / reserved 4,452.0 MiB, 9,556.6 s (~2.65 h, 427 examples/s). Resumed 6 epochs: peak allocated 3,202.7 MiB / reserved 3,574.0 MiB, 4,776.4 + 4,775.6 + 4,779.2 s (~3.98 h, ~437 examples/s). Total ~6.64 h.

## Training

- Stage 1: 4 epochs on the full 1,012,101-row train split, lr=3e-4, 500-step linear warmup + cosine decay to 10%.
- Stage 2: resumed 6 epochs in three 2-epoch chunks (`resume1/2/3`), each starting from the previous stage's best checkpoint with lr=1e-4, 200-step linear warmup + cosine decay to 10%. Validation loss dips slightly at epochs 7 and 9 after the cyclic learning-rate restart.
- Validation loss (5,000-row subset, epochs 1-10): 0.3254 → 0.2219 → 0.1859 → 0.1688 → 0.1648 → 0.1560 → 0.1588 → 0.1505 → 0.1554 → 0.1474.
- Teacher-forced train loss (epochs 1-10): 0.6008 → 0.3099 → 0.2354 → 0.2029 → 0.1998 → 0.1787 → 0.1809 → 0.1672 → 0.1675 → 0.1589.
- Training-loop greedy test on first 500 rows: loss 0.1382, structure validity 493/500 (98.6%), Top-1 exact 56/500 (11.2%).
- Artifacts: `experiments/retro-ord-v3/{best.pt,run.json,epochs.jsonl,epochs_full.jsonl,metrics.json,metrics_epoch4.json,training_summary.json}`; intermediate resume weights were cleaned, while their `metrics.json`, `run.json`, `epochs.jsonl` and logs remain in `experiments/retro-ord-v3-resume{1,2,3}/`.

## Evaluation

Beam-5, 100 validation / 100 test rows (`experiments/retro-ord-v3/retro_evaluation.json`; unified reports `report_retro_{validation,test}.json`):

| Split | Valid structure | Top-1 exact | Top-5 exact | Top-1 fragment recall | Top-5 fragment recall | Self-included |
|---|---:|---:|---:|---:|---:|---:|
| validation | 100/100（100%） | 13/100（13%） | 25/100（25%） | 0.315 | 0.461 | 0% |
| test | 99/100（99%） | 16/100（16%） | 26/100（26%） | 0.243 | 0.400 | 1% |

Compared with the epoch-4 model: test valid 98% → 99%, Top-1 12% → 16%, Top-5 20% → 26%, Top-5 fragment recall 36.7% → 40.0%. Compared with the previous baseline (`experiments/retro-ord-v2`, beam-5 test 100 rows): valid 71% → 99%, Top-1 2% → 16%, Top-5 4% → 26%, Top-5 fragment recall 8% → 40.0%.

- OOD/refusal artifacts: `experiments/retro-ord-v3/ood_detector/` (Tanimoto threshold 0.2121, alpha 0.05), `refusal_policy.json` (min mean token log-prob -0.1459, 90% confidence coverage, 99 calibration points). On 100 validation rows: valid 99%, refused 13%. Predictions containing the target product itself remain refused via `input_product_in_reactants`.
- Unified reports: `report_retro_{validation,test}.json` (beam-5), `retro_evaluation.json`.

## Template-assisted candidates

- Pure ORD-trained model still prefers acetic anhydride + phenol or acetyl chloride + phenol for phenyl acetate, because ORD contains almost no direct “acetic acid + phenol → phenyl acetate” records.
- `src/chem_ai/chemistry/retrosynthesis_templates.py` adds transparent rule templates:
  - ester hydrolysis/disconnection: `CC(=O)Oc1ccccc1 → CC(=O)O.Oc1ccccc1` (acetic acid + phenol);
  - amide hydrolysis/disconnection: e.g. paracetamol `CC(=O)Nc1ccc(O)cc1 → CC(=O)O.Nc1ccc(O)cc1`.
- `RetroService` and `training.retro` prepend template candidates (`source="template"`, with `rule`/`rule_label`) before model candidates (`source="model"`), deduplicating identical SMILES. WebUI labels template candidates with a “规则模板” badge and keeps model log-probability on model candidates.

## Condition suggestions

- `experiments/condition-retro-v1/condition_model.joblib` (copied into `experiments/retro-ord-v3/`) predicts solvents, reagents/catalysts, temperature, and time from product + candidate reactants (Morgan fingerprints, 1024 bits each). During inference, every valid candidate is scored with its own reactants, and the WebUI renders a separate condition block inside each candidate card; the top-level `conditions` field keeps a copy of the top candidate for API compatibility.
- Test metrics (8,000 examples): solvent Top-3 hit 68.7%, micro-F1 0.229; reagent/catalyst Top-3 hit 84.6%, micro-F1 0.309; temperature MAE 36.6°C, R² 0.316; time MAE 7.23 h, R² -0.048.
- Probabilities below 0.1 are suppressed to avoid low-confidence noise; predictions are data-driven suggestions only and are not experimentally verified. Reagent/catalyst labels are dominated by metal-catalyzed coupling datasets in ORD, so suggestions for esterification may be incomplete or biased.

## Usage

```bash
# CLI inference (includes template candidates and conditions)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --input "CC(=O)Oc1ccccc1" --beam-size 5 --device cuda

# WebUI with this v3 baseline checkpoint (new default is experiments/retro-ord-uspto-pretrain-v2/best.pt)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.serving.webui \
  --checkpoint experiments/retro-ord-v3/best.pt --device cuda --port 8765
```

For input `CC(=O)Oc1ccccc1` the top candidate is `CC(=O)O.Oc1ccccc1` (template, rank 1), followed by model candidates `CC(=O)OC(C)=O.Oc1ccccc1` and `CC(=O)Cl.Oc1ccccc1`; condition suggestions show water solvent and roughly 79°C / 4.3 h, with no reagent above the 0.1 probability threshold.

## Known limitations and failure modes

- Top-1 exact reactant recovery is still 13–16% (Top-5 25–26%) on the fixed 100-row beam evaluation; this is a research baseline, not a reliable synthesis planner.
- Template coverage is limited to acyclic ester and amide hydrolysis; lactones, anhydrides, ethers, and other disconnections rely on the neural model.
- Curated targets still include noise from ORD REACTANT-role solvent/reagent labels (e.g. triethylamine, THF, methanol, carbonates), which can appear in candidates and lowers exact-match precision.
- Condition prediction is weak for time and biased toward metal-catalyzed coupling labels; always treat as uncertain suggestions and verify with literature/chemists.
- Predictions require chemistry review; no experimental validation has been performed.
