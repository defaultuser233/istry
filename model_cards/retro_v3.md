# Model Card — Single-Step Retrosynthesis v3 (44M, Full ORD)

## Version and provenance

- Model: character-level SMILES encoder-decoder Transformer (`ProductTransformer`), 44,374,084 parameters, width 512, 6 encoder/decoder layers, 8 heads, Pre-LN (`norm_first=True`), max source 128, max target 192.
- Run: `experiments/retro-ord-v3` (`run_id=95576ad487b247f0879567c3482ed943`, epoch 4).
- Data: `data/splits/ord-retro-v3`, derived from ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0.
  - Built from all 94 ORD source files: 2,429,275 raw reactions scanned; 2,360,657 pairs accepted before splitting; raw retro-v3 splits 1,123,567 / 62,563 / 61,125.
  - Curated with `--keep-common-reactants`: organic fragments only (carbon, ≥2 heavy atoms), at most 4 reactants; common organic compounds listed as ORD REACTANT (including acetic acid `CC(=O)O`, methanol, ethanol) are retained rather than globally excluded.
  - Final splits: train 1,012,101 / validation 60,080 / test 58,828; source-group leakage 0; cross-split product overlap 0; 719,242 rows carry condition variants.
- Input: single canonical product SMILES. Target: canonical sorted dot-separated curated organic reactant SMILES.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU 8GB, BF16 autocast, batch 48, AdamW, gradient clipping 1.0. Peak allocated 3,215.0 MiB / reserved 4,452.0 MiB; training 4 epochs took 9,556.6 s (~2.65 h, 427 examples/s).

## Training

- 4 epochs on the full 1,012,101-row train split, lr=3e-4, 500-step linear warmup + cosine decay to 10%.
- Validation loss (5,000-row subset): 0.6008 → 0.3099 → 0.2354 → 0.2029 (teacher-forced train loss); validation loss 0.3254 → 0.2219 → 0.1859 → 0.1688.
- Training-loop greedy test on first 500 rows: loss 0.1625, structure validity 485/500 (97.0%), Top-1 exact 46/500 (9.2%).
- Artifacts: `experiments/retro-ord-v3/{best.pt,run.json,epochs.jsonl,metrics.json}`.

## Evaluation

Beam-5, 100 validation / 100 test rows (`experiments/retro-ord-v3/retro_evaluation.json`; unified reports `report_retro_{validation,test}.json`):

| Split | Valid structure | Top-1 exact | Top-5 exact | Top-1 fragment recall | Top-5 fragment recall | Self-included |
|---|---:|---:|---:|---:|---:|---:|
| validation | 99/100（99%） | 10/100（10%） | 24/100（24%） | 0.302 | 0.439 | 1% |
| test | 98/100（98%） | 12/100（12%） | 20/100（20%） | 0.207 | 0.367 | 6% |

Comparison with the previous baseline (`experiments/retro-ord-v2`, beam-5 test 100 rows): valid 71% → 98%, Top-1 2% → 12%, Top-5 4% → 20%, Top-5 fragment recall 8% → 36.7%.

- OOD/refusal artifacts: `experiments/retro-ord-v3/ood_detector/` (Tanimoto threshold 0.2121, alpha 0.05), `refusal_policy.json` (min mean token log-prob -0.1505, 90% confidence coverage, 93 calibration points). On 100 validation rows: valid 93%, refused 19%. Predictions containing the target product itself remain refused via `input_product_in_reactants`.
- Unified reports: `report_retro_{validation,test}.json` (beam-5), `retro_evaluation.json`.

## Template-assisted candidates

- Pure ORD-trained model still prefers acetic anhydride + phenol or acetyl chloride + phenol for phenyl acetate, because ORD contains almost no direct “acetic acid + phenol → phenyl acetate” records.
- `src/chem_ai/chemistry/retrosynthesis_templates.py` adds transparent rule templates:
  - ester hydrolysis/disconnection: `CC(=O)Oc1ccccc1 → CC(=O)O.Oc1ccccc1` (acetic acid + phenol);
  - amide hydrolysis/disconnection: e.g. paracetamol `CC(=O)Nc1ccc(O)cc1 → CC(=O)O.Nc1ccc(O)cc1`.
- `RetroService` and `training.retro` prepend template candidates (`source="template"`, with `rule`/`rule_label`) before model candidates (`source="model"`), deduplicating identical SMILES. WebUI labels template candidates with a “规则模板” badge and keeps model log-probability on model candidates.

## Condition suggestions

- `experiments/condition-retro-v1/condition_model.joblib` (copied into `experiments/retro-ord-v3/`) predicts solvents, reagents/catalysts, temperature, and time from product + top reactants (Morgan fingerprints, 1024 bits each).
- Test metrics (8,000 examples): solvent Top-3 hit 68.7%, micro-F1 0.229; reagent/catalyst Top-3 hit 84.6%, micro-F1 0.309; temperature MAE 36.6°C, R² 0.316; time MAE 7.23 h, R² -0.048.
- Probabilities below 0.1 are suppressed to avoid low-confidence noise; predictions are data-driven suggestions only and are not experimentally verified. Reagent/catalyst labels are dominated by metal-catalyzed coupling datasets in ORD, so suggestions for esterification may be incomplete or biased.

## Usage

```bash
# CLI inference (includes template candidates and conditions)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --input "CC(=O)Oc1ccccc1" --beam-size 5 --device cuda

# WebUI (default checkpoint is now experiments/retro-ord-v3/best.pt)
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.serving.webui \
  --checkpoint experiments/retro-ord-v3/best.pt --device cuda --port 8765
```

For input `CC(=O)Oc1ccccc1` the top candidate is `CC(=O)O.Oc1ccccc1` (template, rank 1), followed by model candidates `CC(=O)OC(C)=O.Oc1ccccc1` and `CC(=O)Cl.Oc1ccccc1`; condition suggestions show water solvent and roughly 79°C / 4.3 h, with no reagent above the 0.1 probability threshold.

## Known limitations and failure modes

- Top-1 exact reactant recovery is still 10–12% (Top-5 20–24%) on the fixed 100-row beam evaluation; this is a research baseline, not a reliable synthesis planner.
- Template coverage is limited to acyclic ester and amide hydrolysis; lactones, anhydrides, ethers, and other disconnections rely on the neural model.
- Curated targets still include noise from ORD REACTANT-role solvent/reagent labels (e.g. triethylamine, THF, methanol, carbonates), which can appear in candidates and lowers exact-match precision.
- Condition prediction is weak for time and biased toward metal-catalyzed coupling labels; always treat as uncertain suggestions and verify with literature/chemists.
- Predictions require chemistry review; no experimental validation has been performed.
