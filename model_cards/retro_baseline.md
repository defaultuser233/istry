# Model Card — Single-Step Retrosynthesis Baseline

## Version and provenance

- Model: character-level SMILES encoder-decoder Transformer (`ProductTransformer`), about 1.45M parameters, width 128, 3 layers, 4 heads, max source 128, max target 192.
- Run: `experiments/retro-ord-v2` (`run_id=b9e68558e72a4dceb6b0e24b9dacb4d0`, epoch 10).
- Data: `data/splits/ord-retro-v2` derived from ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0; built from 6 USPTO grants datasets (2011–2016), curated to organic REACTANT-role components, at most 4 fragments, excluding inorganic ions and common solvents/reagents.
- Splits: train 103,445 / validation 13,221 / test 13,098; source-group hash split, source group leakage 0, cross-split product overlap 0.
- Input: single canonical product SMILES. Target: canonical sorted dot-separated organic reactant SMILES.
- Hardware/precision: NVIDIA RTX 5060 Laptop GPU 8GB, BF16 autocast.

## Training

- Trained 10 epochs on full train split, batch 32, learning rate 5e-4, validation loss decreased from 1.181 to 0.536; test teacher-forcing loss 0.515.
- Artifacts: `experiments/retro-ord-v2/{run.json,epochs.jsonl,metrics.json,retro_evaluation*.json}` and reports; the old `best.pt` weight was removed during weight cleanup. The current default local weight is `experiments/retro-ord-uspto-pretrain-v2/best.pt` (44M retrosynthesis model, see `model_cards/retro_v4.md`); the previous ORD-only 44M weight remains at `experiments/retro-ord-v3/best.pt` (`model_cards/retro_v3.md`).

## Evaluation

Greedy (beam 1), 200 validation / 200 test samples (`experiments/retro-ord-v2/retro_evaluation_greedy.json`):

| Split | Valid structure rate | Top-1 exact | Top-1 fragment recall | Self-included |
|---|---:|---:|---:|---:|
| validation | 0.615 | 0.000 | 0.013 | 0.020 |
| test | 0.620 | 0.010 | 0.020 | 0.030 |

Beam-5, 100 validation / 100 test samples (`experiments/retro-ord-v2/retro_evaluation.json`):

| Split | Valid structure rate | Top-1 exact | Top-5 exact | Top-1 fragment recall | Top-5 fragment recall |
|---|---:|---:|---:|---:|---:|
| validation | 0.580 | 0.000 | 0.000 | 0.013 | 0.017 |
| test | 0.710 | 0.020 | 0.040 | 0.035 | 0.080 |

- Unified reports: `experiments/retro-ord-v2/report_retro_{validation,test}.json` (beam-5) and `*_greedy.json` copies.
- Confidence/OOD artifacts: `experiments/retro-ord-v2/ood_detector/` (Tanimoto threshold 0.2364, alpha 0.05) and `refusal_policy.json` (min mean token log-prob -0.3504, 90% coverage target); validation refusal rate 48.7% (146/300). Inference also refuses predictions where the input product appears unchanged among predicted reactants (`input_product_in_reactants`).

## Usage

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v2/best.pt \
  --input "CC(=O)Oc1ccccc1C(=O)O" --beam-size 5 --device cuda
```

浏览器 WebUI（Reactio Draw 右侧边栏“逆合成”标签页，调用同一检查点，见 README“逆合成 WebUI”）：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.serving.webui \
  --checkpoint experiments/retro-ord-v2/best.pt --device cuda --port 8765
```

打开 `http://127.0.0.1:8765`，在 Reactio Draw 主画布绘制目标产物，右侧边栏“逆合成”标签页展示单步候选、RDKit 结构图、置信度与拒答提示，并允许点击候选片段更新画布继续下一轮分析；当前模型不支持自动多步路线规划或条件推荐。

## Known limitations and failure modes

- Exact reactant recovery is low (Top-1 1–2%, Top-5 4% on small test samples); this is a local baseline, not a reliable synthesis planner.
- Trained on a 6-file USPTO grants subset (103k pairs), small character-level model; full ORD extraction (~2.4M raw messages) and a larger model/longer training are needed for stronger generalization; cloud GPU is recommended.
- Training targets are curated organic REACTANT-role components; the model does not predict solvents/catalysts/conditions, stereoselective routes, reaction centers, or multi-step disconnections.
- Predictions require chemistry review; no experimental validation has been performed.
