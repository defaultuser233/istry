# 共享化学模型架构与协议 v1

本文件记录 `src/chem_ai/models/foundation.py` 的本地共享多任务原型，供 M3 后续扩展使用。它当前用于架构与接口验证，尚未在全量反应数据上完成端到端多任务训练。

## 共享编码器

`SharedChemistryEncoder` 接收三种模态：

- SMILES 序列：`SmilesEncoder`，`nn.Embedding` + 位置编码 + Transformer Encoder，带 padding mask 的 masked mean pooling。
- 分子图：`MolecularGraphEncoder`，RDKit 构建原子特征（元素、度、形式电荷、芳香性、氢数、环、杂化、自由基）和键特征（键型、共轭、环），使用 PyTorch 消息传递层和节点 masked mean readout。
- 条件：`ConditionEncoder`，连续条件特征线性/MLP 编码，加上类别条件 embedding 的均值池化。

融合方式：将三个模态向量作为 token，使用可学习 query 的 `nn.MultiheadAttention` 做 cross-attention，再经残差和 LayerNorm 输出 `[B, d_model]` 的融合表示。

## 任务头接口

所有任务头都消费同一 `SharedChemistryModel.encode(batch)` 输出：

| 任务 | 调用 | 输出协议 |
|---|---|---|
| 产物预测 | `model(batch, "product", target_ids=...)` | `product_logits`，形状 `[B, T, vocab_size]`，因果解码器 |
| 条件推荐 | `model(batch, "condition")` | `label_logits [B, L]`、`numeric_mean [B, N]`、`numeric_log_scale [B, N]` |
| 产率预测 | `model(batch, "yield")` | `point [B]`、`quantiles [B, Q]` |
| 候选发现 | `model(batch, "discovery")` | `scores [B, 3]` 评分向量 |

输入 batch 字段：`smiles_ids [B, T]`、`smiles_mask [B, T]`、`graph`（`atom_features`、`edge_index`、`edge_features`、`node_mask`），可选 `condition_continuous` 与 `condition_categorical`。

## 冒烟结果

运行命令（本地 RTX 5060 Laptop GPU）：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.multitask_smoke --device cuda \
  --output experiments/multitask-smoke-v1
```

配置：`d_model=128`、`layers=2`、`heads=4`、BF16 自动混合精度、梯度累积 2、3 步/配置。参数量 **1,197,992**；四任务损失全部有限；checkpoint 加载前后输出最大绝对差 `5.96e-8`。不同序列长度（32/64/128）和 batch size（8/16/32）的峰值保留显存为 100–318 MiB（最高出现在 seq=128、batch=32），吞吐量随配置变化约 78–330 examples/s（首组包含启动预热，测试结果记录于 `experiments/multitask-smoke-v1/metrics.json`）。

## 本地与云端边界

该原型证明共享编码器可被四个任务调用，且显存开销远低于 8 GiB。规划中的 300M–1B 参数基础模型及全量多任务联合训练需要云 GPU 资源和更严格的基准评估；当前本地结果不构成该规模模型的性能结论。
