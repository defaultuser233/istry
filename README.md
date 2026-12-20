# istry

istry 取自 chemistry 的后半部分，是一个面向有机合成化学尤其是逆合成领域的项目，目标是在统一的数据治理、化学表示与可信度评估层之上，构建覆盖反应产物预测、逆合成、反应条件推荐、产率预测和新反应发现的计算模型与工具链。项目以 Open Reaction Database（ORD）等合法开放数据为核心，强调来源追踪、防泄漏数据切分、分布外检测和可复现评估。

当前仓库包含开放反应数据采集与标准化管线、多个可复现的本地基线与共享化学编码器原型、统一评估框架，以及集成在 Reactio Draw 右侧边栏中的逆合成 WebUI。现阶段已在本地 8GB 显存设备完成 44M 参数全量 ORD 逆合成模型、条件建议模型与 149M 参数产物预测模型的训练验证；更大规模的共享化学基础模型面向云端 GPU 训练。

权重清理说明：本地仅保留 44M 逆合成模型权重 `experiments/retro-ord-v3/best.pt`（同目录含 `condition_model.joblib`、OOD 检测器和拒答策略）；其余实验 `.pt` 权重已清理，对应的 `metrics.json`、`evaluation.json`、`run.json` 与报告仍保留。

## 本地复现

在项目根目录运行。Windows 和 Linux x86-64 使用 CUDA 13.0 版 PyTorch；该环境也支持使用 `--device cpu` 运行。

```bash
uv sync --locked --python 3.12
uv run --locked chem-ai-prepare
uv run --locked chem-ai-train --epochs 10 --batch-size 32 --output experiments/product-baseline
```

若 Windows 上已有 `torch-2.14.1+cu130-cp312-cp312-win_amd64.whl`，可用 `uv` 的本地 wheel 入口：

```bash
uv sync --locked --python 3.12 --no-install-package torch
uv run --no-sync chem-ai-prepare
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' chem-ai-train --epochs 70 --batch-size 32 --output experiments/product-baseline-e70
```

使用该安装方式时，后续推理同样通过 `uv run --no-sync --with '<wheel 路径>'` 启动。

`chem-ai-prepare` 用于小型专利分片试跑。全量 ORD 流程固定 GitHub 源提交 `5274485bd65df23794517aef6a3f6e0ac982a8ce`，对照 Hugging Face 镜像清单提交 `6eab1584f228ef2a814c6a63569cb6c842cea2cb`，94 个 Parquet 原始文件合计 1,285,631,196 字节。清单保存逐文件 SHA-256 和许可信息；下载器支持校验、重试和断点续传，raw 文件保存在 `data/raw/ord-full`。

```bash
uv run --no-sync python -m chem_ai.ingestion.ord --manifest-only
uv run --no-sync python -m chem_ai.ingestion.ord --workers 2
uv run --no-sync python -m chem_ai.datasets.ord_corpus --output data/splits/ord-full-v1
```

全量数据生成后，已另外生成严格的 source split（按 ORD dataset 与来源组连通组件）和 scaffold split（按产品 Murcko scaffold），分别位于 `data/splits/ord-full-source-v1` 和 `data/splits/ord-full-scaffold-v1`；两者均保留 1,101,733 条记录。source split 为 1,100,882 / 678 / 173（来源组泄漏 0，测试集较小）；scaffold split 为 905,130 / 89,848 / 106,755（scaffold 泄漏 0，manifest 如实记录来源组重叠 58,418）。时间切分与四种切分对照见下文。

在 16GB 内存本机先使用可复现的每个 split reservoir sample：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  chem-ai-train --data data/splits/ord-full-v1 --max-examples 100000 \
  --epochs 10 --batch-size 32 --output experiments/product-ord-full-local
```

`--max-examples 0` 表示加载整个切分；训练脚本在 `--report-examples 0` 时使用紧凑字段加载并及时释放原始行，16GB 本机可加载全量切分（全量训练示例见下文 149M 模型与逆合成模型）。严格切分可通过 `--data data/splits/ord-full-scaffold-v1`、`data/splits/ord-full-source-v1` 或 `data/splits/ord-full-temporal-v1` 作为训练/评估数据入口。

全库转换逐条流式读取 Reaction 消息，以 SQLite 暂存，保留原始 Parquet。每条训练记录保留数据集 ID、反应 ID、专利/DOI/出版物来源、条件、产率/转化率和原子映射质量；结构无效、多产物歧义、超长和输入重复等情况进入计数报告。输入按专利/DOI/出版物分组，规范化输入不跨训练/验证/测试集；相同输入与产物的记录合并并保留全部来源。输出 manifest 记录原始版本、许可、文件哈希、过滤统计、切分计数和输出哈希。每次生成新切分需使用新的 `--output` 路径。

训练使用验证集损失选取权重，再对测试集计算贪心解码的结构有效率和规范化结构 Top-1 精确匹配率。运行目录保存 `run.json`、`epochs.jsonl`、`metrics.json`（权重清理前还保存 `best.pt`）。CUDA 上优先使用 BF16 混合精度训练，报告 PyTorch 分配和保留的峰值显存。遇到显存不足时可先降低 `--batch-size`。全量 ORD 切分与严格 source/scaffold/temporal 切分结果见下文。

## 首轮结果

在 RTX 5060 Laptop GPU 上，约 145 万参数、批量 32 的 70 轮试验按验证集损失选中第 33 轮。测试集 644 条，Top-1 精确匹配率 0/644，结构可解析率 274/644；PyTorch 峰值保留显存 386 MiB。同一架构在 16 条训练样本上做单批拟合时，贪心解码命中 16/16；第 33 轮权重在抽样的 512 条训练记录上仅命中 3 条。当前权重用于流程验证。建议下一轮扩充训练样本，并在同一验证切分上比较简单基线、分词和解码方案。

## 全量 ORD 基线结果

使用全量 ORD v1 切分的每个 split 固定 reservoir sample 100,000 条、约 145.6 万参数 Transformer、BF16 和 RTX 5060 Laptop GPU 训练 10 轮。训练集/验证集/测试集可用记录总数为 982,307/60,863/58,563；训练实际加载 100,000/100,000/58,563 条。第 10 轮验证损失为 0.64497。

为控制评估时间，结构生成评估使用 `seed=42` 的 500 条验证和 500 条测试样本：

| split | loss | valid | Top-1 exact |
|---|---:|---:|---:|
| validation | 0.64830 | 383/500（76.6%） | 0/500（0%） |
| test | 0.63690 | 355/500（71.0%） | 1/500（0.2%） |

另用 beam=5 在固定 seed 的 100 条验证/100 条测试样本上评估 Top-k：验证有效率 94%、Top-5 命中 0/100；测试有效率 96%、Top-5 命中 2/100（2%）。beam 评估结果保存在 `experiments/product-ord-full-local-beam5/evaluation.json`。

评估结果保存在 `experiments/product-ord-full-local/evaluation.json`；该文件记录 `run.json` 中的数据 manifest、模型 epoch、设备和 CUDA 峰值显存（本次评估分配峰值 72 MiB，保留峰值 106 MiB）。该基线权重 `experiments/product-ord-full-local/best.pt` 已在权重清理中删除，评测工件和 OOD/拒答资产保留。

## 149M 本地产物模型

使用同一份 100k 抽样和 8GB 显存 RTX 5060 Laptop GPU 训练了约 1.49 亿参数的 `ProductTransformer`（`width=768`、编码器/解码器各 9 层、12 头、Pre-LN）。大模型在默认 Post-LN + 无预热下会训练崩溃（输出退化为重复字符），因此训练脚本新增 `--norm-first`、`--warmup-steps`、`--lr-schedule`、`--min-lr-ratio` 和 `--validation-examples`：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli --data data/splits/ord-full-v1 \
  --output experiments/product-ord-full-150m --device cuda \
  --epochs 5 --batch-size 24 --width 768 --layers 9 --heads 12 \
  --learning-rate 0.0003 --max-examples 100000 --validation-examples 5000 \
  --eval-examples 500 --report-examples 0 \
  --norm-first --warmup-steps 500 --lr-schedule cosine --min-lr-ratio 0.1
```

149,260,869 参数、BF16、batch=24，峰值分配显存 5,378.7 MiB / 保留 6,832.0 MiB；首阶段 100k 抽样 5 轮耗时约 79 分钟，吞吐约 109 条/秒，5,000 条验证子集损失从 0.7281 降至 0.5012。随后通过 `--resume` 在全量 982,307 条训练样本上继续训练至 epoch 10（`experiments/product-ord-full-150m-resume1/` 完成 epoch 6–8，`experiments/product-ord-full-150m-resume2/` 完成 epoch 9–10；三个阶段合计约 13.9 小时），最终验证损失降至 0.1477，最终 checkpoint 原为 `experiments/product-ord-full-150m-resume2/best.pt`（约 597MB，已在权重清理中删除；指标、评估与日志保留）。

使用与基线相同的 seed=42 抽样 500 条验证/测试样本评估（`experiments/product-ord-full-150m-resume2/evaluation.json`）：

| 模型 | 验证 loss | 测试 loss | 测试结构有效率 | 测试 Top-1 |
|---|---:|---:|---:|---:|
| 1.46M 基线 | 0.6483 | 0.6369 | 355/500（71.0%） | 1/500（0.2%） |
| 149M epoch 5（100k，5 轮） | 0.5406 | 0.5419 | 460/500（92.0%） | 4/500（0.8%） |
| 149M epoch 10（全量，共 10 轮） | 0.1644 | 0.1636 | 490/500（98.0%） | 154/500（30.8%） |

第一版 Post-LN 崩溃试验的日志与指标保留在 `experiments/product-ord-full-150m-postnorm-collapsed/`（权重已清理）。续训通过 `--resume <checkpoint>` 完成，窗口内不保留中断轮次的半轮进度。模型卡见 `model_cards/product_150m.md`。

## 产率基线结果

使用全量 ORD v1 的固定 reservoir sample：每个 split 加载最多 10,000 条有效 yield measurement（可用测量数为训练 889,997、验证 49,542、测试 44,293）。特征是输入+产物的 2048-bit Morgan 指纹，加上温度（°C）、压力（bar）、反应时间（秒）及其缺失标记。Random Forest 使用 100 棵树，seed=42：

| split | MAE | RMSE | R² | Spearman |
|---|---:|---:|---:|---:|
| validation | 21.19 | 25.42 | 0.164 | 0.380 |
| test | 21.11 | 25.18 | 0.187 | 0.399 |

模型与指标位于 `experiments/yield-ord-full-local/`。该基线仍包含不同测量类型（如 PERCENTYIELD 与 CALCULATEDPERCENTYIELD）的混合标签，后续应按测量类型分组报告。

产率评估脚本 `python -m chem_ai.evaluation.yield_analysis` 另外输出树集成分位区间和分组误差：固定 10,000 条测试样本上，10%–90% 预测区间覆盖率 63.5%、平均宽度 52.90 个百分点；按测量类型、来源 dataset 的误差分组以及极端误差样本保存在 `experiments/yield-ord-full-local/analysis.json`，逐条原始预测保存在 `experiments/yield-ord-full-local/predictions.csv`。

## 条件推荐基线结果

使用 ORD 内的 Pfizer 39k HTE 数据集（38,883 条可用条件记录），按“底物+产物”反应对分组切分为训练/验证/测试 15,761/2,133/2,106 条。特征仅使用底物与目标产物的 1024-bit Morgan 指纹，排除试剂/催化剂/溶剂；目标为溶剂多标签、试剂/催化剂多标签、温度（°C）和反应时间（h）。MultiOutput Random Forest 使用 50 棵树、每类 top-10 标签和阈值 0.5：

| task | validation | test |
|---|---:|---:|
| 溶剂 micro-F1 / macro-F1 / Top-5 hit | 0.260 / 0.228 / 0.557 | 0.102 / 0.106 / 0.637 |
| 试剂/催化剂 micro-F1 / macro-F1 / Top-5 hit | 0.200 / 0.159 / 0.422 | 0.040 / 0.042 / 0.349 |
| 温度 MAE / R² | 18.20 / 0.438 | 22.38 / 0.353 |
| 时间 MAE (h) / R² | 0.072 / -0.129 | 0.431 / 0.000 |

模型与指标位于 `experiments/condition-pfizer-hte-local/`。该基线规模小、标签空间按 top-10 截断，用于验证流程和多任务数据格式。

## 新反应候选发现基线结果

使用固定 `seed=42` 的每 split 样本：3,000 条训练反应作为近邻反应模板库，10 条测试输入作为查询；候选来自训练集最近邻反应模板和产物 Transformer beam-3，生成后执行 RDKit 结构有效性、基本元素/电荷/重原子约束、训练集产物最大 Tanimoto 新颖性评分与成对多样性评分。

10 条查询共生成 76 个去重候选（模型候选 4 个结构无效已计入过滤统计），审核表候选结构有效率 100%，约束通过率 80.3%，新颖候选率 34.2%，候选平均成对多样性 0.211。每条候选单独记录 `generation_status`、`review_status=pending`、`experiment_status=not_tested`，输出在 `experiments/discovery-ord-full-local/`。候选只代表计算筛选，实验验证状态必须由实验流程更新。

## 共享多任务模型原型

`src/chem_ai/models/foundation.py` 实现共享化学编码器（SMILES Transformer + 分子图 GNN + 条件编码器，cross-attention 融合）和四个任务头（产物解码、条件多标签/数值、产率点估计/分位点、候选发现评分）。接口与输入输出协议见 `reports/architecture_v1.md`。

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.multitask_smoke --device cuda \
  --output experiments/multitask-smoke-v1
```

本地 RTX 5060 冒烟：约 119.8 万参数，BF16 + 梯度累积 2，四任务损失全部有限，checkpoint 往返误差 `5.96e-8`；9 组序列长度/批量组合的峰值保留显存 100–318 MiB。结果见 `experiments/multitask-smoke-v1/metrics.json`。

## 共享编码器真实数据单任务头试验

`src/chem_ai/training/foundation_real.py` 用真实 ORD 数据单独训练共享编码器的产物、条件和产率任务头，验证各头可收敛。三个任务均为约 124 万参数、2 层编码器/解码器、d_model=128、BF16，运行在本机 RTX 5060 8GB。

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.foundation_real --task product \
  --output experiments/shared-product-ord-v1 --device cuda --epochs 4 --max-examples 20000
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.foundation_real --task condition \
  --output experiments/shared-condition-ord-v1 --device cuda --epochs 6
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.foundation_real --task yield \
  --output experiments/shared-yield-ord-v1 --device cuda --epochs 8 --max-examples 20000
```

| 任务 | 训练数据 | 验证损失变化（最佳轮） | 测试结果 | 峰值保留显存 |
|---|---:|---|---|---:|
| 产物头 | ORD 每 split 最多 20,000 条，4 轮 | 1.270 → 1.190（第 2 轮） | 100 条生成：有效 13%，Top-1 0/100 | 290 MiB |
| 条件头 | Pfizer HTE 全量 30,683/4,148/4,052，6 轮 | 0.412 → 0.389（第 6 轮） | micro-F1 0.241、macro-F1 0.193（阈值 0.2）；溶剂 Top-5 0.728、试剂/催化剂 Top-5 0.844；温度 MAE 27.08°C（R² -0.034）、时间 MAE 0.588 h | 194 MiB |
| 产率头 | ORD 20,000/2,000/2,000 条测量，8 轮 | 0.107 → 0.099（第 8 轮） | MAE 22.45、RMSE 26.33、R² 0.112、Spearman 0.339；10%–90% 区间覆盖率 77.1% | 342 MiB |

结果与轨迹分别位于 `experiments/shared-{product,condition,yield}-ord-v1/`。产物头在 2 轮后验证损失回升，当前模型规模和训练步数下不能用于结构预测；产率头略低于 Morgan + Random Forest 基线；条件头标签排序学到有效信号，但温度/时间回归仍接近常数预测。条件头阈值在验证集选择后用于测试集。数据切分沿用 ORD v1 与 Pfizer HTE 的底物+产物分组切分。

## 统一评估、可靠性与高级基线

四个基线均通过 `src/chem_ai/evaluation/framework.py` 输出统一 `evaluation-v1` 报告（bootstrap 95% 置信区间、分组指标、逐条可追溯预测记录）：

```bash
uv run --no-sync python -m chem_ai.evaluation.yield_analysis
uv run --no-sync python -m chem_ai.evaluation.product_diagnostics
```

产物预测的 OOD 检测器与拒答策略资产保留在 `experiments/product-ord-full-local/{ood_detector,refusal_policy.json}`；重新运行 `chem_ai.evaluation.confidence` 需要对应 checkpoint，产物权重已在清理中删除。当前保留的 44M 逆合成模型 OOD/拒答校准命令为：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.evaluation.confidence --experiment experiments/retro-ord-v3 \
  --checkpoint experiments/retro-ord-v3/best.pt --data data/splits/ord-retro-v3 \
  --max-train 1000 --max-validation 100 --device cuda
```

- 产物预测：`report_{validation,test}.json`（500 条/切分）、OOD 检测器 `ood_detector/`、拒答策略 `refusal_policy.json`（OOD Tanimoto 阈值 0.2430、最小平均 token log-prob -0.4750、目标置信覆盖 90%；验证集拒答率 34.4%）。推理命令 `chem-ai-train --checkpoint ... --input ...` 默认读取 checkpoint 同目录 OOD/策略文件并输出 `mean_token_logprob`、`input_max_train_similarity`、`ood_input`、`refused`、`refusal_reasons`。
- 产物诊断：`product_diagnostics.json` 评估多产物、立体化学和典型失败类别（500 条测试样本中真实立体化学 131 条、真实多组分 48 条；失败归类 exact 1 / wrong connectivity 353 / invalid structure 145 / multi-component prediction 1）。
- 产率预测：`report_{validation,test}.json`（各 10,000 条）；验证集校准区间缩放因子 1.2538 将测试 10%–90% 覆盖率从 63.5% 提升到 80.34%，约束检查 0 违规。HistGradientBoosting 高级基线位于 `experiments/yield-ord-full-local-hgb/`（测试 MAE 20.77、R² 0.200、Spearman 0.393）。
- 条件推荐：`report_{validation,test}.json`；Platt 概率校准（溶剂测试 ECE 0.0274 → 0.0188）与约束检查 0 违规。HistGradientBoosting 高级基线位于 `experiments/condition-pfizer-hte-local-hgb/`（试剂/催化剂 micro-F1 0.274，溶剂 Top-5 0.622）。约束标注工具：`python -m chem_ai.evaluation.constraints --candidates candidates.json --allowed-solvents ... --max-temperature ...`。
- 候选发现：`report_test.json` 记录 bootstrap CI；`review_queue.csv` 增加 `input_ood_score`、`input_ood`、`candidate_ood_score`、`low_confidence`、`refusal_reasons`。拒绝接受被标记 `low_confidence` 的候选，除非 `chem-ai-review ... --override-low-confidence` 显式覆盖。

## 时间切分与切分对照

```bash
uv run --no-sync python -m chem_ai.datasets.temporal_split \
  --input data/splits/ord-full-v1 --output data/splits/ord-full-temporal-v1
uv run --no-sync python -m chem_ai.evaluation.split_comparison
```

时间切分按来源组在 ORD 数据集名称中的最早年份整组划分：test 2015–2016（91,354 条）、validation 2013–2014（117,786 条）、train 892,593 条，来源组泄漏 0。随机/骨架/来源/时间切分的对照报告见 `reports/split_comparison_v1.md`（同预算 ProductTransformer 训练对照）。严格骨架切分只隔离 scaffold（`scaffold_leakage=0`），manifest 如实记录来源组重叠 `source_group_leakage=58418`；来源与时间切分来源组泄漏为 0。

## 单步逆合成（产物 → 原料与条件建议）

当前默认模型为 `experiments/retro-ord-v3/best.pt`（44,374,084 参数，width 512 / 6 层 / 8 头，Pre-LN，第 10 轮权重），在全部 94 个 ORD 文件构建的 `ord-retro-v3` 上训练：初始 4 轮，再分三段各 2 轮续训，共 10 轮。

```bash
# 1. 扫描全部 94 个 ORD 原始文件，提取产物→反应物及条件字段
uv run --no-sync python -m chem_ai.datasets.retro \
  --name-prefix "" --max-files 0 --max-examples-per-file 0 \
  --workers 3 --max-source 128 --max-target 192 \
  --output data/splits/ord-retro-v3-raw

# 2. 清洗：保留有机反应物（含乙酸、醇等常见有机物），最多 4 个组分
uv run --no-sync python -m chem_ai.datasets.retro \
  --curate-input data/splits/ord-retro-v3-raw \
  --curate-output data/splits/ord-retro-v3 \
  --keep-common-reactants --max-reactants 4 --max-source 128 --max-target 192

# 3. 训练 44M 逆合成模型（RTX 5060 8GB，首阶段 4 轮约 2.65 小时）
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli \
  --data data/splits/ord-retro-v3 --output experiments/retro-ord-v3 \
  --max-examples 0 --epochs 4 --batch-size 48 --width 512 --layers 6 --heads 8 \
  --learning-rate 0.0003 --norm-first --warmup-steps 500 --lr-schedule cosine \
  --validation-examples 5000 --eval-examples 500 --report-examples 0 --device cuda

# 3b. 续训 6 轮到第 10 轮（3 段各 2 轮，约 4.0 小时；学习率 1e-4）
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.cli \
  --data data/splits/ord-retro-v3 --output experiments/retro-ord-v3-resume1 \
  --resume experiments/retro-ord-v3/best.pt --max-examples 0 --epochs 2 \
  --batch-size 48 --learning-rate 0.0001 --warmup-steps 200 \
  --lr-schedule cosine --min-lr-ratio 0.1 \
  --validation-examples 5000 --eval-examples 500 --device cuda
# 之后将 --resume 依次改为 resume1/best.pt、resume2/best.pt，
# --output 依次改为 experiments/retro-ord-v3-resume2、resume3 再运行两次

# 4. 训练条件预测模型并放到 checkpoint 同目录
uv run --no-sync python -m chem_ai.training.condition_retro \
  --data data/splits/ord-retro-v3 --output experiments/condition-retro-v1 \
  --max-examples 80000 --max-eval-examples 8000 --top-labels 15 --min-label-count 30
cp experiments/condition-retro-v1/condition_model.joblib experiments/retro-ord-v3/condition_model.joblib

# 5. 单条逆合成推理（含模板候选与条件建议）
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --input "CC(=O)Oc1ccccc1" --beam-size 5 --device cuda

# 6. 固定样本评估（beam-5，100 条验证 + 100 条测试）
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --data data/splits/ord-retro-v3 --max-examples 500 --max-eval 100 \
  --beam-size 5 --output experiments/retro-ord-v3 --device cuda
```

- `ord-retro-v3`：全量 ORD 2,429,275 条原始反应，去重、按来源组切分后 train/validation/test = 1,012,101 / 60,080 / 58,828；来源组泄漏与跨切分产物重叠均为 0；719,242 条带条件字段。清洗保留被 ORD 标为 REACTANT 的常见有机反应物，修复了旧版把乙酸等全局剔除的问题。
- 旧基线 `ord-retro-v2` / 145 万参数模型（6 个 USPTO grants 文件、103,445 条）的指标与报告保留在 `experiments/retro-ord-v2/`（权重已清理）。
- 44M 模型训练 10 轮（首阶段 4 轮 + 续训 6 轮）：验证损失 0.3254 → 0.1474（训练损失 0.6008 → 0.1589；第 7、9 轮因余弦学习率重置略有回升）；首 500 条测试样本贪心解码 loss 0.1625 → 0.1382、结构有效率 97% → 98.6%、Top-1 精确 9.2% → 11.2%；beam-5 评估（100 条验证 / 100 条测试）：验证有效 100%、Top-1 13%、Top-5 25%，测试有效 99%、Top-1 16%、Top-5 26%，Top-5 组分召回 40.0%（验证 46.1%；旧模型 8%）。
- 规则模板 `src/chem_ai/chemistry/retrosynthesis_templates.py` 为酯/酰胺水解断键提供透明候选（界面标注“规则模板”），与模型候选合并去重；例如 `CC(=O)Oc1ccccc1` 首选 `CC(=O)O.Oc1ccccc1`（乙酸 + 苯酚），随后是模型给出的乙酸酐/乙酰氯 + 苯酚候选。
- 条件模型 `experiments/condition-retro-v1/`：测试集溶剂 Top-3 命中 68.7%、试剂/催化剂 Top-3 命中 84.6%、温度 MAE 36.6°C、时间 MAE 7.23 小时（时间 R² 接近 0，可靠性低）；概率低于 0.1 的建议不展示。条件仅为 ORD 统计建议，非实验确认。
- OOD/拒答策略位于 `experiments/retro-ord-v3/ood_detector/` 与 `refusal_policy.json`（Tanimoto 阈值 0.2121、最小平均 token log-prob -0.1459，90% 覆盖、99 个校准点；100 条验证样本结构有效 99%、拒答率 13%）；预测前体包含目标产物本身仍会拒答。模型卡见 `model_cards/retro_v3.md` 与 `model_cards/condition_retro_v1.md`。

## 逆合成 WebUI（浏览器绘制结构式）

`src/chem_ai/serving/webui.py` 提供本地 Web 服务，直接提供完整的 Reactio Draw 页面（`src/chem_ai/web/vendor/reactio/`，MPL-2.0，来源 `Paivel/reactio-draw`），并在其右侧边栏注入“逆合成”标签页；不使用 iframe 嵌套。前端逻辑在 `src/chem_ai/web/retro_panel.js` 与 `retro_panel.css`，通过同页的 `window.ReactioAPI` 读写画布。可以在 Reactio Draw 主画布中绘制目标产物或从 SMILES 载入，然后调用 `ord-retro-v3` 检查点做单步逆合成分析：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.serving.webui \
  --checkpoint experiments/retro-ord-v3/best.pt --device cuda --port 8765
```

浏览器打开 `http://127.0.0.1:8765`，默认选中右侧边栏的“逆合成”标签页，仍可切换到 Reactio Draw 自带的 Analysis、Characters、Labels 等标签页。面板会展示目标产物、预测前体候选、RDKit 渲染的二维结构、平均 token 对数概率、OOD/拒答提示、规则模板标记与条件建议；点击候选原料中的片段会直接更新主画布并把它设为下一轮目标，手动逐级探索多步路线。可在 Reactio Draw 画布上继续编辑结构，再点击“分析逆合成”重新读取画布。没有 GPU 时可加 `--device cpu`。安装脚本入口后也可使用 `chem-ai-webui`。API：`GET /api/status`、`GET /api/render?smiles=...`、`POST /api/retrosynthesis`（JSON：`{"smiles": "...", "beam_size": 5}`）。服务默认仅监听 `127.0.0.1`，不依赖额外 Python Web 框架。

## 数据与许可清单

- `metadata/sources.yaml`：各数据源访问方式、字段、更新频率、增量方式、授权要求和适用等级。
- `metadata/licenses.yaml`：许可状态、归属/相同方式共享标记和训练使用边界。
- `metadata/dataset_manifest.json`：ORD 原始版本和派生数据集的 manifest/quality 哈希汇总。
- `metadata/schema_version.json`：产品预测记录 schema 版本与缺失值约定。
- `metadata/uspto-lowe-figshare-5104873.json`：USPTO Figshare 文章 5104873 的 5 个原始文件（1,494,665,893 字节，MD5 校验通过，位于 `data/raw/uspto/`）；Figshare 元数据无许可信息，暂不用于训练。
- `metadata/chembl-37.json`：ChEMBL 37 完整 PostgreSQL 数据转储（主文件 2,088,889,426 字节，含 LICENSE/README/attribution/checksums 共 2,088,927,915 字节，SHA-256 校验通过，位于 `data/raw/chembl/chembl_37/`）；CC-BY-SA-3.0，尚未做 ETL。
- `reports/data_card_v1.md`：ORD 数据卡（来源、许可、过滤统计、四种切分与偏差限制）。

## 测试与统一评估接口

```bash
uv run --no-sync pytest -q
```

当前 27 项单元测试覆盖 SMILES 标准化、切分确定性（含时间切分）、图/共享模型四任务前向、共享编码器真实任务损失可训练性、统一评估/自助法置信区间、候选约束、Tanimoto OOD 检测与拒答策略、低置信度审核覆盖、产物多产物/立体化学诊断、条件与产率约束/校准、统一 `DatasetConnector` 接口、主动学习采样策略、候选状态数据结构和审核队列更新、逆合成条件预测，以及逆合成 WebUI 的静态/API 服务、Reactio Draw 页面注入、RDKit SVG 渲染、规则模板候选、推理字段与自包含产物拒答。CI 配置见 `.github/workflows/ci.yml`（`uv lock --check`、ruff lint/format、compileall、pytest），`ruff` 已加入 dev 依赖并写入 `uv.lock`。`src/chem_ai/evaluation/framework.py` 提供 `PredictionRecord`、回归/区间/二分类/比率指标、bootstrap 置信区间和带版本号的评估报告结构；`src/chem_ai/evaluation/ood.py` 与 `confidence.py` 提供 OOD 检测和低置信度拒答；`chem_ai.ingestion.ord_connector` 提供 ORD 的 `manifest/verify/download/parse` 统一入口与 JSONL 采集日志。各模型适用范围与失败模式见 `model_cards/`。

## 本地推理与评估

当前保留的 44M 逆合成模型权重为 `experiments/retro-ord-v3/best.pt`（同目录包含 `condition_model.joblib`、`ood_detector/` 与 `refusal_policy.json`）。产物预测、产率、条件与旧逆合成基线的 `.pt` 权重已在清理中删除，指标与报告保留在 `experiments/`。

单条逆合成推理（包含模板候选与条件建议）：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --input "CC(=O)Oc1ccccc1" --beam-size 5 --device cuda
```

固定样本评估：

```bash
uv run --no-sync --with 'D:/Downloads/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl' \
  python -m chem_ai.training.retro \
  --checkpoint experiments/retro-ord-v3/best.pt \
  --data data/splits/ord-retro-v3 --max-examples 500 --max-eval 100 \
  --beam-size 5 --output experiments/retro-ord-v3 --device cuda
```

推理以 JSON 返回 `input_product`、`reactants`、`candidates`（含 `source=template/model`、`rule_label`、`mean_token_logprob`、`conditions`）、`valid`、`self_included`、`refused`、`refusal_reasons` 等字段；评估输出 loss、结构有效率和 Top-1/Top-5 精确匹配率、组分召回率与 bootstrap 置信区间。

## 致谢

本项目使用了大量开放科学数据与开源软件，特此感谢：

- **Open Reaction Database（ORD）** 及 `ord-schema` 团队：提供结构化反应数据、反应条件与产率记录，以及配套的数据解析工具。本项目使用的 ORD 数据遵循 CC-BY-SA-4.0 许可。
- **Reactio Draw**（Pavel Sakharov 与贡献者）：提供浏览器端化学结构编辑器；本项目在其右侧边栏集成逆合成分析面板，并保留其 MPL-2.0 许可与版权声明（`src/chem_ai/web/vendor/reactio/LICENSE`）。
- **olomol**（Jan Salomon）：其浏览器端化学结构编辑与页面嵌入设计为本项目的 WebUI 方案提供了重要参考。
- **RDKit**：提供 SMILES 标准化、分子描述符、二维结构渲染等化学信息学基础能力。
- **PyTorch、NumPy、scikit-learn**：提供模型训练、数值计算和机器学习基线实现。
- **uv、ruff、pytest**：提供 Python 环境管理、代码检查和测试工具。
- **USPTO 开放专利反应数据、ChEMBL（EMBL-EBI）、PubChem（NCBI）** 等数据项目的维护者与贡献者：为反应预测、分子性质与逆合成研究提供了开放数据基础。

感谢所有将化学数据、工具和文档开放共享的研究者与开源社区。

