# 基准报告 v1

固定数据版本：ORD `5274485bd65df23794517aef6a3f6e0ac982a8ce`，全量 94 个 Parquet 文件，CC-BY-SA-4.0。完整数据切分位于 `data/splits/ord-full-v1`；严格 source/scaffold 切分位于 `data/splits/ord-full-source-v1` 与 `data/splits/ord-full-scaffold-v1`。

| 任务 | 基线 | 测试数据 | 主要指标 |
|---|---|---|---|
| 产物预测 | 约 145.6 万参数字符级 Transformer，10 万抽样训练 | 500 条固定测试样本 | Top-1 0.2%（1/500），结构有效率 71.0%；beam-5 100 条测试 Top-5 2%（2/100） |
| 产物预测（本地 149M） | 1.49 亿参数 Pre-LN 字符级 Transformer（width 768 / 9 层 / 12 头），10 万抽样 5 轮 + 全量 982,307 条续训至 epoch 10 | 与基线同口径的 500 条测试样本 | Top-1 30.8%（154/500），结构有效率 98.0%（490/500），测试损失 0.1636；验证 loss 0.1644（500 条），5,000 条验证子集 epoch 10 损失 0.1477；测试循环首 500 条 Top-1 16.2% |
| 产率预测 | 2048-bit Morgan + 条件特征，Random Forest 100 树，固定 1 万条抽样 | 1 万条固定测试样本 | MAE 21.11，RMSE 25.18，R² 0.187，Spearman 0.399 |
| 条件推荐 | Pfizer 39k HTE，底物+产物 Morgan 特征，MultiOutput RF 50 树 | 2,106 条测试样本（按底物+产物分组） | 溶剂 Top-5 hit 0.637、micro-F1 0.102；温度 MAE 22.38°C |
| 候选发现 | 近邻反应模板 + Transformer beam-3 + 有效性与新颖性筛选 | 10 条固定测试查询 | 76 个审核候选，结构有效率 100%，约束通过率 80.3%，新颖候选率 34.2%，成对多样性 0.211 |

## 共享编码器真实数据单任务头

| 任务 | 设置 | 验证损失 | 测试结果 | 工件 |
|---|---|---:|---|---|
| 产物头 | ORD 每 split 最多 20,000 条，4 轮，约 124.8 万参数 | 1.270 → 1.190（第 2 轮） | 100 条生成有效率 13%，Top-1 0% | `experiments/shared-product-ord-v1/` |
| 条件头 | Pfizer HTE 30,683/4,148/4,052，6 轮，约 124.0 万参数 | 0.412 → 0.389（第 6 轮） | micro-F1 0.241（验证选择阈值 0.2），macro-F1 0.193；溶剂 Top-5 0.728；试剂/催化剂 Top-5 0.844；温度 MAE 27.08°C，R² -0.034；时间 MAE 0.588 h | `experiments/shared-condition-ord-v1/` |
| 产率头 | ORD 20,000/2,000/2,000 条测量，8 轮，约 124.7 万参数 | 0.107 → 0.099（第 8 轮） | MAE 22.45，RMSE 26.33，R² 0.112，Spearman 0.339，10%–90% 区间覆盖率 77.1% | `experiments/shared-yield-ord-v1/` |

这批试验用于验证共享编码器各任务头在真实 ORD 数据上的可训练性与收敛性。产物头验证损失在 2 轮后回升；条件头标签排序优于随机但温度/时间回归较弱；产率头性能略低于 Morgan + Random Forest 基线。条件头加载了该 HTE 数据集的全部可用记录（30,683/4,148/4,052），与条件推荐基线的 15,761/2,133/2,106 抽样子集不同，指标不能直接等同比较。

## 统一评估报告与可靠性补充

四个基线均输出 `report_validation.json` / `report_test.json`（统一 schema `evaluation-v1`），包含 model_version、dataset_version、bootstrap 95% 置信区间、分组指标和逐条可追溯预测记录：

- 产物预测：`experiments/product-ord-full-local/report_{validation,test}.json`；测试有效结构率 0.710（95% CI [0.670, 0.747]），Top-1 0.002（95% CI [0.000, 0.006]），并按来源数据集分组。OOD 检测器阈值 0.2430；拒答策略要求 90% 置信覆盖，对应最小平均 token log-prob -0.4750；500 条验证样本拒答 172 条（34.4%）。
- 产物诊断：`experiments/product-ord-full-local/product_diagnostics.json`。500 条测试样本中，真实多组分产物 48 条、模型预测多组分 1 条；含立体化学真实产物 131 条，其中有效 82 条、连接匹配 1 条；失败类别为 exact 1、stereochemistry mismatch 0、multi-component prediction 1、wrong connectivity 353、invalid structure 145。数据预处理另有 45,650 条多产物/歧义反应被过滤。
- 产率预测：`experiments/yield-ord-full-local/report_{validation,test}.json`（各 10,000 条）。原始 10%–90% 树区间覆盖率 63.5%；用验证集校准缩放因子 1.2538 后测试覆盖率 80.34%、平均宽度 66.23 个百分点。测试集约束检查 10,000 条全部通过。
- 条件推荐：`experiments/condition-pfizer-hte-local/report_{validation,test}.json`。测试集 Top-5 溶剂命中率 0.637（95% CI [0.615, 0.658]）。Platt 校准后测试溶剂概率 ECE 0.0274 → 0.0188，试剂/催化剂 ECE 0.0172 → 0.0200；测试集 2,106 条约束检查全部通过。
- 候选发现：`experiments/discovery-ord-full-local/report_test.json`。结构有效率 100%，约束通过率 0.803（95% CI [0.711, 0.895]），新颖候选率 0.342（95% CI [0.250, 0.461]）；输入 OOD 初筛将 19/76 候选标记为低置信度（25.0%，95% CI [0.151, 0.355]），审核接受需显式覆盖。

## 高级基线（HistGradientBoosting）

| 任务 | 模型 | 验证集 | 测试集 | 工件 |
|---|---|---:|---:|---|
| 产率预测 | 2048-bit Morgan + 条件特征，HGB 200 轮 | MAE 20.86，R² 0.180 | MAE 20.77（95% CI [20.50, 21.02]），RMSE 24.98，R² 0.200，Spearman 0.393 | `experiments/yield-ord-full-local-hgb/` |
| 条件推荐 | 底物+产物 Morgan，逐标签 HGB 80 轮 | 见 metrics.json | 溶剂 Top-5 0.622（CI [0.600, 0.641]）、micro-F1 0.091；试剂/催化剂 Top-5 0.334、micro-F1 0.274；温度 MAE 22.63°C、R² 0.364；时间 MAE 0.602 h | `experiments/condition-pfizer-hte-local-hgb/` |

HGB 产率基线相对 Random Forest（MAE 21.11、R² 0.187）略有改善；HGB 条件基线在试剂/催化剂 micro-F1 上提升，但溶剂 Top-5 与数值误差未超过 RF 基线，说明当前特征与数据规模仍是主要瓶颈。

## 切分对照

随机 / 骨架 / 来源 / 时间四种切分的对照报告见 `reports/split_comparison_v1.md` 与 `data/splits/ord-full-temporal-v1/manifest.json`。时间切分按来源组最早年份分组：test 2015–2016（91,354 条）、validation 2013–2014（117,786 条）、train 其余及无年份记录（892,593 条），来源组泄漏 0。骨架切分只保证 scaffold 互斥（scaffold 泄漏 0），manifest 记录来源组重叠 58,418，不宣称为来源隔离。

## 单步逆合成（产物 → 原料与条件建议）

- 旧基线：`ord-retro-v2`（6 个 USPTO grants 文件，145 万参数）：beam-5 测试 100 条有效结构率 71%、Top-1 2%、Top-5 4%、Top-5 组分召回 8%。
- 新数据：`ord-retro-v3` 扫描全部 94 个 ORD 文件（2,429,275 条原始反应），保留常见有机反应物并最多 4 组分，最终 1,012,101 / 60,080 / 58,828 条，来源组与跨切分产物泄漏均为 0，719,242 条带条件字段（溶剂/试剂/催化剂/温度/时间）。
- 旧 ORD-only 44M 基线：`experiments/retro-ord-v3/`，44,374,084 参数 10 轮，验证损失 0.1474；beam-5 测试有效 99%、Top-1 16%、Top-5 26%、Top-5 组分召回 40.0%；500 条贪心测试有效 98.6%、Top-1 11.2%（`model_cards/retro_v3.md`）。
- 分子预训练：ChEMBL 37 `data/splits/molecules-chembl-v1` 共 2,668,711 个唯一分子（2,135,102 / 266,725 / 266,884，剔除 131,130 个与 ORD 验证/测试重叠的分子），44M 模型掩码 SMILES 去噪 3 轮，验证损失 0.0456 → 0.0202、测试 0.0205（`experiments/molecule-pretrain-44m-v1/`）。
- 新默认模型：44,377,159 参数字符级 Pre-LN Transformer（width 512 / 6 层 / 8 头，词表 71），以分子预训练 `init.pt` 初始化，在 `ord-uspto-retro-v1`（ORD 1,012,101 + USPTO Lowe 420,912 = 1,433,013 条训练）上微调 6 轮，验证损失 0.1308；beam-5 评估（100 条验证 / 100 条测试）：验证有效 100%、Top-1 17%、Top-5 29%、Top-5 组分召回 51.2%；测试有效 99%、Top-1 13%、Top-5 28%、Top-5 组分召回 43.8%。500 条贪心测试有效 99.2%、Top-1 12.0%（`experiments/retro-ord-uspto-pretrain-v2/`、`model_cards/retro_v4.md`）。
- 规则模板：`src/chem_ai/chemistry/retrosynthesis_templates.py` 提供酯/酰胺水解逆推候选并与模型合并去重；乙酸苯酯 `CC(=O)Oc1ccccc1` 首选 `CC(=O)O.Oc1ccccc1`（乙酸 + 苯酚），候选明确标注来源。
- 条件建议：`experiments/condition-retro-v1/` 测试集（8,000 条）溶剂 Top-3 命中 68.7%、试剂/催化剂 Top-3 命中 84.6%、温度 MAE 36.6°C（R² 0.316）、时间 MAE 7.23 小时（R² -0.048）；概率 <0.1 的条目隐藏，输出标注为数据驱动建议。
- OOD/拒答：Tanimoto 阈值 0.2115、最小平均 token log-prob -0.1014（90% 置信覆盖、99 个校准点），100 条验证样本结构有效 99%、拒答率 14%。
- 工件：`data/splits/{ord-retro-v3,molecules-chembl-v1,ord-uspto-retro-v1}/`、`experiments/{retro-ord-v3,molecule-pretrain-44m-v1,retro-ord-uspto-pretrain-v1,retro-ord-uspto-pretrain-v2,condition-retro-v1}/`、`model_cards/{retro_v4,retro_v3,condition_retro_v1}.md`。
- 边界：Top-1 精确匹配仍只有 13–17%（固定 100 条样本）；模板只覆盖酯/酰胺；USPTO 没有独立留出测试集，验证/测试仍为 ORD；条件（尤其时间与试剂类别）置信度有限，需化学人员复核。

## 解释边界

- 上述指标来自固定小样本或单一数据集，用于验证数据管线、特征/标签格式和基线可运行性。
- 条件推荐的输入只使用底物和目标产物，不把待预测条件作为特征；同一底物+产物反应对不跨切分。
- 产物预测的拒答策略只在 500 条验证样本上校准；低置信度标记用于提示人工复核，不能替代化学审查。
- 候选发现的“新颖”仅是相对训练集指纹相似度的计算标记，不代表实验可行或已发现新反应。
- 产物预测和条件推荐的高分假设不成立：当前产物 Top-1 很低，条件基线较弱；扩大训练数据、模型规模或改进解码前不能用于生产决策。
