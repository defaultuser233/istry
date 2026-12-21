# 化学 AI 项目 TODO

> **目标**：构建可复现、可评估的单步反应智能基线，覆盖产物预测、条件推荐、产率预测、新反应候选发现。先完成可信数据管线与基线，再推进共享基础模型和实验闭环。
>
> **边界**：模型生成候选需化学审查；实验操作和验证必须由具备资质与安全条件的人员完成。详细历史清单见 `docs/roadmap_detail.md`。

## 当前阶段（下一步可执行任务）

- [x] 用真实 ORD 样本训练共享编码器的单任务头，先验证产物/条件/产率头可收敛。
- [x] 将统一评估框架接入全部基线，输出分组指标、置信区间和可追溯预测记录。
- [x] 将 OOD 检测接入产物推理与候选审核流程，定义低置信度拒答阈值。
- [x] 补充产物预测的多产物、立体化学评估和典型失败案例。
- [x] 完善条件推荐与产率预测的约束检查、校准和高级基线。
- [x] 增加时间切分（Temporal Split）与随机/骨架/来源切分的对照报告。
- [x] 配置 CI（格式化、静态检查、pytest）并保持 `uv.lock` 可复现。
- [x] 用新实验/训练结果更新模型卡、基准报告和数据卡。
- [x] 提供 Reactio Draw 右侧边栏逆合成 WebUI（同页 ReactioAPI 读写画布 + 本地推理 API + RDKit 结构渲染）。
- [x] 在本机 8GB 显存训练并评估 149M 参数产物预测模型，接入 Pre-LN、预热与余弦学习率调度选项。
- [x] 构建全量 ORD 逆合成数据集 `ord-retro-v3`（含条件字段），训练 44M 逆合成模型与条件预测模型，并在 WebUI/CLI 接入规则模板与条件建议。
- [x] 构建 ChEMBL 分子预训练集 `molecules-chembl-v1` 与 ORD+USPTO Lowe 合并逆合成数据集 `ord-uspto-retro-v1`，完成 44M 分子预训练+逆合成微调（新默认模型 `retro-ord-uspto-pretrain-v2`）。

## 阻塞项（需要外部条件）

| 项目 | 阻塞原因 | 解除条件 |
|---|---|---|
| 300M–1B 共享基础模型 | 本地 8GB 显存、16GB 内存不足 | 租用云 GPU 并确认预算、数据版本与评估方案后 |
| 大规模云端预训练/多卡训练 | 本机无法承载长时训练 | 完成小规模原型和显存/吞吐实测后 |
| 真实实验验证闭环 | 缺少实验合作、人工审核和安全流程 | 建立实验合作与审核流程后 |
| 文献/补充材料数据 | 需逐来源确认版权与再利用许可 | 记录许可与来源证据后 |

## 已完成里程碑

| 里程碑 | 结果 | 证据 |
|---|---|---|
| ORD 全量接入 | 94 个 Parquet、1,285,631,196 字节全部通过大小与 SHA-256 校验 | `metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json` |
| ORD 标准化与切分 | 2,429,275 条原始消息，2,342,288 条可用；train/validation/test 为 982,307 / 60,863 / 58,563 | `data/splits/ord-full-v1/manifest.json`、`quality_report.json` |
| 严格泛化切分 | source split 来源组泄漏 0（1,100,882/678/173）；scaffold split scaffold 泄漏 0（905,130/89,848/106,755，manifest 如实记录来源组重叠 58,418）；temporal split 来源组泄漏 0 | `data/splits/ord-full-{source,scaffold,temporal}-v1/manifest.json` |
| 产物预测基线 | 约 146 万参数 Transformer；测试 Top-1 0.2%，结构有效率 71.0%；beam-5 Top-5 2% | `experiments/product-ord-full-local/`、`experiments/product-ord-full-local-beam5/` |
| 149M 本地产物模型 | 149,260,869 参数 Pre-LN Transformer（width 768 / 9 层 / 12 头）；100k 抽样 5 轮后在全部 982,307 条训练样本上续训至 epoch 10（约 13.9 小时，bf16，峰值保留显存 5.7–6.8GB）；同口径 500 条测试样本验证 loss 0.1644、测试 loss 0.1636、结构有效率 98.0%（490/500）、Top-1 30.8%（154/500），显著优于 1.46M 基线；Post-LN 无预热崩溃对照与 `--resume` 续训流程已保留 | `experiments/product-ord-full-150m-resume2/`、`model_cards/product_150m.md` |
| 产率预测基线 | Morgan + Random Forest；测试 MAE 21.11、R² 0.187、Spearman 0.399；10%–90% 区间覆盖率 63.5% | `experiments/yield-ord-full-local/` |
| 条件推荐基线 | Pfizer HTE；测试溶剂 Top-5 hit 0.637、micro-F1 0.102；温度 MAE 22.38°C | `experiments/condition-pfizer-hte-local/` |
| 新反应候选发现基线 | 代码化候选生成、有效性与约束检查、新颖性/多样性评分、审核表与实验队列 | `experiments/discovery-ord-full-local/`、`src/chem_ai/discovery/` |
| 共享多任务原型 | 1,197,992 参数共享编码器 + 四任务头；GPU 冒烟通过，峰值保留显存最高 318 MiB | `experiments/multitask-smoke-v1/metrics.json`、`reports/architecture_v1.md` |
| 共享编码器真实数据单任务头 | 产物/条件/产率头验证损失分别降至 1.190/0.389/0.099；条件标签 Top-5 0.728/0.844，产率测试 MAE 22.45；峰值保留显存 194–342 MiB | `experiments/shared-{product,condition,yield}-ord-v1/`、`src/chem_ai/training/foundation_real.py` |
| 统一评估报告 | 四个基线均输出 `report_validation.json`/`report_test.json`，含 bootstrap 95% CI、分组指标和逐条可追溯预测记录 | `experiments/*/report_*.json`、`src/chem_ai/evaluation/framework.py` |
| OOD、拒答与产物诊断 | 产物推理默认加载 OOD/拒答策略（OOD 阈值 0.2430、最小 token log-prob -0.4750，验证集拒答 34.4%）；候选审核低置信度标记 25%（19/76）且接受需显式覆盖；多产物/立体化学诊断输出 | `experiments/product-ord-full-local/{ood_detector,refusal_policy.json,product_diagnostics.json}`、`experiments/discovery-ord-full-local/report_test.json` |
| 约束、校准与高级基线 | 产率验证集校准区间测试覆盖率 80.34%；条件 Platt ECE 溶剂 0.0274→0.0188；约束检查 0 违规；产率 HGB 测试 MAE 20.77、条件 HGB 试剂/催化剂 micro-F1 0.274 | `experiments/yield-ord-full-local/analysis.json`、`experiments/condition-pfizer-hte-local/metrics.json`、`experiments/{yield-ord-full-local-hgb,condition-pfizer-hte-local-hgb}/` |
| 时间切分与切分对照 | temporal split 892,593/117,786/91,354（测试 2015–2016，来源组泄漏 0）；随机/骨架/来源/时间同预算 ProductTransformer 对照报告 | `data/splits/ord-full-temporal-v1/manifest.json`、`reports/split_comparison_v1.md` |
| 单步逆合成基线 | `ord-retro-v2` 数据集 103,445 / 13,221 / 13,098（角色感知、有机组分筛选、零组/产物泄漏）；约 145 万参数 Transformer 验证损失 1.181→0.536；beam-5 测试有效率 71%、Top-1 精确 2%、Top-5 精确 4%、Top-5 组分召回 8%；OOD/拒答策略已接入 | `data/splits/ord-retro-v2/`、`experiments/retro-ord-v2/`、`model_cards/retro_baseline.md`、`src/chem_ai/datasets/retro.py`、`src/chem_ai/training/retro.py` |
| 分子预训练与全量逆合成 | ChEMBL 37 `molecules-chembl-v1` 2,668,711 个唯一分子（2,135,102 / 266,725 / 266,884，剔除 131,130 个 ORD 验证/测试重叠分子），44M 掩码 SMILES 预训练 3 轮，验证损失 0.0456→0.0202、测试 0.0205；`ord-uspto-retro-v1` = ORD 1,012,101 + USPTO Lowe 420,912 = 1,433,013 条训练（验证/测试保持 ORD 60,080/58,828，泄漏 0）；新默认 44M v4 微调 6 轮验证损失 0.1308，beam-5 测试有效 99%、Top-1 13%、Top-5 28%、Top-5 组分召回 43.8%，500 条贪心 Top-1 12.0%、有效率 99.2%（旧 ORD-only 基线 Top-1 16%、Top-5 26%、召回 40.0%）；OOD/拒答校准阈值 0.2115、logprob -0.1014，验证拒答率 14%；模板候选与逐候选条件建议保留 | `data/splits/{molecules-chembl-v1,ord-uspto-retro-v1,ord-retro-v3}/`、`experiments/{molecule-pretrain-44m-v1,retro-ord-uspto-pretrain-v1,retro-ord-uspto-pretrain-v2,retro-ord-v3,condition-retro-v1}/`、`model_cards/{retro_v4,retro_v3,condition_retro_v1}.md`、`src/chem_ai/datasets/{molecules,uspto_lowe}.py`、`src/chem_ai/training/pretrain.py` |
| 逆合成 WebUI | 直接提供 Reactio Draw 完整界面并在右侧边栏注入“逆合成”标签页（非 iframe）；通过同页 `ReactioAPI` 读写画布，支持单步候选、RDKit 结构图、置信度/OOD 提示、逐候选条件与片段逐级探索；31 项 pytest 含页面注入/API/渲染/拒答/规则模板测试 | `src/chem_ai/serving/webui.py`、`src/chem_ai/serving/retro_engine.py`、`src/chem_ai/web/retro_panel.{js,css}`、`tests/unit/test_webui.py` |
| 外部数据库原始下载 | ORD 94 文件 1,285,631,196 字节校验通过；USPTO Figshare 5 文件 1,494,665,893 字节 MD5 校验通过（许可字段为空，所有者确认本地研究使用）；ChEMBL 37 PostgreSQL 完整库 2,088,889,426 字节与 `chembl_37_chemreps.txt.gz` 279 MB SHA-256 校验通过 | `metadata/ord-data-5274485b...json`、`metadata/uspto-lowe-figshare-5104873.json`、`metadata/chembl-37.json`、`data/raw/{ord-full,uspto,chembl}/` |
| 工程与文档 | `uv.lock`（含 ruff）、31 项 pytest、ruff lint/format 通过、GitHub CI、统一采集接口、模型卡、数据卡与基准报告 | `.github/workflows/ci.yml`、`pyproject.toml`、`tests/`、`model_cards/`、`reports/data_card_v1.md`、`reports/benchmark_report_v1.md` |

## 阶段路线图

| 阶段 | 状态 | 下一步重点 |
|---|---|---|
| M0 数据源登记与采集 | ORD/USPTO/ChEMBL 原始数据已下载 | 按许可补 PubChem/文献等来源并做 ETL |
| M1 Schema 与预处理 | 初版完成 | 组分角色、条件/产率深度标准化与迁移测试 |
| M2 数据切分与基线 | 完成 | 按新结果迭代更强模型 |
| M3 共享基础模型 | 本地原型完成，云端训练阻塞 | 真实数据单任务头训练、预训练任务与联合训练设计 |
| M4 评估与可靠性 | 当前阶段完成 | 后续补充跨来源/外部数据验证 |
| M5 候选发现与反馈 | 候选与审核工具初版完成，实验闭环阻塞 | 审核界面、实验数据回流与主动学习实验 |
| M6 服务与发布 | 文档、模型卡、数据卡与逆合成 WebUI 完成 | 云端推理 API、监控、版本回滚和发布检查（需云资源/后续阶段） |

## 使用约定

- `[x]` 表示有代码、测试、实验或文档证据；不要把外部阻塞项放进当前阶段清单。
- 优先级只维护在“当前阶段”和“阻塞项”；完整历史细节查 `docs/roadmap_detail.md`。
- 每次完成工作后更新本页“已完成里程碑”与相关证据路径。
