# 数据卡 — ORD 反应数据集 v1

## 数据来源与许可

- 主数据源：Open Reaction Database (ORD)，固定 GitHub 源提交 `5274485bd65df23794517aef6a3f6e0ac982a8ce`，Hugging Face 镜像清单提交 `6eab1584f228ef2a814c6a63569cb6c842cea2cb`。
- 原始文件：94 个 Parquet，1,285,631,196 字节，逐文件大小与 SHA-256 校验通过，保存于 `data/raw/ord-full/`。
- 许可：ORD 数据为 CC-BY-SA-4.0（不同于仓库代码许可）；归属与相同方式共享义务在再分发数据或模型前需复核。
- USPTO Figshare 5 个原始压缩包已下载并 MD5 校验（1,494,665,893 字节，`metadata/uspto-lowe-figshare-5104873.json`），但许可元数据仍为空，未用于本数据卡切分/训练；ChEMBL 37 完整 PostgreSQL 转储已下载并 SHA-256 校验（主文件 2,088,889,426 字节，含文档共 2,088,927,915 字节，`metadata/chembl-37.json`，CC-BY-SA-3.0），尚未做 ETL；PubChem/文献未纳入。

## 处理流程与规模

- 标准化规则：`ord-product-normalization-v3`，逐条流式读取 Reaction 消息，SQLite 暂存，保留数据集/反应 ID、专利/DOI/出版物来源、条件、产率/转化率、原子映射质量。
- 原始消息 2,429,275；可用反应记录 2,342,288；剔除跨切分输入 186,506；合并重复 input/product 560,417；最终随机切分输出 1,101,733 条。
- 过滤计数：多产物/歧义 45,650、超长 20,954、不可读 14,807、产物已在输入 4,894、非法输入 655、缺产物 27。
- 字段覆盖率（可用消息）：conditions 80.25%，temperature 42.79%，reaction_time 43.21%，yield 44.11%，pressure 4.67%，mapping_present 94.91%，mapping_valid 91.88%，conversion 0.13%。
- 随机切分 `data/splits/ord-full-v1`：train/validation/test = 982,307 / 60,863 / 58,563；跨切分输入与来源组已隔离。

## 严格切分

| 切分 | 分组方式 | train / validation / test | 泄漏记录 |
|---|---|---:|---|
| source | ORD dataset + 来源组连通组件 | 1,100,882 / 678 / 173 | 来源组泄漏 0（组分高度不均衡） |
| scaffold | 产物 Murcko scaffold | 905,130 / 89,848 / 106,755 | scaffold 泄漏 0；记录来源组重叠 58,418（scaffold 切分的固有限制，已在 manifest 标明） |
| temporal | 来源组按 ORD 数据集名称最早年份整组划分；无年份组入 train | 892,593 / 117,786 / 91,354 | 来源组泄漏 0；test 年份 2015–2016，validation 2013–2014 |

- temporal split 清单：`data/splits/ord-full-temporal-v1/manifest.json`。
- scaffold 切分按产物骨架分组，同一来源（专利/DOI）可因不同产物骨架跨切分；manifest 明确记录 `source_group_leakage=58418`，不将其宣称为来源隔离切分。

## 逆合成派生数据集

- `data/splits/ord-retro-v1`：从 6 个 USPTO grants 原始 Reaction 消息扫描 750,594 条，按组分角色提取 REACTANT 与单一产物，抽样 150,000 对；去除重复 pair 16,868 条、跨切分产物行 1,922 条后，train/validation/test = 104,659 / 13,329 / 13,222；拒绝明细：缺失/歧义产物 9,336、产物出现在反应物中 1,431、超长 5,689；来源组泄漏 0、跨切分产物重叠 0。
- `data/splits/ord-retro-v2`：在 v1 基础上筛选有机反应物组分（含碳且重原子数 ≥2，排除无机离子/碳酸盐及常见溶剂试剂，最多 4 个组分），保留 103,445 / 13,221 / 13,098 条，平均目标约 2 个有机组分，来源组泄漏 0。
- 输入为单一产物 canonical SMILES，目标为排序后的 canonical 点分隔反应物 SMILES；`max_source=128`、`max_target=192`。逆合成数据目前仅覆盖 USPTO grants 2011–2016 的 6 个来源文件，尚未覆盖 ORD 全量来源。

## 主要偏差与限制

- ORD 混合专利抽取、文献补充与高通量实验数据，证据等级与字段完整性不同；本数据卡未逐条区分证据等级。
- 多产物/歧义、超长、不可映射记录被过滤，评测仅覆盖单产物、结构可解析、输入输出长度限制内的记录。
- 条件与产率字段存在单位、测量方法差异（如 PERCENTYIELD、CALCULATEDPERCENTYIELD、NMR/GC 测产率混用），按统一单位转换但仍保留测量类型分组。
- 原子映射质量不足的记录不用于依赖精确反应中心的监督任务，但保留在产物/产率等任务中。
- 数据卡对应版本不包含 ChEMBL/PubChem/文献/独立 USPTO；这些来源需另行许可与采集审查。
