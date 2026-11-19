# LatentWorld

## 最新实验 · 四件物品的联合搜索

机器人观察家庭中的四处家具后，预测下一步四件目标物品的位置，并预先选好要搜索的家具。每件目标物品有两个公开候选位置，四组候选互不重叠。96 个测试家庭中，48 个家庭里的四件物品联动，另外 48 个家庭里的物品独立移动。[任务和生成规则](docs/JOINT_ROUTINE_SEARCH.md)

| 四次检查找齐率 | Flow | 自回归模型 | SGM NEP-GCN | SGM NEP-HEAT | 最近一次观测 |
|---|---:|---:|---:|---:|---:|
| 联动家庭，重新抽取位置 | 38.66% | 43.98% | 16.67% | 14.12% | 29.17% |
| 联动家庭，日常移动 | 70.25% | 67.82% | 55.09% | 53.24% | 50.00% |
| 独立家庭，重新抽取位置 | 6.25% | 6.83% | 5.29% | 4.51% | 10.19% |
| 独立家庭，日常移动 | 35.42% | 37.73% | 37.04% | 41.90% | 28.01% |

在预先指定的主指标“联动家庭重新抽取位置”上，保留每件物品的位置分布、打乱四件物品的组合后，Flow 找齐率从 **38.66% 降到 26.39%**。差值为 **12.27 个百分点**，按家庭配对的 95% 区间为 **8.10 至 16.67**。自回归模型在同一指标上领先 Flow 5.32 个百分点，差值区间覆盖零。[完整对比与区间](results/2026-11-20_sgm_routine_search/test_report.md) · [4 至 7 次检查的结果](results/2026-11-20_sgm_routine_search/test_budgets.md)

实验归档提供三个种子的逐条预测、模型选择记录和复算命令。Release 提供 96/24/96 个训练、验证和测试家庭的数据，以及用于复核的权重。[实验归档](results/2026-11-20_sgm_routine_search/README.md) · [下载数据、权重与结果](https://github.com/WeneShan/LatentWorld/releases/tag/sgm-routine-search-v1)

## 四个物品的联合位置预测与搜索

SGM 程序把每一步的局部观测写入图记忆。LatentWorld 把图结构和观测证据编码为每节点 48 维的连续表示，再用条件离散 Flow 联合生成四件物品在下一时刻的位置。搜索时，模型从八个候选位置中一次选定要检查的地点，四件物品都在选定地点内即为成功。[研究想法](joint_location_prediction_idea.md) · [评估协议](docs/JOINT_NEP_BENCHMARK_V2.md)

### 300 场景实验结果

本轮使用 300 个训练场景、20 个验证场景和 20 个独立测试场景。下表为三个训练种子在同一批 60 个测试时刻上的平均结果。NEP-product 将 SGM NEP 的单物品位置概率相乘，得到四件物品的联合分布。

| 测试指标 | SGM NEP-product | LatentWorld |
|---|---:|---:|
| 单物品位置准确率 | 52.92% | 53.89% |
| 联合 Brier 分数，越低越好 | 0.8694 | 0.8042 |
| 检查 2 个位置，实际找齐率 | 30.00% | 35.56% |
| 检查 3 个位置，实际找齐率 | 37.22% | 55.56% |
| 检查 4 个位置，实际找齐率 | 47.78% | **71.11%** |

检查四个位置时，实际找齐率提高了 **23.33 个百分点**。按真实条件分布评估同一批搜索决策，期望找齐率提高 **12.33 个百分点**，按场景配对的 95% 置信区间为 **+8.08 至 +16.75**。单物品准确率和联合 Brier 差值的区间均覆盖零。[正式测试报告](results/2026-11-18_joint_location_flow_300/comparison_report.md) · [逐种子统计](results/2026-11-18_joint_location_flow_300/comparison_summary.json)

在 1,200 张测试记忆图中，**1,181 张（98.42%）**完整恢复了节点与关系，**153 张（12.75%）**还同时恢复了容差范围内的全部历史属性。验证集的计数和时间指标仍有未达标项。本轮按配置在重建训练结束后启动 Flow，测试其位置生成能力。[记忆重建指标](results/2026-11-18_joint_location_flow_300/test_memory_preservation.json) · [验证质量门](results/2026-11-18_joint_location_flow_300/preservation.json)

### 下载与复现

| 入口 | 内容 |
|---|---|
| [下载完整实验结果 ZIP](https://github.com/WeneShan/LatentWorld/releases/download/joint-location-300-v1/sgm-joint-300-results.zip) | 39 个文件，包含测试报告、三个种子的验证与测试结果、重建指标、训练曲线和作业日志 |
| [数据和模型](https://github.com/WeneShan/LatentWorld/releases/tag/joint-location-300-v1) | 完整数据划分、重建器、NEP 与 Flow 权重、归一化参数和缓存 |
| [复现步骤](results/2026-11-18_joint_location_flow_300/README.md) · [实验配置](configs/joint_nep_300.json) | 环境、文件校验、训练与最终评估命令 |
| [训练入口](scripts/run_joint_benchmark.py) · [模型源码](src/latentworld/) · [测试](tests/) | 数据生成、记忆重建与联合预测的实现 |
| [实验归档](results/README.md) · [进展记录](STATUS.md) | 历史实验、诊断与原始指标 |

## 历史实验 · 2026-11-15 关系证据重建

[报告与原始指标：关系证据重建及 200 场景扩展](results/2026-11-15_bayesian_evidence_reconstruction/README.md)

| 方法 | 训练场景 / 更新 | 属性联合容差准确率 | 整张记忆正确率 |
|---|---:|---:|---:|
| 原证据编码器 | 20 / 4k | 21.11% | 2.00% |
| Bayesian evidence | 20 / 4k | 61.66% | 10.50% |
| Bayesian evidence 扩大规模 | 200 / 40k | **91.83%** | **29.50%** |

三组使用相同的 5 个验证场景、200 个快照。属性指标在每条有效关系上要求支持／反对计数误差 ≤0.5、年龄误差 ≤1 步、最近状态正确；整张记忆还要求全部节点和边结构正确。扩大规模同时增加数据和预算，不能分离两者的贡献。checkpoint 由 val 选择，未访问 test。

## 历史结构重建结果

[完整结果与原始证据：2026-11-13 图重建实验汇总](results/2026-11-13_graph_reconstruction/README.md)

| 实验 | 验证整图完全重建率 |
|---|---:|
| 100 场景，40k 更新，所选 checkpoint | 33.45% |
| 500 场景，40k 更新，所选 checkpoint | 52.05% |
| 1,000 场景，40k 更新，所选 checkpoint | 48.30% |
| 1,000 场景延长至 80k，最后一步 | 44.35% |
| 从相同 48.30% 起点联合训练 encoder + decoder，最后 20k | 38.25% |
| 从相同起点固定 decoder、只训练 encoder，最后 20k | 44.25% |

以上为同一 evaluation seed 1501、2,000 张验证图。延长训练和两轮 latent 蒸馏的 `best.pt` 均保留了更早的 48.30% 模型，不能把它算作新训练的收益。其他 decoder 诊断、80/80 oracle latent fitting 的适用边界、三组评估种子与完整曲线见报告。

## 关系证据重建的数据与表示

```text
SGM Dynamic House Simulator
  → 实际部分观测
  → 原 SGM Agent 程序化更新记忆图
  → 图结构 + 从实际观测构建的关系证据
  → 冻结 LG-VAE + Bayesian evidence encoder → N×48 latent
  → decoder → 节点类型 / 有向边 / 关系标签 / 证据属性
```

Decoder 额外使用节点数、行注册表及磁拉普拉斯参数 `q`，不读取原图或原始计数。证据字段为本项目定义的支持次数、反对次数、距最近有效检查的时间和最近支持状态；它们不等于完整 SGM 原生历史统计，也不是校准的世界概率。当前评估记忆图保真度与保存后重载解码，尚未证明无损压缩、固定总容量或可靠在线更新。

## 复现入口

- [关系证据数据、指标与实现记录](docs/RELATION_EVIDENCE_VALIDATION.md)
- [最新重建与断点续训复现](docs/REPRODUCING_EVIDENCE_RECONSTRUCTION.md)
- [环境、数据采集、训练和结果复现](docs/REPRODUCING_GRAPH_RECONSTRUCTION.md)
- [官方 LG-VAE 适配与指标定义](docs/OFFICIAL_LG_VAE_SGM.md)
- [固定 decoder 的 latent 蒸馏](docs/LG_VAE_ENCODER_ONLY_REFINEMENT.md)
- [历史 Reader / Teacher 流程](docs/LEGACY_README_20260930.md)
- [当前状态](STATUS.md)

| 路径 | 用途 |
|---|---|
| `scripts/expand_sgm_graph_training.py` | SGM 轨迹扩展及图快照提取 |
| `src/latentworld/lg_vae_sgm.py` | 图适配、重建目标与指标 |
| `scripts/train_official_lg_vae.py` | 官方模型训练、验证、预算延长 |
| `src/latentworld/lg_vae_diagnostic.py` | Decoder 与 oracle latent 诊断 |
| `src/latentworld/lg_vae_refinement.py` | 训练图 latent 修正与蒸馏损失 |
| `scripts/train_lg_vae_refinement.py` | 联合训练 / 固定 decoder 训练 |
| `scripts/collect_relation_evidence.py` | 实际观测采集、SGM 回放与保持验证集不变的扩展 |
| `src/latentworld/relation_evidence.py` | 正负证据去重、缺席判据、时间与属性标签 |
| `src/latentworld/bayesian_evidence.py` | 每节点证据均值与精度聚合 |
| `scripts/train_bayesian_evidence.py` | 重建训练、有效更新计数、断点恢复与独立解码验证 |
| `scripts/archive_evidence_results.py` | 小型指标归档与大文件 SHA-256 清单 |
| `vendor/lg_flow/PROVENANCE.json` | LG-Flow 版本与所用源码哈希 |
| `results/2026-11-13_graph_reconstruction/` | 报告、机器可读指标、曲线、历史源码快照 |
| `results/2026-11-15_bayesian_evidence_reconstruction/` | 证据重建、200 场景扩展、中断及续训记录 |

2026-11-15 及更早实验的大型文件按各自报告归档。本次 300 场景实验的数据和权重可从页面顶部的版本下载入口获取。

## 第三方实现

LG-VAE 使用 [LG-Flow](https://github.com/asiraudin/LG-Flow) 的官方模型与图变换，固定 upstream commit `89cb0e06eaf23ecede639a4f21bfc1001142ded9`，保留 MIT 许可证及[兼容补丁记录](docs/LG_FLOW_COMPATIBILITY.patch)。SGM、ELF、ChatGLM 等历史依赖的许可证保留在各自 `vendor/` 目录。
