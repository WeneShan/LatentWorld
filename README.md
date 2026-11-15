# LatentWorld

研究目标：使用 SGM 生成器提供的动态环境数据，学习可保存图世界信息的连续表示，再探索用 Flow Matching 随新观测更新这种表示。

**当前完成的是 SGM Agent 图记忆的结构及关系证据保存／恢复实验。** 使用 LG-VAE 节点表示，并新增 Bayesian evidence aggregation。旧的 GLM、128×512 slots、Direct Reader 和其他实验分支保留供复核，不代表当前主线。

**当前架构已选择 LG-VAE 节点表示。** 后续主线为“旧节点 latent＋新观测→条件 Flow→新节点 latent”；容量随节点数增长，固定总容量与非实体绑定槽位不再是主线约束。决定、接口边界和待实现步骤见[节点记忆架构](docs/LG_VAE_NODE_MEMORY.md)。

**最新结果（2026-11-15）：** 200 个训练场景、40,000 次有效更新后，属性容差准确率 **91.83%**，整张记忆正确率 **29.5%**，结构整图正确率 **79.5%**。表示为每节点 `24d 结构 + 12d 证据均值 + 12d log precision`，另外保存 registry 和 `q`。1 次/10 次确认的受控计数探针仍未通过，因此质量门为 false；**本轮 Bayesian 重建没有启动 Flow**。更早的短 Flow 诊断已完成但未通过，不代表在线更新成功。

## 最新实验结果

[最新报告与原始指标：关系证据重建及 200 场景扩展](results/2026-11-15_bayesian_evidence_reconstruction/README.md)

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

## 数据与表示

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

仓库包含代码、配置、许可证和小型结果文件。训练数据、缓存、模型权重与 latent tensor 留在本地集群；位置和哈希记录在实验 protocol/manifest 中。

## 第三方实现

LG-VAE 使用 [LG-Flow](https://github.com/asiraudin/LG-Flow) 的官方模型与图变换，固定 upstream commit `89cb0e06eaf23ecede639a4f21bfc1001142ded9`，保留 MIT 许可证及[兼容补丁记录](docs/LG_FLOW_COMPATIBILITY.patch)。SGM、ELF、ChatGLM 等历史依赖的许可证保留在各自 `vendor/` 目录。
