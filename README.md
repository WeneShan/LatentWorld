# LatentWorld

研究目标：使用 SGM 生成器提供的动态环境数据，学习可保存图世界信息的连续表示，再探索用 Flow Matching 随新观测更新这种表示。

**当前完成的是 SGM Agent 图记忆的编码／重建实验。** 最新验证对象为官方 LG-VAE 的 `N×24` 逐节点 latent；它尚不是固定容量世界记忆，最新系列也尚未启动 Flow。旧的 GLM、128×512 slots、Direct Reader 和其他实验分支保留供复核，不代表当前已验证方案。

## 最新实验结果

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
  → directed typed graph snapshots
  → LG-VAE encoder → N×24 latent
  → decoder → 节点类型 / 有向边 / 关系标签
```

Decoder 额外使用节点数、行注册表及磁拉普拉斯参数 `q`。历史计数、概率和描述等属性尚未完整重建；不宣称净字节压缩或已经实现在线 Flow 世界模型。评估的是记忆图保真度，不是原 SGM 的物品位置预测准确率。最新系列不读取 test。

## 复现入口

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
| `vendor/lg_flow/PROVENANCE.json` | LG-Flow 版本与所用源码哈希 |
| `results/2026-11-13_graph_reconstruction/` | 报告、机器可读指标、曲线、历史源码快照 |

仓库包含代码、配置、许可证和小型结果文件。训练数据、缓存、模型权重与 latent tensor 留在本地集群；位置和哈希记录在实验 protocol/manifest 中。

## 第三方实现

LG-VAE 使用 [LG-Flow](https://github.com/asiraudin/LG-Flow) 的官方模型与图变换，固定 upstream commit `89cb0e06eaf23ecede639a4f21bfc1001142ded9`，保留 MIT 许可证及[兼容补丁记录](docs/LG_FLOW_COMPATIBILITY.patch)。SGM、ELF、ChatGLM 等历史依赖的许可证保留在各自 `vendor/` 目录。
