# SGM 图记忆重建实验汇总

整理日期：2026-11-13。本目录汇总 9 个已完成实验及其原始报告，覆盖官方 LG-VAE
验证、数据扩展、训练预算、解码器诊断和 latent 修正蒸馏。

**最近结论：固定解码器、只训练编码器，缓解了联合训练的退化，但没有超过相同起点。**
第 20,000 步验证整图重建率为 44.25%，联合训练为 38.25%；两者仍低于起始模型的
48.30%。两轮最终 `best.pt` 都选择 update 0，即保留原模型，不能算作新的提升。

## 任务与评价口径

数据来自 SGM 模拟器的观测轨迹，并由原 SGM Agent 更新得到记忆图快照。这里重建的是
**Agent 已经保存的图**，不把未观察到的 simulator 世界真值当作图重建目标。
模型重建节点类型、有向连接和关系标签；历史计数、边概率、描述等完整记忆属性尚未验证。

表示为 **N×24 的逐节点连续 latent**，并传递节点行注册表、节点数和磁拉普拉斯参数 `q`。
因此这不是已实现的固定容量 128×512 世界记忆，也不能仅凭这些结果声称净字节压缩。
Decoder 不读取原图邻接矩阵或 encoder 的谱特征。

主指标是所有有效有向边标签和节点类型同时正确的**整图完全重建率**。
边 micro-F1、FP/FN 是辅助指标；错关系类型同时计入 FP 与 FN。
高边 F1 不等于高整图重建率，尤其一张大图出现一条错边即判整图失败。
除 tiny 试验外，普通验证集固定为 20 场景 / 2,000 快照。
表中默认使用 evaluation seed 1501；1502/1503 的原始结果同时保留。
三个 evaluation seed 是同一训练模型的随机调制重评估，**不是三次独立训练**。

## 数据规模与预算

| 实验 | 训练场景 / 图 | 更新次数 | 所选 checkpoint | 验证整图正确率 | 边 F1 | 最后一步整图正确率 |
|---|---:|---:|---:|---:|---:|---:|
| 官方模型 tiny | 8 个选定快照 | 8,000 | 2,000 | 0 / 20 | 71.2214% | 0 / 20 |
| 原始 100 场景 | 100 / 10,000 | 40,000 | 38,000 | 33.45% | 98.0916% | 33.05% |
| 100 场景 + hard-edge loss | 100 / 10,000 | 40,000 | 40,000 | 29.55% | 98.1863% | 29.55% |
| 只扩展至 500 场景 | 500 / 50,000 | 40,000 | 36,000 | 52.05% | 99.3456% | 50.30% |
| 只扩展至 1,000 场景 | 1,000 / 100,000 | 40,000 | 38,000 | 48.30% | 99.3686% | 46.70% |
| 1,000 场景继续训练 | 1,000 / 100,000 | 累计 80,000 | 仍为 38,000 | 48.30% | 99.3686% | 44.35% |

Tiny 的训练重建为 7/8，不能将其看作泛化成功。其余规模实验的 batch 均为 8：
40,000 次更新分别对应 32、6.4、3.2 个训练集遍历，因此“更多数据”比较固定了更新预算，
没有固定 epoch 数。80k 延长实验沿用原学习率时间表，40k 后保持 1e-5，没有重启调度。
更多数据在 100→500 时有收益，但 500→1,000 和 40k→80k 未产生单调提升。

## Decoder 与逐图 latent 诊断

以下来自 500 场景模型，缓存 latent 的本轮基线为 **51.90%**；不要把它与重新编码的
52.05% 当作完全相同的测量。两个 decoder 分支都冻结 encoder，使用训练图标签训练
10,000 次更新，在第 9,000 步选到最好 checkpoint。

| 分支 | 验证整图正确率 | 边 F1 |
|---|---:|---:|
| 缓存 latent 原模型 | 51.90% | 99.3472% |
| 固定 encoder，微调原 decoder | 54.05% | 99.3749% |
| 固定 encoder，改用 pair MLP decoder | 35.80% | 98.7540% |

另一个 **oracle latent fitting** 实验固定 encoder 和 decoder，只把每张图的 latent
当作优化变量：20 个验证场景 × 时刻 25/50/75/100，共 80 张图，从 **35/80 → 80/80**。
每图最多 300 步，并使用该验证图的真实连接标签修正 latent。
这说明这些图存在更好的可解码 latent；它既不是 encoder 已经学会的输出，也不是普通
验证泛化成绩。该诊断不导出优化后 latent，不作为 Flow GT。

## 将修正后的 latent 蒸馏回 encoder

两个实验均从同一个 1,000 场景模型的 best checkpoint（原 update 38,000）出发，
相同 train/val、seed 41、batch 8、20,000 outer updates、相同损失和 LR schedule。
只在训练图上做最多 30 次 inner latent optimization，再学习生成这些修正目标。
验证和导出只做一次 encoder/decoder 前向，不在验证图上修正 latent。

| 项目 | 联合训练 E+D | 固定 D、只训练 E |
|---|---:|---:|
| 起始验证整图正确率 | 48.30% | 48.30% |
| 新训练 checkpoint 最好成绩 | 46.40%（6k） | 47.55%（6k） |
| 最后 20k 整图正确率 | 38.25% | 44.25% |
| 最后 20k 边 F1 | 99.1666% | 99.3537% |
| 固定 2,000 图训练探针：起点 → 最后 | 59.50% → 61.65% | 59.50% → 61.85% |
| 最终选择的 checkpoint | update 0 | update 0 |
| Inner optimizer steps | 93,719 | 99,503 |

固定 decoder 的参数和全部缓冲区 SHA-256 前后一致，decoder 梯度日志均为 0；
encoder 仍从固定 decoder 接收重建梯度。完整性证据见该轮的 `decoder_integrity.json`。
Slurm step `3163643.6` 正常完成（exit 0），用时 01:06:20；父 Jupyter allocation
之后到期并不表示本轮训练超时。联合训练作业为 `3167489`。

当前能支持的结论是：本次固定 decoder 减轻了退化，但尚未把逐图 latent 修正的收益
转成未见图上的 encoder 泛化提升。训练探针升高、验证下降，与泛化不足相符；
尚不能据此确定唯一机制，也不能宣称 latent matching 的权重或 decoder 漂移已被证明是根因。
本轮没有训练 Flow，因此这些结果不能用于判断 Flow Matching 是否适合世界模型。

![训练规模与 latent 修正验证曲线](figures/reconstruction.svg)

## 文件索引与可核验性

- [summary.csv](summary.csv) / [summary.json](summary.json)：区分 selected checkpoint 与 last update。
- [learning_curves.csv](learning_curves.csv)：174 条中间验证记录，包括失败和回退。
- [training_samples.json](training_samples.json)：按原日志频率记录的训练统计，不是每一步的完整统计。
- `runs/<run>/`：原样复制的 results、protocol、status、latest metrics 和冻结校验。
- `execution/`：启动清单、GPU 预检，以及可用的历史源码快照；launch 的状态可能是启动时状态，
  完成状态应以对应 run 的 status/results 为准。
- [manifest.json](manifest.json)：原文件路径、大小、SHA-256 和生成文件校验值。
- [复现说明](../../docs/REPRODUCING_GRAPH_RECONSTRUCTION.md)：环境、数据生成与命令。

此包不包含训练数据、prepared tensor cache、模型权重或 latent tensor 导出。
原始大文件保留在集群 `runs/` 与工作区 `dataset/`，报告中的路径和哈希用于定位它们。
本归档没有加载数据/检查点，没有访问 test，也没有启动额外训练。

在保留本地 runs 的工作区重建归档：

```bash
python scripts/archive_lg_vae_results.py --output results/NEW_ARCHIVE
python scripts/plot_lg_vae_archive.py --archive results/NEW_ARCHIVE
```
