# 关系证据保存／恢复与在线更新：首轮验证

2026-11-13。用户授权设计关系证据并验证两个能力：压缩后保存／恢复，以及
根据新观测在线更新。这里记录已实现的协议和运行入口，效果以输出指标为准。

本文保留各阶段的时间顺序，早期“已启动／待完成”描述是当时状态。
截至 2026-11-15 的完成状态、同口径汇总及原始报告见
[关系证据重建归档](../results/2026-11-15_bayesian_evidence_reconstruction/README.md)。
最新 Bayesian 200 场景续训已完成，本轮未启动 Flow。

## 证据语义与数据

沿用原 SGM 生成器和原 Agent 拓扑更新，但不把原 `times_observed` 等字段
直接当作正负证据。`relation_evidence_v1` 根据公开观测单独生成：

- 每个 event ID 只处理一次，同事件内重复描述／关系只计一次。
- 正观测增加该有向、有类型关系的支持量。
- 只有 `exhaustive=true` 且 detection probability 为 1 的位置检查，才能对
  此位置中已记录但本次缺失的关系增加反对量。
- 不因在别处见到同描述对象而否定旧位置；不把漏检、遮挡当作反证。
- 保留关系记录，恢复 `support / contradict / age / last_supported`。
  age 表示距最后一次有效检查该关系的时间，包含支持和反对检查。
- 暂无时间衰减。展示分数为 `(1+support)/(2+support+contradict)`，只解释为
  平滑历史支持分数，不是校准的当前世界概率。

新采集 20 train / 5 val 场景，每场景 40 步，种子分别为 700000–700019、
710000–710004。每步只检查一个家具位置，但该位置检测完整。因此这是动态
世界中的部分观测，不是把整个世界交给模型。未读取 test，也未落盘 simulator
隐藏真值；原有 0.75 检测率数据和历史结果保持不变。

数据路径：`/gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence_v1_20261113_035000`。
终末证据审计：train 支持 3965、反对 1529；val 支持 974、反对 406。
真实训练支持计数最大为 9，验证最大为 8；“1 vs 10”是额外受控属性扰动，
其中 10 略超训练计数范围，必须与分布内的恢复指标分开解释。

## 模型实际变化

使用 `runs/lg_vae_data500_20261104_180600/best.pt` 的官方 LG-VAE 结构参数。

```text
图结构                         图结构 + 新证据特征
  ↓                                ↓
冻结的 LG-VAE encoder           扩展的 LG-VAE encoder
  ↓                                ↓
结构节点向量 24d                证据节点向量 24d
                 ↓ concatenate
              每节点 48d
            ↙            ↘
冻结的结构 decoder       新关系属性头
节点 / 边 / 关系         正负证据 / 年龄 / 最近状态
```

证据分支复用官方 `EncodermLPE` 结构，加入节点观察特征和边历史特征投影；
属性头使用有序节点向量、关系查询与 pooled latent。原结构 encoder/decoder
参数和缓冲区冻结，并在训练结束后与起点逐项比较。为取得确定性目标，两条
encoder 的 modulation 设为 0，目标取 eval posterior mean；这与历史随机
modulation 评价设置不同，当前结构参考线需在新数据上重新报告。

表示容量为 `N×48`，加 registry 与全局 `q`，不是固定容量或无损字节压缩。
属性加入前后的网络并非原样官方 LG-VAE，新增部分明确属于本项目适配。

## 在线 Flow

3 层、128 hidden 的双向 Transformer 接收：旧节点状态、当前观测 tokens、
公开身份编码、birth mask、环境时间间隔和 Flow 时间。节点身份代码不包含
关系或历史计数；只从当前观测追加新对象，不读取未来节点全集。

预测节点 48d latent 和一个全局规范化 `log(q)`。旧状态按公开 key 显式映射，
新增行先用标准化零初值，再由条件 Flow 更新。Decoder 使用预测的 `q`，不从
目标图获得它；初始状态只编码公开静态布局。

训练：4000 次证据 codec updates，再 4000 次 Flow updates；初期 teacher
forcing，随后在 4 步窗口中逐渐使用模型自己采样的旧状态。Flow 使用标准
速度匹配，warmup 后增加冻结 decoder 上的结构与属性损失。目标归一化统计
只由 train 拟合。正式评估使用 16 步 ODE，并从初始公开布局连续滚动 40 步。

两个阶段均为本次授权的有界验证：即使 codec 属性门未通过，也运行预定的
短 Flow 诊断，以测量附加误差；此时报告明确标记诊断性质，不宣称有效的
完整世界记忆。不会继续其他实验、额外种子或大规模训练。

## 验证与产物

- `data_audit.json`：输入哈希、场景数、支持／反对事件、计数范围。
- `codec_best.pt / codec_last.pt`：证据模型；best 只用 val 属性指标选择。
- `latents_only.pt`：只有节点 latent、q、公开 registry 和场景／步数；重新
  加载后直接解码，不运行 encoder，不读取原始证据作为 decoder 输入。
- `reconstruction.json`：train/val 结构及属性误差、同拓扑属性扰动、zero/
  foreign latent 对照、冻结参数完整性。
- `decoded_examples.json`：从保存的 latent 解码的图与历史支持分数。
- `flow_last.pt`：条件 Flow 与 train-only 归一化参数。
- `online.json`：teacher-forced 单步 ODE 与完整 online rollout，逐 horizon
  指标，新关系／变化证据／保留证据分组，以及匹配噪声的条件屏蔽检查。
- `online_decoded_examples.json`：各验证场景第 40 步实际预测记忆的解码。
- `results.json / status.json`：综合结果与完成状态；运行异常写入 failure。

结构错边、漏边不因属性评价而隐藏：报告 joint edge+attribute recall，以及
要求整图结构正确且所有有效属性在容差内的 `whole_memory_accuracy`。
计数容差 ±0.5，年龄 ±1，最后支持状态必须正确。分别报告支持／反对状态，
避免只预测多数类也得到高分。

属性 gate 为 val 容差准确率 ≥90%、反对状态准确率 ≥90%，且受控 1/10 probe
至少 90% 在 ±1 内。online gate 另要求属性 ≥85%、相对 codec 的边 F1 下降
不超过 2pp。它们不是“整张记忆无损”的判据；后者单独由 whole memory 指标
说明。没有把低 MSE 或短程序成功等同于学习成功。

## 运行与验证记录

代码：`src/latentworld/relation_evidence.py`、`src/latentworld/lg_evidence.py`、
`scripts/train_lg_evidence_flow.py`；配置：`configs/lg_relation_evidence_flow.json`。
SGM 收集和 Agent 回放使用独立进程，入口 `scripts/collect_relation_evidence.py`。

28 项相关测试通过；GPU smoke 覆盖证据训练、保存重载、Flow 的 decoder-loss
反传、采样条件训练、完整 rollout、干预与 JSON 导出。smoke 每阶段仅 4 次
更新，质量门未通过符合预期，不能作为训练效果结果。

主验证复用已授权分配 3175065，实际 step **3175065.7** 已确认 RUNNING，
节点 gpu3090n5，单张 RTX 3090（24GB）。
应用预算最多 4 小时，srun step 最多 5 小时；启动时分配剩余超过 13 小时。
启动记录与实际命令：
`runs/relation_evidence_launch_20261113_035000/training_launch.json`。
标准输出／错误：同目录 `training.out / training.err`。
结果目录：`runs/lg_relation_evidence_flow_20261113_040400/`。
只检查应用启动，不设置持续轮询。

## 首阶段已返回结果

启动确认时 codec 已完成 4000 次更新；按预定 val 指标选中 update 3500。
200 个验证快照来自 5 个独立场景，并非 200 个独立场景。

| 指标 | 验证结果 |
|---|---:|
| 结构整图正确率 | 79.50% |
| 边 F1 | 99.17% |
| 最近支持／反对状态正确率 | 94.44% |
| 支持、反对计数 MAE | 0.662 / 0.253 |
| 年龄 MAE（步） | 2.149 |
| 四种属性同时满足容差 | 21.11% |
| 结构和全部属性同时正确的整张记忆 | 2.00% |

保存 latent 后重载解码已执行，原结构参数／缓冲区完整性检查通过。
受控 1 vs 10 支持计数扰动虽然预测顺序正确，但数值仍集中在约 1 附近，
20 对均未同时落入 ±1。结合分布内属性误差，不能宣称证据已可靠压缩恢复。
当前是“结构大体可恢复、证据精度不足”，属性 gate 未通过。79.5% 使用新的
短轨迹数据和确定性编码策略，不应与旧数据的整图结果直接比较为提升。

原在线 Flow 诊断现已完成；`status.json` 的 codec/online gate 均为 false。
具体在线数值以该目录 `online.json` 和 `results.json` 为准，不把程序运行等同能力通过。

## Bayesian evidence reconstruction，2026-11-13

根据 [Bayesian Context Aggregation](https://openreview.net/forum?id=ufZN2-aehFa)
采用高斯自然参数的精度相加，按
[TGN](https://arxiv.org/abs/2006.10637) 的消息绑定思路把源节点、目标节点、
关系、接收端角色和时间绑定后编码。这是论文机制的项目适配，不是完整复现
BA 或 TGN。RKN 的状态转移不混入本轮保存／恢复实验。

原结构 encoder/decoder 冻结，24d topology 不变。证据通道由原 24d mean
改为 **12d mean + 12d log precision**，总计仍为每节点 48 维。每个已有关系
总结生成 support、contradiction、latest-check 三种因子；前两类分别按有效
支持／反对次数加权，最后一类携带年龄、最近支持状态及 Fourier 时间特征。
每个因子分别发送至两端，接收端角色明确区分。

对于接收节点，固定先验为 N(0,I)，累积：

```
precision = 1 + sum(count * learned_factor_precision)
information = sum(count * learned_factor_precision * learned_factor_mean)
mean = information / precision
stored_z = [frozen_topology, mean, log(precision)]
```

这些是 learned pseudo-observations；precision 不是已校准的关系概率。
本轮每张累计证据快照从先验重新编码，不把累计计数再次加进旧 posterior，
因此不会把同一观测重复累积。是否能正确解码逐关系证据仍须实测；保存
precision 不等于保证无损。没有额外的原始计数表提供给 decoder。

结构 latent 保留每节点身份坐标，但节点数仍可变化；当前不是固定总容量。
磁性电荷 q 与公开 registry 仍随 latent 保存，不能描述为只存一个无侧信息的
向量。本轮不验证 q 的在线预测，也不验证递归更新。

训练沿用 20 train / 5 val × 40 步、seed 41、batch 2、4000 updates、
AdamW 2e-4、相同属性损失、容差及 best 选择指标。编码器结构与可训练参数量
有变化，因此这是同表示容量和更新预算的比较，不是等参数量的单因素消融。
新 runner 校验旧、新输入文件 SHA-256、结构 checkpoint 和训练预算一致。

原始关系属性头保留。评估包括：

- 真正保存／重新加载 `latents_only.pt` 后解码；不调用 encoder。
- 结构整图正确率、属性 MAE、属性联合容差和 whole-memory accuracy。
- zero/foreign 全 latent，以及只清除／替换 evidence 的干预。
- 同图 support=1/10 对照；10 超过训练最大计数 9，单独标明为外推诊断。
- base 参数与缓冲区逐项相等检查。

新增文件：`src/latentworld/bayesian_evidence.py`、
`scripts/train_bayesian_evidence.py`、`scripts/run_bayesian_evidence.sh`、
`configs/lg_bayesian_evidence.json`、`tests/test_bayesian_evidence.py`。
16 项新旧相关测试通过，GPU smoke step 3175065.9 完成，保存重载／评估流程
通过；4 次更新的 smoke 不代表重建质量合格。

正式结果目录：`runs/lg_bayesian_evidence_20261113_132719/`。
启动命令、分配、stdout/stderr 记录在
`runs/bayesian_evidence_launch_20261113_132719/launch.json`。
本轮入口只训练重建，**不会启动 Flow**。完成后 `comparison.json` 将按同样
指标直接对比原 `lg_relation_evidence_flow_20261113_040400` 重建结果。

### 正式结果

step **3175065.10** 已 COMPLETED，exit 0，耗时 2 分 30 秒；4000 次更新
完成，按预定指标选中 update 4000。两轮的数据文件哈希、冻结结构 checkpoint
和训练预算均一致。验证集为 5 个场景的 200 个快照，共 11519 条证据记录。

| 指标 | 原证据编码器 | Bayesian 适配 |
|---|---:|---:|
| 结构整图正确率 | 79.50% | 79.50% |
| 属性联合容差准确率 | 21.11% | 61.66% |
| 整张记忆：结构与所有属性同时正确 | 2.00% (4/200) | 10.50% (21/200) |
| 最近支持状态准确率 | 94.44% | 96.56% |
| 支持计数 MAE | 0.662 | 0.342 |
| 反对计数 MAE | 0.253 | 0.112 |
| 年龄 MAE（步） | 2.149 | 0.655 |

train 属性容差准确率为 68.90%，整张记忆 16.63%；因此残余误差不仅存在于
验证数据。原结构参数和缓冲区逐项一致，保存后重载 latent 的独立解码通过。

只干预 evidence 坐标、保持 topology/q 不变时，同一 4-scene 子集的属性准确率：
normal 60.62%、zero evidence 1.56%、foreign evidence 1.45%。donor 场景不参与
该子集评分，不能将 60.62% 与全部 5-scene 的 61.66% 混为一个统计口径。

同图 support=1/10 的 20 对探针均保持预测顺序，均值分别为 1.07/6.71，
没有一对同时落入 ±1。10 是训练范围外的计数，结论是高计数外推仍低估，
不能直接当成分布内成功率。分布内属性准确率也未达到 90%，所以 codec gate
仍为 false；本轮未启动 Flow、未访问 test。

这支持“当前 BA/TGN 机制适配提高证据恢复”的局部结论，不证明单独哪种机制
造成收益，也不证明无损记忆或概率校准；只有一个 seed、5 个验证场景。

### 扩大训练规模

用户授权扩大当前方法的训练规模。新增配置
`configs/lg_bayesian_evidence_200.json`：200 train / 原 5 val，40 步／场景，
40000 updates，batch 2；平均每张快照的抽样次数仍约 10 次。
模型文件、48d 表示、冻结结构 checkpoint、损失、AdamW、每 500 次评估及
容差均保持不变；证据网络从 seed 41 重新初始化，不续接小规模 best 权重。

`collect_relation_evidence.py --extend-from` 将旧 20 train 和全部 5 val 的
公开轨迹、提取图原样复制至新目录，校验公开数据与图文件哈希、生成器和
SGM updater 版本；只收集新增 180 train。原目录不修改。回放仍调用 SGM
Agent 的原观测更新逻辑，不读取隐藏世界作为证据目标。

训练入口的 `--comparison-mode scaling` 在开始优化前强制检查：同验证文件、
原训练数据完整保留、同模型源码/表示/损失/optimizer/容差，且仅扩大训练规模。
完成后与 `lg_bayesian_evidence_20261113_132719` 比较；新增检查不改变模型计算。
support=10 probe 是否超出训练计数范围改为根据实际训练数据审计判定。

23 项单元测试通过。step **3175065.11** 于 2026-11-13 16:09 启动，
在 gpu3090n5 上复用单张 RTX 3090；确认时已开始收集新增场景。
启动时剩余分配时间约 81 分钟，任务预计 30–35 分钟，step 上限 45 分钟，
总流水线软上限 40 分钟，保留至少 30 分钟分配缓冲。无自动轮询。

- 数据：`dataset/latentworld/relation_evidence200_20261113_160841`（工作区根目录下）。
- 预期结果：`runs/lg_bayesian_evidence200_20261113_160841/`。
- 启动脚本：`runs/bayesian_scale200_launch_20261113_160841/run.sh`。
- 实际命令、源码快照和资源检查：同目录 `launch.json`、`source_snapshot/`。
- stdout/stderr：同目录 `pipeline.out`、`pipeline.err`。

流水线顺序为扩展数据 → SGM 回放 → 比较条件检查 → Bayesian 重建训练 →
latent 保存重载／干预／对比报告；**没有 Flow 阶段**。本轮数据和预算同时增加，
只能评估整体规模扩展效果；未读 test，不能宣称无偏测试集性能。

### 扩容中断及续跑，2026-11-15

检查发现 step 3175065.11 在运行 14分12秒后 exit 1，未完成 40000 次更新。
第 13576 次按 seed 41 抽样时，两个样本恰为 scene 700151 step 1 与
scene 700137 step 1，均没有已观测关系。8000 张训练快照中此类快照有 23 张。
固定证据先验和冻结 topology 产生不含 grad_fn 的零损失，原 runner 无条件
backward 因而报错；不是模型数值发散，也不是数据采集失败。

按预定 val 目标选中的已保存 best 为 update 12500；last 保存至 13500。

| 指标 | 20 场景／4000 updates | 200 场景中途 best／12500 updates |
|---|---:|---:|
| 结构整图正确率 | 79.50% | 79.50% |
| 属性联合容差准确率 | 61.66% | 83.97% |
| 整张记忆正确率 | 10.50% | 14.50% |
| 最近支持状态正确率 | 96.56% | 99.09% |
| 支持计数 MAE | 0.342 | 0.176 |
| 反对计数 MAE | 0.112 | 0.071 |
| 年龄 MAE（步） | 0.655 | 0.339 |

最后一次 13500 验证为属性 76.78%、整张记忆 12.5%；不能把最后一次和按规则
选择的 best 混用。`interim_comparison.json` 保存本次中途审计；尚无完整
`comparison.json`，最终 latent 保存重载和干预评估也尚未执行。

修复仅位于训练 runner：无证据批次不 backward、不推进 optimizer、不计入
有效更新预算；含证据但 loss detached 则明确报错。checkpoint 新增 sampler、
Torch/CUDA RNG 和有效／空批次计数。旧 checkpoint 用同一 seed 和采样调用
重放恢复 Python sampler；模型、AdamW 状态、数据哈希和训练契约均核对。
旧 best 被带入独立续跑目录，避免丢失更好的已有解，原实验文件不覆盖。

28 项相关测试通过，覆盖真实空批次边界、AdamW 状态不推进、混合批次仍训练、
sampler 重放及恢复条件拒绝不一致。模型与证据定义的源码未改变。
续跑入口仍为 `train_bayesian_evidence.py`，新增 `--resume-checkpoint`。
新输出 `runs/lg_bayesian_evidence200_resume_20261115_190326/`；启动命令、源码
快照及 stdout/stderr 见 `runs/bayesian_scale200_resume_launch_20261115_190326/`。
只完成原定 40000 次有效更新，无 Flow 阶段。

### 续跑完成结果

step **3192862.0** 已 COMPLETED（exit 0），耗时 17分45秒。sampler 重放后
准确遇到原第 13576 次空批次，并成功跳过；最终累计抽样 40001 次，完成
40000 次有效 optimizer updates。无 failure.json，应用 status 为 completed。

按既定验证目标选中 update **39500**；下表来自保存、重新加载 latent 后的
完整评价，不再是中途训练日志。

| 指标 | 20 场景／4000 updates | 200 场景／选中 39500 |
|---|---:|---:|
| 结构整图正确率 | 79.50% | 79.50% |
| 属性联合容差准确率 | 61.66% | 91.83% |
| 整张记忆正确率 | 10.50% (21/200) | 29.50% (59/200) |
| 最近支持状态正确率 | 96.56% | 99.72% |
| 支持计数 MAE | 0.342 | 0.109 |
| 反对计数 MAE | 0.112 | 0.040 |
| 年龄 MAE（步） | 0.655 | 0.206 |

train 属性容差准确率 93.52%、整张记忆 35.0%。最终 update 40000 单独的
验证指标为属性 90.89%、整张记忆 22.0%；与选中 39500 的结果分开记录。
原结构参数／缓冲区完整性检查通过，验证数据哈希与小规模实验一致。

保持 topology/q 不变，仅干预 evidence 坐标的同一 4 场景子集：normal
91.56%、zero evidence 6.06%、foreign evidence 4.19%，说明恢复依赖证据 latent。

但受控 1/10 支持计数探针仍未通过：20 对预测顺序均正确，预测均值为
1.02/5.35，全部没有同时落入 ±1。目标 10 的恢复比小规模时的 6.71 更低。
新训练数据最大支持计数 15，因此 10 已在计数范围内；人工修改的属性组合
仍不保证属于自然轨迹分布。自然数据平均误差改善不等于对单属性干预稳定。
属性准确率和负证据状态门已通过，但该计数探针未通过，整体 codec gate
仍为 false；没有启动 Flow，没有验证这版编码器的在线递归更新。

完整报告：`runs/lg_bayesian_evidence200_resume_20261115_190326/comparison.json`
及 `reconstruction.json`。本轮已完成原定训练；未自动增加数据或预算。
