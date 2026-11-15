# Current status — 2026-11-15

最新工作为 Bayesian evidence aggregation 的关系证据保存／恢复验证，代码与结果见[2026-11-15 归档](results/2026-11-15_bayesian_evidence_reconstruction/README.md)。之前的 SGM Agent 图记忆重建与 latent-refinement 结果见[历史归档](results/2026-11-13_graph_reconstruction/README.md)。

扩大规模任务 step **3175065.11** 已 FAILED（exit 1，14分12秒）：第 13576 次
抽样首次出现两张均无证据的早期快照，零损失没有 grad_fn，原脚本仍 backward。
数据采集与 200 场景准备已完成，保存到 update 13500；按原选择指标，best 为
update 12500：属性容差准确率 **83.97%**，整张记忆 **14.5%**，最近状态 **99.09%**。
以上为中断时的中途验证；续跑完成后的成绩如下。

空批次处理与断点续跑已修复，28 项测试通过。续跑 step **3192862.0** 已
COMPLETED（exit 0，17分45秒，gpu3090n1 单 RTX 3090）。从原 last checkpoint
恢复后，正确跳过第 13576 次抽样的空证据批次，完成 **40000 次有效更新**；
累计抽样 40001 次，跳过 1 次。
按原定指标选中 update **39500**：val 属性容差 **91.83%**、整张记忆 **29.5%**、
最近状态 **99.72%**；结构整图仍 **79.5%**。latent 保存重载解码及冻结参数检查通过。
证据清零／foreign 干预子集从 91.56% 降至 6.06%／4.19%。1/10 计数探针
均值为 1.02/5.35，20 对均未同时满足 ±1，故 codec gate 仍为 false；未启动 Flow。
训练计数最大为 15，不能再将计数 10 简单称为范围外外推，但人工组合仍需独立验证。
续跑输出：`runs/lg_bayesian_evidence200_resume_20261115_190326/`；
日志与命令：`runs/bayesian_scale200_resume_launch_20261115_190326/`。
原失败目录与全部 checkpoint 保留；不启动 Flow，不持续轮询。
训练场景 **20 → 200**，每场景仍 40 步，更新 **4000 → 40000**；验证仍为原
5 个场景，文件逐字节复用。模型、损失、容量、optimizer、评估频率和容差不变，
原扩大规模训练从相同随机种子重新初始化证据分支；本次仅续跑该训练。
新增数据：`/gpfs/work/cpt/haoranzheng23/dataset/latentworld/relation_evidence200_20261113_160841/`。
预期结果：`runs/lg_bayesian_evidence200_20261113_160841/`。
脚本、实际命令及日志：`runs/bayesian_scale200_launch_20261113_160841/`。
本轮同时扩大数据和训练预算，不能分别归因于其中一个因素。

- 新编码器采用 BA 的精度聚合及 TGN 启发的端点／关系／时间绑定；24d 结构冻结，证据为 12d 均值 + 12d log precision，总维度仍为 N×48。
- 同数据、同 4000 次更新和同容差比较旧重建；本轮不启动 Flow。
- 16 项相关测试及 GPU smoke 通过，正式输出 `runs/lg_bayesian_evidence_20261113_132719/`；以该目录 `status.json`、`reconstruction.json` 和 `comparison.json` 为准。
- 正式 step **3175065.10** 已 COMPLETED（exit 0，2分30秒），选中 update 4000。相同验证集上，属性容差准确率 **21.11% → 61.66%**，整张记忆 **2.0% → 10.5%**；结构整图仍为 **79.5%**，冻结结构权重／缓冲区未变。
- 证据部分清零／替换后，干预子集属性准确率由 60.62% 降至 1.56%／1.45%，支持 decoder 使用证据 latent。1/10 支持计数探针平均预测 1.07/6.71，仍低估高计数；10 超过训练最大计数 9。属性 gate 未通过，未启动 Flow。
- 方法、边界和完整结果见[关系证据验证文档](docs/RELATION_EVIDENCE_VALIDATION.md#bayesian-evidence-reconstruction2026-11-13)。这是单 seed、5 个验证场景的适配结果，不能分别归因于 BA/TGN 或声称无损重建。

当前架构决定：用户已选择 [LG-VAE 节点表示](docs/LG_VAE_NODE_MEMORY.md)。固定总容量及非实体绑定不再是当前要求。

新任务已实现[关系证据保存／恢复与在线 Flow 验证](docs/RELATION_EVIDENCE_VALIDATION.md)：

- 20 train / 5 val 新 SGM 场景，每场景 40 步，单位置完整检测；原数据不覆盖，不读 test。
- 独立证据规则从观测生成支持、反对、年龄和最近支持状态，避免继承旧计数异常。
- 冻结原结构 encoder/decoder 的 24d 通道，新增 24d LG-VAE 证据通道与属性头。
- 条件 Flow 使用旧 latent、新观测和公开身份；解码所需 q 由模型预测。
- 28 项测试及 GPU 短流程通过；短流程仅验证程序，质量门未通过，不作为有效训练成绩。
- 原任务 step **3175065.7** 的应用已完成，输出 `runs/lg_relation_evidence_flow_20261113_040400/`。
- Codec 4000 updates 已完成，val 选择 update 3500：结构整图正确 79.5%，边 F1 99.17%，最近支持状态正确 94.44%；属性容差准确率仅 21.11%，结构与全部属性同时正确的整张记忆为 2.0%。保存重载流程通过，但证据保存质量门未通过。
- 预定的有界 Flow 诊断已完成，codec/online gate 均未通过。原结构权重／缓冲区未改变。新数据与确定性编码策略不同，79.5% 不能直接当作相对旧实验的提升。

以下为原结构重建系列的历史状态：

- 固定 decoder 训练完成：20,000 outer updates，验证最后一步整图正确率 44.25%，新训练 checkpoint 最好为 47.55%（6k）；均未超过同起点 48.30%。
- 对照联合训练最后一步为 38.25%，新 checkpoint 最好 46.40%。
- 两轮 best checkpoint 都保留 update 0；不得把保留起点误报为提升。
- 冻结轮次 decoder 参数／缓冲区 SHA-256 完全一致；任务 3163643.6 正常 exit 0。
- 最新这些图重建实验没有启动 Flow、没有读取 test；逐图 oracle 使用验证标签，只能说明可解码 latent 的存在，不能当作泛化成绩或 Flow 训练目标。
- 当前表示是 N×24 加注册表/q，容量随节点数增长；历史属性保留与在线 Flow 更新仍未验证。

旧状态记录见 [LEGACY_STATUS](docs/LEGACY_STATUS.md)。
