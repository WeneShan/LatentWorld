# Native-text GLM Teacher-only 小实验

本轮按用户确认的范围，仅运行 native-text GLM + 新 Reader。目标是验证观测到潜在记忆、再到位置与历史预测的链条。暂不训练 Flow Student，不重跑 SGM，不运行在线 rollout，也不同时启动 soft-projector / No-GLM 对照。

## 模型与证据边界

```text
公开布局 + 截至当前实际获得的观测
    → 规范化文本（native-evidence-v1）
    → GLM 原生 tokenizer / token embeddings
    → 冻结 ChatGLM3-6B-32K
    → 可训练 Cross-Transformer Bottleneck
    → 128 × 512 潜在记忆
    → memory-only Cross-Attention Reader
    → 位置 / 历史候选分数
```

GLM 路径为工作区根目录的 `model/chatglm3-6b-32k`，固定 revision 为 `5e12a231fe1640a5bac73363de0044be6e20b54a`。它的权重、原生词嵌入均冻结。本路径移除了观测侧 soft projector；查询侧保留原来的冻结 T5 特征与可训练适配器。

文本仅包含公开布局、已发生观测、检测概率与观测范围。当前问题、监督答案、模拟器隐藏真值和未来观测不能进入 Teacher。超出 GLM 上下文时显式失败，不静默截断。实际数据的首批 10 个训练场景最长完整历史为 20,915 tokens；5 个验证场景最长为 20,015 tokens。GPU 预检还会重新保存逐场景长度。

Reader 沿用 v3 新增的两层、256 维、4 heads Cross-Attention，约 128 万参数；此前运行停在输入对齐阶段，该 Reader 尚未接受任务训练。Query 仅控制对记忆的注意力，分类器只接收读出的值；没有 query-only 分类残差。零记忆应产生相同的候选分数，置换记忆槽位应保持读出不变。

主任务使用 BCE + pairwise softplus ranking。每个历史查询类型分别构造 50% known / 50% unknown，标签仅来自实际观测；缺少合法样本时使用训练集伴随前缀补充。每 4 次更新加入一对来自训练场景的受控样本：相同问题、不同已观测位置，要求相应答案改变。它们的 loss 权重为 0.5，验证仍使用独立场景。

冻结 GLM hidden states 可按原生 token ID 精确缓存，默认最多占用 1 GiB 主机内存；不缓存训练中的瓶颈输出或梯度图。

## 小实验配置与停止条件

- 数据：`dataset/latentworld/trajectories/pilot_v1` 中固定前 10 个 train 场景、前 5 个 val 场景；test 不参与。
- 最多 2,000 次 prefix 更新，前缀无放回采样；每 250 次做固定验证，保存验证最优与最新检查点。
- 更新至少达到 1,000 次后，连续 3 次验证未提高 0.005 则早停。验证质量为 location accuracy、NDCG、known-history、unknown-history 的宏平均。
- 单独提交 1 GPU、64 GiB 主机内存、最多 4 小时的 Slurm 作业。为完成与保存预留至少 40 分钟；可用工作时间中再给最终完整诊断预留 30%。
- 继承 `runs/flow_v3_20260927_162004_seed0/budget.json`，由 Slurm 实际运行时间核算原先 24 GPU 小时总额。本轮不自动重提、不启动下游阶段。

GPU 预检先验证原生 tokenizer 前缀、最长序列、完整梯度、冻结 GLM、零记忆等分数和槽位置换不变性。另保存 5 个验证场景的 GLM 原生文本事实回答（位置、时间、对象集合、关系）作为输入诊断。该自由生成诊断不选择检查点，也不是结构化任务成绩；native-text 路径没有待训练的 soft-projector 对齐阶段。

Teacher 最终验证对全部 5 × 101 个前缀执行相同查询，并比较正常、zero、other-scene、random、row-permuted 记忆。验收沿用严格任务门槛：位置 accuracy 至少 20%，且比训练集拟合的类别 prior 高至少 5 个百分点；相对 prior 的按场景配对 NDCG bootstrap 95% 区间下界大于 0；每种历史查询的 known / unknown Top-1 均至少 80%；受控事实切换准确率至少 95%。这些是推进门槛，不是预期成绩。

另加入记忆依赖门槛：

- zero / other-scene 的候选**去均值后** logit RMS 变化超过 `max(0.001, 10 × 槽位置换数值误差)`，避免把整体分数偏移误判成有效读取。
- zero / other-scene 均使平衡历史准确率下降至少 5 个百分点；正常记忆相对 zero 的配对 NDCG 区间下界大于 0。
- zero 候选分数标准差小于 `1e-6`；槽位置换的去均值 logit RMS 变化小于 `0.001`。

这些检查在训练前、定期验证和训练后保存。随机初始化不通过任务门槛并不禁止本轮学习；最终任一门槛失败则记为 `quality_gate_failed`。即使全部通过，小实验检查点也带有 `authorizes_flow=false`，不能直接创建正式 Flow target cache 或启动 Student。

## 运行与产物

仅在登录节点执行轻量测试、初始化和提交；真实 GLM/GPU 工作由 Slurm 启动。使用新的绝对运行路径，避免覆盖旧实验：

```bash
source scripts/activate.sh
python -m pytest -q
bash -n scripts/run_teacher_pilot.slurm

python -m latentworld.teacher_pilot initialize \
  --run /ABSOLUTE/NEW/RUN \
  --config configs/teacher_native_pilot.json

sbatch --output=/ABSOLUTE/NEW/RUN/slurm/%j.out \
  --error=/ABSOLUTE/NEW/RUN/slurm/%j.err \
  scripts/run_teacher_pilot.slurm --run /ABSOLUTE/NEW/RUN
```

初始化保存数据子集、配置、源文件摘要和源码快照。提交后不能悄悄改变这份实验的源码或数据；启动时会核验。资源、Account/QoS 与排队情况每次提交前重新确认。

主要产物：

| 文件 | 用途 |
|---|---|
| `run.json` / `source_snapshot.tar.gz` | 精确数据子集与源码版本 |
| `budget.json` / `status.json` | 作业分配、累计 GPU 时间与运行状态 |
| `teacher/preflight.json` | 原生输入、梯度、显存和架构不变性 |
| `teacher/native_text_probe.json` | 冻结 GLM 直接生成的事实诊断 |
| `teacher/training.jsonl` | 任务损失、梯度与验证曲线 |
| `teacher/validation_*.json` / `memory_gate_*.json` | 同一查询下的正常与干预指标 |
| `teacher/checkpoint.pt` / `best.pt` | 含优化器与采样器状态的最新/最优检查点；不重复保存 GLM 权重 |
| `teacher/selected_validation.json` / `gate.json` | 最优检查点的完整前缀评估与推进门槛 |
| `RESULTS.md` | 结果摘要；若超时或失败则明确记录 |

已有检查点可在新的独立分配中用 `--resume` 恢复，配置、源码与数据必须一致；后续运行继续计入原预算。脚本返回码 2 表示任务质量门槛失败，3 表示未完整结束，不能只凭 Slurm 是否启动判断训练成功。

本轮通过只能说明这条 Teacher-only 链条在该子集上有效，不能单独证明 GLM 语义知识带来因果增益，也不替代完整测试集或后续 SGM 主方法比较。类似地，旧 Teacher / Student 同样低分并不能证明 Flow 无损保留动态信息。
