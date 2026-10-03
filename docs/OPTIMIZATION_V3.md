# Teacher / Reader 优化实施

本版先定位旧检查点的信息丢失位置，再训练改进的主方法。最终只比较 LatentWorld 与原始 SGM + NEP-HEAT；不增加 no-GLM、文本 Teacher、SGM no-prior 等训练分支。已有结果保留于 `results/2026-09-27_glm6b32k_sgm_comparison`。

## 网络与监督

- GLM 仍是本地冻结的 ChatGLM3-6B-32K，官方代码及权重 revision 保持 `5e12a231fe1640a5bac73363de0044be6e20b54a`。
- 新增独立对齐阶段：公开布局和一次实际部分观测经 projector 产生 soft tokens，与 GLM 原生 tokenizer 编码的问题拼接。原生输出层只对答案及 EOS 做移位因果交叉熵；提示、布局和观测位置不作词表监督。仅 projector 可训练，其初始输出 RMS 对齐原生词嵌入，并有可学习尺度。
- 对齐任务为检查位置、观测时间、已观测对象集合与已观测关系。标签全部来自实际观测。验证使用原生模型的 KV 缓存手动贪心生成，不调用存在版本兼容问题的 ChatGLM `chat()/generate()` 封装。
- Teacher 读取完整已观测前缀时不接收问题或答案。Teacher 更新中每四次加入一次权重 0.1 的对齐损失。
- Reader 改为两层 Cross-Attention，hidden 256、4 heads。Query 只影响 attention query；key/value 仅来自 memory，且没有投影 bias。分类器只接收最终读出向量。移除原 `reference + reference * read` 路径，不使用槽位或候选序号编码。Reader 和记忆最终投影保留 FP32；GLM/ELF 使用 BF16。
- 每条查询的任务损失为 BCE 加权重 1 的正负候选 pairwise softplus ranking loss，保留多位置正例。
- 每种历史查询抽取一条 known、一条 unknown；已知 change 在可用时等概率抽 changed/unchanged。时间来自真实证据，不再以时间奇偶选主体，也不生成零长度 change 区间。缺失类型记录数量，Teacher 可在另一个合法训练前缀重算对应 memory 补足，绝不把其标签套给当前 memory。
- 前缀采样按时间分层打乱、无放回覆盖。检查点保存采样位置、独立监督 RNG、优化器和训练 RNG。

Flow 的 128 slots、16 ODE steps、噪声尺度和 self-conditioning 算法不变。本版不以更小的 flow loss 替代任务性能判断。

## 诊断与评估

旧 Teacher 的 train/val 缓存绑定原 target-space ID，并核对三个阶段的 Reader 参数一致。分别对 Teacher 与最终 Student rollout 的正常、全零、另一场景、匹配尺度的随机 memory 记录候选原始 logits、均值、标准差、softmax entropy、top-1 分布、排序变化和任务表现。Student 的另一场景记忆也通过 Student 自由 rollout 生成，不用 Teacher 替代；扰动随机数流与正常轨迹采样分离。槽位行排列仅检查集合不变性。

固定同一组验证场景、前缀和查询，比较 Teacher、Student 在纯噪声 tau=0 的 clean 预测、以 Teacher 旧记忆为条件的单步 ODE、每四步重置为 Teacher 的 rollout，以及最终模型的完整自由 rollout。额外 tau=.5/.9 是使用目标插值的诊断，明确不可部署。报告 memory 时序/场景方差，以及 MSE 相对于时序方差的比值。

当前位置在观测该步之前预测。自然分布历史查询沿用旧评估；另设确定性的平衡验证题库，按类型和 known/unknown 分开报告。Teacher 在完整 val/test 上直接评估，测试结果只用于报告。训练类别位置频率与均匀随机参考只用于诊断/门槛，频率只由 train 标签拟合。

Teacher 选择标准为位置 Accuracy、NDCG、known-history 宏平均与 unknown-history 宏平均的均值；Student 按单步 ODE 任务表现选择，最终 rollout 按完整轨迹表现选择。每 500 次更新验证；对齐每 250 次验证。训练到 2,000 次后，连续三次验证未提升 0.005 会提前结束该阶段。阶段时间上限也会结束训练，保留最新和最佳检查点，并给最终完整验证预留阶段预算的 20%。

## 质量门槛

| 阶段 | 必须满足 |
|---|---|
| Alignment | 验证贪心生成：位置、时间、关系 exact match 各 ≥ 90%，对象集合 F1 ≥ 80% |
| Toy / 10 scenes | 同一问题、不同已观测位置准确率 ≥ 95%；梯度有限且非零、同一固定题库的任务指标提升、已知历史读取依赖 memory |
| Teacher | 完整 val 位置 Accuracy ≥ max(20%, train-only prior + 5pp)；按场景 paired bootstrap 的 NDCG 提升下界 > 0；三类历史的 known/unknown 各 ≥ 80%；控制事实准确率 ≥ 95%；换另一场景 memory 后平衡历史准确率下降 ≥ 5pp |
| Student | 完整 val 的单步 ODE Accuracy/NDCG 均保留 Teacher 的 ≥ 90%；各类 known-history 下降 ≤ 10pp |
| Rollout | 完整 100-step 验证完成且数值有效，随后报告三项正式比较 |

门槛失败写入 `quality_gate_failed`，进程非零退出，流水线停止下游。未通过 Teacher 的权重不能生成 v3 目标缓存或创建正式 Student。v2 检查点仍可诊断，不能拿来恢复 v3 训练；v3 目标缓存必须来自新的冻结 Teacher。

## 预算和独立 Slurm 作业

| 阶段 | 更新上限 | GPU 小时上限 |
|---|---:|---:|
| 旧检查点诊断 | 0 | 2 |
| GLM 对齐 | 5,000 | 2 |
| Toy / 10 scenes | 1,000 | 0.5 |
| Teacher | 10,100 | 4 |
| 新目标缓存 | 0 | 0.5 |
| Student | 4,000 | 2 |
| Rollout | 2,500 | 5 |
| 阶段表和正式比较 | 0 | 7 |

阶段合计 23 GPU 小时，另预留 1 小时给预检、模型加载和保存。独立预检作业 walltime 1 小时，正式作业 23 小时；均为一张 GPU。`budget.json` 以 Slurm 实际分配运行时间计费，不计排队时间，不占用或停止已有 Jupyter。主作业继续前通过 `sacct` 核对前一个作业的真实用量，并至少留 30 分钟结束缓冲。不会自动追加超预算作业；阶段超时或不完整检查不会被标记成训练完成。

配置为 `configs/flow_v3.json`，脚本为 `scripts/run_v3.slurm`。初始化和提交应使用唯一的新路径；提交前按 HPC skill 重查实时权限和队列：

```bash
source scripts/activate.sh
python -m latentworld.v3_pipeline initialize --run runs/UNIQUE_V3_RUN
# 下列 Job ID 由实际 sbatch 返回值填写。
sbatch --time=01:00:00 --job-name=lw-v3-check scripts/run_v3.slurm \
  preflight --run /absolute/path/to/runs/UNIQUE_V3_RUN
sbatch --time=23:00:00 --dependency=afterok:PRECHECK_JOB_ID --kill-on-invalid-dep=yes \
  scripts/run_v3.slurm main --run /absolute/path/to/runs/UNIQUE_V3_RUN
```

运行目录保存源码摘要并检查提交后的变化，防止排队期间悄悄换代码。预检检查真实 GLM 对齐梯度、完整前缀 Teacher、零记忆及排列约束、Student BF16 梯度，以及原生 KV 缓存生成。主作业复用旧 SGM 的训练检查点，但会用当前同一评估代码重新评测 SGM；不复用口径未经核对的汇总数字。

独立入口：`python -m latentworld.cli diagnose ...`、`align ...`、`evaluate-teacher ...`，以及 `python -m latentworld.cli v3 teacher|student|rollout ...`。分阶段恢复使用相同配置、缓存和输出路径的 `--resume`；整条流水线不会自动重复阶段或重提作业，人工恢复也必须继续累计本轮预算。

主要产物为 `diagnostics/DIAGNOSIS.md` 与原始 JSON、各阶段 `gate.json`/`selected_validation.json`/`training.jsonl`、`stage_matrix/status.json`、`comparison/RESULTS_zh.md`、训练曲线及 `online.pt`。未运行的阶段不会产生虚假的零分结果。接口测试只能证明实现约束；是否改善任务性能必须等待独立 GPU 作业及门槛结果。
