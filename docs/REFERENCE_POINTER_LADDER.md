# Real SGM Reference-Pointer Ladder

本轮只回答：公开 observation 中的位置 reference 能否被神经模型稳定复制到同一位置的 candidate，以及模型能否从历史选择正确对象的最新事实。训练标签统一为既有 `last_observed_then_prior` 规则；固定 100 train / 20 val，不打开 test，不训练 Bottleneck、Flow、observed_at 或 changed。每个阶段独立随机初始化；前级只提供通过/失败授权，不传递权重。

前一轮完整结果位于 `runs/real_direct_20260930_214413_seed0/RESULTS.md`：Direct validation rule agreement 3.70%，rule-imitation validation 4.75%。这解释了为什么当前先检查确定性接口，而不扩大 world-model 训练。

## 冻结的任务定义

- Object canonical key 是公开记录中 **完全相同的 `description` 字符串**。真实数据没有公开的唯一 object ID；同一描述可能代表多个实际实体、跨 category 出现。模型不能读取 simulator 的隐藏 `object_id`，也不能偷偷改成 `(description, category)` 匹配。Category/T5 只在 P4 加入。
- Location canonical key 将 `location 007` 规范为 `location 07`。神经输入继续复用既有 `flow_model.location_reference_code` 的 64 维确定性编码，观测和 candidate 两端经过同一个可训练、归一化的 encoder。没有按候选 index 的 embedding/classifier。
- 第 `p` 个 query 的证据严格是 `steps[:p]`，不含第 `p` 步的 observation 或其 world truth。时间随事实一起输入，不使用任意集合行序。
- 规则的 category prior 只从 train 拟合，并冻结其 JSON 和摘要。主训练完全不使用 simulator truth；唯有构造这份既有规则资产时使用训练标签。Val 标签只做数据完整性哈希，最终 truth diagnostic 才用于评分。
- 接受所有规则最大分数对应的位置；不学习原候选列表中“首个并列项”这个任意决策。P0 同时审计事件 reference 的可映射性、独立从最新事件及 prior 重建出的正例、规则输出及重排映射。

最终 CPU P0 的 10,000 train 和 2,000 val query 全部通过。所有 12,000 个 observation 的 location reference 也都存在于候选中。Train 中 4,146 个 query、val 中 858 个 query 没有匹配的已见记录；多正例分别为 3,077 / 588。因此每级都单独报告 `last_observed` 和 `category_prior` 子集。

## 阶段与硬门槛

| 阶段 | 输入 / 增量 | Train rule | Val rule | 其他条件 |
|---|---|---:|---:|---|
| P0 mapping | CPU 完整映射 trace，无网络 | 映射 100% | 映射 100% | 重排、事件 reference、独立目标重建全部一致 |
| P1 tiny | 固定 64 queries，显式给予一个合法 rule location | 100% | — | Candidate top-set、ID rename 100% |
| P2 reference | 同一 shared pointer，10,000 / 2,000 queries | ≥99% | ≥95% | Candidate top-set ≥99.9%；renamed ≥95% |
| P3 latest | 完整 `(object key, location ref, time)` 历史和 query key | ≥98% | ≥95% | Moved ≥95%、paired latest ≥95%、干预检查 |
| P4 category | 在 P3 的独立实例中加入类别特征 | ≥95% | ≥95% | 保留 P3 的完整验收 |
| P4 T5 | 加入冻结 T5 的公开语义特征 | ≥95% | ≥95% | 保留 identity encoder 和验收 |
| P4 layout | 加入公开静态布局关系特征 | ≥95% | ≥95% | 保留 identity encoder 和验收 |
| P4 full Direct | 独立恢复现有完整 `RealDirectTeacher` 的 adapter + Reader | ≥95% | ≥95% | 不添加 pointer 输出作为旁路 |
| Truth diagnostic | 复用最后一级保存的预测，只换评估标签 | 只报告 | 只报告 | 不训练、不选 checkpoint、不 gate |

P1/P2 是明确的 **oracle reference-copy 诊断**。正确 reference 经过同一个归一化 encoder 时，自相似度可能在初始化时就最高。这类通过说明 reference、候选和 loss 接口可用，不能宣称模型已学会世界知识。每级保存 `initial.json` 记录未训练表现。

P3 不接收 rule 预选 location、positive index、已选 event、是否见过的 oracle flag。Object 共享 identity 相似度与可学习 recency 权重共同产生 event attention；读取的 location representation 再与候选比较。额外的 null observation 提供固定 train prior，null attention 由模型学习；prior 也承担最新多个等价 observation 的平分裁决。因此必须看已见和 moved 子集，不能把 fallback 成绩当作 history selection 成绩。

P4 的 category/T5/layout 增量维持同一 reference pointer 边界。最后一级才切回既有完整 Direct adapter/Reader；它既没有 pointer logits 残差，也没有固定 prior logits 输入，需要从公开类别等特征拟合相同规则。若只在这一级下降，能定位到完整 Direct 集成边界，但不能据此把失败归因到其中某一个唯一参数或组件。

## 损失、排列与干预

统一采用多正例 listwise loss：

\[
L=\log\sum_{j\in C_{valid}}e^{s_j}-\log\sum_{i\in P}e^{s_i}.
\]

Padding 不进入 denominator、positive 集或 attention。训练每次抽样对同一场景的 location IDs 作随机双射，并同步处理事件、候选和正例。完整 Direct 还同步修改 public layout 引用。训练同时打乱 candidate 顺序。

候选重排先按 canonical reference 对齐 logits，最大误差要求 ≤1e-4；完整 top-score 集合（容差 1e-5）的一致率需达到阶段门槛。严格 top-1 一致率单独报告，因为合法并列项可能受 argmax 的顺序裁决影响。ID renaming 单独要求规则一致率及 P3+ moved 一致率。

P3 起在完整 2,000 val queries 上比较正常、zero、other scene、集合 row shuffle；另对所有已见 query 修改该对象的最新 location，同时保留其他对象和旧事实。旧/新事实同时答对率需 ≥95%。Zero / other-scene 相对正常 history 的 **已见子集** agreement 降幅至少 5 个百分点，按 scene 配对 bootstrap 的 95% 区间下界需大于 0。

带时间戳的集合重排必须保持答案和 logits，而不是故意降低成绩。P3/incremental P4 的 zero 表示移除全部历史事实，固定 prior 仍可用；Full Direct 的 zero 则是其全部 memory tensor 置零，两者的零干预定义在报告中区分。

Movement 分组仅依据可见历史中该 description 的观测位置集合变化，不用 simulator 隐藏轨迹 ID。报告 observed once、repeated same、moved once、moved、multiple objects without movement、multiple objects with query movement。不同分组可重叠。

## 执行、预算和恢复

```bash
source scripts/activate.sh
python -m latentworld.reference_pipeline initialize \
  --run runs/reference_pointer_NEW_seed0 \
  --parent-run runs/real_direct_20260930_214413_seed0
sbatch scripts/run_reference_pointer.slurm --run runs/reference_pointer_NEW_seed0
```

Initialize 在 CPU 上先完成 P0。P0 失败时禁止提交 GPU；run 入口还会再次检查。训练在 `gordonboateng_fyp / 1gpu / gpu3090` 上使用单 GPU、1 CPU、48G RAM，最长 3 小时。逐阶段上限合计 141 分钟，额外预留 30 分钟；继承原 8 GPU 小时轮次和 24 GPU 小时总账本，不增加额度，不依赖其他项目的作业。

训练和最终验收共享阶段上限；只按规则一致率选择 best checkpoint。`checkpoint.pt` 单独保存配对的最新 model/optimizer、sampler 和 RNG，避免恢复时把 best model 与末步 optimizer 混用。预算或时间不足记为 `time_limit`，不是质量门通过；缺失或失败的 gate 都禁止启动下游。

每级输出 `initial.json`、`training.jsonl`、`quick_validation.json`、`best.pt`、`checkpoint.pt`、`evaluation.json`、`rows.json.gz`、`gate.json`、`status.json`。根目录的 `RESULTS.md` 汇总逐级表格；源码快照、资产/数据哈希、Slurm allocation 和实际 GPU 时间账本都保存。本诊断的 checkpoint 使用独立 phase，永远 `authorizes_flow=false`，全部通过也只运行 truth diagnostic 后停止。

## P4 Direct 续跑

作业 `2998781` 在 P4 Direct 的 35 分钟阶段上限处停止：保存了第 4,725 步的最新 model/optimizer/sampler/RNG，第 3,000 步为当时最佳检查点。原目录保留原样，续跑使用新的结果目录，引用前面已通过的阶段，并复制、校验 P4 检查点后继续。训练配置和最多 10,000 步的原上限保持不变。

```bash
source scripts/activate.sh
python -m latentworld.reference_resume \
  --run runs/reference_pointer_resume_NEW_seed0 \
  --parent-run runs/reference_pointer_20261002_020146_seed0
sbatch scripts/resume_reference_direct.slurm \
  --run runs/reference_pointer_resume_NEW_seed0
```

新增运行窗口为 P4 最多 100 分钟，条件式 truth diagnostic 最多 5 分钟；分配 135 分钟，预留 30 分钟。之前 P4 已用的时间继续计入累计阶段账本，原轮次 8 小时和总计 24 GPU 小时也照常累积。`continuation.json` 单独记录运行时限，避免修改训练配置导致检查点身份不一致。

完整 Direct 的评估改为先保存完整 val bank，再处理 train 和各干预 bank；每 64 个 query 原子保存一次，保留原有每 32 个 query 的随机序列边界。缓存绑定模型权重、评估代码、数据、prior、查询索引和干预参数。恢复时检查摘要并跳过完成的块；换了模型权重就不能复用旧预测。

`evaluation_progress.json` 显示当前完成数量，`partial_*.json` 表示某个完整评估 bank 的结果；这些都不等于整个阶段已经通过。仍需全部指标齐备后才生成最终 `evaluation.json` 和 gate。P4 未通过时，后续继续停止。
