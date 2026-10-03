# Task-Supervised Full-History Encoder

本轮先证明实际观测历史能够形成可读取的潜在世界表示。SGM Simulator 的当前真值仅提供状态标签，历史答案仅从已获得的 observation history 构造。没有任何查询答案、隐藏世界状态、未来观测或累积 SGM 图进入 Teacher。

## 模型与接口

```text
O_1 ... O_t + public layout
  → frozen T5-small descriptors + numeric time/sensor fields + location reference codes
  → FeatureProjector (512)
  → 2-layer bidirectional Transformer (512, 8 heads, FFN 2048, dropout 0)
  → 2-layer Cross-Attention Bottleneck (128 learned queries)
  → M*_t [1, 128, 512]
  → memory-only Reader (256, 2 layers, 4 heads)
  → current location / observed history scores
```

Teacher 可训练部分及记忆均为 FP32。T5 特征提取保持冻结；这不是 GLM Teacher。记忆和 observation records 不加行序号位置编码，真实时间作为内容保留。`forward(context, events, time)` 不接收问题，Reader 查询不修改记忆。旧配置没有 `teacher_backend` 时继续使用 GLM，以兼容历史检查点。

默认 Teacher 可训练参数为 17,152,769，其中 Reader 为 1,284,865；冻结的 T5 参数不计入。短历史 toy 中对象只在对应观测更新时移动，位置题检验刚观察到的事实绑定，单独标记为受控训练诊断。

`max_history_records=2048`；超限直接报错，禁止静默截断。预检扫描完整 train/val，保存最长记录数，并在真实最长输入上验证梯度、显存和排列不变性。

排列检查用两次 `eval + no_grad` 前向比较原记录与打乱记录；训练/推理模式的误差单独记录。预检失败也保存具体误差值。修复代码后新建运行目录时，将上一 task-history 目录作为 `--parent-run`，继承本轮已用 GPU 时间及各阶段耗时，禁止重新获得 8 小时额度。

真实场景状态评估保持原先的 **观测前预测**：前缀 `p` 只写入前 `p` 次观测，回答 step `p` 的当前查询。`M_100` 可以回答历史问题，没有虚构 step 101 的位置标签。

## 严格阶段门控

| 阶段 | 工作量上限 | 验收 |
|---|---|---|
| 短历史 | 64 个成对 episode，2 对象、4 位置，长度 1/2/4；全部前缀；最多 2,000 更新，每 100 验证 | current、6 个历史分层、同问题不同事实均 ≥95%；梯度有限且非零；记忆依赖通过 |
| Teacher | 全部 100 train / 20 val；最多 20,200 更新 | 完整验证，任务门与记忆门全部通过 |
| 冻结缓存 | 新目录保存完整 train/val 所有前缀 | 精确 Teacher/Reader/config/assets 身份一致 |
| Student | 最多 2,000 更新 | 完整 ODE 验证保留 Teacher ≥90% 位置 Acc 和 NDCG，六个历史分层均下降 ≤10pp |
| Rollout | 最多 500 更新，连续自身记忆，unroll 4 | 完整自由 rollout 同样通过上述任务保留门槛 |
| 最终验证 | Teacher、pure-noise clean、ODE、Teacher-reset block4、自由 rollout | 相同 val 查询与冻结 Reader，完整结果才可导出 online.pt |

短历史训练按 `current` 及三种 history 的 known/unknown 七个池循环抽样，确保每种历史已知/未知采样量相同。短历史通过后仅 warm-start 参数；主 Teacher 使用新优化器，不把 toy 混入正式轨迹。主 Teacher 的 PrefixSampler 每轮无放回覆盖全部 10,100 前缀；缺少合法历史分层时，另取真实 companion prefix 并计算其自己的记忆，禁止借用别的前缀答案监督当前记忆。

所有结构化监督使用 BCE + ranking（λ=1），state/history 权重均为 1。Teacher AdamW lr=1e-4、wd=.01、clip=1。每 500 更新在 20 个 val 场景的 0/5/…/100 前缀及固定历史查询库选择检查点。优先完全通过诊断门槛的权重，其次比较六分层最低 Top-1，再比较 Acc/NDCG/known/unknown 宏平均。最后必须用完整 20×101 个前缀验收，部分验证不能解锁缓存或 Student。

Teacher 任务门：Location Acc ≥ max(20%, train-only category prior +5pp)；逐场景配对 bootstrap NDCG 优于该 prior 的 95% CI 下界 >0；每种 history 的 known 和 unknown Top-1 ≥80%；同一查询改变观测事实的正确率 ≥95%。

记忆门：zero/swap 的候选中心化 logit RMS 差异 >max(.001, 10×行置换误差)；两种干预均使平衡 history 宏平均下降 ≥5pp；NDCG 优于 zero memory 的逐场景配对 CI 下界 >0；zero-memory 候选 std <1e-6；行置换误差 <.001。行置换应保持读取不变，不能把这种不变当作 memory collapse。

Flow 架构、噪声、时间采样、自条件保留原实现，ODE steps=16。clean 诊断从 τ=0 的纯噪声开始。只有阶段验收全部通过才继续。小样本 pilot 或 toy gate 永远没有生产 Flow 授权。

最终按 1/4/8/16/32/100 步汇总可用任务指标、MSE 和以 Teacher 时间方差归一化的 MSE。block4 定期使用 Teacher 记忆重置，只用于定位累计漂移。

## 预算与恢复

| 阶段 | 最多分钟 |
|---|---:|
| GPU 预检 | 10 |
| 短历史 | 30 |
| Teacher（包括完整验收） | 120 |
| 冻结缓存 | 30 |
| Student（包括验收） | 60 |
| Rollout（包括验收） | 60 |
| 最终验证 | 90 |
| 完成缓冲 | 80 |
| 合计 | 480 |

每个训练阶段为最终完整验收预留 30% 时段。因此更新数都是上限，不能保证在限时内跑满。超时、失败或部分验证均停止下游。单轮 8 小时和原 24 GPU 小时账本均按 `sacct` 实际用量累计，人工恢复不会得到新的 8/24 小时。每阶段用时也跨恢复累计；不自动重投。

检查点保存模型、匹配优化器、PrefixSampler、Python/NumPy/Torch/CUDA RNG、监督采样器、rollout 位置和自身记忆。中断的验证先重做，然后才能继续更新。最终最优模型评估不会覆盖最新模型对应的优化器状态。Teacher/Reader/坐标冻结后生成独立 `targets/`，拒绝旧 GLM cache 和不匹配目标身份。

## 运行

先在轻量环境初始化（不会加载模型），再提交独立单 GPU Slurm 作业。替换 `RUN` 为新的绝对目录，旧结果不会覆盖：

```bash
source scripts/activate.sh
python -m pytest -q tests
python -m latentworld.task_pipeline initialize --run RUN \
  --config configs/task_history.json \
  --parent-run runs/teacher_native_20260929_133734_seed0
sbatch scripts/run_task_history.slurm --run RUN
```

必要的人工恢复：`sbatch scripts/run_task_history.slurm --run RUN --resume`。质量门失败后同一轮不会继续。提交前必须按 HPC skill 检查实时权限、资源和额度；不要终止其他训练或 Jupyter 会话。

入口 `latentworld.task_pipeline`；Teacher 在 `task_teacher.py`，短历史在 `task_curriculum.py`，训练在 `task_training.py`，最终验证在 `task_evaluation.py`。每个 run 保存配置、源码快照、预算账本、阶段日志、质量门、原始候选 logits、最优与最新检查点、`RESULTS.md`。本轮不加载 test 数据，不新增 SGM、显式图编码器或确定性更新对照。
