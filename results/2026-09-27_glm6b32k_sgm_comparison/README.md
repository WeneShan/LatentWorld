# GLM-6B-32K LatentWorld 与 SGM 首轮结果（2026-09-27）

本轮训练与评估全部完成，但 LatentWorld Flow 的任务成绩明显低于 SGM + NEP-HEAT。此目录保留完整结果和原始指标，供后续诊断与比较。

## 主要结果

| 指标 | LatentWorld Flow | SGM + NEP-HEAT |
|---|---:|---:|
| 固定观测位置准确率 ↑ | 4.61% | 31.56% |
| 在线位置预测准确率 ↑ | 4.61% | 31.73% |
| 对象搜索成功率 ↑ | 36.89% | 92.33% |
| 对象搜索平均动作数 ↓ | 8.8729 | 3.3346 |

[完整指标和 95% 置信区间](comparison/RESULTS_zh.md) · [训练总结](RUN_SUMMARY_zh.md)

## 实验范围

- 只比较 LatentWorld Flow 与原始 SGM + NEP-HEAT 两种主方法。
- Teacher 使用冻结的 ChatGLM3-6B-32K；Student 使用 ELF Flow Writer 与冻结的结构化 Reader。
- 数据：100 条训练、20 条验证、100 条测试轨迹，每条 100 步；随机种子为 0。
- 每种方法的三项任务均完成 100 个测试场景，每项共 10,000 个时间步。
- 固定观测任务使用相同观测序列；在线任务使用相同世界状态序列，各方法自行选择观测位置。
- Teacher / Student / rollout 分别训练 2000 / 4000 / 2500 次更新；SGM 训练 25 epochs。
- Slurm 作业 2990626 于 2026-09-27 04:24:35（北京时间）正常结束，退出码 0:0，耗时 15:43:53。

## 需要诊断的现象

Student 和 rollout 的验证损失几乎保持在 0.346736。有实际观测证据的历史查询在此次采样评估中 Top-1 均为 0%。这些现象提示表示或读出可能退化；本轮尚未确认具体原因。

这是单训练种子的首轮结果。置信区间按测试场景 bootstrap 计算，不代表不同训练种子之间的方差。不能把流程正常完成或蒸馏损失降低等同于方法有效。

## 文件说明

- `comparison/`：三项任务、两种方法的完整逐场景结果，历史查询记录及比较报告。
- `teacher/`、`student/`、`rollout/`：逐更新训练指标和最终阶段状态。
- `preflight/`：真实 GLM、Teacher、Student 单步/rollout、SGM GPU 预检记录。
- `config.json`：本轮正式配置。
- `pipeline.json`：阶段完成记录、检查点哈希及执行命令。
- `provenance.json`：数据、模型资产、源码指纹、代码参考提交和软件版本。
- `SHA256SUMS`：归档文件的完整性校验值。

原始记录中的绝对路径指向实验集群，不是 GitHub 下载地址。模型权重保存在原始本地运行目录 `runs/flow_main_20260926_121013_seed0_bf16fix/`；部署权重为 `online.pt`。

![训练与验证曲线](training_curves.png)
