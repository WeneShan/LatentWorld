# v2 验收记录

日期：2026-09-26。开发分支：`codex/latentworld-glm-flow`。这些结果验证代码接口与训练闭环，不代表完整模型的任务准确率。

| 检查 | 实际结果 |
|---|---|
| CPU 自动测试 | **26 项通过，0 失败**；pytest 命令报告 9.18 秒 |
| 官方 GLM 微型配置 | 连续嵌入、padding、冻结参数下输入梯度与逐块 checkpoint 通过 |
| 微型阶段流程 | Teacher 更新 → 目标缓存 → Student 更新 → rollout → 恢复 → 导出通过 |
| 恢复一致性 | 分段恢复的 rollout 参数与连续运行逐元素一致 |
| 缓存保护 | Teacher/前缀变化被拒绝；限时中断后恢复通过 |
| 信息与时序 | 真值/未来隔离、多标签、unknown、预测先于观测、查询不改写记忆通过 |
| 原始 NEP-HEAT | CPU 上 6 次原始位置选择与新候选得分接口一致；排除已访问位置通过 |
| 官方 ELF-B 检查点 | CPU 实际加载成功；主干 86,807,296 参数，约 7.7 秒；仅任务/角色嵌入新增 |
| 现有数据接口 | 100 条训练轨迹＋20 条验证轨迹通过，最大完整前缀 701 条输入记录 |
| 静态检查 | 31 个 Python 文件语法、Slurm shell 语法、vendor SHA256、git diff 空白检查通过 |

测试没有用正式测试划分选择参数，没有下载完整 GLM 权重，没有提交新的 Slurm 作业，没有运行完整 Teacher/Student 训练或新的准确率比较。SGM 检查使用现有历史 NEP-HEAT 检查点，只验证接口保持原有选择。

原始记录保存在 [`runs/flow_checks_20260926_003142`](../runs/flow_checks_20260926_003142/)：

- [pytest 日志](../runs/flow_checks_20260926_003142/pytest.log) 与 [JUnit XML](../runs/flow_checks_20260926_003142/pytest.xml)
- [SGM 接口结果](../runs/flow_checks_20260926_003142/sgm_scores.json) 与 [日志](../runs/flow_checks_20260926_003142/sgm_scores.log)
- [汇总 JSON](../runs/flow_checks_20260926_003142/summary.json)

仍需后续 GPU 实验确认：完整 6B 加载及峰值显存、实际长前缀下的吞吐、Teacher/Student 收敛、与 SGM 主方法的最终成绩。部署步骤见 [GLM_DEPLOYMENT.md](GLM_DEPLOYMENT.md)。
