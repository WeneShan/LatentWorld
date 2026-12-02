# 实验归档

目录日期对应实验归档版本。不同协议使用不同的数据、目标和成功条件，跨版本对比请使用各报告指定的同一评估集。

| 日期 | 实验 | 内容 |
|---|---|---|
| 2026-12-02 | [Benchmark 2 V3 验证集迭代进展（V3a/V3b & Step 3 诊断）](2026-12-02_benchmark2_v3_val/val_comparison.md) | Reset-Aware 因果编码、60 步全前缀关系记忆、3-seed 验证集结果、边门控与 `unary-only` 归因诊断（`v3c` 正在跑） |
| 2026-12-02 | [Benchmark 1 & 2 九项综合指标测试汇总](2026-12-02_extended_metrics/benchmark2_test_extended.md) | 覆盖 Found-All、Progress、Avg Checks、MRR、NDCG、Hit@m、Joint Brier、Joint NLL、ECE 的双基准测试集全指标 |
| 2026-12-01 | [Benchmark 2 复杂家庭基准（V2 Per-Edge Gated Pair）](2026-12-01_benchmark2_complex_v2/test_report.md) | 432 个家庭（4 房间/24 家具/48 物品，Q=6, K=4，三类家庭），192 测试家庭结果与 Step 1 零重训诊断 |
| 2026-12-01 | [Benchmark 1 门控关系记忆（Gated Pair Flow / AR）](2026-12-01_benchmark1_gated_pair/test_report.md) | 96 测试家庭（Q=4, K=2）对比全部 SGM 基线、搜索预算曲线、无监督门控与有效模态质量 |
| 2026-11-20 | [家庭联动与四物品搜索](2026-11-20_sgm_routine_search/README.md) | 96 个测试家庭、SGM 论文基线、Flow 与自回归模型、4–7 次检查找齐率及逐种子预测 |
| 2026-11-18 | [联合位置预测的补充对照](2026-11-18_joint_baselines/report.md) | 六种方法、精确后验参考、与锁定的 NEP 和 Flow 配对比较 |
| 2026-11-18 | [联合位置预测，300 个训练场景](2026-11-18_joint_location_flow_300/README.md) | 记忆重建、NEP 与离散 Flow 三种子对比、完整数据和权重 |
| 2026-11-15 | [图记忆关系证据](2026-11-15_bayesian_evidence_reconstruction/README.md) | Bayesian 证据编码、计数与整记忆重建 |
| 2026-11-13 | [图结构重建](2026-11-13_graph_reconstruction/README.md) | LG-VAE 数据规模、训练预算、编码器改进与诊断 |
| 2026-09-30 | [时间寻址](2026-09-30_temporal_addressing_extension/) | 历史事实查询的受控实验 |
| 2026-09-27 | [GLM 与 SGM](2026-09-27_glm6b32k_sgm_comparison/README.md) | 早期 Teacher、Student、rollout 与 SGM 对比 |
