# 实验归档

目录日期对应实验归档版本。不同协议使用不同的数据、目标和成功条件，跨版本对比请使用各报告指定的同一评估集。

| 日期 | 实验 | 内容 |
|---|---|---|
| 2026-12-05 | [Stage 3：公开拓扑边权敏感性扫描、无头二维机理矢量图与 VirtualHome 3D 回放包](2026-12-05_stage3_sensitivity_and_replay/README.md) | 冻结 Stage 1/2 模型与 $s=1$ 验证阈值，完成双基准五档跨房边权敏感性扫描（$s \in \{0.5, 0.75, 1.0, 1.25, 1.5\}$，10,000 次配对簇 bootstrap）、预注册无挑图二维矢量图（`.pdf/.svg/.png`）及供本地 Windows `SynVid.exe` 渲染与导出三维坐标的 `vh_3d_replay/` 数据包 |
| 2026-12-05 | [Part A：精确归一化成对 MRF 对照、零样本 $Q=6 \to Q=12$ 组合查询泛化与 GPU 扩展性验证](2026-12-05_parta_exact_mrf_and_q12/README.md) | 4,096 态精确配分函数 $\log Z$ 成对 MRF（无门控 vs 选择性门控）对照、全新 192 测试户（`8000000..8000191`）未知分组复合查询 $Q=12$（$16{,}777{,}216$ 态）零样本泛化与 `block_product` 上界参考、以及 RTX 3090 上 $Q \in \{4,6,8,10,12\}$ 耗时交叉曲线（$Q=12$ 下 `clean_flow` `88.7 ms` vs 精确枚举 `272.6 ms`） |
| 2026-12-05 | [Stage 2：冻结模型闭环停问校准、全新 192 户确认、拒答扫描与首访后验坍缩审计](2026-12-05_stage2_calibrated_voi/README.md) | 零重训绑定源 17 文件 SHA-256，对等 15 点网格验证校准后开启 `7900000..7900191` 全新 192 测试户（10,000 次分层家庭 bootstrap + Holm 校正）、Hub 校准诊断、匹配/失配拒答扫描及 17,280 条非所属同伴首访真值对数评分增益审计 |
| 2026-12-05 | [`Interactive SRF` 与 `MC Joint-VoI` 双基准确认实验（`HOMER+` 原生闭柜 + `Benchmark 2` 双成本机制）](2026-12-05_interactive_srf_voi/README.md) | `HOMER+` 原生 VirtualHome 闭柜遮挡（`27.89%`）Go/No-Go 门禁检验，以及自包含无 `LG-VAE` 依赖的 `Benchmark 2` 盲变点 192 新测试户双机制（`unit_check` vs `room_travel`）确认实验、1.5 次物理试探上界核验与同问率 `MC Joint-VoI` vs `SLaTe-PRO` 对比 |
| 2026-12-04 | [外部真实日程基准 `HOMER+`（CoRL 2023）闭环共享容器行走预算搜索（升级 3）](2026-12-04_upgrade3_homer_closed_loop/README.md) | 跨基准外部泛化验证（3 户 × 10 官方留出测试日 × 18 回合 × 3 种子 = 1,620 配对评估），共享家具同时观测、VirtualHome 平面图移动距离预算 `FA@20m..35m`、无监督耦合边恢复与定性闭环轨迹案例 |
| 2026-12-04 | [Benchmark 2 主动联合搜索与无重置提示隐式变点推断（事项 A + 事项 B）](2026-12-04_benchmark2_bridge_ab/README.md) | 严格同张量边际对照、带预算找齐率 `FA@6..12`、一步前瞻主动枢纽探测（89.4%），以及拔掉 `reset`/`r=0.20`/软教师拐杖的极简模型 `CleanSelectiveForecaster`（混合户隐藏边 0.772 AUROC、首检扑空隐式变点恢复） |
| 2026-12-03 | [Benchmark 2 V4 强化验证（Chow-Liu / NEP-GCN / OOD 压力测试 / 机制消融）](2026-12-03_benchmark2_v4_upgrades/README.md) | 升级 1（Online Chow-Liu Forest、V4 打乱边际对照、SGM 官方 NEP-GCN、mixed 户内隐藏边 AUROC/AUPRC 与 192 户 95% CI）与升级 2（3 组零重训 OOD 压力测试 + Flow/AR 对称 6 组 V4 机制隔离消融） |
| 2026-12-03 | [Benchmark 2 V4 保留测试集最终主表与消融（192 家庭 · 9 项标准指标）](2026-12-03_benchmark2_v4_test/test_v4_full_report.md) | 锁定 V4（Pre-Prop 局部初门控 + `n_eff` + 阻尼软消息传递 + 50/50 Unary）与 V3a/V3b/V3d 消融在 192 个未见家庭的 9 项全指标主表、配对统计检验与无监督边门控演化 |
| 2026-12-02 | [Benchmark 2 V3/V4 验证集完整迭代报告（48 家庭 · 3-Seed）](2026-12-02_benchmark2_v3_val/val_v4_comparison.md) | Reset-Aware 因果编码（V3a）、60 步 `lag=0` 关系记忆（V3b）、`lag=1,2` 消融（V3c）、去全局 `ctx_*` 局部门控（V3d）与 V4 完整验证选型与诊断 |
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
