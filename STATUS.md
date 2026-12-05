# Current status — 2026-12-05

## 单轨顶会推进（IROS 2027 / IEEE RA-L）：Stage 1–3 及 Part A（精确 MRF + $Q=12$ 扩展性）全部完成并归档

围绕单轨投稿路线（**[升级路线图](docs/S2_FRONTIER_SURVEY_AND_UPGRADE_ROADMAP.md)**），已在 `gpu3090n6` 上跑通全部五套预注册配对实验与可视化/3D 回放数据包，结果归档于 **[`results/2026-12-05_interactive_srf_voi/`](results/2026-12-05_interactive_srf_voi/README.md)**、**[`results/2026-12-05_stage2_calibrated_voi/`](results/2026-12-05_stage2_calibrated_voi/README.md)**、**[`results/2026-12-05_parta_exact_mrf_and_q12/`](results/2026-12-05_parta_exact_mrf_and_q12/README.md)** 与 **[`results/2026-12-05_stage3_sensitivity_and_replay/`](results/2026-12-05_stage3_sensitivity_and_replay/README.md)**：

1. **Stage 1 `HOMER+` 原生闭柜曝光受限巡检 + `MC Joint-VoI` Go/No-Go 实验（Job `3294549`）**：
   - 基于 VirtualHome 原生属性（`CAN_OPEN` 且 `CLOSED`）区分开放承载面与封闭容器，遮挡 **`27.89%`** 测试巡检（阳性目击 `9,231 → 2,858`），全知最短路余量相对透明巡检显著扩大 **`+0.175 [+0.023, +0.327] m`**（由 `1.045 m` 升至 **`1.221 m`**）。
   - 因 `HOMER+` 静态收纳先验强（`SRF` 在原生闭柜下仍达 `90.54%` 单物体 Top-1，仅 `7.28%` 回合总余量 `> 6 m`），预设主问价 $c^* = 6\text{ m}$ 严格触发 **No-Go**（$\mathrm{DiD}(6\text{m}) = -0.006 [-0.027, +0.016]$，问率 `1.3%`）。
   - 同时确认四项显著正结果：`SRF` 联合预测显著击败同边际 `SRF-Shuffled`（`Joint NLL -0.1500 [-0.2135, -0.0865]`，`Joint Brier -0.0037 [-0.0062, -0.0013]`）；低问价 $c = 2\text{ m}$ 取得显著净节省 **`+0.505 [+0.146, +0.865]` eq-m**；$c = 6\text{ m}$ 下避免 `ECROM-HMM` 的过度提问净亏损（`+0.300 [+0.180, +0.419]` eq-m）；且在同一 `SRF` 信念的同问率对比中，路径感知 `MC Joint-VoI` 在 `25%` 与 `50%` 问率下分别比 `SLaTe-PRO` 边际熵策略少走 **`0.337 [+0.208, +0.453] m`** 与 **`0.198 [+0.076, +0.334] m`**。
2. **`Benchmark 2` 自包含盲变点双成本机制（`unit_check` vs `room_travel`）确认实验（Job `3294829`）**：
   - 完全移除历史 `LG-VAE` 权重依赖，使用确定性严格因果 48 维公开拓扑与巡检特征，在 `192` 个独立测试户（`7800000..7800191`，`1,152` 任务 × `3` 种子 = `3,456` 条配对记录）上从头训练并对比 9 种预测器/选问策略。
   - `SRF-Blind`（`clean_flow`）对 `mixed` 家庭隐藏耦合边的 `|g*R|` 无监督识别达 **`0.783 AUROC / 0.756 AUPRC`**（`clean_ar` `0.774 / 0.753`）；禁问时相对同边际 `clean_flow_shuffled` 在 `unit_check` 下少查 **`+0.867 [+0.747, +0.988]` 次**，在 4 房间 `room_travel` 下节省 **`+6.104 [+5.478, +6.719]` eq-m**（少走 `4.881 m` + 少查 `1.222` 次）。
   - 实证核验 `unit_check` 下物理探查剩余 $m \le 4$ 个合法位的期望额外检查不超过 $(m-1)/2 \le 1.5$（$c = 2$ 时 `probe - paid` 为 **`-0.333 [-0.344, -0.322]` 次**），而在同一批样本的 `room_travel`（$c = 6\text{ m}$）下反转为 **`+9.569 [+9.428, +9.717]` eq-m**；并在 `10%/25%/50%/75%` 四档同问率下一致显著优于同一信念上的 `SLaTe-PRO` 边际熵选问（`unit_check` 省 `0.068–0.382` 次，`room_travel` 省 `0.189–1.026` eq-m）。
3. **Stage 2 冻结模型闭环停问校准、全新 192 户确认、拒答扫描与首访后验坍缩审计（Job `3295272`，定量实验封板）**：
   - 严格通过 SHA-256 绑定源 17 个文件与 `best_model` 推理指纹（零重训），在对等 15 点网格上完成 48 验证户闭环阈值锁定后，一次性评估 **`192` 个全新测试户（`7900000..7900191`，10,000 次分层家庭 bootstrap + Holm 校正）**：
   - **主检验（`clean_flow × room_travel × c=6 × p=0`）严格遵守停止规则**：三项优效对比（`raw - cal = -0.006 [-0.316, +0.302]`、`no_ask - cal = -0.124 [-0.500, +0.263]`、`DiD_cal = -0.221 [-0.777, +0.319]`，Holm $p = 1.000$）均未获确认。Hub 诊断揭示根因：测试集预测免费收益均值 `9.447`，而实测闭环物理节省均值恰好为 **`5.786` eq-m**（验证集 `6.043` eq-m，紧贴问价 `6` eq-m），且单任务级相关性弱（`Pearson r = 0.065`）；校准将问率从 `97.2%` 降至 `77.4%`（省问费 `1.188` eq-m、多花物理成本 `1.193` eq-m），同时总成本仍领先 `Shuffled` **`5.910 [+5.231, +6.599]` eq-m**（源于禁问自主搜索已领先 **`6.131 [+5.485, +6.785]` eq-m**），并在相同 15 点调参预算下领先 `slate_entropy_15` **`+0.410 [+0.042, +0.775]` eq-m**。
   - **高价/拒答止损与低价净收益**：在高于盈亏线的问价（`unit_check c=2/3/4` 省 `0.311/0.299/0.156` 次，`room_travel c=8/12` 省 `1.798/2.831` eq-m）及匹配拒答率（`c=6, p=0.2/0.4` 相对 `raw` 减轻损失 `0.939/1.670` eq-m）下，验证集校准大幅压缩无效提问；在低问价（`unit_check c=1` 净省 `+0.282`，`room_travel c=2/4` 净省 `+3.778/+1.867` eq-m）下保持显著净收益。
   - **首访物理证据跨物体后验坍缩审计（`17,280` 条非所属同伴观测）**：在 `room_travel` 共同首站下，`clean_flow` 对其余 5 个未直接受检同伴取得真值对数评分增益 **`+0.132 [+0.118, +0.147]` nats/peer**（相对 `Shuffled` `+0.143 [+0.127, +0.160]`，相对 `blind_chow_liu` `+0.086 [+0.075, +0.098]`；两个解析独立对照恒为 `0.000`）；`linked/redraw/miss` 单次扑空达 **`+0.524 [+0.450, +0.599]` nats/peer**，`mixed` 户内真值评分正增益集中于耦合同伴 **`C->C`（`+0.195 [+0.163, +0.229]`）**，其余三类跨独立物配对区间均跨零。
   - *口径修正备忘*：`Benchmark 2` 共 60 步，其中强制重采样步为 `times = [10, 30, 60]`（共 3 步），时间均匀生成边缘重采样率为 $(57\times 0.20 + 3\times 1.00)/60 = 0.240$；`CleanSelectiveForecaster` 中的 `hazard`（`0.268–0.290`）是有效共观测计数 `n_eff` 的可学习衰减率。
4. **Part A 精确归一化成对 MRF 对照、零样本 $Q=6 \to Q=12$ 复合查询泛化与 GPU 扩展性验证（Jobs `3296021` + `3296269`）**：
   - 在与 `clean_flow` 共享同一 60 步盲因果编码器下训练 4,096 态精确 $\log Z$ 归一化成对 MRF（`exact_mrf_ungated` vs `exact_mrf_selective`），并在全新 192 测试户（`8000000..8000191`）上评估 $Q=6$ 与未知分组边界 $Q=12$（$16{,}777{,}216$ 态）：
   - 三项 Holm 主检验中，`clean_flow` 在 $Q=6$ 上显著优于无门控精确 MRF `exact_mrf_ungated`（**`+0.848 [+0.178, +1.524]` eq-m，Holm $p = 0.0417$**）；精确 MRF 内加入选择性门控将 `mixed` 隐藏边恢复从 `0.6952 AUROC / 0.6276 AP` 提升至 **`0.7636 AUROC / 0.7273 AP`**（物理成本差 `+0.245 [-0.299, +0.788]` eq-m 未达显著，`clean_flow` 相对 `exact_mrf_selective` 为 `+0.603 [-0.004, +1.212]` eq-m，`clean_ar` 与 `clean_flow` 持平），支持核心贡献在于**跨模型通用的选择性规律结构建模**。
   - 在零重训 $Q=6 \to Q=12$ 打乱未知分组复合查询（全 66 对边）上，`clean_flow` 保持 **`0.7911 AUROC / 0.5526 AP`**（`clean_ar` `0.7944`，`vanilla_blind_flow` 跌至 `0.6475`），检索成本比 `vanilla_blind_flow` 省 `+0.600 [+0.064, +1.130]` eq-m（名义 $p=0.0270$，Holm $p=0.0540$；每目标交互项 `-0.044 [-0.134, +0.047]`，相对已知真实分块 `block_product` 仍有 `3.403 [2.860, 3.960]` eq-m 余量）。
   - RTX 3090 实测扩展性曲线明确交叉点：$Q=6$ 时精确推断更快（`13.33 ms` vs `53.43 ms`），至 $Q=12$（`16,777,216` 态）时 `clean_flow` 端到端 **`88.73 ms`** 反超精确流式枚举（**`272.60 ms`**）约 **3.07 倍**。
5. **Stage 3 公开拓扑五档边权敏感性、无挑图二维矢量图与 VirtualHome 3D 回放数据包（Job `3296283`）**：
   - 冻结 Stage 1/2 权重与 $s=1.0$ 验证锁定阈值，在 $s \in \{0.5, 0.75, 1.0, 1.25, 1.5\}$ 五档走廊跨房边权下重跑闭环：`Benchmark 2` 禁问纯导航优势点估计从 **`+5.410` 单调增至 `+6.452` eq-m**（五档全正），$c=1$ 校准净收益五档均正（`+4.734 ~ +5.303` eq-m），$c=6$ 五档均跨零；`HOMER+` 在 $c=1$ 五档单调正收益（`+0.562 → +0.703` eq-m）；且在双基准 × 五档尺度 × `25%/50%` 同问率共 **20 格**中，`MC Joint-VoI` 相对同信念边际熵全部显著少走物理路程（`B2` 省 `0.362–0.875 m`，`HOMER+` 省 `0.136–0.344 m`）。
   - 产出预注册无挑图双基准矢量图（`stage3_{b2_case,homer_case,overview_figure}.{pdf,svg,png}`，显式标明 `Schematic Public-Topology Coordinates`），导出 [`vh_3d_replay/`](results/2026-12-05_stage3_sensitivity_and_replay/vh_3d_replay/README.md)，并已完成本地 Windows `VirtualHome v1.0.0 (SynVid.exe)` 真实三维包围盒导出（[`assets/virtualhome/vh_custom_scene2_3d_bboxes.json`](assets/virtualhome/vh_custom_scene2_3d_bboxes.json)）与四组双视角分屏对比视频及关键帧渲染（[`assets/virtualhome/renders/`](assets/virtualhome/renders/)）。

---

# Historical status — 2026-12-04

## 主线里程碑已完成：Selective Routine Flow (`SRF`) 与盲变点交互搜索

当前仓库已围绕统一主方法 **`Selective Routine Flow (SRF)`** 完成整理与归档（新会话接手请先读 **[`docs/PROJECT_HANDOFF.md`](docs/PROJECT_HANDOFF.md)**，制作海报、毕业论文与顶会手稿请查阅 **[`docs/POSTER_AND_PAPER_GUIDE.md`](docs/POSTER_AND_PAPER_GUIDE.md)** 与 **[`README.md`](README.md)**）：

1. **Benchmark 2 标准主表与最强基线对照（192 测试家庭，$Q=6, K=4$，4,096 态）**：
   - `SRF`（`v4_flow`）取得 6-Cell Brier **`0.8914`**、首猜找齐 **`20.41%`**、Hit@4 **`35.15%`**、平均检查 **`10.33` 次**，显著优于 `Online Chow-Liu Forest`（`0.9218 / 15.56% / 10.87`）、`Vanilla Flow`（`0.9515 / 14.41%`）、`Vanilla AR`（`0.9493 / 14.19%`）、`Single-Object Bayesian`（`0.9687 / 12.34%`）及官方 SGM `NEP-GCN`（`0.9751 / 9.45%`）。
   - 共享选择性规律模块的随机顺序 AR 变体（`v4_ar`）达到 `0.8904 / 20.50%`，验证了结构建模跨生成方式的通用性。
2. **严格同张量边际对照与预算搜索（事项 A）**：
   - 同一批 1,024 抽张量逐列置换下，`SRF` 相比 `SRF-Shuffled` 平均少查 **`1.69 [-1.92, -1.46]` 次**，10 次检查内找齐率 `FA@10` 提升 **`+15.45 [+12.91, +17.99]` 个百分点**；一步期望检查前瞻在 `mixed_redraw` 首检以 `88.4%–89.4%` 概率主动探测耦合物体。
3. **无重置提示与未知切换率极简模型 `SRF-Blind`（事项 B）**：
   - 移除全部 `reset` 输入、`r=0.20` 与软教师蒸馏后，`CleanSelectiveForecaster` 自主学出边缘切换率 `0.283–0.288`（理论真值 `0.280`），混合家庭内有效关系势 $|g\cdot R|$ 达 **`0.7717 AUROC / 0.7397 AUPRC`**，全面击败同编码器 `Vanilla Blind-Flow / AR`、`Blind Chow-Liu` 与 `Blind Bayesian`；未通知重置首检老位置扑空后将 `FA@10` 从单物体滤波的 `0.68%` 拉升至 **`44.09%`**。
4. **OOD 压力测试与对称机制消融（升级 2）**：
   - 冻结权重在慢切换（`r=0.05`）、快切换（`r=0.40`）与随机脱钩噪声（`p=0.80`）三组共 288 户 OOD 测试中全部保持第一；6 组对称机制消融确认学习型前置边门控为首要增益来源。
5. **外部真实日常数据集 `HOMER+`（CoRL 2023）闭环共享容器行走预算搜索已完成（升级 3 收尾）**：
   - 在完全独立于自建生成器的外部 `HOMER+` 三户纵向数据集（`HouseholdA/B/C`，每户 55 天训练 / 10 天验证 / 10 天官方留出测试，共 30 个独立留出家庭测试日、1,620 次配对评估，共享家具同时观测与平面图最短路径行走成本）上完成了充电桩待命 3 小时盲时间调度主实验（Job `3290089`）与固定时刻表高频巡检饱和上界对照（Job `3289403`），结果归档于 **[`results/2026-12-04_upgrade3_homer_closed_loop/`](results/2026-12-04_upgrade3_homer_closed_loop/README.md)**。
   - 主实验中 `SRF (Ours, Flow)` 取得 `Joint Brier = 0.4880`、`Joint NLL = 1.4013`、`Hit@4 = 89.51%`（显著优于 `SRF-Shuffled` `NLL -0.1372 [-0.2022, -0.0722]`、`Vanilla Flow` `NLL -0.0984 [-0.1835, -0.0133]`、`Longitudinal Chow-Liu` `Brier -0.0677` 与 `Longitudinal HMM` `Brier -0.0999`），混合查询下有效关系势 $|g\cdot R|$ 无监督恢复跨日真实耦合边达 `0.6896 AUROC`（`AR` 变体 `0.7215`），并在闭环空间前瞻搜索中显著缩短相比 `Longitudinal HMM` 的行走距离（全集 `-0.33 m [-0.49, -0.17]`，`FA@20m +3.27 pp`；活跃位移切片 `-1.09 ~ -1.17 m`）。全部既定实验里程碑（Benchmark 1/2、升级 1、升级 2、事项 A/B、升级 3）均已收官。

---

# Historical status — 2026-11-18

## 300 个训练场景的联合位置预测

作业 `3204536.1` 已完成。重建训练增加 80,000 次更新，第 79,000 次更新的 checkpoint 被选中。冻结该编码器后，三个种子的 NEP 和离散 Flow 均已完成最终测试。测试集整图结构正确率 98.42%，全记忆达标率 12.75%。允许检查四个位置时，Flow 和 NEP 的实际找齐率分别为 71.11% 和 47.78%。[正式结果与复现](results/2026-11-18_joint_location_flow_300/README.md)

## 已完成：仅延长训练预算至 80k

用户要求将最新 200 场景重建训练预算加倍。step **3192862.4** 已 COMPLETED，
exit 0，用时 **22分18秒**；gpu3090n1、单张 RTX 3090。本次仅查询完成结果，
没有持续轮询，也没有启动新训练。

从已完成的 update **40000 last checkpoint** 恢复模型、Adam 和抽样序列，
继续至 **80000 次有效更新**；保留旧 best **39500** 参与同一指标的选择。
200 train / 5 val、seed 41、batch 2、LR 2e-4、每 500 步验证、模型／损失／
容差均保持不变；只增加更新预算，未重新采集数据，仍不启动 Flow。
新增 `budget_extension` 校验仅允许增加 `ae_updates`；普通 resume 仍严格检查配置。
38 项相关测试通过，GPU 及 checkpoint preflight 通过，原目录保持不变。

按原定验证分数选中 **update 80000**，也是最后一步。相同 5 场景／200 快照上：
属性联合容差 **91.83% → 95.15%**，整张记忆 **29.5% → 35.5%（71/200）**，
最近支持状态 **99.72% → 99.80%**。支持／反对／年龄 MAE 分别降至
**0.07485 / 0.03168 / 0.14204**。结构冻结，整图仍 **79.5%**，边 F1 **99.17%**。
train 属性 **96.90%**、整张记忆 **44.26%**；保存后重载解码与冻结检查通过。

同图计数 1/10 探针平均预测 **0.986 / 5.030**，仍为 **0/20** 对同时满足 ±1；
比 40k 的高计数预测 5.346 更低估。干预子集属性 normal/zero/foreign 为
**94.77% / 6.40% / 4.25%**，支持 decoder 依赖证据内容。codec gate 仍 false，
没有启动 Flow，未访问 test。累计抽样 80001 次、有效更新 80000 次、跳过 1 次。
训练曲线有波动，80k 选为 best 不足以证明继续加倍必然提高；按整张记忆单一指标
的峰值为 61000 步 36%，该指标不是 checkpoint 选择规则。

配置：`configs/lg_bayesian_evidence_200_80k.json`。
脚本、实际 srun 命令、preflight、stdout/stderr：
`runs/bayesian200_80k_launch_20261115_224423/`。
新结果目录：`runs/lg_bayesian_evidence200_80k_20261115_224423/`。
应用上限 90 分钟、Slurm step 上限 2 小时；实际在 22分18秒完成。

## 已完成：40k 结果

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

## 2026-11-16: Joint location v1 implementation and launch

New staged pipeline: SGM native audit -> controlled two-object/four-location
trajectories -> frozen 80k memory retest -> co-inspection evidence reconstruction
-> hard preservation gate -> independent classifier and conditional discrete Flow.
Details: `docs/JOINT_LOCATION_V1.md`; config: `configs/joint_location_v1.json`.
23 tests passed. Smoke step 3192862.7 completed and correctly blocked Flow after
only two training updates. The smoke result is not a reconstruction benchmark.
Production step **3192862.8** started on gpu3090n1 (one RTX3090 in the existing
yushanpan_fyp allocation); 64 train / 16 val trajectories, 40 steps; no test.
Run: `runs/joint_location_v1_20261116_0030`. Logs:
`logs/joint_location/20261116_0030.{out,err}`. Four-hour runtime bound.
Flow may start only after every preservation gate passes; otherwise the run
ends at `stopped_at_preservation_gate`. No continuous job polling requested.

## 2026-11-16: SGM-derived joint benchmark versus NEP

- Protocol: `docs/JOINT_NEP_BENCHMARK_V2.md`; locked defaults in
  `configs/joint_nep_benchmark_v2.json`.
- Dataset generated at `/gpfs/work/cpt/haoranzheng23/dataset/joint_nep_v2_20261116`:
  100 train / 20 val / 20 test households, 60 forecast contexts each
  (6000 / 1200 / 1200), four objects and eight furniture locations.
- Four balanced controlled dynamics families have matched one-object marginals,
  15% independent exceptions and identical local observation budgets. SGM provides
  sampled houses, movement operations and explicit memory updates; the correlated
  dynamics are an explicitly documented extension, not the original benchmark.
- Added same-window cross-location co-evidence codec and generalized discrete
  Flow to four categorical outputs. NEP imports the pinned official HEAT model
  and featurizers, with documented public reference/candidate adaptation.
- 15 targeted tests passed. GPU smoke **3192862.11** completed on gpu3090n1 and
  correctly stopped before Flow after two codec updates. Data collection step
  **3192862.12** completed in 5m18s; private-label mutation did not change NEP
  features, and equal-marginal audit error was below 3e-15.
- Production job **3197751** was submitted with
  `scripts/run_joint_nep_v2.slurm`, account `gordonboateng_fyp`, QoS `1gpu`.
  Scheduler confirmed RUNNING on gpu3090n3, one RTX3090, at 13:16 on Nov 16.
  Run: `runs/joint_nep_v2_3197751`; stdout/stderr:
  `logs/joint_nep_v2/3197751.{out,err}`. 12h allocation, 10h application bound.
- Three training seeds per method, validation-only checkpoint selection, sealed
  test evaluated after all selections. Flow is conditional on memory preservation
  passing; a failure is reported without relaxing the gate.
- Final outputs: `comparison_report.md`, `comparison_summary.json`, per-seed
  comparisons and family breakdowns. Joint Brier is sample-bias corrected for
  DFM; finite-budget set-search and household bootstrap accompany ordinary
  location accuracy. Raw sparse empirical TV is diagnostic, not the main ranking.
- No claim that LatentWorld beats NEP is made before this experiment completes;
  any advantage is a system-level result, not an isolated Flow ablation.
