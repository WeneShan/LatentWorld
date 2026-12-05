# 海报、毕业论文与顶会手稿一站式制作指南 (`POSTER_AND_PAPER_GUIDE.md`)

> **给本地 Antigravity 客户端 / 写作助手的最高优先级说明**：
> - 若这是新开启的接手会话，请同步阅读 **[`docs/PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md)**（内含项目完整演进背景、本轮双模型核心讨论纪要、Flow vs. AR 定案理由与审稿边界共识）。
> - 本文件是当前仓库实验结果、模型命名、核心叙事与本地绘图 JSON 数据的**唯一权威口径字典**。集群上的大型中间目录 `runs/` 与 `dataset/` 未纳入 Git，但**制作海报、PPT、毕业论文和顶会论文所需的全部汇总统计、逐格指标、预算曲线和 95% 配对置信区间均已完整保存在 `results/` 目录下的轻量 `.json` 与 `.md` 文件中**，可直接用本地 Python (`matplotlib` / `seaborn`) 离线读取出图。

---

## 一、严格模型身份与命名对照表（防止混淆 `Ours` 与 `Baseline`！）

> [!IMPORTANT]
> 代码库中所有带 `v4_ar` 或 `clean_ar` 名称的模型**绝不是外部基线**！它们与 `v4_flow` / `clean_flow` 共享 **99% 完全相同的本文核心架构（选择性规律门控、有效转移计数、二跳传递补全与成对势表）**，仅将最后采样器替换为随机顺序自回归，用于消融验证“本文模块跨生成方式的通用性”。真正的原始自回归基线是 **`ar`（公开重置）** 和 **`vanilla_blind_ar`（盲重置）**！

| 内部代码键名 (`method`) | 推荐海报 / 论文正式展示名 | 真实角色分类 | 在海报 / 论文中放置的位置 |
|---|---|---|---|
| **`v4_flow`** | **`Selective Routine Flow (SRF, Ours)`** | **本文主方法（公开 Reset 协议）** | **主表领衔主行、主架构图** |
| **`clean_flow`** / **`srf_flow`** | **`SRF-Blind / SRF (Ours)`** | **本文无重置极简主方法 & 外部 `HOMER+` 闭环主方法** | **盲变点推断主表与 `HOMER+` 外部验证表领衔主行** |
| `v4_ar` / `clean_ar` / `srf_ar` | `SRF w/ AR Variant`（共享模块 AR 变体） | **本文共享架构对照变体** | **消融表（2×2 生成方式通用性对照）或主表紧邻副行** |
| `v4_flow_shuffled` / `clean_flow_shuffled` / `srf_flow_shuffled` | `SRF-Shuffled`（同张量边际乘积对照） | **核心受控消融（单物体边际 100% 相同，仅消除跨物体相关性）** | **海报核心对比柱状图 / 搜索预算曲线图** |
| **`flow`** / **`vanilla_blind_flow`** / **`vanilla_flow`** | **`Vanilla Flow`**（原始无门控 Flow 基线） | **联合生成基线（开题起点）** | **主表 Baselines 区 + 2×2 消融表** |
| **`ar`** / **`vanilla_blind_ar`** / **`vanilla_ar`** | **`Vanilla AR`**（原始无门控 AR 基线） | **联合生成基线** | **主表 Baselines 区 + 2×2 消融表** |
| **`chow_liu_forest`** / **`blind_chow_liu`** / **`longitudinal_chow_liu`** | **`Online / Longitudinal Chow-Liu Forest`** | **最强经典概率图模型基线（验证集调优）** | **主表 Baselines 区 + 隐藏边检测对比** |
| **`bayesian`** / **`blind_bayesian`** / **`longitudinal_hmm`** | **`Single-Object Bayesian / HMM`** | **单物体精确贝叶斯 / 马尔可夫滤波基线** | **主表 Baselines 区 + 变点恢复对比** |
| **`nep_gcn`** | **`SGM (NEP-GCN)`**（ICML 2023 官方模型） | **领域起点场景图记忆基线** | **主表 Baselines 区** |
| `routine_oracle` | `Privileged Routine Oracle`（非公开上界） | 上帝视角已知真实耦合与映射参考上界 | 若列出须用虚线/灰色分隔并标明 *Privileged Upper Bound* |

---

## 二、统一核心故事主线（100% 衔接开题 PPT、毕设答辩与 IROS/RA-L 论文）

1. **痛点与动机（Problem）**：
   家庭服务机器人寻找多件日常物品（如“笔记本 + 充电器 + 鼠标 + 水杯 + 钥匙 + 眼镜”）时，传统场景图记忆（SGM `NEP-GCN`）把每件物品当成独立个体单猜；而直接套用原始联合生成模型（`Vanilla Flow` / `Vanilla AR`）又会走向另一个极端——把碰巧同帧出现的独立物品强行绑定，导致在真实的“混合家庭”（既有联动组又有独立物）中甚至不如单物体贝叶斯滤波（`20.14%` vs `24.31%`）。
2. **核心方法（Method — `Selective Routine Flow, SRF`）**：
   我们在冻结 LG-VAE 场景图潜表示之上，提出了**无需边标签监督的选择性生活规律建模**：通过跨时间步有效重采样计数区分“真正共同迁移”与“静止重复观测”，在二跳传递补全之前施加局部稀疏边门控得到有效关系势 $|g\cdot R|$，并由条件掩码离散流生成多物体联合信念。
3. **三大硬核实验结论（Key Takeaways）**：
   - **学得准且抗干扰**：在 192 个未见测试家庭上全面超越 `SGM NEP-GCN`、`Single-Object Bayesian`、`Vanilla Flow/AR` 与调优后的 `Online Chow-Liu Forest`；混合家庭内部隐藏耦合边恢复达 **`0.7717 AUROC / 0.7397 AUPRC`**；三项零重训 OOD 分布偏移压测全部排名第一。
   - **同边际下显著加速预算搜索**：严格同一批 1,024 抽预测张量下，保留跨物体配对相比逐列打乱（`SRF-Shuffled`）平均少查 **`1.69` 次**，**10 次检查内找齐率 `FA@10` 提升 `+15.45` 个百分点**（`active` 策略 `57.64%` vs `42.19%`；`raw_greedy` 策略 `57.87%` vs `42.88%`；`mixed_ordinary` `FA@12` 从 `86.6%` 升至 `92.0%`）。
   - **无重置提示下实现“一查扑空、全组变点切换”**：彻底移除 `reset` 提示与已知 `r=0.20` 后，极简模型 `SRF-Blind` 通过可学习有效共现衰减参数 `hazard`（收敛至 `0.283–0.290`；注：60 步含 3 个强制重置步，时间均匀生成边缘重采样率为 `0.240`）自适应加权历史共现；在未通知发生重置时，首次检查老位置扑空的瞬间即可触发其余耦合物体大幅信念更新（TV 偏移 `0.424`；在独立新户首访审计中 `linked/redraw/miss` 使其余 5 个同伴的真实位置对数概率跃升 `+0.524` nats/peer），使 `FA@10` 从单物体贝叶斯的 **`0.68%`** 与 Chow-Liu 的 **`6.58%`** 跃升至 **`44.09%`**。
   - **第三方真实人类日程基准 `HOMER+`（CoRL 2023）跨基准闭环验证**：在完全独立于自建生成器的外部 VirtualHome 纵向日常数据集上（3 户 × 10 官方留出测试日、共享容器同时揭示多物、米级平面图移动成本），`SRF` 显著击败 `SRF-Shuffled`（`Joint NLL -0.1372`，`Hit@4 +2.53 pp`）、`Vanilla Flow`（`NLL -0.0984`）、`Longitudinal Chow-Liu`（`Brier -0.0677`）与 `Longitudinal HMM`（`Brier -0.0999`，活跃日程行走距离缩短 `-1.09 ~ -1.17 m`，`FA@20m` 提升 `+3.27 pp`），并在零边标签下以 `0.690–0.722 AUROC` 恢复跨日真实耦合边。

---

## 三、海报（Poster）黄金四栏布局建议（直接给本地制作使用）

> [!TIP]
> 海报黄金法则：**少字、大图、只推一个主角名字 `Selective Routine Flow (SRF, Ours)`**。如果同一张海报同时出现公开 Reset（V4）和隐藏 Reset（Blind）两套数字，务必在子标题醒目标注 **`(Known Reset)`** 与 **`(Blind / Unannounced Changepoint)`**。Benchmark 1（$Q=4, K=2$）建议仅用一句话角注或极小副表说明“对比全部 12 个 SGM 官方基线提升 +35%”，把核心版面留给更有挑战性的 Benchmark 2（$Q=6, K=4$, 4,096 态，含 `mixed` 异质家庭）。

- **板块 1（左上 · 任务痛点直观示意图）**：
  画一个包含 `4 个联动办公物品（笔记本、充电器、鼠标、耳机）+ 2 个独立日常物品（水杯、钥匙）` 的家庭平面示意图，对比三种行为：
  - *SGM / 单物体贝叶斯*：找到笔记本在书房后，仍去客厅老位置找充电器（孤立预测）；
  - *Vanilla Flow*：把独立的水杯也错误绑死（伪相关负迁移）；
  - *Selective Routine Flow (Ours)*：只传递真实联动组信念，不动独立物。
- **板块 2（左下 · `SRF` 极简方法框图）**：
  `SGM Partial Inspections` $\to$ `Frozen LG-VAE + Causal Episodic GRU` $\to$ `Transition-Weighted Selective Edge Potential |g·R|` $\to$ `Masked Discrete Flow` $\to$ `Online Belief Conditioning Search`。
- **板块 3（右上 · 主表 + 同边际搜索预算曲线图，海报视觉中心！）**：
  - **左半边精简主表**：放 `SGM NEP-GCN`、`Bayesian`、`Vanilla AR`、`Vanilla Flow`、`Online Chow-Liu Forest` vs **`SRF (Ours)`**（突出 `Found-All: 9.5% → 20.4%`, `Hit@4: 18.0% → 35.2%`, `Brier: 0.975 → 0.891`）。
  - **右半边折线/分组柱状图（极抓眼球）**：画检查预算 $b \in \{6, 8, 10, 12\}$ 下的找齐率曲线（`SRF` vs 同张量 `SRF-Shuffled` vs `Chow-Liu` vs `Bayesian`），高亮标注 **`FA@10: +15.5 pp (95% CI [+12.9, +18.0])`**！
- **板块 4（右下 · 两大杀手锏亮点图 + 2×2 严谨性验证）**：
  - **亮点图 A（盲变点恢复对比柱状图）**：未通知重置首检老位置扑空后，后续 10 次内找齐率 `FA@10`：`Bayesian 0.7%` vs `SRF-Shuffled 2.1%` vs `Chow-Liu 6.6%` vs **`SRF-Blind (Ours) 44.1%`**！
  - **亮点图 B（混合家庭隐藏边恢复 + OOD 鲁棒性）**：`Mixed` 户内隐藏边 AUROC（`Chow-Liu 0.583` $\to$ `Vanilla Flow 0.623` $\to$ **`SRF-Blind 0.772`**）及 20% 耦合噪声下 `Chow-Liu` 跌破 `Bayesian` 而 `SRF` 稳居第一。
  - **角落 4 行小表（回应开题与严谨性）**：`Vanilla Flow (14.4%) / Vanilla AR (14.2%)` $\to$ `SRF-Flow (20.4%) / SRF-AR (20.5%)`，一句话点明：*“共享选择性规律设计在两种联合生成方式上均稳定带来 +6 pp 提升”*。

---

## 四、本地离线绘图 JSON 数据源精确索引（无需连接集群即可出全部高清图）

本地 Antigravity 客户端写 Python 绘图脚本时，直接读取以下已入库 JSON 文件即可：

| 目标图表 / 表格 | 本地仓库 JSON 文件路径 | 关键字段说明 |
|---|---|---|
| **图 1：搜索预算曲线 (`FA@6,8,10,12` & `Avg Checks` & 95% CI)** | [`results/2026-12-04_benchmark2_bridge_ab/bridge_a_summary.json`](../results/2026-12-04_benchmark2_bridge_ab/bridge_a_summary.json) | `overall[method][policy]` 含 `checks, found_at_6, found_at_8, found_at_10, found_at_12, mixed_first_check_coupled_pct`；`cells[cell]` 为六格细分；`paired_ci95` 为 192 户配对 95% CI |
| **图 2：盲重置主表、首检扑空变点恢复与 2×2 基线对照** | [`results/2026-12-04_benchmark2_bridge_ab/bridge_b_summary.json`](../results/2026-12-04_benchmark2_bridge_ab/bridge_b_summary.json) | `forecasting`（含 `clean_flow, clean_ar, vanilla_blind_flow, vanilla_blind_ar, blind_chow_liu, blind_bayesian`）；`first_miss`（首检扑空后的 TV 偏移与 `FA@8/10`）；`mixed_edges`（`0.7717` AUROC）；`paired_ci95` |
| **图 3：共观测衰减参数 `hazard` 收敛轨迹** | [`results/2026-12-04_benchmark2_bridge_ab/learned_hazards.json`](../results/2026-12-04_benchmark2_bridge_ab/learned_hazards.json) | 含 seeds `41, 42, 43` 在 `step=1000..4000` 的 `hazard` 演化（注：60 步含 3 个强制重置步，真实均匀边缘重采样率为 `0.240`，`hazard` 应规范表述为 `n_eff` 共观测衰减率而非生成真值恢复） |
| **图 4：公开 Reset 9 项全指标主表与 V2→V3→V4 演进** | [`results/2026-12-03_benchmark2_v4_test/test_v4_full_summary.json`](../results/2026-12-03_benchmark2_v4_test/test_v4_full_summary.json) | 含全部 20 个模型在 6 个子场景及总体上的 9 项标准指标（`Found-All, Progress, Avg Checks, MRR, NDCG, Hit@4, Brier, NLL, ECE`） |
| **图 5：随时间步演化的隐藏边识别 (`t=10 -> 30 -> 60`)** | [`results/2026-12-03_benchmark2_v4_upgrades/upgrade1_edge_audit.json`](../results/2026-12-03_benchmark2_v4_upgrades/upgrade1_edge_audit.json) | 含 `chow_liu_MI`、V2、V3b、V3d、V4 在 `all` 与 `mixed` 户内及按步数拆分的 AUROC/AUPRC 和配对 CI |
| **图 6：三项冻结权重 OOD 压测 (`r=0.05, r=0.40, p=0.80`)** | [`results/2026-12-03_benchmark2_v4_upgrades/ood_slow_r005_summary.json`](../results/2026-12-03_benchmark2_v4_upgrades/ood_slow_r005_summary.json)<br>[`ood_fast_r040_summary.json`](../results/2026-12-03_benchmark2_v4_upgrades/ood_fast_r040_summary.json)<br>[`ood_noisy_couple_080_summary.json`](../results/2026-12-03_benchmark2_v4_upgrades/ood_noisy_couple_080_summary.json) | 每份 JSON 含 `v4_flow, v4_ar, v3d_flow, gated_pair_flow, chow_liu_forest, bayesian` 在失配环境下的完整分格与总体指标及边检测分数 |
| **图 7：机制隔离消融（含 192 户配对 95% 误差棒）** | [`results/2026-12-03_benchmark2_v4_upgrades/upgrade2b_ablations_summary.json`](../results/2026-12-03_benchmark2_v4_upgrades/upgrade2b_ablations_summary.json) | 含 `v4`、`post_gate`、`no_bp`、`no_gate`（Flow 与 AR 双线）均值及全部配对 95% CI |
| **图 8：外部 `HOMER+` 闭环共享容器移动距离预算曲线与配对 CI** | [`results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_summary.json`](../results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_summary.json)<br>[`upgrade3_homer_scheduled_patrol_summary.json`](../results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_scheduled_patrol_summary.json) | 含 `overall_search, displaced_ge2_search, by_family_search, by_household_search`（`FA@15m..35m`, `travel_meters`, `visits`）、`forecasting`（含 `\|g*R\|` 边识别）与 `paired_day_cis`（30 测试日 95% CI） |
| **图 9：外部 `HOMER+` 留出测试日逐步闭环导航定性轨迹图** | [`results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_case_study_episode.json`](../results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_case_study_episode.json) | 含单回合初始边际、每步从哪走到哪（米数）、当场发现/排除物品及未触碰物品的后验分布跳变（`SRF` vs `SRF-Shuffled`） |
| **图 10：双基准 `MC Joint-VoI` 同问率曲线与 1.5 次物理试探上界反转** | [`results/2026-12-05_interactive_srf_voi/b2_rate_curve.json`](../results/2026-12-05_interactive_srf_voi/b2_rate_curve.json)<br>[`b2_paired_summary.json`](../results/2026-12-05_interactive_srf_voi/b2_paired_summary.json)<br>[`stage1_homer_rate_curve.json`](../results/2026-12-05_interactive_srf_voi/stage1_homer_rate_curve.json) | 含 `Benchmark 2`（`unit_check` vs `room_travel`）与 `HOMER+` 原生闭柜的同问率配对差（对比 `SLaTe-PRO`）、纯导航增益 `G_nav`（`+6.104` eq-m）及 `probe_minus_paid`（`-0.333` 次 vs `+9.569` eq-m） |
| **图 11：Stage 2 闭环停问校准、拒答曲线与首访同伴真值对数增益** | [`results/2026-12-05_stage2_calibrated_voi/b2_stage2_paired_summary.json`](../results/2026-12-05_stage2_calibrated_voi/b2_stage2_paired_summary.json)<br>[`b2_stage2_calibration_summary.json`](../results/2026-12-05_stage2_calibrated_voi/b2_stage2_calibration_summary.json)<br>[`b2_stage2_nonresponse.json`](../results/2026-12-05_stage2_calibrated_voi/b2_stage2_nonresponse.json)<br>[`b2_stage2_first_visit_shift.json`](../results/2026-12-05_stage2_calibrated_voi/b2_stage2_first_visit_shift.json) | 含 `7900000..7900191` 全新 192 测试户校准对比、Hub 十分位预测 vs 实省、匹配/失配拒答曲线，以及 17,280 条非所属同伴首访 TV 与真值对数评分增益（`linked/redraw/miss +0.524`、`mixed C->C +0.195`） |
| **图 12：Part A 精确成对 MRF 消融、零样本 $Q=12$ 全 66 边识别与耗时交叉曲线** | [`results/2026-12-05_parta_exact_mrf_and_q12/b2_mrf_q12_summary.json`](../results/2026-12-05_parta_exact_mrf_and_q12/b2_mrf_q12_summary.json)<br>[`b2_mrf_q12_scaling.json`](../results/2026-12-05_parta_exact_mrf_and_q12/b2_mrf_q12_scaling.json) | 含 `8000000..8000191` 全新 192 户 `exact_mrf_ungated / exact_mrf_selective` 对照、未知分组 $Q=12$（`0.7911 AUROC` vs `0.6475`）与 `block_product` 上界、以及 $Q=4..12$ 耗时交叉曲线（$Q=12$：`88.73 ms` vs `272.60 ms`） |
| **图 13：Stage 3 五档拓扑边权敏感性、无挑图机理矢量图与 VirtualHome 3D 实景视频/三维坐标** | [`results/2026-12-05_stage3_sensitivity_and_replay/stage3_sensitivity_summary.json`](../results/2026-12-05_stage3_sensitivity_and_replay/stage3_sensitivity_summary.json)<br>[`stage3_overview_figure.pdf`](../results/2026-12-05_stage3_sensitivity_and_replay/stage3_overview_figure.pdf)<br>[`assets/virtualhome/vh_custom_scene2_3d_bboxes.json`](../assets/virtualhome/vh_custom_scene2_3d_bboxes.json)<br>[`assets/virtualhome/renders/`](../assets/virtualhome/renders/) | 含双基准 $s \in \{0.5..1.5\}$ 敏感性汇总、预注册双基准矢量大图、`TestScene2` 209 个节点真实三维 `bounding_box (x, y, z)`，以及 `upgrade3_case_study`（俯视 + 第三人称）、`active_cross_room`、`representative` 四组 3D 分屏对比 MP4 与关键帧（图/视频注请标明定量指标基于 `HOMER+` 公开平面图距离，3D 视频在原生 `TestScene2` NavMesh 上将未放置自定义节点就近映射至同位置原生家具可视化回放） |
| **附录表：Benchmark 1 对比全部 12 个 SGM 官方基线** | [`results/2026-12-01_benchmark1_gated_pair/test_summary.json`](../results/2026-12-01_benchmark1_gated_pair/test_summary.json)<br>[`results/2026-12-02_extended_metrics/benchmark1_test_extended.json`](../results/2026-12-02_extended_metrics/benchmark1_test_extended.json) | 96 户测试集（$Q=4, K=2$）对比 `NEP-HEAT/GCN/MLP, HMS, Myopic, Frequentist, Bayesian, Priors` 等及 4–7 次预算曲线 |

---

## 五、写作严谨性红线（避免审稿人或答辩委员挑刺）

1. **准确区分两套实验协议**：
   - `V4`（`SRF`）系列结果对应 **公开 Reset 协议**（与早期 SGM routine search 基线对齐）；
   - `CleanSelectiveForecaster`（`SRF-Blind`）系列结果对应 **隐藏 Reset / 未知切换率盲协议**。切勿把两张不同协议下的绝对 Brier 数字混在同一张无标注表格里对比。
2. **准确归因 Flow 与 AR 的关系**：
   - 不要声称“离散流采样算法本身显著优于随机顺序自回归”——在共享选择性规律架构下，两者总体表现接近（公开协议 `20.41%` vs `20.50%`；盲协议平均检查 `10.79` vs `10.82`，`Ord-3 Brier` `0.8453` vs `0.8287`）。
   - 正确表述：**本文以 `Selective Routine Flow` 作为主实现（在无门控盲基线上搜索优于原始 AR，且自然匹配无序目标集合），并通过随机顺序 AR 变体验证了选择性规律建模的跨解码器通用性**。
3. **准确表述边识别与搜索成本边界**：
   - 盲设定下 `0.7717 AUROC / 0.7397 AUPRC` 来自**门控后的有效关系势幅度 $|g\cdot R|$**（原始门值 $g_{ij}$ 为 `0.5707`，公开协议下 V4 $g_{ij}$ 为 `0.6888` / `0.6967`），图注请写 *Effective gated pairwise potential magnitude $|g\cdot R|$*。
   - 一步期望检查前瞻（`active`）将 `mixed_redraw` 首检探测耦合物体的比例从 `69.6%` 提高到 **`88.4%–89.4%`**，但在等成本（cost=1）设定下总检查次数与贪心策略持平；在外部 `HOMER+` 平面图距离设定下（Upgrade 3），一步空间前瞻（`lookahead`）在全部模型上均稳定短于 `rate_greedy`（如 `SRF` 全集 `23.56 m → 23.42 m`），且平面图距离须规范表述为 *modeled VirtualHome room-and-adjacency floorplan travel distance*。
   - 在 `HOMER+` 上同时坦诚呈现日常高收纳率与共享枢纽容器的客观边界：全集无筛选日间平均下，`SRF` 相比纵向 `HMM` 显著节省距离（`lookahead -0.33 m [-0.49, -0.17]`，活跃切片 `-1.09 ~ -1.17 m`），而与同边际 `SRF-Shuffled` 的纯耦合距离差主要体现在活跃跨房间日程（`lookahead` 活跃切片 `20.61 m` vs `20.82 m`，典型回合节省 `3.5–10.5 m`）；当高频巡检使单物体 Top-1 饱和至 `96.7%` 时，`SRF` 门控自动收敛关闭、保持零负迁移。
   - 在真独立家庭（`independent_ordinary`）上，联合模型相对自身打乱边际仍有约 `+0.19 ~ +0.32` 次检查的微小代价（因门控接近零但非严格恒等于零），坦诚报告这一客观边界会大幅提升论文可信度。
