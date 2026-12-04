# Upgrade 3：外部真实日程数据集 `HOMER+`（CoRL 2023）闭环共享容器行走预算搜索

本目录归档 **Upgrade 3** 外部跨基准泛化与物理平面图闭环主动搜索实验结果，打破与本项目自建 Benchmark 1/2 生成器之间的任何同源性循环，验证 **`Selective Routine Flow (SRF)`** 在第三方纵向人类日常活动数据集 **[`HOMER+` (Patel, Prakash & Chernova, CoRL 2023)](https://openreview.net/forum?id=rvh0vkwKUM)** 上的联合概率预测、无监督耦合边发现与闭环移动搜索表现。

## 实验协议与物理环境设计

- **外部数据集与严格时间切分**：覆盖 `HOMER+` 全部 3 个独立家庭（`HouseholdA`、`HouseholdB`、`HouseholdC`，分别含 `46 / 46 / 37` 个动态可移动物品与 `23 / 27 / 24` 个静态承载容器，异质候选集大小 $K_i \in \{2, 3, 4\}$），每户按时间顺序严格划分为 **`55` 天训练（`000..054`）、`10` 天验证（`055..064`）、`10` 天官方留出测试（`test/000..009`）**。
- **零测试标签泄漏采样与统计功效**：仅基于 `train55` 的互信息结构与日间活动先验构造 `coupled`、`mixed`（4 耦合 + 2 独立）、`general` 三类 $Q=6$ 搜索任务，共 **`30` 个独立留出家庭测试日、`540` 个留出测试回合 × `3` 个随机种子（`41, 42, 43`）= 每种方法/策略 `1,620` 次配对评估**，在 30 个独立家庭测试日聚类上计算 $t_{0.975,29}=2.045$ 配对 95% 置信区间。
- **共享容器与平面图最短路径行走成本**：机器人从走廊中心（`hallway_hub`）出发，在 VirtualHome 房间拓扑与 `'CLOSE'` 邻接构建的最短路径平面图上移动；每次访问容器 $u$ 支付平面图行走距离 $d(\text{pos}, u)$（米），并**同时揭示所有以 $u$ 为候选位置的目标物品（在场即同时找齐，不在场即同时排除并触发跨物体联合粒子后验更新）**。

## 两组互补观测机制结果

1. **主实验：充电桩待命 3 小时 + 无时刻表盲时间按需调度（`upgrade3_homer_docked_*`，Slurm Job `3290089`）**
   - 模拟真实家庭服务机器人在执行早间稀疏巡检后回充电桩停靠 3 小时（`dock_gap = 18` 步未观测），且**对所有方法屏蔽固定作息时钟（`clock_blind = True`）**，按需响应用户多物品取物请求：
   - **联合预测与无监督边发现全面领先**：**`SRF (Ours, Flow)`** 取得 `Joint Brier = 0.4880`、`Joint NLL = 1.4013`、`Hit@4 = 89.51%`，显著优于同张量打乱对照 `SRF-Shuffled`（`Joint NLL -0.1372 [-0.2022, -0.0722]`，`Hit@4 +2.53 pp`）、`Vanilla Flow`（`0.5018 / 1.4997`，`NLL -0.0984 [-0.1835, -0.0133]`）、`Vanilla AR`（`0.4969 / 1.4518`）、`Longitudinal Chow-Liu Forest`（`0.5557`，`Brier -0.0677 [-0.0874, -0.0479]`）与 `Longitudinal HMM-Bayesian`（`0.5880 / 1.8513`，`Brier -0.0999`）；在零边标签监督下，`mixed` 查询上的有效关系势 $|g\cdot R|$ 对真实跨日耦合边的识别达 **`0.6896 AUROC / 0.2527 AUPRC`**（`SRF w/ AR` 变体达 `0.7215 AUROC / 0.3354 AUPRC`）。
   - **闭环移动搜索收益与客观物理边界**：在一步空间前瞻（`lookahead`）下，`SRF` 全测试集平均行走 **`23.42 m`**，显著优于 `Longitudinal HMM-Bayesian`（`23.75 m`，**`-0.33 m [-0.49, -0.17]`**，**`FA@20m +3.27 pp [+1.98, +4.56]`**；活跃位移切片 `rate_greedy` 节省 **`-1.17 m [-2.17, -0.17]`**，`lookahead` 节省 **`-1.09 m`**），并优于 `Longitudinal Chow-Liu Forest`（`23.49 m`）。由于 `HOMER+` 日常收纳率高（单物体 Top-1 已达 `91.5%`，距离全知最短路径下界 `22.51 m` 仅差 `0.91 m`）且多物品共享餐桌/橱柜/冰箱，全集平均上 `SRF` 相对 `SRF-Shuffled` 的纯耦合距离差主要集中在活跃位移日程（`lookahead`：`20.61 m` vs `20.82 m`，节省 `-0.21 m`），在典型跨房间用餐/休闲回合单回合可节省 **`3.5 m – 10.5 m`**（详见定性案例轨迹）。
2. **饱和上界对照：固定时刻表 + 连续高频巡检（`upgrade3_homer_scheduled_patrol_*`，Slurm Job `3289403`）**
   - 当提供精确 10 分钟作息时钟且每 10 分钟连续巡检 3 个容器时，单物体 `HMM` 先验已饱和至 `96.33%` Top-1（距离全知最短路径 `22.51 m` 仅差 `0.52 m`）。此时 **`SRF (Ours, Flow)`** 仍取得全场最佳 `Joint NLL = 0.5989` 与 `Joint Brier = 0.2336`，且门控自动收敛关闭，实现严格零负迁移。

## 文件清单

| 文件 | 说明 |
|---|---|
| [`upgrade3_homer_docked_report.md`](upgrade3_homer_docked_report.md) | 主实验（充电桩待命 3 小时 + 盲时间调度）完整 Markdown 报告与 30 测试日配对 95% CI |
| [`upgrade3_homer_docked_summary.json`](upgrade3_homer_docked_summary.json) | 主实验机器可读 JSON（供本地离线绘制行走预算曲线 `FA@15m..35m`、分家庭/分住户柱状图与误差棒） |
| [`upgrade3_case_study_episode.md`](upgrade3_case_study_episode.md) | 留出测试日真实回合逐步闭环导航与跨物体信念更新轨迹对比（`SRF` vs `SRF-Shuffled`） |
| [`upgrade3_case_study_episode.json`](upgrade3_case_study_episode.json) | 定性案例完整 JSON 数据（供本地绘制平面图路径对比示意图） |
| [`upgrade3_homer_scheduled_patrol_report.md`](upgrade3_homer_scheduled_patrol_report.md) | 饱和上界对照（固定时刻表 + 连续高频巡检）完整报告 |
| [`upgrade3_homer_scheduled_patrol_summary.json`](upgrade3_homer_scheduled_patrol_summary.json) | 饱和上界对照机器可读 JSON |
