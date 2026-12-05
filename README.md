# LatentWorld: Selective Routine Flow for Multi-Object Household Forecasting & Search

> **新会话交接 / 制作海报 / 毕业论文 / 顶会手稿直达入口**：
> - **项目完整交接与核心讨论纪要**：请先阅读 **[`docs/PROJECT_HANDOFF.md`](docs/PROJECT_HANDOFF.md)**（记录本轮全部关键设计讨论、Flow vs. AR 叙事定案、方法学防踩坑共识及集群资产地图）。
> - **海报与论文排版及绘图字典**：请阅读 **[`docs/POSTER_AND_PAPER_GUIDE.md`](docs/POSTER_AND_PAPER_GUIDE.md)**（内含统一命名词典、海报四栏排版蓝图、全部可复制主表及本地离线出图的 JSON 数据路径索引）。

**LatentWorld** 研究部分可观测家庭环境中的多物体联合位置预测与预算交互搜索问题。现有场景图记忆方法（如 [SGM, ICML 2023](https://proceedings.mlr.press/v202/kurenkov23a.html)）按单物体边际分布独立预测每个物品的位置；而在真实家庭中，部分物品会随人类生活规律（routine）成组联动迁移（如笔记本电脑、充电器与鼠标），另一部分物品则彼此独立移动。

如果直接用原始离散流（Vanilla Flow）或原始自回归模型（Vanilla AR）建模联合分布，模型会在混合家庭（部分耦合 + 部分独立）中学出虚假伪相关，甚至落后于单物体贝叶斯滤波。为此，本项目提出 **Selective Routine Flow (`SRF`)**：在冻结 [LG-VAE](https://github.com/asiraudin/LG-Flow) 场景图潜空间与双时间尺度情景记忆之上，**在零边标签监督下从稀疏巡检历史中学习哪些物体共享潜在生活日程**，再通过条件掩码离散流生成多模态联合配置，并在交互搜索中利用跨物体反馈快速找齐目标物品。

---

## 核心架构与方法主线

```text
部分巡检历史 (inspected, seen) + 动态场景图记忆 (SGM)
  ├── 冻结 LG-VAE 图编码器 ──────────────────► 物品/家具 48 维场景潜表示
  ├── 双时间尺度 / 无重置因果 GRU 情景记忆 ──► 单物体候选位置近期信念 (Unary)
  └── 转移加权共现统计 (n_eff) + 前置局部稀疏边门控 + 二跳传递补全
        ──► 选择性生活规律关系势 |g·R|（保留真实耦合组，抑制独立物伪相关）
              └──► 条件掩码离散流 (Selective Routine Flow) ──► 联合位置分布样本
                    └──► 在线联合信念条件化 / 一步期望检查主动探测 ──► 预算内找齐全部目标
```

围绕这一主线，仓库完成了从公开重置基准（**V4 / `SRF`**）到完全拔除“公开重置标志与已知切换率”拐杖的极简盲变点模型（**`SRF-Blind` / `CleanSelectiveForecaster`**）的完整验证链：

1. **选择性跨物体日程学习（抗混合场景伪相关）**：在混合家庭（4 耦合 + 2 独立）中，原始 Flow/AR 因乱连假边而产生负迁移；`SRF` 通过前置局部边门控抑制假边，在零边标签监督下将混合家庭内隐藏耦合边识别提升至 **`0.7717 AUROC / 0.7397 AUPRC`**（盲设定有效关系势 $|g\cdot R|$）。
2. **同边际控制下的真实交互搜索收益**：在完全相同的 1,024 抽单物体边际分布下（逐列置换打乱对照 `SRF-Shuffled`），保留跨物体配对使平均检查次数减少 **`1.69` 次**（95% CI `[-1.92, -1.46]`），**10 次检查内找齐率 `FA@10` 提升 `+15.45` 个百分点**（`[+12.91, +17.99]`）。
3. **无重置提示下的隐式多物体变点推断（一查联动）**：当不告知模型是否发生日程切换、也不提供真实切换率 `r=0.20` 时，`SRF-Blind` 通过可学习共现衰减参数 `hazard`（收敛至 `0.283–0.290`；注：60 步含 3 个强制重置步，均匀生成边缘重采样率为 `0.240`）自适应加权历史共现，并在未通知重置步首次检查老位置扑空后，**单次扑空即触发其余耦合物体大幅信念迁移（TV 偏移 `0.424`）**，将 10 次内找齐率从单物体贝叶斯的 `0.68%` 和 Chow-Liu 的 `6.58%` 拉升至 **`44.09%`**。
4. **跨生成器的共享设计验证**：将同一套选择性规律模块独立用于随机顺序自回归训练（`SRF w/ AR Variant`），同样相对 `Vanilla AR` 实现同量级跃升（`+6.31` 个百分点首猜命中率），确证核心收益源于选择性规律结构建模而非单一采样器巧合。
5. **外部真实日常基准 `HOMER+`（CoRL 2023）闭环物理距离搜索验证（Upgrade 3）**：在完全独立于自建生成器的第三方纵向家庭活动数据集 `HOMER+`（`HouseholdA/B/C`，30 个官方留出测试日、1,620 次配对评估，支持共享容器一次查出多物与平面图米级移动成本）上，`SRF` 在充电桩待命盲时间调度场景取得 **`Joint Brier = 0.4880` / `Joint NLL = 1.4013`**（显著优于同张量 `SRF-Shuffled` `NLL -0.1372`、`Vanilla Flow` `NLL -0.0984`、`Chow-Liu` `Brier -0.0677` 与 `HMM` `Brier -0.0999`），无监督隐藏耦合边识别达 **`0.6896 AUROC`**（`AR` 变体 `0.7215`），并在活跃日程上相比纵向 `HMM` 显著缩短 **`1.09–1.17 m`** 行走距离。
6. **双基准路径感知主动提问（`MC Joint-VoI`）、闭环停问校准与首访后验坍缩审计**：在零 `LG-VAE` 依赖的 `Benchmark 2` 两批独立测试户（`7800000..7800191` 与 `7900000..7900191`）及 `HOMER+` 原生闭柜（遮挡 `27.89%` 巡检）上（[2026-12-05_interactive_srf_voi/README.md](results/2026-12-05_interactive_srf_voi/README.md) · [2026-12-05_stage2_calibrated_voi/README.md](results/2026-12-05_stage2_calibrated_voi/README.md)），`SRF-Blind` 纯闭环搜索在 4 房间地图上比同边际 `Shuffled` 节省 **`6.10–6.13` eq-m**（隐藏边 `|g*R|` 达 **`0.783 AUROC`**），首访物理证据对其余 5 个非所属同伴产生 **`+0.132` nats/peer** 真值对数评分增益（`linked/redraw/miss` 达 **`+0.524` nats/peer**，`mixed` 中正增益集中于 `C->C +0.195`）；实证核验纯检查 $(K-1)/2 = 1.5$ 试探上界与跨房反转（`probe - paid` 从 `-0.333` 次反转为 **`+9.569` eq-m**）；证明同问率与同 15 点调参预算下 `MC Joint-VoI` 优于同一信念上的 `SLaTe-PRO` 边际熵选问，并厘清付费提问净收益取决于问价、拒答率与物理探查成本的精确边界。
7. **精确归一化成对 MRF 对照、零样本 $Q=6 \to Q=12$ 扩展性曲线与 Stage 3 拓扑敏感性 / 3D 回放包**：在全新 192 测试户（`8000000..8000191`，[2026-12-05_parta_exact_mrf_and_q12/README.md](results/2026-12-05_parta_exact_mrf_and_q12/README.md)）上，`clean_flow` 在 $Q=6$ 上经 Holm 校正显著击败 4,096 态精确 $\log Z$ 无门控成对 MRF（`+0.848 [+0.178, +1.524]` eq-m，Holm $p=0.0417$），选择性门控跨精确 MRF（`0.695 → 0.764 AUROC`）、Flow 与 AR 一致提升隐藏边识别；零重训扩展至打乱未知分组 $Q=12$（$16{,}777{,}216$ 态）时保持全 66 对边 **`0.7911 AUROC`**（`vanilla_blind_flow` `0.6475`），且 RTX 3090 采样耗时 **`88.73 ms`** 反超精确枚举（`272.60 ms`）**3.07 倍**。Stage 3（[2026-12-05_stage3_sensitivity_and_replay/README.md](results/2026-12-05_stage3_sensitivity_and_replay/README.md)）进一步验证五档跨房边权（$0.5\times \sim 1.5\times$）下结论稳健，并发布预注册矢量机理图与本地 Windows `VirtualHome v1.0.0` 3D 一键回放数据包。

---

## 主要实验结果汇总（Benchmark 2 · 432 家庭 · $Q=6, K=4$ · 4,096 联合状态）

Benchmark 2 包含 192 训练 / 48 验证 / 192 未见测试家庭（4 房间、24 处家具、48 件物品；测试集含 64 `linked` 全联动、64 `mixed` [4 耦合 + 2 独立]、64 `independent` 全独立家庭），每组实验均在固定 3 个训练种子 `[41, 42, 43]` 上评估，按家庭聚类计算 192 户配对 95% 置信区间。

### 1. 标准主表（公开 Reset 协议 · 192 未见测试家庭）

完整报告：[test_v4_full_report.md](results/2026-12-03_benchmark2_v4_test/test_v4_full_report.md) · [upgrade1_chow_liu_and_edge_audit.md](results/2026-12-03_benchmark2_v4_upgrades/upgrade1_chow_liu_and_edge_audit.md) · [upgrade1_nepgcn_b2_test.md](results/2026-12-03_benchmark2_v4_upgrades/upgrade1_nepgcn_b2_test.md) · [bridge_a_active_search_report.md](results/2026-12-04_benchmark2_bridge_ab/bridge_a_active_search_report.md)

| 方法（公开代码名） | 类别 | 6-Cell Brier ↓ | Ord-3 Brier ↓ | 首猜全中率 (`FA@6`) ↑ | Hit@4 ↑ | 10次内找齐 (`FA@10`) ↑ | 平均检查次数 ↓ | `mixed_ord` 首猜 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SGM NEP-GCN` (`nep_gcn`) | 外部图记忆基线 | 0.9751 | 0.9504 | 9.45% | 17.96% | — | 12.28 | 17.71% |
| `Single-Object Bayesian` (`bayesian`) | 单物体精确滤波基线 | 0.9687 | 0.9377 | 12.34% | 19.83% | 39.15% | 12.11 | 24.31% |
| `Vanilla AR` (`ar`) | 原始无门控 AR 基线 | 0.9493 | 0.9036 | 14.19% | 22.57% | — | 11.28 | 20.31% |
| `Vanilla Flow` (`flow`) | 原始无门控 Flow 基线 | 0.9515 | 0.9082 | 14.41% | 23.11% | — | 11.17 | 20.14% |
| `Online Chow-Liu Forest` (`chow_liu_forest`) | 验证调优经典树图基线 | 0.9218 | 0.8511 | 15.56% | 25.10% | 52.00% | 10.87 | 21.09% |
| `SRF-Shuffled` (`v4_flow_shuffled`) | 同张量打乱边际对照 | 0.9163 | 0.8328 | 17.16% | 24.23% | 42.88% | 11.95 | 26.39% |
| **`Selective Routine Flow` (`v4_flow`, Ours)** | **本文主方法 (Primary)** | **0.8914** | **0.8050** | **20.41%** | **35.15%** | **57.87%** | **10.33** | **26.30%** |
| *`SRF w/ AR Variant` (`v4_ar`, Variant)* | *共享模块生成方式对照* | *0.8904* | *0.8067* | *20.50%* | *35.45%* | *58.45%* | *10.28* | *26.30%* |

- **192 户配对 95% 置信区间**：
  - `SRF (Ours) - Online Chow-Liu Forest`：6-Cell Brier **`-0.0304 ± 0.0087`**，首猜找齐 **`+4.85% ± 1.49%`**，平均检查 **`-0.50 ± 0.15`**，`FA@8` **`+7.47% ± 2.01%`**。
  - `SRF (Ours) - SRF-Shuffled`（严格同一批 1,024 采样张量逐列置换）：平均检查 **`-1.69 [-1.92, -1.46]`**，`FA@8` **`+9.75% [+7.54%, +11.96%]`**，`FA@10` **`+15.45% [+12.91%, +17.99%]`**，`FA@12` **`+17.68% [+15.12%, +20.24%]`**。在 `mixed_ordinary` 日常步上，`FA@10` 从 `76.39%` 升至 **`80.03%`**，`FA@12`（主动前瞻）从 `86.63%` 升至 **`92.01%`**。

---

### 2. 无重置提示与隐式变点推断（Blind-Changepoint 协议 · 移除 `reset` 与 `r=0.20`）

在更贴近真实家庭部署的盲设定中（[bridge_b_blind_changepoint_report.md](results/2026-12-04_benchmark2_bridge_ab/bridge_b_blind_changepoint_report.md)），所有模型均**不接收任何历史或当前 `reset` 标志、不使用软教师蒸馏、不硬编码 `r=0.20`**，且神经网络基线共享完全相同的 60 步因果 GRU 编码器：

| 方法（公开代码名） | 类别 | 6-Cell Brier ↓ | Ord-3 Brier ↓ | 平均检查次数 ↓ | `FA@8` ↑ | `mixed` 隐藏边 AUROC ↑ | 未通知重置首检扑空后：`FA@10` (`linked_redraw`) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Blind Bayesian` (`blind_bayesian`) | 单物体盲滤波基线 | 0.9741 | 0.9194 | 12.02 | 28.99% | — | 0.68%（16.59 次检查） |
| `Blind Chow-Liu` (`blind_chow_liu`) | 经典树图盲基线 | 0.9496 | 0.8725 | 11.62 | 31.57% | 0.5830 (`MI`) | 6.58%（15.63 次检查） |
| `Vanilla Blind-AR` (`vanilla_blind_ar`) | 同编码器原始 AR 基线 | 0.9550 | 0.8797 | 11.44 | 33.04% | 0.5954 (`\|K*K\|`) | 16.97%（14.62 次检查） |
| `Vanilla Blind-Flow` (`vanilla_blind_flow`) | 同编码器原始 Flow 基线 | 0.9755 | 0.8696 | 10.97 | 35.56% | 0.6230 (`\|K*K\|`) | 40.50%（12.30 次检查） |
| `SRF-Blind Shuffled` (`clean_flow_shuffled`) | 同张量打乱边际对照 | 0.9590 | 0.9135 | 11.84 | 32.35% | — | 2.05%（16.64 次检查） |
| **`SRF-Blind` (`clean_flow`, Ours)** | **极简盲模型主实现** | **0.9369** | 0.8453 | **10.79** | 38.40% | **0.7717 (`\|g*R\|`)** | **44.09%（12.15 次检查）** |
| *`SRF-Blind w/ AR` (`clean_ar`, Variant)* | *共享模块生成方式对照* | *0.9361* | *0.8287* | *10.82* | *38.89%* | *0.7705 (`\|g*R\|`)* | *45.23%（12.09 次检查）* |

---

### 3. 冻结权重 OOD 压力测试与机制隔离消融

- **三项零重训 OOD 压测**（[upgrade2a_ood_stress_tests.md](results/2026-12-03_benchmark2_v4_upgrades/upgrade2a_ood_stress_tests.md)，共 288 户新测试场景，训练仅见 `r=0.20` 与完美耦合，推理仍按 `r=0.20` 不告知环境变化）：
  - **慢速切换 (`r_true=0.05`)**：`SRF` 取得 6-Cell Brier **`0.7723`** / FA **`35.62%`**（优于 `Chow-Liu 0.8048 / 28.98%` 与 `Bayesian 0.9202 / 32.07%`）；
  - **快速切换 (`r_true=0.40`)**：`SRF` 取得 **`0.9378 / 13.59%`**（`AR` 变体 `0.9341 / 13.82%`），大幅领先 `Chow-Liu 0.9721 / 9.68%` 与 `Bayesian 0.9922 / 5.15%`；
  - **随机脱钩噪声 (`p_follow=0.80`)**：`Chow-Liu` 因有限样本互信息过拟合假边而跌破 `Bayesian`（`8.30%` vs `10.56%`），`SRF` 依然保持全场第一（**`12.24%`**，Brier **`0.9532`**）。
- **对称机制消融**（[upgrade2b_v4_mechanism_ablations.md](results/2026-12-03_benchmark2_v4_upgrades/upgrade2b_v4_mechanism_ablations.md)）：移除学习门控（`no_gate`）造成最大退化（Flow Hit@4 `35.15% → 32.54%`, Brier `+0.0083`）；门控后置（`post_gate`）使 `mixed` 户内门值 AUROC 下降 `-0.030`（Flow）/ `-0.051`（AR）；解码期软消息主要改善强耦合 `linked_ordinary` Brier（`0.5582 → 0.5283`）。

---

### 4. 外部真实日常基准闭环移动搜索（`HOMER+`, CoRL 2023 · 30 个留出测试日 · 共享容器米级距离预算）

完整报告：[2026-12-04_upgrade3_homer_closed_loop/README.md](results/2026-12-04_upgrade3_homer_closed_loop/README.md) · [upgrade3_homer_docked_report.md](results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_report.md) · [upgrade3_case_study_episode.md](results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_case_study_episode.md)

为彻底打破与自建合成基准的同源性，我们在外部纵向日常活动数据集 **`HOMER+`**（`HouseholdA/B/C`，每户 55 天训练 / 10 天验证 / 10 天官方留出 `routines_test`，异质候选数 $K_i \in \{2,3,4\}$，访问单个共享容器同时揭示在场与缺席的全部相关物品）上评测了充电桩待命 3 小时 + 盲时间按需调度场景（`540` 个无标签泄漏留出回合 × `3` 种子 = `1,620` 次配对评估）：

| 方法（公开代码名） | 类别 | Joint Brier ↓ | Joint NLL ↓ | Hit@4 ↑ | `mixed` 隐藏边 `\|g*R\|` AUROC ↑ | 全集行走距离 (`lookahead`, m) ↓ | 活跃位移日程行走距离 (`lookahead`, m) ↓ | `FA@20m` (`lookahead`) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Longitudinal HMM-Bayesian` (`longitudinal_hmm`) | 55 天纵向马尔可夫滤波基线 | 0.5880 | 1.8513 | 83.80% | — | 23.75 | 21.70 | 35.06% |
| `Longitudinal Chow-Liu Forest` (`longitudinal_chow_liu`) | 55 天纵向互信息树图基线 | 0.5557 | 1.3921 | 90.37% | — | 23.49 | 20.63 | 36.91% |
| `Vanilla AR` (`vanilla_ar`) | 同骨干原始无门控 AR 基线 | 0.4969 | 1.4518 | 89.17% | — | 23.43 | 20.70 | 37.78% |
| `Vanilla Flow` (`vanilla_flow`) | 同骨干原始无门控 Flow 基线 | 0.5018 | 1.4997 | 89.56% | — | 23.35 | 20.56 | 38.83% |
| `SRF-Shuffled` (`srf_flow_shuffled`) | 同张量打乱边际对照 | 0.4921 | 1.5385 | 86.98% | — | 23.44 | 20.82 | 38.21% |
| **`Selective Routine Flow` (`srf_flow`, Ours)** | **本文主方法 (Primary)** | **0.4880** | **1.4013** | **89.51%** | **0.6896** | **23.42** | **20.61** | **38.33%** |
| *`SRF w/ AR Variant` (`srf_ar`, Variant)* | *共享模块生成方式对照* | *0.4779* | *1.3728* | *90.49%* | *0.7215* | *23.36* | *20.49* | *38.83%* |
| *`Omniscient Shortest Tour` (`oracle_tour`)* | *上帝视角物理最短路径下界* | *—* | *—* | *—* | *—* | *22.51* | *19.19* | *41.30%* |

- **30 个独立留出测试日聚类配对 95% CI**：`SRF` 相比同张量 `SRF-Shuffled` 显著降低 `Joint NLL` **`-0.1372 [-0.2022, -0.0722]`** 与 `Joint Brier` **`-0.0040 [-0.0077, -0.0004]`**（`Hit@4` 提升 **`+2.53 pp`**）；相比 `Vanilla Flow` 显著降低 `Joint NLL` **`-0.0984 [-0.1835, -0.0133]`**；相比 `Longitudinal Chow-Liu` 显著降低 `Joint Brier` **`-0.0677 [-0.0874, -0.0479]`**；相比 `Longitudinal HMM` 显著缩短行走距离（全集 `lookahead` **`-0.33 m [-0.49, -0.17]`**，`FA@20m` **`+3.27% [+1.98%, +4.56%]`**；活跃位移切片 `rate_greedy` **`-1.17 m [-2.17, -0.17]`**）。

---

### 5. Benchmark 1 基础验证（96 测试家庭 · $Q=4, K=2$ · 对比全部 12 个 SGM 基线）

完整报告：[2026-12-01_benchmark1_gated_pair/test_report.md](results/2026-12-01_benchmark1_gated_pair/test_report.md) · [benchmark1_test_extended.md](results/2026-12-02_extended_metrics/benchmark1_test_extended.md)

在包含全部 SGM ICML'23 官方基线（`NEP-HEAT`、`NEP-GCN`、`NEP-MLP`、`HMS`、`Myopic`、`Frequentist`、`Bayesian`、`Priors`）的 4 物品基准上，门控关系流模型在 `linked_redraw` 主指标达到 **`51.62%`**（`Vanilla Flow 38.66%`、`NEP-GCN 16.67%`、`NEP-HEAT 14.12%`），同时在 `independent_ordinary` 上保持 `36.23%`（与 `NEP-GCN 37.04%` 持平，消除无门控成对模型的独立场景退化）。

---

## 仓库目录结构与复现入口

| 目录 / 文件 | 说明 |
|---|---|
| **[`docs/PROJECT_HANDOFF.md`](docs/PROJECT_HANDOFF.md)** | **项目完整交接文档与核心讨论纪要（新会话上手第一站：研发决策脉络、关键争鸣结论与避坑指南）** |
| **[`docs/POSTER_AND_PAPER_GUIDE.md`](docs/POSTER_AND_PAPER_GUIDE.md)** | **海报、毕业论文与顶会写作总指南（命名对照表、排版蓝图、主表与本地绘图 JSON 索引）** |
| **[`docs/S2_FRONTIER_SURVEY_AND_UPGRADE_ROADMAP.md`](docs/S2_FRONTIER_SURVEY_AND_UPGRADE_ROADMAP.md)** | **2025–2026 前沿文献调研与单轨 IROS 2027 / IEEE RA-L 升级路线图（封闭容器曝光受限巡检 + 修正版 Joint-VoI 主动提问 + VirtualHome 3D 闭环）** |
| **[`results/README.md`](results/README.md)** | **全部实验版本归档总目录（含机器可读 `.json` 与 `.md` 报告）** |
| `src/latentworld/complex_routines.py` | Benchmark 2 多候选（$K=4$）、异质家庭（`linked` / `mixed` / `independent`）日程生成器与精确后验参考 |
| `src/latentworld/complex_flow.py` | 通用 $(Q, K)$ 掩码离散流、随机顺序 AR 及成对势基础模块 |
| `src/latentworld/complex_v3_flow.py` | 双时间尺度因果情景记忆与 60 步持久关系记忆（V3a / V3b / V3d） |
| `src/latentworld/complex_v4_flow.py` | `SRF`（V4）完整模型与机制隔离消融变体（`no_bp` / `post_gate` / `no_gate`） |
| `src/latentworld/complex_graphical.py` | 在线平滑 Chow-Liu 森林基线（精确树置信传播）与二分类边检测 AUROC/AUPRC |
| `src/latentworld/active_search.py` | 严格同张量边际置换、Cramér's-V 收缩后验更新与一步期望检查主动前瞻搜索 |
| `src/latentworld/blind_routine_flow.py` | `SRF-Blind`（`CleanSelectiveForecaster` 极简无重置模型）与同编码器 `BlindVanillaForecaster` 基线 |
| `src/latentworld/homer_closed_loop.py` | 外部 `HOMER+`（CoRL 2023）异质候选支持掩码 `SRF`、纵向 `HMM / Chow-Liu` 基线与共享容器平面图闭环搜索 |
| `src/latentworld/homer_stage1.py` | `HOMER+` 原生 VirtualHome 闭柜曝光受限巡检特征与前后端曝光校准滤波 |
| `src/latentworld/voi_query_planner.py` | 零负偏共享路线池 `MC Joint-VoI` 主动提问规划器、`SLaTe-PRO` 边际熵对照与匹配物理试探对照（`probe_substitute`） |
| `src/latentworld/b2_blind_interactive.py` | 自包含 SGM `Benchmark 2` 采集器、严格因果 48 维公开节点特征编码与 4 房间/纯检查双成本地图 |
| `src/latentworld/b2_stage2_replay.py` / `b2_stage2_statistics.py` | Stage 2 冻结信念对等 15 点闭环阈值校准、匹配/失配拒答扫描与首访非所属同伴后验审计 |
| `scripts/run_complex_v4_test.py` | Benchmark 2 保留测试集（192 家庭）主评估脚本 |
| `scripts/run_upgrade1_baselines.py` / `run_b2_nepgcn.py` | 升级 1（Chow-Liu、打乱边际、隐藏边审计、官方 `NEP-GCN`）运行脚本 |
| `scripts/run_upgrade2a_ood.py` / `run_upgrade2b_ablations.py` | 升级 2（3 组冻结权重 OOD 压测 + 6 组对称机制消融）运行脚本 |
| `scripts/run_bridge_a_active_search.py` / `run_bridge_b_blind_reset.py` | 事项 A（主动搜索与预算找齐率）与事项 B（盲变点推断与 2×2 基线对照）运行脚本 |
| `scripts/run_upgrade3_homer.py` | 升级 3（外部 `HOMER+` 平面图闭环主动搜索与定性轨迹提取）运行脚本 |
| `scripts/run_homer_interactive_srf.py` / `run_b2_blind_voi_confirmatory.py` | Stage 1 `HOMER+` 原生闭柜 Go/No-Go 与 `Benchmark 2` 盲变点双成本机制 `MC Joint-VoI` 确认实验脚本 |
| `scripts/run_b2_stage2_calibration.py` | Stage 2 冻结模型闭环停问校准、全新 192 户确认、拒答扫描与首访后验审计脚本 |
| `tests/` | 单元测试套件（`test_active_search.py`、`test_blind_routine_flow.py`、`test_complex_v4_flow.py`、`test_complex_graphical.py` 等） |
| [`STATUS.md`](STATUS.md) · [`docs/`](docs/) | 项目里程碑状态记录、早期 LG-VAE 图记忆重建文档与历史归档（`docs/legacy/`） |

### 快速运行单元测试

```bash
PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/.deps/lg_vae:$PWD/.deps/discrete_flow:$PWD/tests" \
  .venv/bin/pytest tests/test_homer_closed_loop.py tests/test_active_search.py tests/test_blind_routine_flow.py \
  tests/test_complex_graphical.py tests/test_complex_v4_flow.py tests/test_complex_v3_flow.py \
  tests/test_complex_routines_v2.py tests/test_extended_metrics.py tests/test_routine_gated_pair_flow.py -q
```

---

## 早期阶段归档与第三方致谢

- **前期图记忆编码基础（2026-11-13 至 2026-11-20）**：冻结 LG-VAE 图结构与关系证据重建（1,200 张测试记忆图结构恢复率 `98.42%`）及早期 300 场景实验归档保留于 [`results/2026-11-18_joint_location_flow_300/`](results/2026-11-18_joint_location_flow_300/README.md)、[`results/2026-11-15_bayesian_evidence_reconstruction/`](results/2026-11-15_bayesian_evidence_reconstruction/README.md) 与 [`docs/RELATION_EVIDENCE_VALIDATION.md`](docs/RELATION_EVIDENCE_VALIDATION.md)。
- **第三方开源组件**：LG-VAE 基于官方 [LG-Flow](https://github.com/asiraudin/LG-Flow)（commit `89cb0e06eaf23ecede639a4f21bfc1001142ded9`，MIT License，兼容补丁见 [`docs/LG_FLOW_COMPATIBILITY.patch`](docs/LG_FLOW_COMPATIBILITY.patch)）；场景仿真与图记忆基线基于 [Scene Graph Memory (SGM, ICML 2023)](https://proceedings.mlr.press/v202/kurenkov23a.html)。
