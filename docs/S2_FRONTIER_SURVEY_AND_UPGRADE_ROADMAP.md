# 2025–2026 前沿文献调研与单轨顶会投稿升级路线图（IROS 2027 / IEEE RA-L）

> **战略定位（单轨推进 · 投稿优先 · 毕设同源拆解）**：
> - **唯一主轨道**：全项目按 **IROS 2027（截稿 `2027-03-01`）/ IEEE RA-L（严格 6+2 页篇幅上限）** 顶会/顶刊录用标准单轨推进；本科毕业论文（FYP Thesis）直接从该单轨成果中展开机制推导、消融分析与可视化详述，不维护第二套分叉支线。
> - **核心品牌与贡献守恒**：保留唯一主方法名 **`Selective Routine Flow (SRF)`**（交互式主动提问闭环记作 **`Interactive SRF`**）。**不打包大杂烩 `EI-SRF`**，明确砍掉会改变问题定义的“多模式非平稳记忆槽（`Mode Bank`）”与“双仿真器堆叠（`AI2-THOR`）”，将全部火力集中于 **`曝光受限封闭容器巡检 + 修正版联合粒子 Joint-VoI 主动提问 + VirtualHome 3D 空间闭环`**，精准补齐现有 `HOMER+` 实验的物理省路天花板短板。

---

## 一、现状审视：现有 `SRF` 的核心护城河与唯一外部审稿短板

### 1.1 已钉死的核心贡献（不可稀释的主线）
现有实验（Benchmark 1/2、Bridge A/B、OOD 与外部 `HOMER+`）已确立了两层紧密咬合的核心贡献：
1. **编码器端选择性生活规律提纯**：在混合家庭（既有成组联动物品又有独立物品）中，零边标签监督学习转移加权有效共现 `n_eff` 与前置局部稀疏门控关系势 $|g\cdot R|$，消除 `Vanilla Flow / AR` 的伪相关负迁移。
2. **解码器端联合配对驱动的交互后验坍缩**：相比单物体边际 100% 相同的逐列置换对照 `SRF-Shuffled`，保留离散流样本间的跨物体配对使 Benchmark 2 平均检查减少 **`1.69` 次**（95% CI `[-1.92, -1.46]`，`active` 策略下 `FA@10` 从 `42.19%` 跃升至 **`57.64%`**，`+15.45 pp`），并在无重置提示（`SRF-Blind`）首检扑空后将 `FA@10` 从 `2.05%` 拉升至 **`44.09%`**。

### 1.2 外部 `HOMER+` 评测的真实审稿隐患：“`0.91 m` 全知天花板锁死”
在外部真实日程基准 `HOMER+`（CoRL 2023，3 户 × 10 留出测试日 = 1,620 次配对评估）的当前协议下（见 [`upgrade3_homer_docked_report.md`](../results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_report.md)）：
- `SRF` 相比 `SRF-Shuffled` 在联合概率预测上显著占优（`Joint NLL -0.1372 [-0.2022, -0.0722]`，`Joint Brier -0.0040 [-0.0077, -0.0004]`）；
- **但全集 `lookahead` 物理行走距离差仅为 `-0.0199 m [-0.0856, +0.0458]`（跨 0 不显著）**！
- **根因诊断**：当前 ` _simulate_patrol_split` 假设早间巡检路过任意容器即可获得**完美透视观测**（即使 `fridge`、`cupboard`、`cabinet` 柜门紧闭也能直接看穿内部物品）。这导致测试时刻单物体 `Top-1` 高达 **`91.49%`**，`SRF` 全集平均行走 `23.42 m` 距离上帝全知最短路径 `Omniscient Shortest Tour`（`22.51 m`）**仅剩 `0.91 m` 的理论最大可压缩空间**！
- **推论**：只要这层“隔门透视拐杖”还在，不仅纯物理导航拉不开差距，即便直接外挂付费主动提问（如提问代价 $c_{\text{ask}} = 6\text{ m}$），由于全知回答最多也只能省 `0.91 m`，理性规划器在绝大多数回合都会保持沉默。

> **破局核心洞察**：把日常被动巡检修正为符合 3D 具身物理现实的**“开放表面可见、封闭容器未开柜遮挡（Exposure-Censored Patrol）”**，不仅消除了不真实的透视假设，更直接打开了 `HOMER+` 上数米至十余米的真实不确定性空间——在此空间内，**`SRF` 的纯导航跨物体坍缩**与**付费 `Joint-VoI` 主动提问**将同时释放出显著且不可替代的物理省路收益！

---

## 二、2025–2026 前沿相关工作拆解与精准对标定位

### 2.1 代表性前沿文献（2023–2026）

| 论文 / 系统 | 发表信息 | 核心切入点 | 实验环境 | 相对本工作的空白（我们的精准切入点） |
|---|---|---|---|---|
| **STAR / STARBench**<br>*Searching in Space and Time: Unified Memory-Action Loops for Open-World Object Retrieval* | T. Chen *et al.* (UT Austin, R. Martín-Martín 团队)<br>**ICRA 2026** (`arXiv:2511.14004`) | 统一长期非参数记忆、工作记忆与 VLM 动作循环，支持开放词表时空回忆与空间搜索。 | 基于 **VirtualHome** 构建动态基准 `STARBench` + Tiago 真机。 | 聚焦单目标开放词表时空检索；未建模多目标选择性共迁联合分布，也无校准的联合路径成本 VoI 提问。 |
| **ECROM**<br>*Retrospective Open-Vocabulary Memory for Long-Term Object Search* | J. Wang *et al.* (NUS, H. Soh 团队)<br>**2026** (`arXiv:2610.00330`) | **曝光校准回顾性记忆**：区分“因视锥/遮挡未看清（censored）”与“确认不在场”，按曝光度加权长期先验。 | 基于 10 个 HM3D 场景自建长期摆放与不均匀巡检协议。 | 仅做逐物体边际曝光校准，无法利用“开柜未见 A 即知联动组 B/C 已迁往书房”的跨物体联合信念坍缩。 |
| **Routine Change Memory**<br>*How Should a Home Robot Update Its Memories When Human Routines Change?* | O. Wang & M. Srivastava (UCLA)<br>**2026** (`arXiv:2611.29818`, CoRL Workshop) | 实证发现住户作息突变/往复时，纯 LLM 文本摘要记忆易混叠或覆盖历史规律，保留原始观测历史更鲁棒。 | 自建 31–50 天模拟家庭日常作息环境。 | 揭示了 LLM 摘要记忆的统计缺陷，但未给出混合家庭零边标签联合流模型与主动澄清决策准则。 |
| **CMAR-search**<br>*Commonsense and Memory Augmented Reasoning for Object Search in Dynamic Interactive Environments* | K. Liao *et al.* (Beihang Univ.)<br>**ICRA 2026** (`arXiv:2610.30606`) | 功能 3D 场景图（F3DSG）+ LLM 常识分层推理（功能区 → 容器）寻找移动或被遮挡物品。 | 3D 动态交互家庭仿真（含开闭容器搜索）。 | 依赖 LLM 通用常识，缺少针对特定家庭个体作息的稀疏统计门控与校准联合采样。 |
| **MoMa-SG**<br>*Articulated 3D Scene Graphs for Open-World Mobile Manipulation* | M. Büchner *et al.* (Bonn / ETH / Freiburg)<br>**CoRL 2026** (`arXiv:2602.16356`) | 构建带运动学关节（柜门、抽屉、冰箱）的动态铰接 3D 场景图并推断包含关系。 | 3D 仿真 + Toyota HSR / Spot 真机。 | 聚焦上游三维铰接场景图感知构建，不涉及跨日多物体生活规律联合预测。 |
| **HOMER+ / SLaTe-PRO**<br>*Predicting Routine Object Usage for Proactive Robot Assistance* | M. Patel, A. G. Prakash, & S. Chernova (Georgia Tech)<br>**CoRL 2023** | 时序潜变量预测日常物体位置，并在高不确定时按**预期熵减**向用户主动提问。 | 基于 **VirtualHome** 的 3 户 × 75 天纵向数据集 `HOMER+`。 | 无混合家庭稀疏成对门控，且熵减提问未耦合共享容器平面图真实行走代价（无法区分“高熵但顺路”与“高熵且跨房绕远”）。 |
| **COS-POMDP**<br>*Multi-Object Search in 3D Space / Correlated Object Search* | K. Zheng *et al.* (Brown Univ.)<br>**IROS / ICRA / IJRR** | 经典相关性辅助目标搜索 POMDP 框架，利用已知/先验空间共现指导三维视锥搜索。 | 3D 仿真与移动机器人寻物。 | 通常依赖静态空间邻近先验，未解决长周期稀疏巡检下“部分联动 + 部分独立”动态生活规律的无边标签联合流学习。 |

---

## 三、单轨升级技术方案：曝光受限闭环 × 修正版 `Joint-VoI` 主动提问

围绕 **8 页顶会篇幅内一个高度凝聚的科学故事**，我们在完全保留 `SRF` 神经网络核心架构的前提下，打通以下两个严密咬合的具身交互模块，并辅以 VirtualHome 3D 真实空间度量与定性渲染：

```text
┌───────────────────────────────────────────────────────────────────────────────────┐
│        VirtualHome 3D / HOMER+ 具身家庭环境（单引擎深度贯通，零冗余堆砌）          │
│  • 开放表面（table / counter / desk / sofa）路过可见，曝光度 α_t(u) ∈ (0, 1]       │
│  • 封闭容器（fridge / cupboard / cabinet / microwave 等）未开柜时 α_t(u) = 0       │
│  • 真实房间拓扑 / NavMesh 行走米数 d(pos, u) + 开柜检查代价 c_open + 提问代价 c_ask │
└───────────────────┬───────────────────────────────────────────────▲───────────────┘
                    │ 曝光校准巡检历史 (α_t, seen_t)                │ 导航开柜检查 u*
                    ▼                                               │ 或 主动提问 q_obj(j*)
┌───────────────────────────────────────────────────────┐           │
│ 1. 曝光感知 Selective Routine Flow (SRF, Ours)         │           │
│  • 前端区分“路过未开柜（α=0，零证据）”与“确认缺席”    │           │
│  • 有效共现计数 n_eff + 前置稀疏门控 |g·R|             │           │
│  • 条件掩码离散流生成 n = 1,024 组校准多物体联合粒子   │           │
└───────────────────┬───────────────────────────────────┘           │
                    │ 联合粒子集 S_t + 曝光校准观测似然更新          │
                    ▼                                               │
┌───────────────────────────────────────────────────────────────────┴───────────────┐
│ 2. 蒙特卡洛联合路径价值统一规划器 (MC Joint-VoI Spatial Planner)                   │
│  • 在联合粒子集 S_t 上直接回放候选路线，无偏估计剩余行走+开柜期望代价 D_MC(S_t)   │
│  • 计算可核验对象位置提问收益 VoI(j) = D_MC(S_t) - E_{a}[D_MC(S_t | X_j = a)]     │
│  • 若 max_j VoI(j) > c_ask（且未超提问配额 B_ask ≤ 1）：提问并坍缩整组联动物体粒子│
│  • 否则：执行一步空间前瞻前往最优容器 u* 实地验证并做贝叶斯粒子更新               │
└───────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 模块 A：封闭容器遮挡与前后端一致的曝光校准（`Exposure-Censored Sensing`）

直接对接 `src/latentworld/homer_closed_loop.py`：
1. **基于 VirtualHome 物理属性的容器曝光分级**：
   - 解析 `HOMER+` / VirtualHome 静态承载节点的类别与 `CAN_OPEN / CLOSED` 属性，将家庭容器划分为：
     - **开放承载面（Open Surfaces，$\alpha_{\text{patrol}} = 1.0$ 或视距衰减 $\in [0.7, 1.0]$）**：如 `table`, `kitchen_counter`, `coffee_table`, `desk`, `sofa`, `bed`, `bookshelf`, `bathroom_counter`, `sink`；
     - **封闭遮挡容器（Closed Enclosures，日常路过巡检不开门 $\alpha_{\text{patrol}} = 0.0$）**：如 `fridge`, `cupboard`, `cabinet`, `closet`, `dishwasher`, `microwave`, `stove`, `washing_machine`, `nightstand`（抽屉）。
2. **前端历史编码与有效重叠修正**：
   - 将观测张量通道从二值 `(inspected, seen)` 升级为连续曝光感知通道 `(\alpha_t, seen_t, \alpha_t (1 - seen_t))`：当 $\alpha_t(u) = 0$ 时，“未看见且缺席”负证据通道严格为 `0`，杜绝把“柜门关着没看见”误编码为“确认不在柜内”。
   - 同步在 `_blind_effective_overlap` 中仅按有效高曝光巡检步计入共现统计，防止一扇未开的柜门同时遮挡多件独立物品时人为制造虚假缺席相关性。
3. **后端滤波与搜索似然一致性（对齐并超越 `ECROM` 2026）**：
   - 在纵向单物体基线（升级为 `ECROM-style Exposure-Calibrated HMM`）、`Chow-Liu` 以及闭环搜索粒子更新中，统一使用校准观测似然：给定物品真实位于容器 $u$ 且当次观测曝光度为 $\alpha \in [0, 1]$，检出概率为 $\alpha \, p_{\text{det}}$，未检出似然为 $1 - \alpha \, p_{\text{det}}$。
   - 在主动寻物阶段（On-Demand Search），机器人到达目标容器 $u$ 后支付开柜操作代价 $c_{\text{open}}$（此时实地打开柜门获得 $\alpha_{\text{active}}(u) = 1.0$ 确认取物；若测试视锥受限局部扫视模式，则支持保留未清零粒子与换位复查）。

### 3.2 模块 B：消除负偏差的蒙特卡洛联合粒子主动提问（`MC Joint-VoI Querying`）

修复原启发式函数在计算信息价值时的独立边际乘积偏差：
1. **为什么必须替换原 `_greedy_expected_remaining_cost` 的边际乘积项？**
   - 原函数用单物体边际累计命中率的独立乘积 $1 - \prod_j \text{cum\_checked}_j$ 近似“走到下一站前是否仍未找齐”。在两物品互斥分布于等距容器 A、B 的反例中，真实免费 $\mathrm{VoI} = 0$，但独立乘积近似会算出负的免费信息价值（$-c_2/4$）。
2. **向量化联合粒子路径回放估计器 $\widehat{D}_{\text{MC}}(\mathcal{S}_t, \text{pos})$**：
   - 给定当前位置 $\text{pos}$、未找齐集合 $U_t$ 与存活联合粒子集 $\mathcal{S}_t = \{X^{(s)}\}_{s=1}^{N_{\text{alive}}}$（当 $N_{\text{alive}}$ 低于阈值时融合 `_slot_posterior` 平滑独立回退分布以防粒子耗尽）：
   - 生成候选访问序列 $\pi(\mathcal{S}_t) = (u_1, u_2, \dots, u_L)$（按当前后验期望命中率 / 移动距离比排序）；
   - **直接在联合粒子矩阵上向量化统计每一步仍未找齐全部目标的精确粒子比例**：
     $$\widehat{D}_{\text{MC}}(\mathcal{S}_t, \text{pos}; \pi) = \sum_{\ell=1}^{L} \widehat{P}_{X \sim \mathcal{S}_t}\!\Big(\exists j \in U_t,\; X_j \notin \{u_1, \dots, u_{\ell-1}\}\Big) \cdot \big(d(u_{\ell-1}, u_\ell) + c_{\text{inspect}}(u_\ell)\big), \quad u_0 = \text{pos}.$$
   - 在评估回答 $X_j = a$ 后的条件期望剩余代价时，取 $\widehat{D}^*(\mathcal{S}_t^{(j,a)}) = \min\big\{\widehat{D}_{\text{MC}}(\mathcal{S}_t^{(j,a)}, \text{pos}; \pi(\mathcal{S}_t^{(j,a)})),\; \widehat{D}_{\text{MC}}(\mathcal{S}_t^{(j,a)}, \text{pos}; \pi(\mathcal{S}_t))\big\}$（候选路线集合显式包含原路线 $\pi(\mathcal{S}_t)$），从而在数学上**严格保证任意粒子分布下免费信息价值 $\mathrm{VoI}(q_j) \ge 0$**！
3. **物理可核验问题空间与公平结算准则**：
   - 候选问题集收敛为零歧义的**单物体位置提问** $\mathcal{Q}_{\text{ask}} = \{q_{\text{obj}}(j) : j \in U_t\}$（*“请问物品 $j$ 现在放在哪里？”*），每回合最多允许提问 $B_{\text{ask}} \le 1$ 次（并支持测算人类以概率 $p_{\text{unknown}}$ 回答“不确定”的鲁棒性）。
   - **严格物理确认原则**：人类回答 $X_j = u_{\text{true}}$ **仅用于在线坍缩联合信念（不免除机器人亲自走到 $u_{\text{true}}$ 取物的物理路程！）**。因此提问省下的每一米路程，100% 来自**少跑错误的空柜子与连带收窄其余联动物体位置**。
   - **触发条件**：当 $\max_{j \in U_t} \mathrm{VoI}(q_{\text{obj}}(j)) > c_{\text{ask}}$ 时发出提问并计入总努力代价 $\text{Total Cost} = \text{Travel (m)} + c_{\text{inspect}} \cdot N_{\text{visits}} + c_{\text{ask}} \cdot N_{\text{asks}}$；否则直接导航搜索。

### 3.3 模块 C：加权拓扑空间敏感性核验与无头 2D 轨迹/后验回放图（严控工程边界）

遵循 HPC 无头节点高可靠与高投入产出比原则（鉴于公开 `HOMER+` JSON 中 `bounding_box` 均为 `None`，仅含 `INSIDE / ON / CLOSE` 公开拓扑边，不做低性价比的 Unity 无头反推对齐）：
1. **定量敏感性层**：明确报告“加权公开房间—家具拓扑图最短路”（分别列出行走距离、检查次数与米等价总成本），并通过跨房边权缩放敏感性（如 `0.75× / 1.0× / 1.25×`）验证核心结论对尺度设定的稳健性。
2. **可审计视觉层**：用纯 Python 矢量绘图离线生成**同一任务下 `SRF` vs `SRF-Shuffled` 逐步访问顺序、首访命中/扑空瞬间其余物体后验跳变热力图与累计成本对比图**（含 1 个典型跨房受益例与 1 个无需提问边界例），静态矢量图服务于论文正文，逐帧导出服务于 IROS 补充视频与 FYP 答辩演示。

---

## 四、已完成定量封板结果总览（Stage 1 + Stage 2，`2026-12-05`）

完整归档见 **[`results/2026-12-05_interactive_srf_voi/`](../results/2026-12-05_interactive_srf_voi/README.md)**（`HOMER+` Job `3294549` + `Benchmark 2` Job `3294829`）与 **[`results/2026-12-05_stage2_calibrated_voi/`](../results/2026-12-05_stage2_calibrated_voi/README.md)**（Stage 2 新留出 192 户校准确认 Job `3295272`）。

### 4.1 预注册主检验结果与物理决策边界诊断

正值表示成本节省，方括号为配对 95% CI（`Benchmark 2` 为按家庭类型分层的 `192` 户聚类；`HOMER+` 为 `3` 户共 `30` 个独立留出测试日聚类）：

| 预设主检验场景（`Clean Flow` / `SRF`） | 禁问总代价 $C_{\text{srf}, 0}$ | 纯导航耦合增益 $G_{\text{nav}}$ | 自身净提问收益 $\Delta(c^*)$ | 付费提问双重差分 $\mathrm{DiD}(c^*)$ | 主问价提问率 |
|---|---:|---:|---:|---:|---:|
| **Stage 1 `B2` 纯检查（`7800000+`, $c^* = 2$, `raw`）** | `11.372` 次 | **`+0.867 [+0.747, +0.988]`** | `-0.313 [-0.368, -0.250]` | `+0.055 [-0.025, +0.130]` | `64.5%` |
| **Stage 1 `B2` 跨房间（`7800000+`, $c^* = 6\text{ m}$, `raw`）** | `77.939` eq-m | **`+6.104 [+5.478, +6.719]`** | `-0.032 [-0.487, +0.396]` | `-0.166 [-0.649, +0.334]` | `97.9%` |
| **Stage 2 `B2` 跨房间（`7900000+`, $c^* = 6\text{ m}$, `cal`）** | `76.405` eq-m | **`+6.131 [+5.485, +6.785]`** | `-0.124 [-0.500, +0.263]` | `-0.221 [-0.777, +0.319]` | `77.4%` |
| **Stage 1 `HOMER+` 原生闭柜（$c^* = 6\text{ m}$, `raw`）** | `28.185` eq-m | `-0.011 [-0.050, +0.028]` | `+0.178 [-0.115, +0.470]` | `-0.006 [-0.027, +0.016]` | `1.3%` |

三组预注册实验共同锁死了 **8 页 IROS 2027 主文的核心论点与严谨边界**（“**选择性联合信念显著改善多物体物理闭环搜索；付费提问的边际增值由问价、拒答率与物理探查成本共同决定**”）：
1. **选择性联合信念的物理搜索增益与首访机制证据**：
   - 在两批独立确认测试户（`7800000..7800191` 与 `7900000..7900191`）上，禁问闭环搜索分别比严格同边际 `Shuffled` 节省 **`+6.104` 与 `+6.131` eq-m**（隐藏边 `|g*R|` 达 **`0.783 AUROC / 0.756 AUPRC`**）。
   - Stage 2 在 `17,280` 条非所属同伴观测上证实：共同首访物理证据为 `clean_flow` 带来 **`+0.132 [+0.118, +0.147]` nats/peer** 的真实位置对数评分增益（相对 `Shuffled` `+0.143`，相对 `blind_chow_liu` `+0.086`；解析独立对照恒为 `0.000`）；`linked/redraw/miss` 单次扑空达 **`+0.524 [+0.450, +0.599]` nats/peer**，`mixed` 户内正评分收益集中于耦合同伴 **`C->C`（`+0.195 [+0.163, +0.229]`）**，其余三类跨独立物区间均跨零。
2. **定理级双机制反转（`probe_substitute`）**：纯检查下实地均匀探查剩余 $m \le 4$ 个合法位的期望额外检查不超过 $(m-1)/2 \le 1.5$（$c=2$ 时 `probe - paid = -0.333 [-0.344, -0.322]` 次）；同一批样本在 4 房间跨房成本（$c=6\text{ m}$）下反转为 **`+9.569 [+9.428, +9.717]` eq-m**。
3. **同问率与对等调参预算下的选问优势**：在同一 `SRF` 信念上，`MC Joint-VoI` 在同问率曲线（`Benchmark 2` 四档问率省 `0.189–1.026` eq-m；`HOMER+` `25%/50%` 问率少走 `0.337 m / 0.198 m`）及对等 15 点验证调参预算（Stage 2 `room_travel, c=6` 比 `slate_entropy_15` 省 **`+0.410 [+0.042, +0.775]` eq-m**，`unit_check, c=1` 省 **`+0.148 [+0.094, +0.202]` 次**）下均显著优于边际熵选问。
4. **闭环停问校准的制度响应与两大边界**：
   - Stage 2 Hub 诊断表明 `clean_flow` 在跨房下的实测闭环免费物理节省均值为 **`6.043`（验证）/ `5.786`（测试）eq-m**，紧贴问价 `6` eq-m 且单任务相关性弱（`Pearson r = 0.065`），因此在主问价 $c=6$ 下三项付费提问优效检验均未获确认（Holm $p=1.000$，校准总成本仍领先 `Shuffled` `5.910` eq-m）。
   - 当问价或拒答率偏离盈亏线时，闭环阈值校准有效调节总体提问率：高问价（`unit_check c=2/3/4` 省 `0.311/0.299/0.156` 次，`room_travel c=8/12` 省 `1.798/2.831` eq-m）与匹配拒答率（`c=6, p=0.2/0.4` 相对 `raw` 减轻损失 `0.939/1.670` eq-m）下大幅压缩无效提问；低问价（`unit_check c=1` 净省 `+0.282`，`room_travel c=2/4` 净省 `+3.778/+1.867` eq-m）下保留显著净收益。
   - 在外部 `HOMER+` 上，原生闭柜遮挡 `27.89%` 巡检使全知余量升至 `1.221 m`（`SRF` Top-1 仍达 `90.54%`），理性触发 $c^*=6\text{ m}$ No-Go 并避免 `ECROM-HMM` 的 `+0.300` eq-m 过度提问亏损。

### 4.2 面向审稿证伪的精选基线表（契合 8 页顶会容量）

| 基线名称 | 对齐的前沿文献 | 用于严格证伪的审稿假设 |
|---|---|---|
| **`SRF-Shuffled + MC-VoI`** | 本文严格同边际控制 | 证伪“省路只是因为 `SRF` 单物体位置预测更准，与跨物体联合分布无关” |
| **`ECROM-style Exposure-Calibrated HMM + Single-VoI`** | `ECROM` (2026) + `HOMER+` HMM | 证伪“只要把封闭容器曝光似然修好，单物体长期记忆就够用了” |
| **`SLaTe-PRO Entropy-Querying` (Matched Belief & Budget)** | `HOMER+ / SLaTe-PRO` (CoRL 2023) | 证伪“按香农熵最大选问就够了，不需要耦合共享容器平面图距离算路径 VoI” |
| **`Longitudinal / Blind Chow-Liu + MC-VoI` & `Vanilla Flow / AR + MC-VoI`** | 经典概率树图 / 原始离散流 (NeurIPS'24) | 证伪“传统互信息树或无门控流在混合查询下也能同样准确地导航与跨物体更新” |
| **`Frozen Local LLM Selector`（FYP 扩展可选）** | Wang & Srivastava (2026) / `Qwen2.5-7B` | 作为本科毕设扩展章节，对比本地冻结大模型候选打分与校准概率流的决策效率 |

---

## 五、对接 `IROS 2027`（`2027-03-01` 截稿）与 FYP 毕设的 12 周单轨执行表

| 阶段与时间窗 | 核心工程与实验里程碑 | 代码与归档落点 | 当前状态 / 论文产出 |
|---|---|---|---|
| **Stage 1（第 1–2 周）**<br>新环境就绪 + 双基准确认实验 | 1. 在当前工作区拉取公开 `HOMER+` 并配齐 `.venv + .deps`，全通单测；<br>2. 完成 `HOMER+` 原生闭柜遮挡巡检 + `MC Joint-VoI` Go/No-Go（Job `3294549`）；<br>3. 完成零 `LG-VAE` 依赖的 `Benchmark 2` 盲变点 192 新户双成本机制确认实验（Job `3294829`）。 | `src/latentworld/homer_stage1.py`<br>`src/latentworld/voi_query_planner.py`<br>`src/latentworld/b2_blind_interactive.py`<br>`results/2026-12-05_interactive_srf_voi/` | **已完成（`2026-12-05`）**：锁定主表、1.5 试探上界反转与同问率优势曲线 |
| **Stage 2 + Part A（第 3–5 周）**<br>闭环校准、首访审计、精确 MRF 与 $Q=12$ 扩展性 | 1. 零重训绑定源 17 文件 SHA-256，在全新 192 测试户（`7900000..7900191`）完成闭环停问校准、Hub 诊断、拒答扫描与 17,280 条首访同伴对数增益审计（Job `3295272`）；<br>2. 在全新 192 测试户（`8000000..8000191`）完成 4,096 态精确归一化成对 MRF 对照、零样本 $Q=12$（`16,777,216` 态）未知分组泛化与 RTX 3090 扩展性交叉曲线（Jobs `3296021` + `3296269`）。 | `src/latentworld/b2_stage2_*.py`<br>`src/latentworld/b2_exact_mrf_and_q12.py`<br>`results/2026-12-05_stage2_calibrated_voi/`<br>`results/2026-12-05_parta_exact_mrf_and_q12/` | **已完成并定量封板（`2026-12-05`）**：完成全部主辅定量实验、机制审计与扩展性防守 |
| **Stage 3（第 6–8 周）**<br>拓扑距离敏感性、无挑图 2D 矢量图与 VH 3D 回放包 | 1. 冻结 $s=1$ 验证阈值，完成双基准五档跨房边权敏感性扫描（`0.5×..1.5×`，Job `3296283`）；<br>2. 生成预注册无挑图双基准矢量机理图（`.pdf/.svg/.png`）并导出本地 Windows `VirtualHome v1.0.0` 3D 回放与三维坐标导出包 `vh_3d_replay/`。 | `src/latentworld/stage3_*.py`<br>`scripts/stage3_vh_export.py`<br>`results/2026-12-05_stage3_sensitivity_and_replay/` | **集群侧全部完成（`2026-12-05`）**：矢量机理图与本地 Windows 3D 回放包已入库 |
| **Stage 4（第 9–12 周）**<br>IROS 2027 8 页终稿打磨 & FYP 扩写 | 1. 直投 **IROS 2027 正会**（`2027-03-01` 截稿，6+2 页）：以 `SRF` 选择性联合信念改善物理闭环搜索为主轴，完整呈现首访跨物体坍缩、1.5 试探上界反转、价格/拒答校准响应与 `HOMER+` 余量边界；<br>2. 从同一套数据、证明与图表展开本科毕业论文各章节与答辩 PPT。 | 论文 LaTeX 手稿 + 一键复现出图包 | **IROS 2027 投稿定稿 + FYP 毕设主体成稿** |

---

## 六、核心参考文献索引（Literature Review 权威核定版）

1. **STAR (ICRA 2026)**: T. Chen, S. Kumar, J. Xu, G. Pavlakos, J. Biswas, and R. Martín-Martín, *"Searching in Space and Time: Unified Memory-Action Loops for Open-World Object Retrieval,"* in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2026 (`arXiv:2511.14004`).
2. **ECROM (2026)**: J. Wang, Z. Xue, J. Chen, S. Peng, and H. Soh, *"Retrospective Open-Vocabulary Memory for Long-Term Object Search,"* `arXiv:2610.00330`, 2026.
3. **Routine Change Memory (2026)**: O. Wang and M. Srivastava, *"How Should a Home Robot Update Its Memories When Human Routines Change?,"* `arXiv:2611.29818` (CoRL Workshop), Nov. 2026.
4. **CMAR-search (ICRA 2026)**: K. Liao, Q. Li, X. Zhang, C. Chen, Q. Sun, and J. Niu, *"CMAR-search: Commonsense and Memory Augmented Reasoning for Object Search in Dynamic Interactive Environments,"* in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2026 (`arXiv:2610.30606`).
5. **MoMa-SG (CoRL 2026)**: M. Büchner, A. Röfer, T. Engelbracht, T. Welschehold, Z. Bauer, H. Blum, M. Pollefeys, and A. Valada, *"Articulated 3D Scene Graphs for Open-World Mobile Manipulation,"* in *Proc. Conf. Robot Learn. (CoRL)*, 2026 (`arXiv:2602.16356`).
6. **SGM (ICML 2023)**: A. Kurenkov *et al.*, *"Modeling Dynamic Environments with Scene Graph Memory,"* in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 202, 2023 (`arXiv:2305.17537`).
7. **HOMER+ / SLaTe-PRO (CoRL 2023)**: M. Patel, A. G. Prakash, and S. Chernova, *"Predicting Routine Object Usage for Proactive Robot Assistance,"* in *Proc. Conf. Robot Learn. (CoRL)*, PMLR vol. 229, 2023.
8. **COS-POMDP (IROS 2021 / IJRR)**: K. Zheng, Y. Sung, G. Konidaris, and S. Tellex, *"Multi-Resolution POMDP Planning for Multi-Object Search in 3D,"* in *Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS)*, 2021 (`arXiv:2110.09991`).
9. **Discrete Flow Matching (NeurIPS 2024)**: I. Gat *et al.*, *"Discrete Flow Matching,"* in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 37, 2024 (`arXiv:2407.15595`).
