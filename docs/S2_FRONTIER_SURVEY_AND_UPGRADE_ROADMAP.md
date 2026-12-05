# 2025–2026 前沿文献调研与 S2 升级路线图：具身 3D 闭环与非平稳主动提问 (`EI-SRF`)

> **文档定位**：本文件汇总了 **2025–2026 年家庭服务机器人长期记忆与动态物体搜索（ICRA / CoRL / arXiv 最新工作）** 的前沿调研、实验环境真相拆解，以及 **LatentWorld 下一阶段（Semester 2 毕业论文深化 & 顶会投稿冲刺）** 将现有 **`Selective Routine Flow (SRF)`** 升级为 **`Embodied & Interactive Selective Routine Flow (EI-SRF)`** 的完整技术蓝图（联合 **路线 2：3D 视觉场景图具身仿真** 与 **路线 3：非平稳作息漂移 + 联合信息增益主动提问**）。

---

## 一、现状诊断：为什么 `SRF` 内核并不落后，但需要一次“具身 + 交互”升级？

### 1.1 产生“不够潮流”错觉的两个表层原因
1. **视觉与感知表征外壳差异**：2025–2026 年具身智能顶会普遍采用 **3D 视觉仿真画面（VirtualHome 3D / AI2-THOR / Habitat）+ 第一视角 RGB-D 局部视锥观测 + VLM/LLM 语义接口**；而当前 `SRF` 直接在抽象场景图符号拓扑上运行，缺少 3D 房间俯视渲染图、相机视场角遮挡（censored observation）和容器开闭画面。
2. **对标文献与基线的时间戳停留在 2023–2024**：当前仓库主实验对标 `SGM (ICML 2023)`、`HOMER+ (CoRL 2023)`、`Discrete Flow Matching (NeurIPS 2024)` 与经典 `HMM / Chow-Liu`，尚未纳入 2025–2026 年的 **LLM 记忆摘要基线**、**VLM 时空检索基线** 及 **曝光校准长期记忆基线**。

### 1.2 2026 年文献中的真实算法空白（`SRF` 的核心护城河）
纵观 2025–2026 年最新论文（见第二节详述），现有前沿工作绝大多数聚焦在**上游感知与单物体语义检索**（“怎么用开放词表建 3D 场景图”、“怎么让 VLM 查历史记录找某一个杯子”），却普遍遗留了三个下游概率决策空白：
1. **混合家庭中的跨物体伪相关负迁移**：真实家庭同时存在“成组联动物品（如笔记本+充电器+鼠标）”和“独立移动物品（如水杯、钥匙）”。纯 VLM 常识或无门控生成模型极易乱连假边，而单物体记忆模型完全浪费了成组迁移线索。
2. **非平稳作息往复漂移（Regime Shift）下的模式混叠**：当住户因周末、居家办公或生病改变作息并随后恢复常态时，LLM 文本摘要记忆会覆盖旧习惯或把两种模式混成一团（Wang & Srivastava, UCLA, 2026.11）。
3. **缺少校准的多物体联合分布来驱动“物理行走 vs. 主动问人”权衡**：单物体模型无法计算“问人类一句话能同时消除多少件联动物体的 3D 搜寻路程”，VLM 启发式提问又缺乏校准的概率信息增益保证。

> **核心结论**：`SRF` 基于 **Discrete Flow Matching (NeurIPS 2024 Spotlight)** 的选择性联合概率流恰恰填补了 2026 年具身记忆缺失的**下游联合世界状态推理层**。只要在 S2 将其接入 **3D 视觉具身闭环（路线 2）** 并解锁 **非平稳多模式记忆 + 联合信息增益主动提问（路线 3）**，就能兼具 2026 最前沿的具身交互观感与不可替代的概率决策深度。

---

## 二、2025–2026 前沿相关工作全景拆解与实验环境调查

### 2.1 代表性前沿论文精要（2025–2026）

| 论文 / 系统 | 作者与发表信息 | 核心方法与切入点 | 实验环境（是否自建协议？） | 相对本项目的局限（我们的切入点） |
|---|---|---|---|---|
| **STAR / STARBench**<br>*Searching in Space and Time: Unified Memory-Action Loops for Open-World Object Retrieval* | T. Chen *et al.* (UT Austin, **Roberto Martín-Martín** 团队 — 同为 SGM 作者)<br>**ICRA 2026** (`arXiv:2511.14004`) | 将非参数化长期记忆、工作记忆与 VLM 动作循环统一，支持同时“在时间上回忆历史位置”与“在空间上主动导航搜索”。 | 基于 **VirtualHome** 构建 `STARBench` 动态开放世界寻物基准 + **Tiago 真机**验证。 | 以单目标开放词表时空检索为主；未建模多目标间的选择性共迁概率耦合，也无校准的联合信息增益提问。 |
| **ECROM**<br>*Retrospective Open-Vocabulary Memory for Long-Term Object Search* | J. Wang, Z. Xue, J. Chen, S. Peng, & H. Soh (NUS)<br>**2026** (`arXiv:2610.00330`) | 提出**曝光校准回顾性记忆（Exposure-Calibrated Memory）**：区分“去过但因视锥遮挡没看清（censored observation）”与“真不在那里”，按观测曝光度加权长期先验。 | 借用 **10 个 HM3D 3D 家庭场景**，**自建长期动态摆放与不均匀巡检基准**。 | 仍是逐概念/单物体边际先验推断，无法利用“看见 A 不在餐桌即知 B/C 已整体搬去书房”的跨物体联合变点坍缩。 |
| **Routine Change Memory**<br>*How Should a Home Robot Update Its Memories When Human Routines Change?* | O. Wang & M. Srivastava (UCLA)<br>**2026.11** (`arXiv`, Nov 2026) | 研究住户作息发生阶段性突变并恢复（如 `常态 → 生病 → 恢复 → 再生病`）时的记忆更新；实证发现 **LLM 文本摘要记忆在旧作息回归时严重失效**，保留原始观测历史显著更优。 | **自建 31–50 天模拟家庭日常作息环境**，对比规则历史、纯 LLM 摘要记忆与历史增强 LLM。 | 指出了 LLM 摘要覆盖旧习惯与混叠模式的痛点，但未给出能自动分离多物体联动模式并支持主动澄清的联合生成模型。 |
| **CMAR-search**<br>*Commonsense and Memory Augmented Reasoning for Object Search in Dynamic Interactive Environments* | K. Liao *et al.* (Beihang Univ.)<br>**ICRA 2026** (`arXiv:2610.30606`) | 构建功能 3D 场景图（F3DSG），结合 LLM 常识推理与分层动作空间（宏观功能区 → 微观容器）寻找移动或被遮挡物体。 | 3D 动态交互家庭仿真环境（支持开闭容器搜索遮挡物）。 | 依赖 LLM 常识推理单次目标归属，当住户个体习惯偏离通用常识或混合独立噪声物品时缺少统计门控纠偏。 |
| **MoMa-SG**<br>*Articulated 3D Scene Graphs for Open-World Mobile Manipulation* | M. Büchner *et al.* (Bonn / ETH / Freiburg)<br>**CoRL 2026** (`arXiv:2602.16356`) | 构建带运动学关节（抽屉、柜门、冰箱）的动态铰接 3D 场景图，从交互轨迹推断父子包含关系并驱动移动操作。 | 3D 仿真与移动操作真机（Toyota HSR / Spot）。 | 侧重三维几何与容器关节状态建图（优秀的上游感知层），不涉及跨多日生活规律的概率联合预测。 |
| **COOL**<br>*Curiosity-Driven Object Ownership Learning for Personalized Robotic Assistance* | S. Huber, R. Hammele, & S. Pirk<br>**2026.10** (`arXiv:2610.09358`) | 结合长期空间记忆与好奇心驱动探索，在共享家庭中学习物品归属关系以辅助个性化寻物。 | 模拟多住户家庭交互环境。 | 聚焦“物品-人”归属关系学习，而非多物体预算受限联合搜索与跨物体变点推断。 |
| **HOMER+ / SLaTe-PRO**<br>*Predicting Routine Object Usage for Proactive Robot Assistance* | M. Patel, A. G. Prakash, & S. Chernova (Georgia Tech)<br>**CoRL 2023** (延续 HOMER CoRL'22) | 提出时序潜变量模型 `SLaTe-PRO` 预测日常物体使用与位置变化，并在不确定性高时引入向用户主动提问（interactive querying）。 | 基于 **VirtualHome** 生成的 3 户 × 75 天纵向日常活动数据集 `HOMER+`。 | 未做混合家庭无监督稀疏成对门控与离散流联合分布采样，且未形成闭环 3D 导航路程 vs. 多物体联合 VoI 提问的统一规划。 |

### 2.2 关于“别人是不是也自己造模拟器”的调研结论
1. **顶会标准范式就是“成熟 3D 引擎/场景资产 + 自建长期动态作息与观测协议”**：无论是 ICRA 2026 的 `STARBench`（基于 VirtualHome）、NUS 的 `ECROM`（基于 HM3D 自建长期摆放协议），还是 UCLA 2026.11 的作息变化研究（自建 31–50 天模拟器），学术界没有现成的一站式多月级动态家庭基准。因此本项目 **“可控机制基准（Benchmark 2）+ 外部真实日常基准（VirtualHome `HOMER+`）”** 的双轨设计完全符合顶会规范。
2. **3D 仿真选型的关键避坑结论**：
   - **纯 `HM3D` 网格是静态扫描模型**，柜门、冰箱、抽屉无法物理交互打开，不适合直接做“开门翻找遮挡容器”闭环；
   - **`VirtualHome 3D`（Unity 渲染器）** 与本项目现有的 `HOMER+` 数据集**天然同源、节点 ID 100% 对应**（连 `STARBench` ICRA'26 也基于 VirtualHome 构建！）；
   - **`AI2-THOR`（`iTHOR` / `ProcTHOR`）** 或 **`Habitat 3.0 + ReplicaCAD`** 则在容器开闭交互 API、相机视锥遮挡（visibility mask）与 Linux 集群无头渲染（headless Vulkan/EGL）上最为成熟。

---

## 三、联合升级总体方案：`EI-SRF`（路线 2 × 路线 3 深度融合）

我们将 **路线 2（3D 视觉场景图闭环仿真）** 与 **路线 3（非平稳作息漂移 + 联合信息增益主动提问）** 统一为 **`Embodied & Interactive Selective Routine Flow (EI-SRF)`**。

### 3.1 为什么两条路线在物理与数学上天然咬合？
在纯符号图上，“检查一个位置”和“问人类一句话”都只是抽象的一步，缺乏真实物理权衡；一旦进入 **3D 具身房屋环境**：
- **物理导航与翻找动作 $a_{\text{nav}}(u)$**：需要支付真实的 **3D 最短导航路径时间/米数 + 容器开闭交互代价 $c_{\text{nav}}(\text{pos}, u)$**（例如从餐厅走到卧室并打开衣柜需 `14 m`），且受限于**相机视场角遮挡（exposure / visibility）**；
- **向人类主动提问动作 $a_{\text{ask}}(q_h)$**：支付固定的交互打扰代价 **$c_{\text{ask}}$**（等效于愿意为少走多少米而开口问一句话，例如折合 `6–10 m` 行走成本），换取人类对某个高杠杆日常问题（如*“今天是在卧室床头办公吗？”*或*“笔记本电脑现在在哪个房间？”*）的回答。

此时，**只有拥有校准多物体联合样本且能过滤独立物伪相关的 `SRF`**，才能准确算出“问这一个问题能连带省下多少米找齐全部 6 件物品的 3D 路程”：
- **单物体记忆（SGM / HMM / ECROM）**：认为问笔记本只影响笔记本 1 件物品，严重低估提问收益（低估 $3\text{–}4\times$），导致该问不问、跑遍全屋；
- **无门控联合模型（Vanilla Flow）或未校准 VLM**：把独立的水杯、钥匙也算进虚假耦合里，或者概率过度自信，导致乱问低价值问题或被假相关误导去错房间；
- **`EI-SRF`（本文升级方案）**：仅当检测到**非平稳作息切换（联合熵升高）**且**真实耦合子图的预期路程缩减量 $\mathrm{VoI}(q_h) > c_{\text{ask}}$** 时，精准发出 1 次高信息增益提问，一步坍缩整组耦合物体的 3D 空间分布！

### 3.2 `EI-SRF` 系统闭环架构图

```text
┌───────────────────────────────────────────────────────────────────────────────────┐
│                3D 具身家庭环境 (VirtualHome 3D Unity / AI2-THOR)                   │
│  • 真实房间 NavMesh 导航距离 (m) + 容器开闭交互 (fridge / cupboard / drawer)        │
│  • 第一视角 RGB-D 视锥检测 + 曝光度校准局部观测 (Exposure-Calibrated Sightings)      │
│  • 非平稳人类作息漂移 (Mode A: 工作日常态 ⇄ Mode B: 居家办公/周末/生病回归)          │
└───────────────────┬───────────────────────────────────────────────▲───────────────┘
                    │ 局部带遮挡观测流 H_t                          │ 执行 3D 导航移动 u*
                    ▼                                               │ 或 发出主动提问 q_h*
┌───────────────────────────────────────────────────────┐           │
│ 1. 曝光校准情景编码与多模式作息记忆库 (Mode Bank)      │           │
│  • 按视锥曝光度 α_t(u) 区分“未看清”与“真缺席”          │           │
│  • K 个可复用生活规律槽 {M^(1)..M^(K)}：突变时切换/新建│           │
│    槽位而不覆盖旧槽，旧作息回归时零样本快速唤醒        │           │
└───────────────────┬───────────────────────────────────┘           │
                    │ 当前后验模式权重 w_t + 转移加权共现统计       │
                    ▼                                               │
┌───────────────────────────────────────────────────────┐           │
│ 2. 选择性成对门控与条件离散流 (Selective Routine Flow) │           │
│  • 前置稀疏门控 |g·R| (+ 可选开放词表语义冷启动先验)   │           │
│  • 生成 n = 1,024 组校准的多物体联合容器分布粒子 X     │           │
└───────────────────┬───────────────────────────────────┘           │
                    │ 存活联合粒子集 {X^(s)}                        │
                    ▼                                               │
┌───────────────────────────────────────────────────────────────────┴───────────────┐
│ 3. 物理距离 × 主动提问统一决策器 (Unified Spatial-VoI Planner)                     │
│  • 计算最优提问路程收益：VoI(q_h) = E_cost(当前粒子) - E_{A_h}[E_cost(提问后粒子)] │
│  • 若 max VoI(q_h) > c_ask 且剩余预算允许提问 ──► 向用户提问 q_h* 并坍缩联合粒子    │
│  • 否则 ──► 执行一步空间前瞻 3D 导航前往最优共享容器 u*，打开容器并在线更新粒子     │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 四、三大核心升级模块技术细节（对接现有代码库）

### 模块 1：非平稳多模式作息记忆库（`Regime-Aware Routine Mode Bank`）
针对 UCLA 2026.11 论文揭示的“作息反复切换时覆盖遗忘旧习惯”难题，扩展现有 `src/latentworld/blind_routine_flow.py`：
1. **结构设计**：维护 $M$ 个（例如 $M=3$ 或动态生长）轻量级规律槽 $\mathcal{B} = \{(\mathbf{U}^{(m)}, \mathbf{R}^{(m)}, g^{(m)})\}_{m=1}^M$，每个槽保存一套单物体位置计数与转移加权成对势表，外加一个当前活跃模式信念向量 $\mathbf{w}_t \in \Delta^{M-1}$。
2. **无监督变点检测与模式唤醒**：
   - 每当发生新巡检（或首检扑空）时，按各模式槽对近期观测窗口的边缘似然更新 $\mathbf{w}_t \propto \big((1-\lambda)\mathbf{w}_{t-1} + \frac{\lambda}{M}\mathbf{1}\big) \odot \mathcal{L}(o_t \mid \mathcal{B})$；
   - 当所有已有槽似然均低于新颖度阈值 $\tau_{\text{new}}$ 时，冻结旧槽权重（**绝不擦除已学好的常态作息槽！**），分配新槽吸收新规律；
   - 当住户从“生病/周末”恢复“常态”时，一步观测匹配旧槽特征即可将 $w_t^{(1)}$ 瞬间拉回主导地位，实现**跨周期零遗忘瞬时恢复**。
3. **可选轻量潮流插件（冷启动语义先验）**：对未充分观测的新物品对 $(i,j)$，可用冻结轻量文本嵌入余弦相似度初始化弱先验 $g_{ij}^{(0)}$，随有效转移观测计数 $n_{\text{eff}}$ 增长平滑退火至纯数据驱动门控。

### 模块 2：基于 3D 期望路程缩减的联合信息增益提问（`Joint-VoI Active Querying`）
扩展 `src/latentworld/active_search.py` 与 `src/latentworld/homer_closed_loop.py`：
1. **候选问题空间 $\mathcal{Q}_{\text{ask}}$**（自然语言模板化，零幻觉且物理可解释）：
   - **对象位置问题** $q_{\text{obj}}(j)$：*“请问物品 $j$ 现在放在哪里？”*（回答直接揭示 $X_j = y_j$）；
   - **房间/活动级二元问题** $q_{\text{room}}(r)$：*“你刚才在房间 $r$ 活动/使用这批物品了吗？”*（回答揭示目标集合中是否有活跃耦合组位于房间 $r$）。
2. **基于联合粒子的精确期望路程价值（Value of Information, VoI）**：
   设当前存活联合粒子集为 $\mathcal{S}_t$，在给定粒子分布下执行闭环空间搜索的期望剩余 3D 行走成本为 $\widehat{D}(\mathcal{S}_t)$（直接调用现有 `_greedy_expected_remaining_cost` 快速近似评估）。对任意候选问题 $q_h \in \mathcal{Q}_{\text{ask}}$，其回答 $a_h$ 的预测分布直接由联合粒子统计给出 $\hat{p}(a_h \mid \mathcal{S}_t)$，提问后存活子集为 $\mathcal{S}_t^{(a_h)} = \{X \in \mathcal{S}_t : h(X) = a_h\}$，则：
   $$\mathrm{VoI}(q_h) = \widehat{D}(\mathcal{S}_t) - \sum_{a_h} \hat{p}(a_h \mid \mathcal{S}_t)\,\widehat{D}\!\left(\mathcal{S}_t^{(a_h)}\right).$$
3. **统一行动准则**：
   - 计算 $q_h^* = \arg\max_{q_h \in \mathcal{Q}_{\text{ask}}} \mathrm{VoI}(q_h)$；
   - 若 $\mathrm{VoI}(q_h^*) > c_{\text{ask}}$（且未超单回合最大允许提问次数 $B_{\text{ask}} \in \{1, 2\}$），机器人向用户发出自然语言问题 $q_h^*$，根据真实回答过滤粒子集 $\mathcal{S}_t \leftarrow \mathcal{S}_t^{(a_h^{\text{true}})}$，**一步连带更新整组耦合物体的信念**；
   - 否则不打扰用户，直接选取空间前瞻最优容器 $u^*$ 导航前往检查。

### 模块 3：3D 视觉场景图与曝光校准闭环桥接（`3D Embodied Bridge`）
分两层平滑推进，兼顾**100% 稳妥出结果**与**3D 顶会视觉冲击力**：
1. **首选主干环境：`VirtualHome 3D Unity` 闭环桥接（与现有 `HOMER+` 无缝贯通）**
   - 直接加载 `HOMER+` 对应的 VirtualHome 3D 公寓场景（`HouseholdA / B / C`），将当前 `homer_closed_loop.py` 中的抽象拓扑移动替换为 **VirtualHome 3D NavMesh 真实路径长度 + 角色/机器人进房开柜动作 + 俯视 3D 轨迹图与第一视角相机截图渲染**。
   - **引入曝光校准局部观测（对齐 `ECROM` 2026）**：当机器人路过房间未打开封闭容器（如 `fridge`、`cupboard`）或相机视锥距离过远时，记录曝光度 $\alpha_t(u) \in [0, 1)$ 而非简单记为 `seen=0`，使编码器区分“路过没打开柜门（censored）”与“打开柜门确认不在（confirmed absent）”。
2. **可选增强环境：`AI2-THOR (iTHOR / ProcTHOR)` 多房间视觉检测闭环**
   - 若需进一步展示端到端开放词表视觉感知，可在 4–6 个 `AI2-THOR` 多房间公寓上挂载轻量级开放词表检测器（如 `YOLO-World` / `Grounded-SAM`）提取每帧可见物体更新场景图，再交由 `EI-SRF` 执行导航与提问规划。

---

## 五、S2 实验设计与 2025–2026 潮流对比基线矩阵

为彻底消除“基线年份偏老”的顾虑，S2 实验将构建横跨**经典统计、图记忆、现代生成流与 2026 大模型记忆**的完整对比矩阵：

### 5.1 拟对比基线清单
1. **`SGM (NEP-GCN / HEAT)`**（ICML 2023）：场景图记忆领域标准起点；
2. **`SLaTe-PRO`**（CoRL 2023，`HOMER+` 原论文基线）：补齐外部数据集原生时序潜变量 + 提问基线；
3. **`Exposure-Calibrated Single-Object Memory`**（复现 `ECROM` 2026 核心思想）：带视锥曝光校准的最强单物体长期记忆基线；
4. **`LLM Summary Memory`**（复现 Wang & Srivastava 2026.11 设定）：由现代 LLM 维护家庭日常文本摘要并推理目标位置与提问；
5. **`LLM Raw-History + Commonsense Agent`**（对齐 `STAR / CMAR-search` ICRA 2026 范式）：直接向 LLM/VLM 输入近期巡检日志 + 房间拓扑与提问选项进行零样本/少样本决策；
6. **`Vanilla Flow` & `EI-SRF Shuffled`**：同骨干无门控流基线与严格同边际打乱对照（隔离选择性联合耦合的纯因果贡献）。

### 5.2 四大核心验证实验与高光图表规划
1. **实验 1（3D 闭环物理寻物与视觉定性展示）**：在 VirtualHome 3D（`HOMER+`）上汇报真实 3D 导航米数、`FA@15m/20m/25m`、容器开闭次数及推理延迟（ms），产出 **3D 俯视房间导航对比图 + 第一视角 RGB 开柜寻物序列图**。
2. **实验 2（非平稳作息往复漂移压测：`Mode A → Mode B → Mode A`）**：构造 `工作日办公 → 生病/居家周末 → 恢复工作日` 多周期切换实验，绘制随天数演化的搜索成本恢复曲线，验证 `EI-SRF` 相比 `LLM Summary Memory` 与单模式 `SRF` 的**零遗忘快速重适应能力**。
3. **实验 3（行走米数 vs. 提问次数 Pareto 前沿曲线）**：扫描提问打扰代价 $c_{\text{ask}}$（控制平均每回合提问 `0 → 0.2 → 0.5 → 1.0` 次），绘制 **“平均提问次数 — 平均 3D 行走米数” Pareto 曲线**，直观证明在同等提问预算下，`EI-SRF` 比单物体 VoI、随机提问和 LLM 启发式提问多省下显著路程。
4. **实验 4（边缘计算效率对比）**：对比 `EI-SRF`（毫秒级本地 GPU/CPU 推理，零云端隐私泄漏）与 `LLM Memory Agent`（秒级延迟、Token 消耗与家庭作息上传隐私风险），呼应具身智能落地与伦理优势。

---

## 六、Semester 2（14 周）分阶段工程实施计划

| 阶段与周次 | 核心工程与科研任务 | 拟新增 / 扩展源码位置 | 阶段里程碑产出 |
|---|---|---|---|
| **Phase 1 (W1–W3)**<br>多模式非平稳记忆与外部原生基线 | 1. 实现 `Regime-Aware Routine Mode Bank`；<br>2. 构建 `Mode A ⇄ Mode B` 往复作息漂移实验；<br>3. 接入 `SLaTe-PRO` 与 `LLM Summary / Raw-History` 基线。 | `src/latentworld/regime_memory.py`<br>`scripts/run_regime_shift.py` | 非平稳恢复曲线 + 对标 LLM 记忆实验表 |
| **Phase 2 (W4–W6)**<br>联合信息增益主动提问 (`Joint-VoI`) | 1. 实现对象级/房间级候选问题库与粒子坍缩 $\mathrm{VoI}(q_h)$ 计算器；<br>2. 完成提问预算扫描与单物 VoI / LLM 提问对比。 | `src/latentworld/voi_query_planner.py`<br>`tests/test_voi_query_planner.py` | 提问次数 vs. 3D 路程缩减 Pareto 曲线 |
| **Phase 3 (W7–W10)**<br>3D 视觉具身仿真桥接与曝光校准 | 1. 打通 `VirtualHome 3D Unity` 场景加载、NavMesh 米级导航与视锥曝光度 $\alpha_t(u)$；<br>2. 渲染高分辨率 3D 房屋俯视轨迹对比图与第一视角 RGB 截图序列。 | `src/latentworld/embodied_vh3d.py`<br>`scripts/render_3d_episodes.py` | 3D 闭环评测主表 + 顶会级 3D 视觉轨迹大图 |
| **Phase 4 (W11–W14)**<br>采样加速、毕业论文定稿与答辩/投稿 | 1. 蒸馏/少步流采样提速（压缩样本数与边缘延迟）；<br>2. 整理完整可复现数据包，完成毕业论文终稿、最终海报与 IROS / RA-L 投稿手稿。 | `docs/` & `results/` 归档 | 毕业论文终稿 + 答辩演示视频 + 顶会手稿 |

---

## 七、核心参考文献索引（供 S2 论文 Literature Review 直接引用）

1. **STAR (ICRA 2026)**: T. Chen, S. Kumar, J. Xu, G. Pavlakos, J. Biswas, and R. Martín-Martín, *"Searching in Space and Time: Unified Memory-Action Loops for Open-World Object Retrieval,"* in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2026 (`arXiv:2511.14004`).
2. **ECROM (2026)**: J. Wang, Z. Xue, J. Chen, S. Peng, and H. Soh, *"Retrospective Open-Vocabulary Memory for Long-Term Object Search,"* `arXiv:2610.00330`, 2026.
3. **Routine Change Memory (2026)**: O. Wang and M. Srivastava, *"How Should a Home Robot Update Its Memories When Human Routines Change?,"* `arXiv` preprint (UCLA), Nov. 2026.
4. **CMAR-search (ICRA 2026)**: K. Liao, Q. Li, X. Zhang, C. Chen, Q. Sun, and J. Niu, *"CMAR-search: Commonsense and Memory Augmented Reasoning for Object Search in Dynamic Interactive Environments,"* in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2026 (`arXiv:2610.30606`).
5. **MoMa-SG (CoRL 2026)**: M. Büchner, A. Röfer, T. Engelbracht, T. Welschehold, Z. Bauer, H. Blum, M. Pollefeys, and A. Valada, *"Articulated 3D Scene Graphs for Open-World Mobile Manipulation,"* in *Proc. Conf. Robot Learn. (CoRL)*, 2026 (`arXiv:2602.16356`).
6. **COOL (2026)**: S. Huber, R. Hammele, and S. Pirk, *"COOL: Curiosity-Driven Object Ownership Learning for Personalized Robotic Assistance,"* `arXiv:2610.09358`, 2026.
7. **SGM (ICML 2023)**: A. Kurenkov *et al.*, *"Modeling Dynamic Environments with Scene Graph Memory,"* in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 202, 2023 (`arXiv:2305.17537`).
8. **HOMER+ / SLaTe-PRO (CoRL 2023)**: M. Patel, A. G. Prakash, and S. Chernova, *"Predicting Routine Object Usage for Proactive Robot Assistance,"* in *Proc. Conf. Robot Learn. (CoRL)*, 2023.
9. **Discrete Flow Matching (NeurIPS 2024)**: I. Gat *et al.*, *"Discrete Flow Matching,"* in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 37, 2024 (`arXiv:2407.15595`).
