# 项目完整交接文档与核心讨论纪要 (`PROJECT_HANDOFF.md`)

> **交接日期**：2026-12-05  
> **当前分支与最新状态**：`joint-location-flow`（全部实验里程碑已 100% 完成并入库，45 项核心单元测试全通）  
> **适用对象**：本地电脑上的 Antigravity 客户端、后续接手会话、论文合作者，以及正在制作海报（Poster）、本科毕业论文（FYP Thesis）、答辩 PPT 与 **IROS 2027 / IEEE RA-L（及冲刺 CoRL）** 手稿的作者本人。

---

## 一、三分钟接手速览（当前进度与阅读入口）

1. **项目一句话定义**：  
   **LatentWorld** 提出了 **Selective Routine Flow (`SRF`)** —— 在部分可观测家庭环境中，**无需任何人工边标签监督**，从日常稀疏巡检历史中自动学习哪些物品随人类生活规律（routine）成组联动迁移、哪些物品独立移动，并通过条件掩码离散流生成多物体联合位置信念，在交互搜索中利用命中/扑空反馈加速找齐全部目标物品。
2. **当前所处阶段**：  
   **实验阶段已圆满收官，正式进入海报制作、毕业论文撰写与顶会投稿排版阶段**。所有制图与写表所需的机器可读 `.json` 数据、逐场景统计表、95% 配对置信区间及定性案例轨迹均已完整提交在 [`results/`](../results/README.md) 目录下，**本地电脑无需连接 HPC 集群即可离线绘出全部论文级图表**。
3. **接手必读三件套（按顺序）**：
   - **第 1 站（本文档）**：[`docs/PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md) —— 了解研发演进脉络、本轮关键学术争鸣与决策原因、踩坑记录与集群资产位置；
   - **第 2 站（写作与制图总字典）**：[`docs/POSTER_AND_PAPER_GUIDE.md`](POSTER_AND_PAPER_GUIDE.md) —— 严格命名对照表（防止把共享模块的 AR 变体误写成外部基线）、海报四栏排版蓝图与 9 张核心图的 JSON 字段索引；
   - **第 3 站（对外总览与主表）**：[`README.md`](../README.md) 与 [`results/README.md`](../results/README.md)。

---

## 二、本轮核心学术讨论与关键决策纪要（必读！写论文/答辩防踩坑核心）

在本轮完整实验冲刺（升级 1 $\to$ 升级 2 $\to$ 事项 A/B $\to$ 升级 3）过程中，我们围绕**“真正的学术贡献是什么”、“Flow 与 AR 的关系怎么讲”、“哪些结论能宣称、哪些边界必须诚实交代”**进行了多轮深入审视与双模型交叉质询（Antigravity × `gpt-6.2-astra`）。以下是接手写作时必须贯彻的 **6 条核心共识**：

### 讨论 1：从“觉得没做出什么贡献”到确立不可替代的核心故事线
- **早期痛点与疑虑**：在刚做完升级 1 和升级 2 时，模型（V4）内部包含转移计数 `n_eff`、前置初门控 `g0`、二跳补全、阻尼软消息传递等多个子模块；单拆某一个微观子模块在 6 格宏平均 Brier 上只有 `0.004 ~ 0.012` 的温和变化，容易让人产生*“是不是只是在合成数据上堆工程模块、缺乏硬核贡献”*的不自信。
- **破局讨论与实验重构（催生了事项 A 与事项 B）**：
  - 讨论明确指出：**本工作的核心贡献绝不是宣称发明了某种通用图神经网络算子，而是揭示并解决了一个家庭机器人搜索中的核心结构矛盾**——传统场景图记忆（SGM `NEP-GCN`、单物体贝叶斯）把物品当孤岛，丢掉了跨物体联动；而直接套用原始联合生成模型（`Vanilla Flow` / `Vanilla AR`）又会在真实的“混合家庭”（既有联动组又有独立物）中强行拟合伪相关，导致表现甚至不如单物体贝叶斯（`20.14%` vs `24.31%`）。
  - 为把这一贡献钉死，我们补做了两组决定性实验：
    1. **事项 A（严格同张量边际对照 `SRF-Shuffled`）**：把 `SRF` 生成的**同一批 `1,024` 抽样本张量**一分为二——一路原样保留跨物体配对，另一路逐列随机置换（保证单物体在每个候选家具上的概率分布 **100% 逐项相等**，仅打断跨物体相关性）。结果保留配对使平均检查减少 **`1.69` 次**（`[-1.92, -1.46]`），**10 次检查内找齐率 `FA@10` 暴涨 `+15.45` 个百分点**（`57.87%` vs `42.88%`）。
    2. **事项 B（拔除全部合成拐杖的极简盲模型 `SRF-Blind / CleanSelectiveForecaster`）**：彻底删掉历史与当前 `reset` 提示、删掉已知切换率 `r=0.20`、删掉软教师蒸馏，仅用极简 6 特征局部门控 + L1 稀疏正则。模型不仅从零学出了理论无偏边缘切换率（`0.283–0.288` vs 理论真值 `0.280`），而且在**未通知发生日程切换、第一次去老位置检查扑空**的瞬间，触发其余耦合物体大幅信念更新（TV 偏移 `0.424`），将后续 10 次内找齐率从单物体滤波的 **`0.68%`** 和 Chow-Liu 的 **`6.58%`** 直接拉升至 **`44.09%`**！
  - **结论**：这两组结果把论文从“涨了几个点的预测器”彻底升维成了**“支持隐式多物体变点推断的预算交互搜索方法”**。

### 讨论 2：开题 PPT 讲的是 Flow，为什么实验里冒出一个同样强的 `AR`？会不会毁掉故事？
- **困惑起因**：此前内部代码表里把 `v4_ar` / `clean_ar` 简写成了 `AR`，乍一看像“作为基线的 AR 追平甚至微超了我们的 Flow”，同时担心违背开题报告“用离散流（Discrete Flow Matching）做联合预测”的主线。
- **事实厘清**：
  - 真正的**原始自回归基线**是无门控的 **`ar`（公开重置，首猜仅 `14.19%`）** 与专门补跑的同编码器 **`vanilla_blind_ar`（盲重置，平均检查 `11.44` 次 / Brier `0.9550`）**；
  - 而 `v4_ar` / `clean_ar` / `srf_ar` **99% 是我们自己的选择性规律架构**（共享完全相同的编码器、有效共现计数、前置稀疏门控与成对势表），仅仅把最后一步采样器从掩码离散流换成了随机顺序自回归（Random-Order AR）。
- **双模型会商定案的呈现策略（兼顾毕设连续性与顶会严谨性）**：
  1. **全文只推一个主方法名：`Selective Routine Flow (SRF, Ours)`**，主架构图只画掩码离散流（自然契合 $Q=6$ 目标物品无固定先后顺序的集合特性，100% 呼应开题 PPT）；
  2. **把 `Vanilla Flow` 与 `Vanilla AR` 明确放回主表 Baselines 区**（注：在盲搜索设定下，哪怕无门控基线内部对比，`vanilla_blind_flow` `10.97` 次检查也优于 `vanilla_blind_ar` `11.44` 次）；
  3. **把 `SRF w/ AR Variant` 定位为“共享选择性规律模块的跨生成方式通用性验证”**（放进 2×2 生成方式对照小表或主表紧邻斜体副行）：
     - 固定 Flow：`Vanilla Flow (14.41%)` $\to$ `SRF (20.41%)`（**`+6.00 pp`**）；
     - 固定 AR：`Vanilla AR (14.19%)` $\to$ `SRF w/ AR (20.50%)`（**`+6.31 pp`**）。
  4. **红线提醒**：**切勿声称“Flow 采样算法本身显著优于随机顺序 AR”**（两者总体成绩接近，盲设定下 `SRF-Flow` 平均检查 `10.79`、边识别 `0.7717` 略优，而 `Ord-3 Brier` 上 `SRF-AR` `0.8287` vs `0.8453` 略优）。主动展示这张 2×2 表反而向答辩评委和审稿人证明：**我们用严谨的对照实验定位出了真正驱动 +6 pp 跃升的源头——即本文提出的选择性生活规律建模，而非单一解码器巧合**。

### 讨论 3：编码器门控提纯 vs. 解码器联合采样的精确机制分工
- **关键实验现象**：在 Benchmark 2 的 `mixed_ordinary`（混合家庭日常步）上，`SRF` 与同张量打乱对照 `SRF-Shuffled` 的**零反馈首猜全中率（Found-All）几乎持平（`26.30%` vs `26.13%`）**，但一旦进入交互搜索，**`FA@10` 从 `76.39%` 升至 `80.03%`，`FA@12` 从 `86.63%` 升至 `92.01%`**，平均检查显著减少 `0.53` 次！
- **机理解释（写作必用）**：
  - `SRF-Shuffled` 打乱的只是最终采样矩阵的列，它**依然享用了 `SRF` 编码器端门控关系传播对单物体边际分布的提纯**（因此在 `mixed_ordinary` 首猜上已经比 `Vanilla Flow` 的 `20.14%` 高出 6 个百分点）；
  - 而解码器端保留**跨物体联合配对**的核心威力，是在**获得第一次检查命中或扑空反馈之后**，通过条件化后验更新一次性收窄其余联动物体的位置。把这两层分工写清楚，论文逻辑会极其通透。

### 讨论 4：隐藏耦合边识别的准确物理量——为什么必须报 $|g \cdot R|$ 而非裸 $g_{ij}$？
- 在无重置盲模型（Bridge B）和外部 `HOMER+`（升级 3）中，若单独读取标量门值 $g_{ij}$，其 AUROC 仅约 `0.571–0.585`；而读取真正送入生成器的**门控后有效关系势幅度 $|g_{ij} \cdot R_{ij}|$**，AUROC 跃升至 **`0.7717`（AUPRC `0.7397`）** 与 **`0.6896–0.7215`**。
- **原因**：当成对打分网络本身已将无关物品对的势表 $R_{ij}$ 学成近似零矩阵时，$g_{ij}$ 即便停留在中等值也不会产生任何跨物体耦合；只有乘积 $|g_{ij} \cdot R_{ij}|$ 才真实度量模型施加在物品 $(i, j)$ 之间的交互强度。此外，术语上应规范写为**“零边标签监督（zero edge-label supervision）”**，避免笼统写“完全无监督”（因训练使用了物品位置观测）。

### 讨论 5：升级 3（外部 `HOMER+` 闭环实验）中的三项关键方法学发现
在将方法迁移到第三方纵向人类日常数据集 **[`HOMER+` (CoRL 2023)](https://openreview.net/forum?id=rvh0vkwKUM)** 时，我们解决了三个极具代表性的真实机器人评测问题：
1. **严格零测试标签泄漏（Zero Test-Truth Selection Bias）**：构建测试回合 `(day, step, query)` 时完全不读取 `val/test` 的真实物品摆放状态，仅依据 `train55` 的互信息池与日间活动分布冻结测试集；将“至少 2 件查询物品离开收纳位（`displaced >= 2`）”作为明确标注的事后分层切片汇报，彻底杜绝选择偏差质疑。
2. **揭示“固定时刻表 + 高频巡检”的先验饱和效应，确立“充电桩待命盲时间调度”主场景**：
   - `HOMER+` 原始数据集中同一活动在每天相近时刻发生；若每 10 分钟巡检 3 个容器并输入精确 10 分钟时钟（Job `3289403`），连单物体 `HMM` 的单物 Top-1 都高达 **`96.33%`**（离上帝最短路径 `22.51 m` 仅差 `0.52 m`），几乎没有剩余不确定性——在此饱和区间，`SRF` 仍保持最佳 `Joint NLL = 0.5989`，且门控自动收敛关闭（`g_ij ≈ 0.006`），验证了**高确定性下零负迁移**。
   - 在更符合真实家庭服务机器人的**“早间稀疏巡检后回充电桩待命 3 小时（`dock_gap=18`）+ 屏蔽固定时钟（`clock_blind`）”**按需调度主场景（Job `3290089`）中，单物确定性回落，**`SRF` 全面击败 `SRF-Shuffled`（`Joint NLL -0.1372`，`Hit@4 +2.53 pp`）、`Vanilla Flow`（`NLL -0.0984`）、`Chow-Liu`（`Brier -0.0677`）与 `HMM`（`Brier -0.0999`，活跃日程少走 `1.09–1.17 m`）**。
3. **攻克稀疏日常数据上的乘法门控死锁鞍点 `(R=0, g=0)`**：
   - 真实家庭物品约 88% 时间静止在收纳位，若从训练第 1 步就对随机初始化的 `g * R` 施加较强 L1 惩罚，优化器会在关系表 `R` 学出共现规律前先把门 `g` 压死到 `0`，进而截断 `R` 的梯度。
   - **解决方案**（见 [`homer_closed_loop.py`](../src/latentworld/homer_closed_loop.py) 中的 `homer_srf_objective`）：采用前 600 步 `gate_l1` 线性预热，并对脱离梯度的单物对数边际 `u_i.detach() + u_j.detach() + g_ij R_ij` 施加**全对复合交叉熵**——由 Gibbs 不等式，该项最优增益严格等于条件互信息 $I(Y_i; Y_j \mid h)$，从而在理论上保证仅对真实互信息大于阈值的联动对开边、对独立物品对关边。

### 讨论 6：目标投稿档位判断与必须诚实交代的客观边界
- **档位共识**：
  - **本科毕设（FYP Thesis & Poster）**：证据链完整度、消融深度与跨外部数据集验证均已达到顶尖本科毕设水准。
  - **IROS 2027 / IEEE RA-L**：具备扎实的正面接收竞争力（核心卖点：部分观测场景图记忆上的多物品预算交互搜索 + 盲变点恢复 + `HOMER+` 共享容器平面图闭环验证）。
  - **CoRL**：处于可冲刺边缘区间；若后续条件允许补充一段真实移动操作平台（或桌面/房间多容器实物）演示视频，竞争力将进一步跃升。不建议投纯通用机器学习主会（ICML / NeurIPS），因核心贡献聚焦在机器人部分可观测多目标交互搜索而非通用生成理论。
- **必须在论文 Discussion / Limitations 中坦诚交代的三条边界（主动写清反而加分）**：
  1. 在真全独立家庭（`independent_ordinary`）中，由于软门控趋近于零而非硬截断为零，相对打乱边际仍有约 `+0.19 ~ +0.32` 次检查的微小残余开销；
  2. 解码期阻尼软消息（`bp_damp`）主要改善强耦合日常步（`linked_ordinary` Brier `0.5582 → 0.5283`），在总体平滑采样 NLL 上存在小幅权衡；
  3. 在 `HOMER+` 日常高收纳率与多物品共享大容器（餐桌/橱柜/冰箱）效应下，无筛选日间平均的纯耦合路程差幅度温和（活跃切片 `lookahead` `-0.21 m`），跨物体更新的大幅省路效应主要集中体现在跨房间活跃用餐/休闲回合（如定性案例单回合省下 `17.50 m`）。

---

## 三、代码架构、实验归档与 HPC 集群资产地图

### 1. Git 仓库已跟踪核心文件（本地 `git pull` 即得）

| 模块路径 | 功能职责 |
|---|---|
| [`src/latentworld/complex_routines.py`](../src/latentworld/complex_routines.py) | Benchmark 2 异质家庭（`linked` / `mixed` / `independent`, $Q=6, K=4$）生成与精确 Oracle 后验 |
| [`src/latentworld/complex_flow.py`](../src/latentworld/complex_flow.py) | 通用 $(Q, K)$ 掩码离散流、随机顺序 AR、成对势基础组件 |
| [`src/latentworld/complex_v4_flow.py`](../src/latentworld/complex_v4_flow.py) | `SRF`（V4 公开 Reset 版）完整架构及对称机制消融（`no_bp` / `post_gate` / `no_gate`） |
| [`src/latentworld/complex_graphical.py`](../src/latentworld/complex_graphical.py) | 在线平滑 Chow-Liu 森林（精确树置信传播采样）与无外部依赖 `binary_auroc_auprc` |
| [`src/latentworld/active_search.py`](../src/latentworld/active_search.py) | 严格同张量逐列置换 `permute_marginals_exact`、Cramér's-V 收缩后验与一步期望检查前瞻搜索 |
| [`src/latentworld/blind_routine_flow.py`](../src/latentworld/blind_routine_flow.py) | `SRF-Blind`（`CleanSelectiveForecaster`，无 `reset`/无 `r=0.20`/无软教师）与同编码器 `BlindVanillaForecaster` |
| [`src/latentworld/homer_closed_loop.py`](../src/latentworld/homer_closed_loop.py) | 升级 3：外部 `HOMER+` 数据加载、VirtualHome 平面图距离矩阵、可变支持集掩码 `SRF`、纵向 `HMM / Chow-Liu` 与共享容器闭环搜索规划器 |
| [`scripts/run_bridge_a_active_search.py`](../scripts/run_bridge_a_active_search.py) / [`run_bridge_b_blind_reset.py`](../scripts/run_bridge_b_blind_reset.py) | 事项 A 与事项 B 训练/评估主脚本 |
| [`scripts/run_upgrade3_homer.py`](../scripts/run_upgrade3_homer.py) | 升级 3（`HOMER+` 闭环实验与定性案例轨迹提取）运行脚本 |
| [`results/`](../results/README.md) | 全部里程碑的 `.md` 报告与机器可读 `.json` 绘图数据源（详见 [`POSTER_AND_PAPER_GUIDE.md`](POSTER_AND_PAPER_GUIDE.md) 第四节） |

### 2. XJTLU HPC 集群未入库大文件资产清单（仅在集群端存在，切勿误删）

> [!CAUTION]
> 集群 GPFS 用户总配额上限为 **`300 GB`**（当前已用约 `296 GB`，剩余约 **`4.0 GB`**）。所有数据集与模型权重已在下述路径就位，**严禁在 GPFS 上执行 `cp -r` 复制大型数据集目录**，以免触发配额耗尽影响其他在跑任务！

- **仓库工作目录**：`/gpfs/work/cpt/haoranzheng23/LatentWorld`
- **数据集目录**：
  - Benchmark 2 主数据集（432 户）：`/gpfs/work/cpt/haoranzheng23/dataset/complex_routines_v2_20261201`
  - Benchmark 2 三组 OOD 压测集（288 户）：`/gpfs/work/cpt/haoranzheng23/dataset/complex_routines_v2_ood_20261203`
  - 外部 `HOMER+`（CoRL 2023）原始与预处理数据（`7.5 GB`）：`/gpfs/work/cpt/haoranzheng23/dataset/HOMER_PLUS`
- **模型权重与逐回合原始预测目录（`runs/`）**：
  - V2 基线与协议文件：`runs/complex_routines_v2_20261201/`
  - V3/V4 主模型、OOD、6 组消融、事项 A、事项 B（`blind_uniform_l1/`）：`runs/complex_v3_val_20261202/`
  - 升级 3 主实验（充电桩待命 3h + 盲时间调度，36 个 `best.pt` + 逐种子 `.json.gz`）：`runs/upgrade3_homer_docked_20261204/`
  - 升级 3 饱和对照（固定时刻表 + 高频巡检）：`runs/upgrade3_homer_20261204/`

### 3. 环境与运行避坑指南（重要技术细节）

1. **`PYTHONPATH` 必设项（解决 `No module named 'flow_matching'`）**：  
   离散流依赖库位于本地 `.deps/discrete_flow`（LG-VAE 位于 `.deps/lg_vae`），直接裸跑 `.venv/bin/python` 会找不到 `flow_matching`。运行任何脚本或单测时请带上：
   ```bash
   export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/.deps/lg_vae:$PWD/.deps/discrete_flow:$PWD/tests"
   .venv/bin/pytest tests/test_homer_closed_loop.py tests/test_active_search.py tests/test_blind_routine_flow.py -q
   ```
2. **HPC 登录节点红线**：  
   绝不在登录节点（`xpszlogin1` / `xpszlogin2`）上运行 GPU 训练或全量推理；`run_bridge_*.py` 与 `run_upgrade3_homer.py` 均内置了 `SLURM_JOB_ID` + GPU 计算节点校验锁。短时单卡实验提交至 `gordonboateng_fyp` 账户、`gpudebug` QoS（分区可写 `--partition=gpu4090,gpu3090,gpudebug`，注意 `gpu3090n[1-5]` 有 `MaxCPUsPerNode=28` 上限，`--cpus-per-task=2` 最易快速调度）。

---

## 四、本地电脑接手后的下一步行动建议（给本地 Antigravity 客户端的指令模板）

在你的个人电脑上打开终端拉取最新代码后：

```bash
git checkout joint-location-flow
git pull origin joint-location-flow
```

你可以直接把下面这段话发给你电脑上的 Antigravity 客户端，让它无缝接手你的海报或论文制作：

> “请先完整阅读仓库里的 `docs/PROJECT_HANDOFF.md`、`docs/POSTER_AND_PAPER_GUIDE.md` 和 `README.md`，严格遵守其中的统一模型命名口径（主方法唯一命名为 `Selective Routine Flow (SRF, Ours)`，区分公开 Reset、盲变点 `SRF-Blind` 与外部 `HOMER+` 三套协议，不把 `SRF w/ AR Variant` 误作外部基线）。然后读取 `results/` 下的对应 `.json` 汇总数据，结合我本地的海报/论文草稿帮我生成高清配色科研图表与排版内容。”
