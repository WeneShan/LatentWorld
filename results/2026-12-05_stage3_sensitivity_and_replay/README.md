# Stage 3：公开拓扑边权敏感性扫描、无头二维机理矢量图与 VirtualHome 3D 回放包

本目录归档单轨顶会路线（`IROS 2027` / `IEEE RA-L`）**Stage 3 公开空间拓扑敏感性、无挑图机理可视化与本地 VirtualHome 3D 回放数据包**（Slurm Job `3296283`，节点 `gpu3090n6` RTX 3090）。

实验严格冻结并逐回合核验 [Stage 1 `HOMER+` 原生闭柜](../2026-12-05_interactive_srf_voi/README.md)（源清单 SHA-256 `c54673358a622b893308d6746c98a580d97d0cc431ce11d19261dd86a6fdb8e2`）与 [Stage 2 `Benchmark 2` 校准测试集](../2026-12-05_stage2_calibrated_voi/README.md)（`7900000..7900191` 全新 `192` 测试户，源清单 SHA-256 `01f18136efbad8e4633b36362a7a48b13a9bd0e90b5edff0b2ee423c46fa40e8`），在不重新训练任何模型、也不随尺度重新拟合停问阈值（全部阈值仅在名义地图 $s=1.0$ 验证集锁定后原样迁移）的前提下，仅缩放走廊枢纽至各房间中心的跨房边权 $d(\text{hub}, \text{center}_r) = 3.5 \cdot s\text{ m}$（$s \in \{0.5, 0.75, 1.0, 1.25, 1.5\}$，房内边权、地面 `0 m` 边、`CLOSE` 邻近边与单次检查 `1` eq-m 恒定不变），重跑完整闭环重规划与 `10,000` 次配对簇 bootstrap。

---

## 一、五档跨房边权敏感性主表（逐点配对 95% CI）

- **`b2`**：`192` 个测试户（按 `linked / mixed / independent` 分层对家庭簇重采样）；
- **`homer`（`native_closed`）**：`30` 个独立留出家庭测试日（按 `HouseholdA/B/C` 分层对测试日簇重采样）；
- 同问率对比（`Entropy minus VoI walk`）在每次配对 bootstrap 重采样内独立重新线性插值，统计口径为**物理行走米数差**（正值表示 `MC Joint-VoI` 比同信念 `SLaTe-PRO` 边际熵少走路，不替代含问费总净收益）。

| 基准 | 跨房尺度 $s$ | 禁问纯导航增益 $G_{\text{nav}}$ (eq-m) | 校准付费净收益 $c=1$ (eq-m) | 校准付费净收益 $c=6$ (eq-m) | `25%` 同问率熵减 $-$ VoI 行走 (m) | `50%` 同问率熵减 $-$ VoI 行走 (m) |
|---|---:|---:|---:|---:|---:|---:|
| **`b2`** | `0.50` | **`+5.410 [+4.808, +6.007]`** | **`+4.862 [+4.469, +5.261]`** | `+0.300 [-0.058, +0.665]` | **`+0.431 [+0.281, +0.579]`** | **`+0.875 [+0.677, +1.076]`** |
| **`b2`** | `0.75` | **`+5.651 [+4.982, +6.316]`** | **`+4.768 [+4.384, +5.163]`** | `+0.161 [-0.189, +0.511]` | **`+0.432 [+0.250, +0.610]`** | **`+0.763 [+0.528, +0.989]`** |
| **`b2`** | `1.00` | **`+6.131 [+5.485, +6.785]`** | **`+4.734 [+4.280, +5.196]`** | `-0.124 [-0.500, +0.263]` | **`+0.362 [+0.182, +0.544]`** | **`+0.559 [+0.329, +0.792]`** |
| **`b2`** | `1.25` | **`+6.360 [+5.620, +7.085]`** | **`+4.961 [+4.414, +5.538]`** | `+0.300 [-0.142, +0.751]` | **`+0.433 [+0.242, +0.625]`** | **`+0.714 [+0.437, +0.986]`** |
| **`b2`** | `1.50` | **`+6.452 [+5.760, +7.146]`** | **`+5.303 [+4.772, +5.831]`** | `+0.439 [-0.011, +0.904]` | **`+0.412 [+0.172, +0.647]`** | **`+0.548 [+0.251, +0.833]`** |
| **`homer`** | `0.50` | `-0.010 [-0.051, +0.029]` | **`+0.562 [+0.330, +0.862]`** | `-0.013 [-0.026, -0.002]` | **`+0.282 [+0.171, +0.401]`** | **`+0.136 [+0.009, +0.255]`** |
| **`homer`** | `0.75` | `-0.006 [-0.044, +0.033]` | **`+0.608 [+0.342, +0.944]`** | `-0.002 [-0.019, +0.015]` | **`+0.320 [+0.201, +0.443]`** | **`+0.180 [+0.041, +0.312]`** |
| **`homer`** | `1.00` | `-0.011 [-0.044, +0.023]` | **`+0.645 [+0.352, +1.009]`** | `-0.035 [-0.074, -0.005]` | **`+0.330 [+0.200, +0.453]`** | **`+0.186 [+0.039, +0.329]`** |
| **`homer`** | `1.25` | `-0.019 [-0.070, +0.029]` | **`+0.691 [+0.372, +1.079]`** | `-0.052 [-0.112, -0.002]` | **`+0.344 [+0.206, +0.463]`** | **`+0.201 [+0.059, +0.336]`** |
| **`homer`** | `1.50` | `-0.007 [-0.056, +0.041]` | **`+0.703 [+0.382, +1.107]`** | `-0.054 [-0.102, -0.007]` | **`+0.330 [+0.201, +0.454]`** | **`+0.209 [+0.060, +0.355]`** |

### 核心结论
1. **跨拓扑尺度的制度稳健性**：
   - **`Benchmark 2`**：禁问纯导航优势 $G_{\text{nav}}$ 的点估计从 $s=0.5$ 的 **`+5.410` eq-m** 单调扩大至 $s=1.5$ 的 **`+6.452` eq-m**（五档逐点 CI 全正）；低问价 $c=1$ 的校准净收益在全部五档均为 **`+4.734 ~ +5.303` eq-m**（先微降后回升），而高问价 $c=6$ 在五档下逐点 CI 全部跨零（即使在 $s=1.5$ 扩大跨房成本后为 `+0.439 [-0.011, +0.904]`），印证 Stage 2 的盈亏边界并非单一 `3.5 m` 参数巧合。
   - **`HOMER+ native_closed`**：全集禁问 $G_{\text{nav}}$ 在五档均跨零（强静态先验饱和），低问价 $c=1$ 净收益点估计从 **`+0.562` 单调升至 `+0.703` eq-m**（五档全正），而 $c=6$ 因先验余量仅约 `1.22 m` 在四档呈微弱负净值、一档跨零。
   - **路径感知 `MC Joint-VoI` vs 同信念边际熵**：在两个基准 × 五档跨房边权 × 两档同问率（`25%` 与 `50%`）共 **20 个评估格**中，逐点 95% CI **100% 为正**（`B2` 省走 `0.362–0.875 m`，`HOMER+` 省走 `0.136–0.344 m`），证明路径感知选问的几何优势对走廊跨房尺度不敏感。

---

## 二、预注册无挑图二维机理图件（`Schematic Public-Topology Coordinates`）

所有二维图件显式标明 **`Schematic Public-Topology Coordinates`**（公开房间包含与节点序示意图，非三维 CAD 平面），且逐帧成本台账严格等于扫描总成本：
1. **[`stage3_b2_case.pdf`](stage3_b2_case.pdf) / [`.svg`](stage3_b2_case.svg) / [`.png`](stage3_b2_case.png)**：
   - 预注册规则自动选出中位典型家庭 `house=7900033, step=30, seed=42`（`linked/redraw`，家庭均值差距 `21.17` eq-m 恰等于 63 个合格户的中位数 `21.17` eq-m）：展示首访 `site 3` 扑空后，`Joint` 后验将全部联动物体同步迁出旧分布、以 `113.25` eq-m 找齐，而同边际 `Shuffled` 保持其余 5 物边际不变、耗时 `119.75` eq-m。
2. **[`stage3_homer_case.pdf`](stage3_homer_case.pdf) / [`.svg`](stage3_homer_case.svg) / [`.png`](stage3_homer_case.png)**：
   - 预注册规则按最小 `(household, day, episode_id)` 选出高置信不提问边界案例 `HouseholdA, day=0, episode=11, step=21, seed=42`（初始平均边际 Top-1 置信度 **`98.7%`** $\ge$ 验证集 $Q_{75}=97.6\%$，`raw VoI c=6` 零提问，`30.25` eq-m 4 站找齐），直观阐明高先验确定性下的理性静默边界。
3. **[`stage3_overview_figure.pdf`](stage3_overview_figure.pdf) / [`.svg`](stage3_overview_figure.svg) / [`.png`](stage3_overview_figure.png)**：双基准上下拼版矢量总览图。

---

## 三、本地 Windows VirtualHome 3D 一键回放与三维坐标导出包（[`vh_3d_replay/`](vh_3d_replay/README.md)）

详见 [`vh_3d_replay/README.md`](vh_3d_replay/README.md)。每个案例目录均按 `HOMER+` 官方 `process_data.py:293-299` 规则将测试时刻原生图与 `CustomScene2_graph.json` 合并为完整 `init_graph.json`（对应 `TestScene2` / `comm.reset(1)`），并生成无 `<char0>` 前缀的 `VirtualHome v1.0.0 (SynVid.exe)` 原生指令脚本（`actions_srf.txt`、`actions_baseline.txt`、`actions_srf_shuffled.txt`、`actions_ecrom_hmm.txt`）：
- **[`vh_3d_replay/upgrade3_case_study/`](vh_3d_replay/upgrade3_case_study/vh_bundle_manifest.json)**（推荐首选 3D Teaser / 分屏对比视频）：对应 `upgrade3_case_study_episode.json`（`HouseholdA, day=4, step=96, 22:00`），`SRF` 全程在餐厅内 4 站找齐（**`13.75 m`**），而同边际 `Baseline (SRF-Shuffled)` 在冰箱后跨房间远赴书房 `bookshelf (275)` 扑空再折返餐厅 `bookshelf (124)`（**`31.25 m`，多走 `17.50 m`**）；
- **[`vh_3d_replay/active_cross_room/`](vh_3d_replay/active_cross_room/vh_bundle_manifest.json)**（描述性极值案例）：Stage 3 `native_closed` 活跃位移跨房合格回合中省路最大值（`HouseholdA, day=5, step=63, episode=105, seed=42`，`SRF 36.25` vs `Baseline 40.75` eq-m，省走 `3.50 m` + 1 次检查）；
- **[`vh_3d_replay/representative/`](vh_3d_replay/representative/vh_bundle_manifest.json)**：对应上方 `stage3_homer_case` 高置信边界案例（`HouseholdA, day=0, step=21, episode=11`）；
- **[`vh_3d_replay/public_receptacles_manifest.json`](vh_3d_replay/public_receptacles_manifest.json)**：`HouseholdA/B/C` 全部 31 处公开承载家具的 `node_id / class_name / room` 索引，供本地 `comm.environment_graph()` 一键导出真实三维 `bounding_box (x, y, z)`。
