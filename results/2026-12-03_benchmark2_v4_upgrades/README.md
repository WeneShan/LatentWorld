# Benchmark 2 V4 深度强化实验归档（升级 1 + 升级 2）

本目录归档了针对论文评审潜在核心质疑完成的两大组强化实验（所有实验均在 Benchmark 2 保留测试集 192 户或全新 OOD 288 户上、3 seeds `[41, 42, 43]` 完成，严格遵循仅公开观测约束）：

## 1. 升级 1：最强缺失基线 + 无监督隐藏边检测 AUROC/AUPRC + 192 户配对统计检验

- 完整报告：[upgrade1_chow_liu_and_edge_audit.md](upgrade1_chow_liu_and_edge_audit.md) | [upgrade1_nepgcn_b2_test.md](upgrade1_nepgcn_b2_test.md) | 锁定超参：[chow_liu_locked.json](chow_liu_locked.json) | 详细指标：[upgrade1_edge_audit.json](upgrade1_edge_audit.json)
- **核心结论**：
  1. **Online Smoothed Chow-Liu Forest**（验证集调优至 `alpha=0.15, mi_thresh=0.05, beta=1.5`，192 户测试 Brier `0.9218` / FA `15.56%`，大幅强于 `bayesian 0.9687 / 12.34%`）仍被 V4 全方位显著拉开：`v4_flow - chow_liu` 6-Cell Brier **`-0.0304 ± 0.0087`**、FA **`+4.85% ± 1.49%`**、Checks **`-0.53 ± 0.13`**、NLL **`-0.9927 ± 0.1892`**；`v4_ar - chow_liu` Brier **`-0.0313 ± 0.0084`**、FA **`+4.94% ± 1.47%`**。
  2. **V4 Shuffled-Marginal Control**（保留与 V4 100% 相同的单物品边际分布，仅跨样本打乱以消除联合耦合）：`v4_flow - v4_flow_shuffled` Brier **`-0.0249 ± 0.0071`**、FA **`+3.50% ± 1.06%`**、Checks **`-1.57 ± 0.23`**、NLL **`-2.1407 ± 0.3194`**，直接证明 V4 的收益来自**真实多物体联合结构**而非仅仅单物品边际更准。
  3. **官方 SGM `NEP-GCN`**（Benchmark 2 192 户，3 seeds）：6-Cell Brier **`0.9751`** / FA **`9.45%`** / Checks `12.28` / Hit@4 `17.96%` / NLL `9.987`；V4 将整体找齐率提升超过 **2.15×**（`20.50%` vs `9.45%`）。
  4. **64 户 `mixed` 家庭内严格无监督隐藏边检测（零边标签监督）**：
     - V2 `gated_pair_flow`：`0.4947` AUROC（随机）
     - `chow_liu_MI`：`0.5833` AUROC（`t=59/60`：`0.7194`）
     - V3b：`0.6397` → V3d：`0.6743` → **`v4_flow`：`0.6888`**（`t=59/60`：**`0.7984 / 0.8515`**）→ **`v4_ar`：`0.6967`**（`t=59/60`：**`0.8194 / 0.8679`**，全测试集 `0.8522 / 0.8638`）。

## 2. 升级 2A：冻结权重 OOD 压力测试（零重训 · 3 组 × 96 户 = 288 户）

- 完整报告：[upgrade2a_ood_stress_tests.md](upgrade2a_ood_stress_tests.md) | JSON 汇总：[slow_r005](ood_slow_r005_summary.json) / [fast_r040](ood_fast_r040_summary.json) / [noisy_couple_080](ood_noisy_couple_080_summary.json)
- 所有神经模型仅在 `r = 0.20, p_follow = 1.0` 上训练并冻结权重，在 3 个失配场景下（仍假设 `r = 0.20`）全部取得 **#1**：
  - **`slow_r005`**（`r_true=0.05`）：`v4_flow` Brier **`0.7723`** / FA **`35.62%`** / Hit@4 **`47.42%`** / NLL **`6.164`**（大幅领先 `chow_liu 0.8048 / 28.98%` 与 `bayesian 0.9202 / 32.07%`）。
  - **`fast_r040`**（`r_true=0.40`）：`v4_ar` Brier **`0.9341`** / FA **`13.82%`**，`v4_flow` `0.9378 / 13.59%`（领先 `chow_liu 0.9721 / 9.68%` 与 `bayesian 0.9922 / 5.15%` 近 3 倍）。
  - **`noisy_couple_080`**（`p_follow=0.80`，20% 概率打破耦合）：`v4_ar` Brier **`0.9515`** / FA **`12.09%`**、`v4_flow` **`0.9532 / 12.24%`** 依然稳赢 `bayesian`（`0.9737 / 10.56%`），而 `chow_liu_forest` 直接崩盘跌破 `bayesian`（`0.9774 / 8.30%`）。

## 3. 升级 2B：V4 机制隔离消融（192 户 · 3 Seeds · 严格同预算 4k Updates）

- 完整报告：[upgrade2b_v4_mechanism_ablations.md](upgrade2b_v4_mechanism_ablations.md)
- 在 Flow 与 AR 两条线完全对称地独立消融 3 个核心设计，清晰分离了学习门控与前置门控的核心增益，以及解码期软消息在强耦合 Brier 与采样 NLL 之间的精细取舍：
  - **去掉学习门控（`v4_no_gate`）**：降幅最大（Flow Brier `0.8914 → 0.8997`, FA `20.41% → 19.26%`, Hit@4 `35.15% → 32.54%`, NLL `+0.316`；AR Brier `0.8904 → 0.9022`, FA `20.50% → 19.81%`, Hit@4 `35.45% → 32.49%`, NLL `+0.443`）。
  - **去掉多跳置信传播（`v4_no_bp`）**：`linked_ord` 多物体链式推理显著恶化（Flow `0.5283 → 0.5582` [+0.030], AR `0.5383 → 0.5556` [+0.017]），整体 Brier 与 Found-All 双降。
  - **门控后置（`v4_post_gate`，先全局融合再门控）**：既损害联合预测与校准（Flow NLL `+0.074`，AR Brier `+0.0047` / Hit@4 `-1.61%`），又大幅削弱 `mixed` 无监督边发现能力（AUROC Flow `0.6888 → 0.6591` [-0.030], AR `0.6967 → 0.6462` [-0.051]）。
