# Benchmark 2 提纯与决策升级归档（事项 A：主动联合搜索 + 事项 B：无重置提示极简模型与隐式变点推断）

本目录归档了在升级 2 与升级 3 之间完成的两项核心方法与设定升级（均在 192 个保留测试家庭、3 seeds `[41, 42, 43]`、每查询 1,024 采样下严格评估）：

## 1. 事项 A：同张量严格边际对照 + 带预算交互找齐率 `FA@b` + 一步期望检查主动前瞻

- 完整报告：[bridge_a_active_search_report.md](bridge_a_active_search_report.md) | 锁定超参：[active_search_locked.json](active_search_locked.json) | 汇总数据：[bridge_a_summary.json](bridge_a_summary.json)
- **核心发现**：
  1. **严格同张量置换对照（100% 相同单物体直方图）下的预算找齐率鸿沟**：
     - 相比同一批 1,024 抽逐列置换的 `v4_ar_shuffled`，保留联合结构的 `v4_ar` 在 192 户配对检验中平均少查 **`1.76 ± 0.25` 次**，`FA@8` 提升 **`+10.8% ± 2.3%`**（`40.9%` vs `30.1%`），`FA@10` 提升 **`+15.6% ± 2.6%`**（`57.7%` vs `42.1%`），`FA@12` 提升 **`+16.9% ± 2.6%`**（`71.6%` vs `54.7%`）。
     - 在 `mixed_ordinary` 上，`FA@10` 从打乱版的 `74.7%` 提升至 **`81.6%`（`+6.9%`）**，`FA@12`（`v4_flow active`）达 **`92.0%` vs `86.6%`**；在 `mixed_redraw` 上 `FA@10` 从 `7.5%` 跃升至 **`32.3%–34.0%`**。
  2. **主动诊断式枢纽探测（Active Hub Probing）自发涌现**：
     - 在 `mixed` 家庭（4 耦合 + 2 独立，随机盲选耦合物体基准为 `66.7%`），单物体模型与打乱对照在 `active` 下第一步选耦合物体比例为 `66.8%–67.3%`（等同随机）；
     - `v4_ar (active)` 在 `mixed_redraw` 下第一步有 **`89.4%`** 的概率主动优先探测耦合物体（相比 `raw_greedy` 的 `63.9%` 提升 **`+25.5` 个百分点**），以优先消解整组不确定性。
  3. **客观边界**：等成本（每次检查代价 = 1）且必须找齐全部 6 物体时，因 2 个独立物体的期望检查开销恒定，`active` 与 `raw_greedy` 总体平均检查次数基本持平（`10.30` vs `10.28`）；粒子耗尽回退至单物体边际先验使 `independent_ordinary` 检查次数从 `9.94` 降至 `9.68`（相对 `shuffled` 剩余 `+0.20 ~ +0.23` 次微小差距）。

## 2. 事项 B：拔掉公开 `reset` 与硬编码 `r=0.20` 拐杖 —— 极简模型 `CleanSelectiveForecaster` 与隐式多物体变点推断

- 完整报告：[bridge_b_blind_changepoint_report.md](bridge_b_blind_changepoint_report.md) | 盲基线锁定：[blind_baselines_locked.json](blind_baselines_locked.json) | 汇总数据：[bridge_b_summary.json](bridge_b_summary.json)
- **核心设计（做减法 + 拔拐杖）**：
  - 完全移除历史与当前步的 `reset` 输入、完全移除真实 `r=0.20` 与软教师蒸馏、移除训练阶段对重置时刻表的过采样（采用时间轴均匀盲采样）；
  - 架构精简为：无重置 cuDNN `nn.GRU` 情景编码器 + 单标量可学习切换率 $\hat{r}=\sigma(\theta_r)$ + 6 维极简局部门控（配轻量稀疏正则 $0.02 \|G\|_1$）+ 干净硬配对势（移除解码期阻尼软消息）。
- **核心结果**：
  1. **自主学出理论真实边缘切换率**：3 个随机种子从初值 `0.25` 一致收敛至 **`hazard = 0.283 ~ 0.288`**，精准吻合盲设定下的理论无偏边缘重采样率 $\frac{54}{60}\times 0.20 + \frac{6}{60}\times 1.00 = \mathbf{0.280}$。
  2. **无提示预测与搜索全面击败同编码器 `Vanilla Blind-Flow / AR`、验证调优 `Blind-Chow-Liu` 与 `Blind-Bayesian`**：
     - **对比真正同编码器的无门控基线（2×2 对照）**：
       - Flow 线：`vanilla_blind_flow`（6-Cell Brier `0.9755`, Ord-3 `0.8696`, FA@6 `16.49%`, FA@8 `35.56%`, Checks `10.97`, Mixed `|K*K|` AUROC `0.6230`）→ **`clean_flow (Ours-Flow)`**（6-Cell Brier **`0.9369`** [`-0.0386`], Ord-3 **`0.8453`**, FA@6 **`19.85%`**, FA@8 **`38.40%`**, Checks **`10.79`**, Mixed `|g*R|` AUROC **`0.7717`**）。
       - AR 线：`vanilla_blind_ar`（6-Cell Brier `0.9550`, Ord-3 `0.8797`, FA@6 `15.89%`, FA@8 `33.04%`, Checks `11.44`, Mixed `|K*K|` AUROC `0.5954`）→ **`clean_ar (Ours-AR)`**（6-Cell Brier **`0.9361`** [`-0.0190`], Ord-3 **`0.8287`**, FA@6 **`20.17%`**, FA@8 **`38.89%`**, Checks **`10.82`** [`-0.62` 次], Mixed `|g*R|` AUROC **`0.7705`**）。
     - **对比经典概率图与单物体滤波**：显著优于 `blind_chow_liu`（`0.9496 / 0.8725`, Checks `11.62`）与 `blind_bayesian`（`0.9741 / 0.9194`, Checks `12.02`）；`clean_ar (active)` 在 `independent_ordinary` 上相对打乱版的额外检查压缩至仅 `+0.19` 次。
  3. **64 户 `mixed` 内部隐藏边恢复创全项目新高**：`clean_flow (|g*R|)` 达 **`0.7717 AUROC / 0.7397 AUPRC`**，`clean_ar (|g*R|)` 达 **`0.7705 AUROC / 0.7430 AUPRC`**（大幅超越 `blind_chow_liu` 的 `0.5830 / 0.5415`，甚至超越带公开 `reset` 拐杖的完整 V4 `0.7292 / 0.6546`）。
  4. **隐式多物体变点推断（Implicit Changepoint Inference）**：在未通知发生重置的 `linked_redraw` 步，约 76% 回合机器人首检老位置扑空（`first_hit == False`）：
     - 单次扑空后，`blind_bayesian` 与同边际 `shuffled` 对其余物体的信念几乎不动（TV 偏移 `0.034 ~ 0.043`），后续需 `16.49 ~ 16.59` 次检查，**`FA@8 = 0.0% ~ 0.2%`，`FA@10 = 0.7% ~ 1.6%`**；`blind_chow_liu` 也需 `15.63` 次（`FA@8 = 1.8%`, `FA@10 = 6.6%`）；
     - `clean_ar` / `clean_flow` 在单次扑空瞬间即触发其余物体 **`0.463 / 0.424` 的大幅信念迁移**，平均检查骤降至 **`12.09 / 12.15` 次**，**`FA@8` 跃升至 `27.7%`，`FA@10` 跃升至 `45.2%`**（约为 `blind_chow_liu` 的 **7 倍**、`blind_bayesian` 的 **65 倍**）。
