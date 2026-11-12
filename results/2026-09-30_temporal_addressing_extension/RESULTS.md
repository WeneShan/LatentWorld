# 时间寻址诊断

状态：quality_gate_failed；停止阶段：bottleneck_observed_at

固定原 64 条受控训练 episode；128×512 slots。以下不是测试集泛化或 SGM benchmark 结果。

| 阶段 | 状态 | Current | Last seen known/unknown | 早期时刻 | 最近时刻 | 已见对象缺席时刻 | 从未见过 | 时间对同时正确 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| direct_observed_at_probe | completed / task fail | 100.00% | 100.00%/100.00% | 68.29% | 95.15% | 79.44% | 100.00% | 17.50% |
| direct_observed_at | completed | 100.00% | 100.00%/100.00% | 100.00% | 100.00% | 96.11% | 100.00% | 100.00% |
| bottleneck_observed_at | quality_gate_failed | 100.00% | 100.00%/100.00% | 60.98% | 94.17% | 97.78% | 100.00% | 75.00% |
| temporal_changed | not_started | — | —/— | — | — | — | — | — |

旧配方 direct probe 只去除 Bottleneck，保留原特征和损失。其已完成的失败可进入 direct 修复，不能授权压缩。
direct 修复共享 observation/query Fourier 时间编码，并在同一记忆上联合监督旧/新时刻；已知/未知平衡。
所有时间分组、时间对及 24 种 ID 重命名后的时间检索均要求 ≥95%；保留 current ≥98%、候选排列一致性 ≥99% 等原检查。
只有 repaired direct 通过才能训练 Bottleneck；压缩后通过才训练 changed。全程不启动 Flow。
旧 compressed checkpoint 的早期时刻结果见 archived_temporal.json。历史训练路径不同，单次得分差不能证明旧事实已被不可逆抹除。
受控验收通过仍需真实轨迹 Teacher 验收，才可作为 Flow target。

direct_observed_at_probe：全 24 种 ID 重命名，13824/13824 个历史问题；known_latest_time=94.13%；known_earlier_time=68.50%；unknown_time_for_seen_object=82.45%；object_never_seen=100.00%；temporal_pair=7.29%。

direct_observed_at_probe 未通过：observed_at/unknown, observed_at/known, temporal/known_earlier_time, temporal/unknown_time_for_seen_object, temporal/temporal_pair, temporal_location_ids

direct_observed_at：全 24 种 ID 重命名，13824/13824 个历史问题；known_latest_time=99.60%；known_earlier_time=100.00%；unknown_time_for_seen_object=95.19%；object_never_seen=100.00%；temporal_pair=97.92%。

bottleneck_observed_at：全 24 种 ID 重命名，13824/13824 个历史问题；known_latest_time=93.00%；known_earlier_time=60.37%；unknown_time_for_seen_object=96.39%；object_never_seen=100.00%；temporal_pair=70.21%。

bottleneck_observed_at 未通过：observed_at/known, retain/observed_at/known, temporal/known_latest_time, temporal/known_earlier_time, temporal/temporal_pair, temporal_retain/known_latest_time, temporal_retain/known_earlier_time, temporal_retain/temporal_pair, temporal_location_ids

bottleneck_observed_at: quality_gate_failed, exit 2; downstream stages were not launched
