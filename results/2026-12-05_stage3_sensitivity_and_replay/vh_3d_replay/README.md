# VirtualHome v1.0.0 (`SynVid.exe`) 本地 Windows 3D 回放与三维坐标导出包

本目录由集群离线验证生成，专为本地 Windows `VirtualHome v1.0.0 (SynVid.exe)` 无弹窗 GPU 渲染与真实三维坐标导出设计：
- **场景号严格对齐**：`HOMER+`（`HouseholdA/B/C`）全部基于 `TestScene2` / `CustomScene2`，在 Python API 中对应 **`comm.reset(1)`**（0-indexed `scene_id = 1`）。
- **`init_graph.json` 完整合并**：严格按 `HOMER_PLUS/process_data.py:293-299` 规则，将该留出测试步的原生动态图与 `GT-RAIL/rail_tasksim (homer)` 的 `CustomScene2_graph.json` 静态节点及边合并，可直接传入 `comm.expand_scene(init_graph)`。
- **`VirtualHome v1.0.0` 原生指令格式（无 `<char0>` 前缀）**：所有 `actions_*.txt` 均为 `[ACTION] <class_name> (node_id)` 原生行（如 `[WALK] <cupboard> (117)`、`[OPEN] <fridge> (1006)`、`[FIND] <food_chicken> (1089)`），调用 `comm.render_script(..., find_solution=False)` 时会精确绑定括号内的 `node_id`。

---

## 一、三个开箱即用回放案例目录

| 子目录 | 来源回合 | `actions_srf.txt` | `actions_baseline.txt` (`SRF-Shuffled`) | 视觉看点与用途 |
|---|---|---:|---:|---|
| **`upgrade3_case_study/`**（**首选推荐**） | `HouseholdA`, Test Day `4`, Step `96` (`22:00`, 对应 `upgrade3_case_study_episode.json`) | **`13.75 m`**（4 站全在 `dining_room`：`117 → 120 → 1006 → 124`） | **`31.25 m`**（5 站：查完 `1006` 后跨屋跑去 `home_office` 的 `bookshelf#275` 扑空，再跑回 `dining_room` 的 `bookshelf#124`，**多走 `17.50 m`**） | **3D 顶拍 Teaser + 左右分屏对比视频最佳素材**（跨房间往返对比极其直观） |
| **`active_cross_room/`** | `HouseholdA`, Test Day `5`, Step `63`, Episode `105`, Seed `42`（Stage 3 `native_closed` 活跃跨房最大省路回合，描述性极值） | `36.25 eq-m`（7 站，行走 `29.25 m`） | `40.75 eq-m`（8 站，多查 `table#114`，行走 `32.75 m`） | Stage 3 `native_closed` 跨房交互开柜（`filing_cabinet#200`, `fridge#1006`, `stove#1002`）实景演示 |
| **`representative/`** | `HouseholdA`, Test Day `0`, Step `21`, Episode `11`, Seed `42`（Stage 3 预注册高置信零提问边界回合，`Top-1 = 98.7%`） | `30.25 eq-m`（4 站） | `30.25 eq-m`（4 站） | 对应论文 `stage3_homer_case.pdf` 的高确定性理性静默边界 |

每个子目录下均包含：
- `init_graph.json`
- `actions_srf.txt`
- `actions_baseline.txt`（与 `actions_srf_shuffled.txt` 逐字节一致，直接对齐 `--actions-baseline` 参数）
- `actions_srf_shuffled.txt`
- `actions_ecrom_hmm.txt`
- `vh_bundle_manifest.json`（含 `scene_id=1`、各站 `node_id`、房间归属、开柜状态、命中物品与 SHA-256 校验和）

---

## 二、本地 Windows PowerShell 一键运行命令

1. 启动 `VirtualHome v1.0.0` 无弹窗 GPU 渲染服务：
```powershell
Start-Process -FilePath ".\SynVid.exe" -ArgumentList "-batchmode -http-port=8080"
```

2. 直接渲染首选跨房对比案例 `upgrade3_case_study`（省路 `17.50 m`）：
```powershell
$CASE = "results\2026-12-05_stage3_sensitivity_and_replay\vh_3d_replay\upgrade3_case_study"
python render_vh3d_demo.py `
  --init-graph "$CASE\init_graph.json" `
  --actions-srf "$CASE\actions_srf.txt" `
  --actions-baseline "$CASE\actions_baseline.txt" `
  --out-dir "vh3d_demo_out\upgrade3_case_study"
```

3. 渲染 Stage 3 `native_closed` 活跃跨房案例 `active_cross_room`：
```powershell
$CASE = "results\2026-12-05_stage3_sensitivity_and_replay\vh_3d_replay\active_cross_room"
python render_vh3d_demo.py `
  --init-graph "$CASE\init_graph.json" `
  --actions-srf "$CASE\actions_srf.txt" `
  --actions-baseline "$CASE\actions_baseline.txt" `
  --out-dir "vh3d_demo_out\active_cross_room"
```

---

## 三、真实三维家具坐标导出索引

同目录下的 [`public_receptacles_manifest.json`](public_receptacles_manifest.json) 已列出 `HouseholdA / HouseholdB / HouseholdC` 全部 **31 处公开承载容器**的精确 `site_index`、`node_id`、`class_name` 与所属 `room`（所有 31 个静态节点均存在于 `scene_id = 1` 的 `init_graph.json` 中）。本地脚本在执行 `comm.reset(1)` + `comm.expand_scene(init_graph)` 后调用 `ok, env_graph = comm.environment_graph()`，按 `node_id` 提取 `bounding_box`（`center: [x, y, z]`, `size: [dx, dy, dz]`）即可一键导出真实三维坐标 JSON。
