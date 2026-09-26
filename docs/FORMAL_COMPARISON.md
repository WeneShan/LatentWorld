# LatentWorld 与 SGM 正式运行

本轮只包含 LatentWorld Flow 和原始 SGM＋NEP-HEAT。固定 seed=0；使用 `pilot_v1` 的 100/20/100 条训练、验证、测试轨迹，各 100 步。GLM 权重在 `/gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k`，ELF/T5 保持既有位置。

## 预算与产物

`configs/flow_formal.json` 固定 Teacher 2,000、Student 单步蒸馏 4,000、rollout 2,500 次更新；rollout 每次 4 步，完整覆盖一次训练场景。SGM 按原入口训练 25 epochs。每 500 次更新和阶段结束时验证全部 20 条验证轨迹；Teacher 验证 0/50/100 前缀，Student 连续写入自己的记忆。最终选取各阶段验证最优检查点。

Teacher 缓存仅含 train/val 的 12,120 个前缀。两种方法都在完整 100 条测试轨迹上进行固定观测、在线位置预测、对象搜索。场景置信区间写入 `comparison/RESULTS_zh.md`；它不表示不同训练种子间的方差。

每轮目录含 `run.json`（不可混用的配置、数据、源码、模型和环境身份）、`pipeline.json`（阶段/尝试/续交 Job ID）、`preflight/status.json`、`logs/`、`slurm/`、三阶段检查点、`comparison/`、`online.pt`、`training_curves.png` 和 `RUN_SUMMARY_zh.md`。缓存和 SGM 预处理数据按同一 run_id 保存到 `dataset/latentworld`。

## 独立提交

先重新检查 Slurm Account/QoS、分区和运行中作业。默认账号 `gordonboateng_fyp`、QoS `1gpu`；每个作业 1 GPU、1 CPU、64GB RAM。分区依照当前调度试算选择；相同时优先 4090。不会停止已有 Jupyter，会由调度器遵守单 GPU 配额。

创建一次新的运行目录（不要复用历史输出名）：

```bash
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
source scripts/activate.sh
task_run="$PWD/runs/flow_main_$(date +%Y%m%d_%H%M%S)_seed0"
python - "$task_run" <<'PY'
import sys
from latentworld.common import DATA, ROOT
from latentworld.main_comparison import initialize_run
initialize_run(sys.argv[1], DATA / 'trajectories/pilot_v1', ROOT / 'configs/flow_formal.json')
PY
```

以下以提交时选定 `gpu3090` 为例。预检需要 1 小时，正式作业每段 24 小时：

```bash
bash -n scripts/run_main_comparison.slurm
preflight_job=$(sbatch --parsable --partition=gpu3090 --time=01:00:00 --job-name=lw-preflight \
  --output="$task_run/slurm/preflight-%j.out" --error="$task_run/slurm/preflight-%j.err" \
  scripts/run_main_comparison.slurm --stage preflight --run-dir "$task_run")
preflight_job=${preflight_job%%;*}
sbatch --parsable --partition=gpu3090 --time=24:00:00 --dependency="afterok:$preflight_job" \
  --output="$task_run/slurm/main-%j.out" --error="$task_run/slurm/main-%j.err" \
  scripts/run_main_comparison.slurm --stage run --run-dir "$task_run" --auto-resubmit
```

记录实际 Job ID、`squeue/scontrol` 状态；运行后检查日志，结束后用 `sacct`、阶段状态和产物验证。`sbatch --test-only` 给出的编号与时间不是已提交作业或开始保证。

## 恢复与失败

每阶段在子进程中运行，完成后释放模型内存。退出码为零但状态为 `time_limit` 时，后续阶段仍不能启动。训练更新数、最优检查点、缓存场景/前缀数都必须符合本轮配置。

到期前至少留 30 分钟保存；验证中断也会保存待完成验证标记，下次先完成验证，再做下一次更新。评估只提交完整场景的结果，恢复时校验权重/数据/种子，跳过完成场景并重跑中断场景。

只有限时中断且本次作业产生了进度，`--auto-resubmit` 才会在同一账号/QoS/分区续交同一运行。CUDA OOM、非有限值、程序错误、身份不一致或无进度时停止自动续交，保留日志。手工恢复正式阶段使用 `--stage run --run-dir PATH --resume --auto-resubmit`。预检失败后修复并新建运行；正式作业不会绕过失败的预检。

SGM 的上游训练器不支持中途恢复。完成阶段有产物哈希记录；中断阶段下次使用新的 `attempt_NNN` 目录重新执行，保留之前文件。源码、依赖或模型清单在排队期间发生变化时，作业会拒绝混用，需要检查后创建新的运行。
