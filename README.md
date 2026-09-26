# LatentWorld v2

按照 [GitHub 架构设计](LatentWorld_完整架构设计.md) 实现的动态世界潜在记忆系统。训练时由冻结的 ChatGLM3-6B-32K 读取已观测历史、生成固定容量目标；在线使用 ELF Flow Writer 更新 `128×512` 记忆，再由冻结的 Structured Reader 输出位置和历史判断。

当前只比较 **LatentWorld 主方法**与**原始 SGM＋NEP-HEAT**。用户最新范围优先于架构文档中的对照和消融章节：不运行其他方法、容量扫描或自由语言生成。

实现与验收见 [v2 实现说明](docs/IMPLEMENTATION_V2.md)，GLM 下载和本地接入见 [部署说明](docs/GLM_DEPLOYMENT.md)。旧实验说明保留在 [legacy 文档](docs/LEGACY_V1.md)，原始 `STATUS.md` 与历史结果保留。

## 安装与轻量检查

在项目根目录执行：

```bash
source scripts/activate.sh
python -m pip install -r requirements-flow.txt
python -m pytest -q tests
python -m latentworld.cli --help
python scripts/download_models.py --model glm --list
```

测试使用微型随机 GLM 和 ELF，在 CPU 上验证接口、梯度、缓存、训练恢复及部署导出；不下载完整 GLM。`--list` 不访问网络或写入权重。

ELF/T5 放在 `dataset/latentworld/models`，GLM 放在工作区根目录的 `model/chatglm3-6b-32k`。显式下载命令：

```bash
python scripts/download_models.py --model existing
python scripts/download_models.py --model glm \
  --target-dir /gpfs/work/cpt/haoranzheng23/model/chatglm3-6b-32k --weight-mirror modelscope
```

## 正式主方法比较

正式配置 `configs/flow_formal.json` 使用全部 100/20/100 条 train/val/test 轨迹，Teacher 2,000 次更新、Student 4,000 次、rollout 2,500 次、SGM 25 epochs。全部 20 条验证轨迹每 500 次更新用于选择检查点；仅比较两种主方法。

独立预检和正式作业使用 `scripts/run_main_comparison.slurm`。入口 `python -m latentworld.main_comparison --stage preflight|run --run-dir PATH` 支持正式阶段 `--resume --auto-resubmit`。预检检查真实 GLM 输入梯度、完整 Teacher、完整尺寸 rollout 和 SGM；正式作业必须依赖预检成功。每轮保存 `run.json`、`pipeline.json`、作业日志、比较报告、训练曲线和部署检查点。完整命令及恢复约定见 [正式运行说明](docs/FORMAL_COMPARISON.md)。

## 分阶段运行

生产训练与 GPU 检查必须在已验证的 Slurm GPU 分配中执行。`scripts/run_flow.slurm` 每次只运行一个明确阶段，不自动下载、安装或启动其他实验。提交前重新确认 Account、QoS、资源与剩余时间；当前模板使用 `gordonboateng_fyp / gpu4090 / 1gpu`，单 GPU、64GB 主机内存。

```bash
mkdir -p runs/slurm
bash -n scripts/run_flow.slurm
sbatch --time=01:00:00 scripts/run_flow.slurm glm-check \
  --output runs/glm_check.json --length 256
```

下面的更新次数是可复现的起始运行配置，不是已经验证充分收敛的训练预算。每一步完成后再启动依赖它的下一步，使用新的运行目录：

```bash
# 1. Teacher：GLM 冻结；训练投影、瓶颈和 Reader。
sbatch scripts/run_flow.slurm teacher --config configs/flow.json \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --output runs/flow_v2/teacher --updates 2000

# 2. 选取验证集最优 Teacher，冻结整个目标空间，缓存 train/val 前缀。
sbatch scripts/run_flow.slurm cache --teacher runs/flow_v2/teacher/best.pt \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --output ../dataset/latentworld/targets/flow_v2

# 3. 单步流蒸馏；该阶段不加载 GLM。
sbatch scripts/run_flow.slurm student --teacher runs/flow_v2/teacher/best.pt \
  --cache ../dataset/latentworld/targets/flow_v2 \
  --output runs/flow_v2/student --updates 4000

# 4. Student 自身记忆 rollout。
sbatch scripts/run_flow.slurm rollout --checkpoint runs/flow_v2/student/best.pt \
  --cache ../dataset/latentworld/targets/flow_v2 \
  --output runs/flow_v2/rollout --updates 1000
```

训练保存 `checkpoint.pt`、验证最优的 `best.pt`、`training.jsonl`、`run.json` 和 `status.json`。`--updates` 是该阶段总更新数；继续已有阶段时添加 `--resume`，配置、数据和目标空间必须一致。Student 验证使用自己的连续记忆，不使用 Teacher 旧记忆。训练在分配到期前至少预留 30 分钟，`time_limit` 状态表示需要恢复，不表示阶段已完成。

缓存中 `M[0]` 只来自公开布局；`M[p]` 来自前 `p` 条观测。每条缓存绑定 Teacher/Reader 权重、配置和数据摘要；不缓存测试集。更换 Teacher 后必须使用新的缓存目录。

## SGM 主方法与统一比较

保留 SGM 原始 HEAT 网络、语义先验、特征、训练损失和尺寸过滤。在同一批部分观测上构造它的训练图；验证划分传给上游名为 `test` 的训练验证入口，最终测试划分不参与训练。

```bash
sbatch scripts/run_flow.slurm sgm prepare \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --output ../dataset/latentworld/sgm_heat/flow_v2

sbatch scripts/run_flow.slurm sgm train \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --prepared ../dataset/latentworld/sgm_heat/flow_v2 \
  --output runs/flow_v2/sgm

sbatch scripts/run_flow.slurm compare \
  --checkpoint runs/flow_v2/rollout/best.pt \
  --heat-dir runs/flow_v2/sgm \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --split test --output runs/flow_v2/comparison
```

`compare` 只运行两种完整方法的固定轨迹预测、在线位置预测和对象搜索，保存逐场景 Accuracy、NDCG、搜索成功率/动作数、写入延迟与 `RESULTS_zh.md`。搜索失败代价为该次动作上限加一（通常为 11），不把未找到对象的提前停止算成功。世界演化与检测随机源独立于方法。沿用 SGM 任务定义，搜索成功按所访问位置的对象真值判定；检测概率控制可写入记忆的观测证据。

内存大小口径分别为连续张量字节数和 SGM 序列化图字节数，报告明确标注，不将它们当成相同的 Python 运行时内存测量。延迟包括各自特征处理或 RPC 开销。历史查询只用于检查 LatentWorld 的功能，按已知/未知样本分别报告。

## 导出与接口

```bash
python -m latentworld.cli export \
  --checkpoint runs/flow_v2/rollout/best.pt \
  --output runs/flow_v2/online.pt
```

导出文件只含 Student、冻结 Reader、槽位坐标及配置；外部依赖只有已有冻结 T5 特征编码器，不需要 GLM、Teacher 瓶颈或观测历史。`FlowStudent` 的接口是 `reset(layout)`、`write(memory, observation)`、`read(memory, Query)`；写入返回新张量，查询不改写记忆。

旧检查点和 CLI 继续通过 `python -m latentworld.legacy_cli ...` 使用，旧 `scripts/pipeline.py` 已显式指向 legacy 入口。新流水线不调用旧变体训练。
