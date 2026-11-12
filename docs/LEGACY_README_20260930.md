> 历史 README，归档于 2026-11-13；当前入口见 [项目 README](../README.md)。

# LatentWorld

当前主线是 **Real SGM Reference-Pointer Ladder**，入口为 `latentworld.reference_pipeline`，配置为 [reference_pointer.json](../configs/reference_pointer.json)，完整协议见 [Reference-Pointer Ladder](REFERENCE_POINTER_LADDER.md)。先执行 CPU 映射审计，再独立训练 tiny pointer → full reference pointer → object/latest selection → category → T5 → public layout → full Direct Reader；前一阶段未通过就停止。主监督是冻结的 `last_observed_then_prior` 规则；最后才用 simulator truth 做不参与 gate 的诊断。固定 100 train / 20 val，本轮不启动 Bottleneck、Flow、历史任务或 test。

```bash
source scripts/activate.sh
python -m latentworld.reference_pipeline initialize --run runs/reference_pointer_NEW_seed0 \
  --config configs/reference_pointer.json \
  --parent-run runs/real_direct_20260930_214413_seed0
sbatch scripts/run_reference_pointer.slurm --run runs/reference_pointer_NEW_seed0
```

单卡 3090，最长 3 小时，预留 30 分钟；继承现有 8 小时轮次 / 24 GPU 小时总账本。P0 的全部 12,000 个 query 和事件 reference 映射已通过。P1–P4 的性能以作业验收文件为准，CPU 审计不等于网络已学会规则。

前一轮 **Real Direct Current + Rule Imitation** 已完成但两个验收都失败：validation 规则一致率分别 3.70% / 4.75%，对应 truth Accuracy 3.30% / 3.35%。其代码、结果和 [Real Direct 说明](REAL_DIRECT_DIAGNOSTIC.md) 完整保留。以下旧命令只供复核，当前执行上面的 reference ladder。

上一轮 128×512 real-SGM Bottleneck Teacher 完成 20,200 次更新，validation Accuracy 2.60%、NDCG 0.2773，质量门未通过；类别先验和最近观测规则为 22.85% / 34.15%。代码与结果保留在 `latentworld.state_pipeline` 和 [state_teacher.json](../configs/state_teacher.json)。下面的 state-Teacher 命令仅供复核，不是本轮提交入口。

```bash
source scripts/activate.sh
python -m latentworld.real_direct_pipeline initialize --run runs/real_direct_NEW_seed0 \
  --config configs/real_direct.json \
  --parent-run runs/state_teacher_20260930_194152_seed0
sbatch scripts/run_real_direct.slurm --run runs/real_direct_NEW_seed0
```

此诊断单 GPU 最多 3 小时 50 分钟，预留 40 分钟，继承原 8 小时轮次 / 24 GPU 小时总账本。两个独立目标完整执行后，即使诊断 gate 失败也保存全部结果；只有代码、数据完整性或时间失败会中止运行。所有检查点均禁止作为 Flow target。

[时间寻址扩展已完整归档并延期](TEMPORAL_ADDRESSING_EXTENSION.md)：repaired direct 的早期时刻 / 时间对为 100% / 100%，压缩后为 60.98% / 75%，而 current/last_seen 仍为 100%。这些是 64 条受控训练 episode 的结果，不能作为真实场景能力证明。完整归档保留全部检查点、日志、源码快照及 SHA-256 清单，原质量门失败记录保持不变。

新 Teacher 仅输入公开静态布局和实际观测前缀，严格用前 `p` 条观测预测下一步真值。最终验收覆盖全部 20 条验证轨迹，检查 Accuracy、NDCG、真实移动对象、latest-fact 绑定、ID / 候选重排与 zero/swap 记忆依赖。当前位置须明显高于训练集类别先验和“最近观察，否则类别先验”。完整协议、阈值与预算见 [Current-state Teacher 说明](CURRENT_STATE_TEACHER.md)。

```bash
source scripts/activate.sh
python -m latentworld.state_pipeline initialize --run runs/state_teacher_NEW_seed0 \
  --config configs/state_teacher.json \
  --parent-run runs/temporal_20260930_163441_seed0
sbatch scripts/run_state_teacher.slurm --run runs/state_teacher_NEW_seed0
```

单 GPU 作业上限 5 小时，预留 50 分钟，继承现有 8 小时轮次和 24 GPU 小时总账本。即使 Teacher 通过，也不会自动启动 Flow。正式比较仍只包含 LatentWorld 主方法和原 SGM 主方法。

以下保留已归档分支的复现方式，**不是当前运行主线**。

时间寻址诊断入口为 `latentworld.temporal_pipeline`，配置为 [binding_temporal.json](../configs/binding_temporal.json)。在位置 ID 增强轮次中 current、last_seen、ID 重命名均达到 100%；当时压缩后 observed_at 的更早已知时刻只有 42/82（51.22%），44 个 known 错误中 40 个返回最近位置。随后时间寻址轮次的完整结论见上述归档。

依次运行：旧特征/旧损失的 **direct_observed_at_probe（无瓶颈）** → 共享时间编码和成对时间监督的 **direct_observed_at** → **bottleneck_observed_at** → **temporal_changed**。probe 的完整诊断即使任务未达标，也只允许进入 direct 修复；修复未过门槛不能进入 Bottleneck。检查点均保持 `authorizes_flow=false`。

观察和查询使用同一个可训练 Fourier 时间编码器，按真实 step 单位编码，不使用任意序列位置。原 64 维位置 reference encoding、随机 ID 双射、BCE + ranking、memory-only Reader 保留。在一次移动样本中，同一份记忆同时回答旧时刻和新时刻问题，并加双向 temporal pair ranking；新增时间监督中两个 known 与两个 unknown 配对，observed_at 原有随机监督权重相应减半。

质量门逐项检查最近已知时刻、更早已知时刻、已见对象在指定时刻缺席、对象从未见过，以及同一对象两个不同位置的时间对同时正确率，每项均须 ≥95%。遍历全部 24 种 ID 重命名后也执行这些检查；保留 current ≥98%、候选顺序一致性 ≥99%、旧任务下降 ≤2 个百分点及 zero/swap 记忆依赖检查。完整但失败的 probe 与通过质量门是两个状态，不允许用前者授权压缩。

```bash
source scripts/activate.sh
python -m latentworld.temporal_pipeline initialize --run runs/temporal_NEW_seed0 \
  --config configs/binding_temporal.json \
  --parent-run runs/binding_rename_20260930_143917_seed0
sbatch scripts/run_temporal_diagnostic.slurm --run runs/temporal_NEW_seed0
```

新作业上限 3 小时，预留 30 分钟；严格继承 4 小时诊断、8 小时本轮、24 GPU 小时总账本，不重置或自动重提。结果保存在新目录的 `RESULTS.md` 和各阶段 `temporal.json` / `temporal_renaming.json.gz`。旧 compressed 结果保留为只读参考；新旧训练路径不同，分数差不能单独证明信息已被不可逆抹除。本轮不增加 episode、时间范围或 slots，不启动 GLM、SGM、Flow、rollout。受控训练集通过后仍需真实轨迹 Teacher 验收，才可恢复 Flow。

以下为前两轮事实绑定流程及其复现方式；相关结果、配置和检查点保持不变。第一轮 direct-current 为 99.51%，但 ID 重命名后为 82.44%；[binding_rename.json](../configs/binding_rename.json) 是随后已执行的位置 ID 修复配置。

诊断严格按顺序执行：事实 token 直接进入 Reader，只训练 `current_location` → 候选顺序 / 位置 ID 检查 → 加入 `128×512` Bottleneck、仍只训练当前位置 → 依次加入 `last_seen`、`observed_at`、`changed`。新门槛为原始当前位置 ≥98%、候选顺序预测一致率 ≥99%、ID 重命名总体和移动对象子集各 ≥95%、成对事实变化 ≥95%。历史任务启用后 known / unknown 分组各 ≥95%，旧任务下降不能超过 2 个百分点。未通过或评估不完整立即停止。

每条事实把 subject、relation、location、time、reliability 联合编码，输入仅来自实际观测。Reader 保留纯记忆值读取，增加固定零值的未匹配选项，避免单事实 softmax 恒为 1；不使用直接送入分类器的 query 残差。训练使用 BCE + pairwise ranking，多任务阶段每次更新同时覆盖当前任务及各历史任务均衡的 known / unknown 样本。候选检查遍历四个位置的全部 24 种候选排列和 24 种 ID 重命名，标签同时重映射。

新训练每次对整个观测前缀、public layout、候选和标签使用同一个随机 ID 双射。每 24 个移动样本精确覆盖 12 种有向转移 × 2 个对象；非移动样本和移动样本各占当前位置监督的一半。移动对中的另一份历史只修改查询对象的最新位置，并加入双向 softplus 排序损失。保存采样 RNG、转移计数和优化器，以便精确恢复。模型选择同时检查重命名和仅修改最新事实的结果，不能因原始 ID 上高分而提前停止。

结果按单次观测、重复同位置、移动一次、移动两次、双对象不移动、双对象之一移动分组；对象历史和双对象语境分组允许重叠。原 64 条 episode 没有移动两次的对象，因此该项使用单独派生的第三次观测探针，明确不参与训练、检查点选择或质量门。它不被伪报为原训练集成绩，也不作为正式泛化 benchmark。

```bash
source scripts/activate.sh
python -m latentworld.binding_pipeline initialize --run runs/binding_NEW_seed0 \
  --config configs/binding_rename.json \
  --parent-run runs/binding_20260930_125253_seed0
sbatch scripts/run_binding_diagnostic.slurm --run runs/binding_NEW_seed0
```

提交前按 HPC 要求重新检查 Account / QoS / 资源。独立单 GPU 作业最多 4 小时，预留 40 分钟，继承前次诊断已用时及原 8 小时轮次和 24 GPU 小时总账本，不自动重提。保存源码快照、数据摘要、最佳 / 最新检查点、正常 / zero / swap 记忆评估、候选偏置报告和任务梯度诊断。`selected_validation.json` 指受控训练集验收，不是正式验证集。诊断检查点使用独立格式且 `authorizes_flow=false`，全部通过也不能直接作为生产 Flow 目标。第一轮未增强配置保留在 [binding_diagnostic.json](../configs/binding_diagnostic.json)，旧结果及源码快照保持不变。

此前 **Task-Supervised Full-History Encoder** 使用冻结 T5、小型双向 Transformer 和交叉注意力瓶颈，不加载 GLM。完整 100 / 20 场景方案保留在 [Task-history 说明](TASK_HISTORY.md)；当前不启动该扩大训练范围的流程。

此前的 [native-text GLM 小实验](NATIVE_TEACHER_PILOT.md) 在质量门槛处停止。相关代码、权重和结果保留用于复核。源码和 CPU 测试通过不代表已经取得性能提升；以 GPU 作业的验收结果为准。

此前 **v3 soft-projector 对齐**运行在质量门槛处停止，尚未进入新 Reader 的任务训练。它与原生文本路径共用 memory-only Reader、BCE + ranking、平衡历史监督；原有流程和总计 24 GPU 小时预算见 [v3 实施文档](OPTIMIZATION_V3.md)。新小实验继承这份预算账本，不重新获得 24 小时额度。

以下保留 v2 的架构和运行方式，供加载旧检查点、复核已归档实验使用；v3 训练使用单独的 `latentworld.cli v3` 入口。

按照 [GitHub 架构设计](LatentWorld_完整架构设计.md) 实现的动态世界潜在记忆系统。训练时由冻结的 ChatGLM3-6B-32K 读取已观测历史、生成固定容量目标；在线使用 ELF Flow Writer 更新 `128×512` 记忆，再由冻结的 Structured Reader 输出位置和历史判断。

最终正式比较的范围仍为 **LatentWorld 主方法**与**原始 SGM＋NEP-HEAT**。当前 task-history 轮次只验证表示与流转移链条，不读取测试集或重跑 SGM。短历史、记忆干预和 Teacher-reset block4 都是诊断，不作为额外对照方法。

实现与验收见 [v2 实现说明](IMPLEMENTATION_V2.md)，GLM 下载和本地接入见 [部署说明](GLM_DEPLOYMENT.md)。旧实验说明保留在 [legacy 文档](LEGACY_V1.md)，原始 `STATUS.md` 与历史结果保留。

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

独立预检和正式作业使用 `scripts/run_main_comparison.slurm`。入口 `python -m latentworld.main_comparison --stage preflight|run --run-dir PATH` 支持正式阶段 `--resume --auto-resubmit`。预检检查真实 GLM 输入梯度、完整 Teacher、完整尺寸 rollout 和 SGM；正式作业必须依赖预检成功。每轮保存 `run.json`、`pipeline.json`、作业日志、比较报告、训练曲线和部署检查点。完整命令及恢复约定见 [正式运行说明](FORMAL_COMPARISON.md)。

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
