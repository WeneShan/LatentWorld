# LatentWorld

## 当前版本 · 连续图记忆与离散 Flow

LatentWorld 从 SGM 生成的房屋和局部观测中构建连续图记忆，联合预测四件物品下一时刻的位置。实验代码位于 [joint-location-flow 分支](https://github.com/WeneShan/LatentWorld/tree/joint-location-flow)。

在 300 个训练场景和 20 个独立测试场景的实验中，从八个候选位置中选四个检查，LatentWorld 实际找齐四件物品的比例为 **71.11%**，SGM NEP-product 为 **47.78%**，均为三个训练种子的平均值。逐种子结果、记忆重建指标与训练日志可直接下载。[正式测试报告](https://github.com/WeneShan/LatentWorld/blob/joint-location-300-v1/results/2026-11-18_joint_location_flow_300/comparison_report.md) · [下载结果 ZIP](https://github.com/WeneShan/LatentWorld/releases/download/joint-location-300-v1/sgm-joint-300-results.zip) · [数据、模型与复现步骤](https://github.com/WeneShan/LatentWorld/blob/joint-location-300-v1/results/2026-11-18_joint_location_flow_300/README.md)

## 早期实现 · ELF-B 共享潜在记忆

SGM 动态部分观测环境上的统一潜在记忆首版。一个 ELF-B 主干共享 `WRITE`、状态/历史读取与语言生成；主方法内部不维护实体绑定的图记忆。

实施约定见 [PLAN.md](PLAN.md)。本仓库的实验以完整运行报告为准，代码存在或作业提交成功不等于实验通过。

## 环境与来源

- `vendor/elf`：官方 PyTorch 分支 `b29d8833609e9ab7f67cd9da39435ac5cea04837`，保留 MIT 许可证。
- `vendor/sgm`：原复现版本 `74e5f9d722469f2d1148fe131aa85dfb049da7cb` 加已有兼容性修正；原始差异在 vendor 内保存。
- `vendor/manifest.json` 记录源文件校验值。新实现集中在 `src/latentworld`。
- ELF 使用新的 Python 3.10/PyTorch 2.3.1 环境；SGM worker 使用现有 Python 3.8 环境，不覆盖旧依赖。
- ELF/T5 下载到工作区 `dataset/latentworld/models`，固定 revision 和 SHA256；训练和测试无需网络。
- ELF 输出词表使用 tokenizer 的 32100 项，区别于 T5 预留的 32128 个嵌入行；答案使用官方 XSum 配置的 EOS 填充与 `decoder_noise_scale=5.0`。记忆和问题条件仍保持干净。

```bash
bash scripts/install.sh
source scripts/activate.sh
python scripts/download_models.py
python -m pytest -q tests
```

## 运行

GPU 训练和推理必须使用已分配的 Slurm GPU。提交前按工作区 HPC 规则重新查询权限、资源和队列。

```bash
mkdir -p runs/slurm
bash -n scripts/run.slurm
sbatch scripts/run.slurm lw_YYYYMMDD_HHMMSS
```

作业依次执行 GPU/源码契约检查、预训练模型梯度与玩具拟合检查、轨迹采集、SGM-HEAT 训练、吞吐测量、三个 ELF 变体训练、在线与固定轨迹评估、诊断和报告。任一必需检查失败会停止。

数据放在 `dataset/latentworld/trajectories/<run_name>`；输出放在 `runs/<run_name>`。`status.json` 记录当前步骤和完整日志路径。训练权重包含优化器、随机状态、轨迹位置及窗口边界记忆，支持 `scripts/pipeline.py <run_name> --resume`；总预算会扣除前次运行时间。

`budget.json` 在正式训练前确定共同更新次数；测试结果不参与此决定。24 GPU 小时是整条流水线预算，正式作业保留终止缓冲。

## 观测和实验边界

公开轨迹文件仅保存已知静态布局、查询和已检测事实；完整世界状态保存在单独的标签文件，仅由监督器和评价器读取。`latentworld.common.sensor` 是感知边界，所有新模型只接收序列化事件。

显式图对照使用同一批观察产生的原 SGM 图与历史统计。潜在记忆及无语言消融不会读取图记录；语言读出不把图输出作为条件。

同 ELF 主干的显式图对照关闭 SGM 的额外手工语义先验，只保留相同静态布局、查询和观测产生的图统计，避免引入主方法没有的额外信息。独立的原 SGM-HEAT 和 Bayesian 基线保留自己的先验机制。

共享主干使用 BF16；小型适配器、记忆门控与递归状态算术、候选分类头使用 FP32，保留相近观测和候选之间的数值差异。图读出头将查询投影与主干读出归一化后做逐元素交互，再进行候选比较；三个 ELF 变体使用同一读出头。这属于新增读出适配设计。

写入门控先归一化主干隐藏表示，权重从零初始化、偏置为 -2，使初始更新比例为约 0.119。观测段使用显式的 `observation_scale=8`，避免少量新记录在 128 个记忆向量中失去影响。该尺度是首版实现超参数，尚无消融结论。

观测与查询中的公开位置编号使用相同的 64 维确定性内容编码，与 T5 语义表示和时间特征一起送入适配器。编号编码由公开字符串生成，支持未见编号，不读取监督标签，不给记忆槽分配实体。显式图对照和无语言消融使用相同编码。此改动针对小样本诊断中数字引用差异在读出层被压缩的问题，其效果仍需实际验证。

小样本验证先单独拟合结构化标签，再加入语言损失；三个情景均衡累积梯度，并关闭小样本验证中的候选 dropout。验证设置单独记录在 `gpu_validation_<job_id>.json`。验证权重只用于诊断，正式实验始终重新加载官方初始化，使用 `configs/default.json` 的共同训练设置。

SGM 的描述匹配允许同描述对象同时出现在多个候选位置，因此采用多标签位置关系监督。漏检不产生确认不存在的标签；没有历史证据时使用 unknown。

时间与感知随机源、动作策略随机源分离。在线搜索按固定世界演化记录推进，模型只能通过所选访问获得新证据。集合置换测试只验证同次输入的排列性质。

SGM 适配层固定上游对象集合的遍历顺序，并隔离世界与 agent 创建 UUID 的随机源。`scripts/sgm_contract_check.py` 检查重复采集、世界与感知独立、采集/回放等价和去重；`scripts/sgm_gpu_check.py` 用实际 HEAT 张量检查连续搜索排除已访问位置。HEAT 的正式训练数据保留原尺寸过滤条件，实际保留图数量另存于数据 manifest。

结果包括 `RESULTS_zh.md`、CSV、图表、每场景指标、原始英文回答、权重、配置和代码清单。单种子初步结果不宣称多种子稳定性，也不预设优于基线。
