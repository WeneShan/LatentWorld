# 执行状态

截至 2026-09-22 20:34（Asia/Shanghai），结构化与英文回答的小样本联合验证已通过。**正式作业正在排队；正式训练、对照评估和最终指标尚未完成。**

## 已验证

- ELF / T5 固定版本权重已下载并通过 SHA256 校验；Python 3.10 / PyTorch 2.3.1+cu121 环境就绪，pip check 通过。
- 12 项行为契约测试通过。最新记录：`runs/reference_adapter_contracts.log`，包含新增位置引用编码。
- 真实 ELF 权重键及维度匹配；此前 GPU 检查确认四项损失均能反向传到写入器。梯度连接成立不代表模型已学会任务。
- SGM 集成检查通过：重复采集一致、感知不改变世界演化、采集/回放一致、观测去重和候选过滤。见 `runs/sgm_contracts.json`。
- 实际 HEAT 在分配的 RTX 3090 上通过连续搜索接口检查；这是未训练模型的接口验证，不是准确率评估。
- 两个完整 100 步场景采集及 HEAT 张量转换通过；训练、验证各 100 个图均保留，监督标签有正例、特征有限。见 `runs/heat_label_contracts.json`。
- 2984759 的结构化玩具拟合通过：第 150、200 次检查均为三个情景分类正确；第 200 次正确候选概率为 0.941、0.966、0.954，平均 BCE 为 0.0267。这是玩具训练集验证，不是正式测试指标。
- 随后的 300 次语言联合更新通过：位置 00、位置 01、unknown 三个情景在共同随机种子 0、1 下，6 个英文回答的事实均正确，图预测均正确。真实 ELF 的四条损失梯度均有限、非零，记忆行置换的最大 logit 差为 2.24e-8。
- 验证作业 2984759 已 COMPLETED，退出码 0:0，分配耗时 12 分 02 秒。报告：`runs/pilot_v1/gpu_validation_2984759.json`；诊断权重：同名 `.pt`，不用于正式初始化。

## 当前作业

| 作业 | 脚本 | 最近观察状态 | 用途 |
|---|---|---|---|
| 2984759 | `scripts/validate.slurm` | COMPLETED，gpu3090n1 | 所有验证通过，已释放 GPU |
| 2984638 | `scripts/run.slurm` | PENDING，Priority，依赖已解除 | 正式轨迹采集、训练、对照评估与报告，最多 22 小时 |

均使用 gordonboateng_fyp。验证用 gpudebug QoS，正式实验用 1gpu。顺序使用 GPU；流水线扣除此前分配时间，并同时受剩余总预算和本次 Slurm 时限约束。目前累计计入约 1.51 GPU 小时。正式作业继续使用 gpu3090；gpu4090 的试排估计更晚，且所有估计都不保证实际启动时间。

最新日志：

- `runs/slurm/latentworld-check-2984759.out`
- `runs/slurm/latentworld-check-2984759.err`
- `runs/pilot_v1/logs/pretrained_and_toy_2984759.log`
- 验证报告：`runs/pilot_v1/gpu_validation_2984759.json`
- 正式作业日志目标：`runs/slurm/latentworld-2984638.out`、`runs/slurm/latentworld-2984638.err`；启动后各阶段日志写入 `runs/pilot_v1/logs/*_2984638.log`。

2984750 因重复 editable 安装的隔离构建程序长时间阻塞在临时 setuptools wheel 的 GPFS 读取而取消，尚未开始模型验证。已去掉该不必要步骤（`activate.sh` 已提供源码路径），保留日志，并将实际分配的 302 秒计入总预算。

## 已解决的问题与实验边界

前几轮小样本拟合未通过：模型倾向输出同一候选；一次较高学习率诊断触发非有限梯度检查。测试停止了流程，正式实验未放行。

迭代修改包括：对齐官方 ELF 词表、解码噪声及答案 EOS 监督；小型模块采用 FP32；查询和读出特征交互；门控输入归一化、零权重初始化及显式观测尺度。小样本验证采用均衡累积并关闭 dropout；加入统一位置引用编码后通过联合拟合。对完整场景的泛化效果尚待正式实验。

2984678 在 400 次结构化更新后失败：unknown 情景预测正确，两个位置仍接近各 0.5。失败检查点已保存。`runs/pilot_v1/toy_diagnosis_2984678.json` 记录对该检查点的只读逐层诊断：输入和记忆保有位置区别，但读出后的候选表示接近。当前增加观测和查询共用的 64 维公开位置引用编码，记忆槽仍不绑定实体；旧配置保留为 `config.before_reference_adapter.json`。

旧玩具日志中的 `loss` 只记录最后一个样本，不能解释为三个情景的平均损失。已修正后续日志为均值，并保存每个样本的损失；旧文件保留原样。

语言联合训练第 100、200 次检查仍有事实错误（分别为 1/6、5/6 正确）；第 300 次达到 6/6。检查使用同一组采样种子对比不同记忆，没有用图预测替换语言输出或手工修正生成的事实。此结果只证明这三个受控样本可以拟合，不是开放域语言能力或正式测试准确率。

失败报告保留在 `runs/pilot_v1/gpu_validation.json`、`gpu_validation_2984627.json`、`gpu_validation_2984650.json` 及对应日志。`batch_probe.log` 是随失败分配结束而中止的辅助诊断，不算通过。

验证权重不作为正式实验初始化。正式配置在 `runs/pilot_v1/config.json`，调整前配置保留为 `config.before_writer_calibration.json`。

## 后续产物

运行状态：`runs/pilot_v1/status.json`。正式轨迹目标：工作区 `dataset/latentworld/trajectories/pilot_v1`。最终报告目标：`runs/pilot_v1/RESULTS_zh.md`，目前尚未生成。

```bash
squeue -j 2984759,2984638
tail -n 40 runs/pilot_v1/logs/pretrained_and_toy_2984759.log
cat runs/pilot_v1/status.json
```
