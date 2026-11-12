# Direct Flow: 端到端学习世界动态

## 概述

Direct Flow 是对原始 Flow Matching 实现的重大改进，解决了以下核心问题：

1. **训练目标错误**：旧方法学习 noise → GLM_teacher_memory 的去噪，新方法直接学习世界动态
2. **训练推理不一致**：新方法训练和推理都使用相同的递归更新方式
3. **记忆未被使用**：新方法端到端优化，确保记忆被有效利用

## 架构对比

### 旧架构（失败）
```
GLM Teacher(完整历史) → target_memory 
  ↓
Flow 学习 noise → target (去噪)
  ↓
推理时：递归更新（误差累积）
结果：5.51% 准确率
```

### 新架构（Direct Flow）
```
观测 → Flow 直接更新记忆 → Reader 预测
  ↑                              ↓
  └────── 任务损失反向传播 ───────┘

训练和推理一致，端到端优化
```

## 快速开始

### 1. 运行测试

```bash
cd /gpfs/work/cpt/haoranzheng23/LatentWorld
source scripts/activate.sh
python -m pytest tests/test_direct_flow.py -v
```

### 2. 小规模 CPU 测试

```bash
python -m latentworld.direct_flow.cli train \
  --config configs/direct_flow.json \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --output runs/direct_flow_cpu_test \
  --updates 10
```

### 3. GPU 训练

```bash
# 提交 Slurm 作业
sbatch scripts/run_direct_flow.slurm

# 或者手动运行
python -m latentworld.direct_flow.cli train \
  --config configs/direct_flow.json \
  --dataset ../dataset/latentworld/trajectories/pilot_v1 \
  --output runs/direct_flow_$(date +%Y%m%d_%H%M%S) \
  --updates 5000
```

## 配置说明

关键超参数（`configs/direct_flow.json`）：

- `slots`: 128 - 记忆槽位数量
- `dimension`: 512 - 记忆维度
- `reader_type`: "memory_cross_attention" - Reader 类型
- `backbone_lr`: 1e-5 - ELF backbone 学习率
- `adapter_lr`: 1e-4 - 其他组件学习率
- `max_training_steps`: 8 - 每个场景训练几步（限制长度）

## 预期性能

### 目标

- **最低目标**：> 15% （超过随机 2.69%）
- **合格目标**：> 25% （接近旧方法的某些基线）
- **理想目标**：> 30% （接近 SGM-HEAT 31.02%）

### 诊断指标

训练过程中会输出：
- `state`: 当前位置预测损失
- `history`: 历史查询预测损失
- `validation`: 验证集平均损失

## 目录结构

```
src/latentworld/direct_flow/
├── __init__.py          # 模块入口
├── model.py             # DirectFlowWriter, DirectFlowStudent
├── training.py          # 训练逻辑
└── cli.py               # 命令行接口

configs/
└── direct_flow.json     # 配置文件

tests/
└── test_direct_flow.py  # 单元测试

scripts/
└── run_direct_flow.slurm # Slurm 训练脚本
```

## 关键改进

### 1. 移除 GLM Teacher

不再需要：
- GLM 预训练模型
- Teacher Cache 预计算
- 复杂的 distillation 流程

### 2. 简化 Flow

不再需要：
- ODE sampling（16步采样）
- Noise injection
- Self-conditioning

直接学习：`M_new = M_old + ΔM(M_old, obs)`

### 3. 端到端优化

```python
# 旧方法：两阶段
# 1. Teacher 生成 target
# 2. Student 学习恢复 target

# 新方法：一阶段
loss = task_loss(Reader(Flow(M, obs)), query, label)
loss.backward()  # 梯度直接到 Flow
```

## 监控训练

### 查看日志

```bash
# Slurm 输出
tail -f runs/slurm/direct-flow-*.out

# 训练日志
tail -f runs/direct_flow_*/training.jsonl
```

### 检查状态

```bash
cat runs/direct_flow_*/status.json
```

### 可视化训练曲线

```bash
python -c "
import json
import matplotlib.pyplot as plt

# 读取训练日志
data = [json.loads(line) for line in open('runs/direct_flow_*/training.jsonl')]
updates = [d['update'] for d in data]
losses = [d['loss'] for d in data]
state = [d['state'] for d in data]
history = [d['history'] for d in data]

plt.figure(figsize=(12, 4))
plt.subplot(131)
plt.plot(updates, losses)
plt.xlabel('Update')
plt.ylabel('Total Loss')
plt.subplot(132)
plt.plot(updates, state)
plt.xlabel('Update')
plt.ylabel('State Loss')
plt.subplot(133)
plt.plot(updates, history)
plt.xlabel('Update')
plt.ylabel('History Loss')
plt.tight_layout()
plt.savefig('training_curves.png')
"
```

## 故障排查

### 问题：测试失败

```bash
# 确保依赖已安装
pip install -r requirements-flow.txt
pip install pytest

# 单独运行失败的测试
python -m pytest tests/test_direct_flow.py::test_name -v
```

### 问题：训练损失不下降

可能原因：
1. 学习率太小 → 增加 `adapter_lr` 到 1e-3
2. 梯度裁剪太严格 → 增加 `grad_clip` 到 5.0
3. 训练步数太少 → 增加 `max_training_steps`

### 问题：内存不足

解决方案：
1. 减小 `slots` (128 → 64)
2. 减小 `dimension` (512 → 256)
3. 减小 `max_training_steps` (8 → 4)
4. 启用梯度检查点：`"gradient_checkpointing": true`

## 与旧方法对比

| 特性 | 旧方法 (flow_model.py) | 新方法 (direct_flow) |
|------|----------------------|---------------------|
| Teacher | 需要 GLM-6B | 不需要 |
| Cache | 需要预计算 | 不需要 |
| 训练目标 | 去噪 noise → target | 直接预测任务 |
| 训练推理 | 不一致（误差累积） | 一致（递归） |
| 记忆使用 | 几乎不使用 | 端到端优化 |
| 准确率 | 5.51% | 待测试 |

## 下一步

1. ✅ 运行测试验证实现正确
2. ⏳ 提交 GPU 作业训练
3. ⏳ 分析训练曲线
4. ⏳ 与简单规则和 SGM 对比
5. ⏳ 如果性能仍差，考虑混合方法

## 参考

- 完整设计文档：`PLAN_FLOW_REFACTOR.md`
- 旧实现：`src/latentworld/flow_model.py`
- 数据格式：`src/latentworld/flow_data.py`
