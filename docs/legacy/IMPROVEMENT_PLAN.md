# Direct Flow 改进实验计划

## 概述

基于当前 5.60% 的准确率结果，我们设计了三组改进实验，目标是在保持 Flow Matching 核心方法的同时提升性能。

---

## 实验组 1：增加训练数据（最推荐）

### 动机
- 当前只有 100 个训练场景
- 60+ 个位置 × 100 步 = 数据密度很低
- 神经网络通常需要更多数据

### 实验设计

#### Exp 1.1: 500 训练场景
```json
{
  "name": "direct_flow_500scenes",
  "train_scenes": 500,
  "validation_scenes": 50,
  "test_scenes": 100,
  "updates": 25000,
  "其他": "保持原配置不变"
}
```

**预期**：准确率 8-12%

#### Exp 1.2: 1000 训练场景
```json
{
  "name": "direct_flow_1000scenes",
  "train_scenes": 1000,
  "validation_scenes": 100,
  "test_scenes": 100,
  "updates": 50000
}
```

**预期**：准确率 12-18%

### 实施步骤

1. **生成数据**（需要 SGM 数据生成器）
```bash
# 假设有数据生成脚本
python generate_sgm_data.py --train 500 --val 50 --test 100 \
  --output ../dataset/latentworld/trajectories/extended_500
```

2. **训练**
```bash
sbatch scripts/run_direct_flow_500scenes.slurm
```

3. **对比**
- 100 scenes vs 500 scenes vs 1000 scenes
- 绘制数据规模 vs 准确率曲线

---

## 实验组 2：调整模型配置

### 动机
- 当前模型可能容量不足
- 或者训练不充分

### 实验设计

#### Exp 2.1: 增加记忆容量
```json
{
  "name": "direct_flow_large",
  "slots": 256,          // 128 → 256
  "dimension": 512,
  "updates": 10000
}
```

**预期**：准确率 6-8%

#### Exp 2.2: 更深的网络
```json
{
  "name": "direct_flow_deep",
  "slots": 128,
  "dimension": 512,
  "depth": 18,           // 12 → 18
  "reader_depth": 4,     // 2 → 4
  "updates": 10000
}
```

**预期**：准确率 6-9%

#### Exp 2.3: 更长的训练
```json
{
  "name": "direct_flow_long_train",
  "updates": 20000,      // 5000 → 20000
  "validation_every": 500,
  "learning_rate_decay": true,
  "lr_schedule": "cosine"
}
```

**预期**：准确率 7-10%

#### Exp 2.4: 更多训练步数
```json
{
  "name": "direct_flow_more_steps",
  "max_training_steps": 20,  // 8 → 20
  "updates": 10000
}
```

**预期**：准确率 6-8%

---

## 实验组 3：改进损失函数

### 动机
- 当前只用任务损失（state + history）
- 可能需要更多监督信号

### 实验设计

#### Exp 3.1: 加入重建损失
```python
# 在 training.py 中添加
def reconstruction_loss(model, memory, observation):
    """预测下一个观测"""
    predicted_obs = model.predict_observation(memory)
    true_obs = observation_features
    return mse_loss(predicted_obs, true_obs)

# 总损失
total_loss = task_loss + 0.1 * reconstruction_loss
```

**配置**：
```json
{
  "name": "direct_flow_reconstruction",
  "reconstruction_weight": 0.1,
  "updates": 10000
}
```

**预期**：准确率 7-10%

#### Exp 3.2: 加入对比损失
```python
def contrastive_loss(model, batch_memories):
    """相似轨迹应该有相似记忆"""
    # 正样本：同一场景的不同步骤
    # 负样本：不同场景
    positive_sim = cosine_similarity(memory_t, memory_t+1)
    negative_sim = cosine_similarity(memory_scene1, memory_scene2)
    return contrastive_objective(positive_sim, negative_sim)
```

**配置**：
```json
{
  "name": "direct_flow_contrastive",
  "contrastive_weight": 0.5,
  "temperature": 0.1,
  "updates": 10000
}
```

**预期**：准确率 7-11%

#### Exp 3.3: 平衡 state 和 history
```json
{
  "name": "direct_flow_balanced",
  "state_weight": 2.0,    // 1.0 → 2.0（当前 state loss 更高）
  "history_weight": 1.0,
  "updates": 10000
}
```

**预期**：准确率 6-8%

---

## 实验组 4：学习率和优化器调优

### 动机
- 当前学习率可能不是最优
- 可能存在梯度问题

### 实验设计

#### Exp 4.1: 更大的学习率
```json
{
  "name": "direct_flow_higher_lr",
  "backbone_lr": 5e-5,    // 1e-5 → 5e-5
  "adapter_lr": 5e-4,     // 1e-4 → 5e-4
  "warmup_steps": 500,
  "updates": 10000
}
```

#### Exp 4.2: 学习率调度
```json
{
  "name": "direct_flow_lr_schedule",
  "lr_schedule": "cosine_with_warmup",
  "warmup_steps": 1000,
  "min_lr_ratio": 0.1,
  "updates": 10000
}
```

#### Exp 4.3: 不同的优化器
```json
{
  "name": "direct_flow_adamw_params",
  "optimizer": "AdamW",
  "beta1": 0.9,
  "beta2": 0.98,          // 0.999 → 0.98
  "eps": 1e-6,            // 1e-8 → 1e-6
  "updates": 10000
}
```

---

## 实验组 5：正则化技术

### Exp 5.1: Dropout 调整
```json
{
  "name": "direct_flow_dropout",
  "candidate_dropout": 0.1,  // 0.25 → 0.1
  "memory_dropout": 0.1,     // 新增
  "updates": 10000
}
```

### Exp 5.2: 权重衰减
```json
{
  "name": "direct_flow_weight_decay",
  "weight_decay": 0.001,    // 0.01 → 0.001
  "updates": 10000
}
```

---

## 快速验证实验（先做这些）

### Quick Exp 1: 双倍训练
- 配置：`updates: 10000`（当前 5000）
- 时间：~3.5 小时
- 成本：低

### Quick Exp 2: 更大学习率
- 配置：`adapter_lr: 5e-4`（当前 1e-4）
- 时间：~2 小时
- 成本：低

### Quick Exp 3: 更多训练步数
- 配置：`max_training_steps: 20`（当前 8）
- 时间：~4 小时
- 成本：低

---

## 实验优先级

### 🔥 高优先级（最可能有效）

1. **增加训练数据**（Exp 1.1/1.2）
   - 理由：数据不足是核心问题
   - 难度：需要生成数据
   - 预期收益：高

2. **更长训练**（Exp 2.3）
   - 理由：当前可能欠拟合
   - 难度：低
   - 预期收益：中等

3. **更大学习率**（Exp 4.1）
   - 理由：快速迭代验证
   - 难度：低
   - 预期收益：中等

### 🟡 中优先级（值得尝试）

4. **增加容量**（Exp 2.1）
5. **重建损失**（Exp 3.1）
6. **学习率调度**（Exp 4.2）

### 🔵 低优先级（后期探索）

7. **对比损失**（Exp 3.2）
8. **更深网络**（Exp 2.2）
9. **正则化调整**（Exp 5.1/5.2）

---

## 实验追踪表

| 实验名 | 配置变化 | 状态 | 准确率 | 训练时间 | 备注 |
|--------|---------|------|--------|---------|------|
| baseline | 当前配置 | ✅ 完成 | 5.60% | 1.75h | - |
| quick_1 | updates×2 | ⏳ 待运行 | - | ~3.5h | - |
| quick_2 | lr×5 | ⏳ 待运行 | - | ~2h | - |
| quick_3 | steps×2.5 | ⏳ 待运行 | - | ~4h | - |

---

## 成功标准

### 短期目标（1-2周）
- [ ] 准确率 > 8%（vs 当前 5.6%）
- [ ] 识别最有效的改进方向
- [ ] 完成 3-5 个实验

### 中期目标（1个月）
- [ ] 准确率 > 12%
- [ ] 验证数据规模的影响
- [ ] 发表技术报告

### 长期目标（2-3个月）
- [ ] 准确率 > 20%
- [ ] 理解方法的理论极限
- [ ] 发表论文/开源项目

---

## 资源需求

### 计算资源
- 每个实验：1 GPU × 2-8 小时
- 快速实验：~10-15 GPU 小时
- 完整实验组：~50-100 GPU 小时

### 数据存储
- 当前数据：~500 MB
- 500 scenes：~2.5 GB
- 1000 scenes：~5 GB

### 时间估算
- 快速实验（3个）：1-2 天
- 中等实验（5个）：1 周
- 完整实验组：2-3 周

---

## 下一步行动

### 立即执行（今天）
1. ✅ 创建实验配置文件
2. ⏳ 提交快速实验
3. ⏳ 开始生成更多数据（如果可能）

### 本周内
1. 分析快速实验结果
2. 根据结果调整计划
3. 运行 2-3 个中优先级实验

### 本月内
1. 完成数据扩展实验
2. 综合分析所有结果
3. 撰写技术报告
