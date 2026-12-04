# 方案 A：重构 Flow Matching 实现

## 问题诊断总结

### 当前实现的核心问题

1. **训练目标错误**：当前 Flow 学习的是 `noise → GLM_teacher_memory` 的去噪过程，而不是学习世界动态
2. **训练推理不一致**：
   - 训练时：`target = GLM(完整历史)` - GLM 看到了所有观测
   - 推理时：递归更新 `M_t = Flow(M_{t-1}, obs_t)` - 没有 GLM，误差累积
3. **记忆未被使用**：诊断显示 zero memory 和 normal memory 准确率几乎相同（2.6% vs 2.35%）
4. **性能远低于简单规则**：
   - LatentWorld: 5.51%
   - 简单规则 (last_observed_then_prior): 34.15%
   - SGM-HEAT: 31.02%

### 根本原因

Flow Matching 在学习**恢复 Teacher 表示**，而不是学习**观测如何改变世界状态**。

---

## 改进方案设计

### 核心思路

**让 Flow 直接从任务监督学习世界动态，而不是模仿 GLM Teacher**

### 架构改动

```
旧架构：
  GLM Teacher → 生成 target_memory → Flow 学习恢复 → Reader 预测

新架构：
  Flow 直接更新记忆 → Reader 预测 → 任务损失反向传播到 Flow
```

---

## 具体实施计划

### Phase 1: 创建新的 Flow Writer（无 Teacher）

**新文件**: `src/latentworld/direct_flow_model.py`

核心改动：

1. **移除去噪目标**：不再学习 `predict_clean(noisy, tau)`
2. **直接记忆更新**：学习 `update(old_memory, observation) → new_memory`
3. **端到端训练**：直接用位置预测任务的损失训练

```python
class DirectFlowWriter(nn.Module):
    """直接学习记忆更新，不经过 noise/denoise 过程"""
    
    def __init__(self, cfg, coordinates):
        super().__init__()
        self.cfg = cfg
        self.backbone = SetBackbone(cfg)
        self.coordinates = coordinates
        self.memory_head = nn.Sequential(
            nn.Linear(cfg['hidden'], cfg['dimension']),
            nn.LayerNorm(cfg['dimension'])
        )
    
    def forward(self, old_memory, observation_features, initialize=False):
        """
        直接计算新记忆，不经过 noise
        
        Args:
            old_memory: [batch, slots, dim] - 旧记忆状态
            observation_features: [batch, n_obs, dim] - 编码后的观测
            initialize: bool - 是否是初始化（从布局开始）
        
        Returns:
            new_memory: [batch, slots, dim] - 更新后的记忆
        """
        # 将旧记忆和观测拼接，用 ELF backbone 处理
        slots = self.coordinates
        parts = (old_memory + slots, observation_features)
        values = torch.cat(parts, 1)
        
        # 角色编码：0=旧记忆, 1=新观测
        roles = torch.cat([
            torch.zeros(old_memory.shape[:2], device=values.device, dtype=torch.long),
            torch.ones(observation_features.shape[:2], device=values.device, dtype=torch.long)
        ], 1)
        
        # 任务编码：3=初始化, 0=更新
        task = 3 if initialize else 0
        
        # ELF backbone 处理
        hidden = self.backbone.hidden(values, task, roles)
        memory_hidden = hidden[:, :old_memory.shape[1]]  # 只取记忆部分
        
        # 输出新记忆
        with torch.autocast('cuda', enabled=False):
            delta = self.memory_head(memory_hidden.float())
            return old_memory + delta  # 残差连接
```

### Phase 2: 创建新的训练流程

**新文件**: `src/latentworld/direct_flow_training.py`

核心改动：

1. **移除 Teacher Cache**：不再需要预先缓存 GLM 的输出
2. **递归训练**：每个训练步骤递归地更新记忆
3. **端到端任务监督**：直接用位置预测损失

```python
def recursive_training_loss(model, public, labels, max_steps=None):
    """
    递归训练：与推理时使用相同的更新方式
    
    Args:
        model: DirectFlowStudent
        public: 场景数据（布局 + 观测序列）
        labels: 标签数据（位置真值）
        max_steps: 最多训练几步（None = 全部）
    
    Returns:
        total_loss: 平均损失
        losses_dict: 各类损失的字典
    """
    device = model.device
    max_steps = max_steps or len(public['steps'])
    
    # 初始化记忆（从布局）
    memory = model.reset(public['context'])
    
    # 递归更新并累积损失
    state_losses, history_losses = [], []
    
    for step_idx in range(max_steps):
        # 在观测前预测（与推理一致）
        examples = prefix_supervision(public, labels, step_idx)
        task_loss = task_losses(model.reader, memory, examples)
        
        state_losses.append(task_loss['state'])
        history_losses.append(task_loss['history'])
        
        # 观测后更新记忆
        if step_idx < len(public['steps']):
            observation = public['steps'][step_idx]['observation']
            memory = model.write(memory, observation)
    
    # 平均所有步骤的损失
    losses_dict = {
        'state': torch.stack(state_losses).mean(),
        'history': torch.stack(history_losses).mean()
    }
    
    total_loss = losses_dict['state'] + losses_dict['history']
    
    return total_loss, losses_dict
```

### Phase 3: 创建简化的 Student 模型

**修改文件**: `src/latentworld/direct_flow_model.py`

```python
class DirectFlowStudent(nn.Module):
    """端到端训练的 Flow Student，无需 Teacher"""
    
    def __init__(self, cfg, encoder, reader_type='memory_cross_attention'):
        super().__init__()
        self.cfg = cfg
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])
        
        # 初始化 coordinates（可学习的槽位位置编码）
        coordinates = torch.randn(1, cfg['slots'], cfg['dimension']) * 0.02
        self.writer = DirectFlowWriter(cfg, coordinates)
        
        # 创建 Reader（可以是 MemoryReader 或其他类型）
        if reader_type == 'memory_cross_attention':
            self.reader = MemoryReader(cfg, encoder)
        else:
            self.reader = StructuredReader(cfg, encoder)
    
    @property
    def device(self):
        return self.writer.coordinates.device
    
    def reset(self, layout, generator=None):
        """从布局初始化记忆"""
        evidence = self.adapter(layout_records(layout))
        old = torch.zeros_like(self.writer.coordinates)
        return self.writer(old, evidence, initialize=True)
    
    def write(self, memory, observation, generator=None):
        """更新记忆（不再使用 ODE sampling）"""
        obs_features = self.adapter(observation_records(observation))
        return self.writer(memory, obs_features, initialize=False)
    
    def read(self, memory, query):
        """读取记忆进行预测"""
        return self.reader(memory, query)
```

### Phase 4: 创建新的训练入口

**新文件**: `src/latentworld/direct_flow_cli.py`

```python
def train_direct_flow(cfg, dataset_dir, output, updates, resume=False):
    """
    训练新的 Direct Flow 模型
    
    特点：
    - 无需 GLM Teacher
    - 无需预先缓存 target
    - 端到端训练
    - 训练和推理一致
    """
    # 创建模型
    encoder = load_text_encoder(cfg)
    model = DirectFlowStudent(cfg, encoder).to(device)
    
    # 创建优化器
    optimizer = torch.optim.AdamW([
        {'params': model.writer.backbone.parameters(), 'lr': cfg['backbone_lr']},
        {'params': model.writer.memory_head.parameters(), 'lr': cfg['adapter_lr']},
        {'params': model.reader.parameters(), 'lr': cfg['adapter_lr']},
        {'params': model.adapter.parameters(), 'lr': cfg['adapter_lr']}
    ], weight_decay=cfg['weight_decay'])
    
    # 加载数据
    train_data = Trajectories(dataset_dir, 'train')
    val_data = Trajectories(dataset_dir, 'val')
    
    # 训练循环
    best_val_loss = float('inf')
    for update_idx in range(updates):
        # 随机采样一个场景
        scene_idx = random.randrange(len(train_data))
        public, labels, _ = train_data.load(scene_idx)
        
        # 计算损失（递归方式）
        loss, losses = recursive_training_loss(model, public, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        optimizer.step()
        
        # 验证和保存
        if (update_idx + 1) % cfg['validation_every'] == 0:
            val_loss = validate_recursive(model, val_data)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, output / 'best.pt')
        
        # 日志
        print(f"Update {update_idx+1}/{updates}, Loss: {loss:.4f}, "
              f"State: {losses['state']:.4f}, History: {losses['history']:.4f}")
```

---

## 实施步骤

### Step 1: 创建核心模型文件（只读，不运行）
- [ ] 创建 `direct_flow_model.py`
- [ ] 实现 `DirectFlowWriter`
- [ ] 实现 `DirectFlowStudent`

### Step 2: 创建训练逻辑（只读，不运行）
- [ ] 创建 `direct_flow_training.py`
- [ ] 实现 `recursive_training_loss`
- [ ] 实现验证函数

### Step 3: 创建 CLI 接口
- [ ] 创建 `direct_flow_cli.py`
- [ ] 添加命令行参数解析

### Step 4: 创建配置文件
- [ ] 创建 `configs/direct_flow.json`
- [ ] 设置合理的超参数

### Step 5: 创建测试
- [ ] 在 `tests/test_direct_flow.py` 中添加单元测试
- [ ] 测试模型前向传播
- [ ] 测试训练循环

### Step 6: 小规模验证
- [ ] 在 CPU 上运行 toy example
- [ ] 验证损失下降
- [ ] 验证梯度流通

### Step 7: GPU 训练
- [ ] 创建 Slurm 脚本
- [ ] 在小数据集上训练（10 scenes, 1000 updates）
- [ ] 检查是否比简单规则好

### Step 8: 完整训练
- [ ] 在完整数据集上训练（100 train / 20 val）
- [ ] 与 SGM 和简单规则对比

---

## 预期改进

### 理论上的优势

1. **训练推理一致**：训练和推理都使用递归更新，没有分布偏移
2. **端到端优化**：直接优化任务目标，没有中间Teacher的误差
3. **简化架构**：移除 GLM、移除 Teacher Cache、移除 ODE Sampling
4. **更好的记忆利用**：因为损失直接反向传播到记忆更新

### 预期性能

- **最低目标**：超过简单规则（>34%）
- **理想目标**：接近 SGM-HEAT（~31%）
- **可接受范围**：15-25%（至少证明记忆有用）

---

## 配置文件建议

```json
{
  "method": "direct_flow",
  "seed": 0,
  "slots": 128,
  "dimension": 512,
  "hidden": 768,
  "depth": 12,
  "heads": 12,
  "reference_dimension": 64,
  "reader_type": "memory_cross_attention",
  "reader_hidden": 256,
  "reader_heads": 4,
  "reader_depth": 2,
  "candidate_dropout": 0.25,
  "gradient_checkpointing": true,
  "bf16": true,
  "backbone_lr": 1e-5,
  "adapter_lr": 1e-4,
  "weight_decay": 0.01,
  "grad_clip": 1.0,
  "state_weight": 1.0,
  "history_weight": 1.0,
  "validation_every": 200,
  "validation_scenes": 2,
  "checkpoint_every": 25,
  "max_training_steps": 8,
  "text_encoder_path": "/gpfs/work/cpt/haoranzheng23/dataset/latentworld/models/t5_small"
}
```

---

## 风险和缓解

### 风险 1：训练不稳定
- **缓解**：使用梯度裁剪、学习率预热、LayerNorm
- **备选**：减小模型尺寸，先在小模型上验证

### 风险 2：性能仍然很差
- **缓解**：加入简单规则作为先验（混合方法）
- **备选**：用 simulator ground truth 而不是只用观测

### 风险 3：训练时间过长
- **缓解**：使用 gradient checkpointing、混合精度训练
- **备选**：先在部分场景上训练

### 风险 4：记忆容量不足
- **缓解**：增加 slots 数量或 dimension
- **备选**：使用外部记忆机制

---

## 成功标准

### 必须达到：
1. 训练损失稳定下降
2. 验证损失不发散
3. 梯度正常（无 NaN/Inf）
4. 记忆确实被使用（zero memory 显著更差）

### 期望达到：
1. 位置预测准确率 > 15%
2. 超过随机基线（2.69%）
3. 记忆更新有明确的模式

### 理想达到：
1. 位置预测准确率 > 30%
2. 接近或超过简单规则（34.15%）
3. 搜索成功率有明显提升

---

## 下一步行动

**用户需要确认**：

1. 是否同意这个改进方案？
2. 是否需要保留旧代码（创建新文件 vs 修改现有文件）？
3. 是否需要先在小模型/小数据上验证？
4. 是否需要我立即开始实施？

**如果用户同意，我将**：

1. 创建 `direct_flow_model.py`
2. 创建 `direct_flow_training.py`
3. 创建测试文件
4. 创建配置文件
5. 提供运行命令
