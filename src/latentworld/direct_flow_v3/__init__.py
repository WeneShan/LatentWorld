"""
Direct Flow V3: 解决 V2 的过拟合问题

V2 的问题：训练损失降到 0.004，验证损失从 2.46 飙升到 10.44 — 严重过拟合。
诊断：max_training_steps=4 + state_weight=2.0 使模型快速记住训练场景。

V3 的改动（相比 V2）：
1. Early stopping：验证损失连续 N 次上升就停止
2. Writer 加 dropout：阻止模型过拟合记忆表示
3. weight_decay 增大（0.01 → 0.1）
4. max_training_steps 恢复到 8（更长的展开 = 更强的正则化效果）
5. state_weight 降回 1.0
6. 验证频率增加（每 200 步 vs 每 400 步）
7. 验证场景数增加（10 vs 5）
"""

from .model import DirectFlowWriterV3, DirectFlowStudentV3
from .training import train_direct_flow_v3, validate_recursive_v3

__all__ = [
    'DirectFlowWriterV3',
    'DirectFlowStudentV3',
    'train_direct_flow_v3',
    'validate_recursive_v3',
]
