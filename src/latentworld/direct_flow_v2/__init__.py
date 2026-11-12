"""
Direct Flow V2: 改进的端到端 Flow Matching 世界模型

改进点（相比 direct_flow v1）：
1. 学习率 warmup + cosine decay 调度
2. 减小 max_training_steps（降低梯度方差）
3. 收紧梯度裁剪（0.5）
4. 加重 state_weight（位置预测）
5. 可选：规则蒸馏损失（用 last-observed 规则作软 Teacher）
"""

from .model import DirectFlowWriterV2, DirectFlowStudentV2
from .training import recursive_training_loss_v2, train_direct_flow_v2, validate_recursive_v2

__all__ = [
    'DirectFlowWriterV2',
    'DirectFlowStudentV2',
    'recursive_training_loss_v2',
    'train_direct_flow_v2',
    'validate_recursive_v2',
]
