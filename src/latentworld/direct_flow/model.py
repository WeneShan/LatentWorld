"""Direct Flow Model: 直接学习世界动态，无需 Teacher"""
import torch
from torch import nn

from ..flow_data import layout_records, observation_records, query_records
from ..flow_model import FeatureProjector, SetBackbone, MemoryReader, StructuredReader


class DirectFlowWriter(nn.Module):
    """
    直接学习记忆更新，不经过 noise/denoise 过程

    核心思路：
    - 输入：old_memory + observation_features
    - 输出：new_memory (通过残差连接)
    - 不再使用 Flow ODE，直接学习 ΔM = f(M_old, obs)
    """

    def __init__(self, cfg, coordinates):
        super().__init__()
        self.cfg = cfg
        self.backbone = SetBackbone(cfg)
        self.register_buffer('coordinates', coordinates.detach().clone())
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
        if old_memory.shape != (observation_features.shape[0], *self.coordinates.shape[1:]):
            raise ValueError(f'Memory shape mismatch: {old_memory.shape} vs {self.coordinates.shape}')

        # 将旧记忆和观测拼接，加上位置编码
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
        memory_hidden = hidden[:, :old_memory.shape[1]]  # 只取记忆部分的输出

        # 输出新记忆（使用残差连接）
        with torch.autocast('cuda', enabled=False):
            delta = self.memory_head(memory_hidden.float())
            return old_memory + delta


class DirectFlowStudent(nn.Module):
    """
    端到端训练的 Flow Student，无需 Teacher

    特点：
    - 不依赖 GLM
    - 不需要预先缓存 target
    - 训练和推理使用相同的递归方式
    """

    def __init__(self, cfg, encoder, reader_type=None):
        super().__init__()
        self.cfg = cfg
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])

        # 初始化可学习的槽位坐标（位置编码）
        coordinates = torch.randn(1, cfg['slots'], cfg['dimension']) * 0.02
        self.writer = DirectFlowWriter(cfg, coordinates)

        # 创建 Reader
        reader_type = reader_type or cfg.get('reader_type', 'memory_cross_attention')
        if reader_type == 'memory_cross_attention':
            self.reader = MemoryReader(cfg, encoder)
        elif reader_type == 'elf_legacy':
            self.reader = StructuredReader(cfg, encoder)
        else:
            raise ValueError(f'Unknown reader type: {reader_type}')

    @property
    def device(self):
        return self.writer.coordinates.device

    def reset(self, layout):
        """
        从布局初始化记忆

        Args:
            layout: 场景布局（静态图结构）

        Returns:
            memory: [1, slots, dim] - 初始化的记忆
        """
        evidence = self.adapter(layout_records(layout))
        old = torch.zeros_like(self.writer.coordinates)
        return self.writer(old, evidence, initialize=True)

    def write(self, memory, observation):
        """
        更新记忆（不再使用 ODE sampling）

        Args:
            memory: [1, slots, dim] - 当前记忆
            observation: 观测事件字典

        Returns:
            new_memory: [1, slots, dim] - 更新后的记忆
        """
        obs_features = self.adapter(observation_records(observation))
        return self.writer(memory, obs_features, initialize=False)

    def read(self, memory, query):
        """
        读取记忆进行预测

        Args:
            memory: [1, slots, dim] - 当前记忆
            query: Query 对象

        Returns:
            logits: [1, n_candidates] - 候选位置的 logits
        """
        return self.reader(memory, query)

    def freeze_reader(self):
        """冻结 Reader（如果需要分阶段训练）"""
        self.reader.freeze()
        return self

    def freeze_writer(self):
        """冻结 Writer（如果需要分阶段训练）"""
        self.writer.requires_grad_(False)
        self.writer.eval()
        return self
