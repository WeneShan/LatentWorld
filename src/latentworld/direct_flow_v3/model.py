"""Direct Flow V3 Model: 加入 Writer Dropout，其余与 V2 相同"""
import torch
from torch import nn

from ..flow_data import layout_records, observation_records
from ..flow_model import FeatureProjector, SetBackbone, MemoryReader, StructuredReader


class DirectFlowWriterV3(nn.Module):
    """
    相比 V2 新增：
    - memory_dropout：在 delta 加到旧记忆之前随机丢弃部分 delta，
      迫使模型不能靠某几个槽位记住训练场景的细节。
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
        # 只在 delta 上加 dropout，不影响旧记忆的读取路径
        self.delta_dropout = nn.Dropout(p=cfg.get('memory_dropout', 0.1))

    def forward(self, old_memory, observation_features, initialize=False):
        if old_memory.shape != (observation_features.shape[0], *self.coordinates.shape[1:]):
            raise ValueError(f'Memory shape mismatch: {old_memory.shape} vs {self.coordinates.shape}')

        slots = self.coordinates
        parts = (old_memory + slots, observation_features)
        values = torch.cat(parts, 1)

        roles = torch.cat([
            torch.zeros(old_memory.shape[:2], device=values.device, dtype=torch.long),
            torch.ones(observation_features.shape[:2], device=values.device, dtype=torch.long)
        ], 1)

        task = 3 if initialize else 0
        hidden = self.backbone.hidden(values, task, roles)
        memory_hidden = hidden[:, :old_memory.shape[1]]

        with torch.autocast('cuda', enabled=False):
            delta = self.memory_head(memory_hidden.float())
            delta = self.delta_dropout(delta)   # ← V3 新增
            return old_memory + delta


class DirectFlowStudentV3(nn.Module):
    def __init__(self, cfg, encoder, reader_type=None):
        super().__init__()
        self.cfg = cfg
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])

        coordinates = torch.randn(1, cfg['slots'], cfg['dimension']) * 0.02
        self.writer = DirectFlowWriterV3(cfg, coordinates)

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
        evidence = self.adapter(layout_records(layout))
        old = torch.zeros_like(self.writer.coordinates)
        return self.writer(old, evidence, initialize=True)

    def write(self, memory, observation):
        obs_features = self.adapter(observation_records(observation))
        return self.writer(memory, obs_features, initialize=False)

    def read(self, memory, query):
        return self.reader(memory, query)
