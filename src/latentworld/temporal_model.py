"""Shared event/query time coordinates without a query-to-classifier path."""
import math

import torch
from torch import nn

from .binding_model import BindingTeacher, FactReader
from .flow_data import KINDS


class SharedTimeEncoding(nn.Module):
    """Continuous Fourier coordinates, in actual step units rather than t/100."""
    def __init__(self, features, dimension):
        super().__init__()
        if features < 4 or features % 2:
            raise ValueError('Time feature dimension must be even and at least four')
        self.register_buffer('frequencies', torch.exp(torch.linspace(math.log(.01), math.log(1.), features // 2)))
        self.project = nn.Sequential(nn.Linear(features, dimension), nn.SiLU(), nn.LayerNorm(dimension))

    def forward(self, times):
        times = torch.as_tensor(times, device=self.frequencies.device, dtype=torch.float32)
        if not torch.isfinite(times).all() or (times < 0).any():
            raise ValueError('Time coordinates must be finite and nonnegative')
        phase = times[..., None] * self.frequencies
        return self.project(torch.cat((phase.sin(), phase.cos()), -1))


class TemporalReader(FactReader):
    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder)
        d, width = cfg['dimension'], cfg['reader_hidden']
        # Registered once here; the evidence writer calls this EXACT same module.
        self.time_encoder = SharedTimeEncoding(cfg['time_features'], d)
        self.time_query = nn.Linear(d, width, bias=False)
        self.from_time_query = nn.Linear(d, width, bias=False)
        self.task = nn.Embedding(len(KINDS), width)
        nn.init.normal_(self.task.weight, std=.02)

    def query_values(self, query):
        base = super().query_values(query)
        at = query.time if query.at_time is None else query.at_time
        clock = self.time_query(self.time_encoder([at])).unsqueeze(0)
        if query.from_time is not None:
            clock = clock + self.from_time_query(self.time_encoder([query.from_time])).unsqueeze(0)
        return base + clock + self.task.weight[KINDS.index(query.kind)].view(1, 1, -1)


class TemporalTeacher(BindingTeacher):
    reader_class = TemporalReader

    def __init__(self, cfg, encoder, compressed=False):
        super().__init__(cfg, encoder, compressed)
        self.fact_time_norm = nn.LayerNorm(cfg['dimension'])

    def fact_values(self, records):
        base = super().fact_values(records)
        times = [0. if r['event_time'] is None else r['event_time'] for r in records]
        present = base.new_tensor([r['event_time'] is not None for r in records]).view(1, -1, 1)
        clock = self.reader.time_encoder(times).unsqueeze(0) * present
        return self.fact_time_norm(base + clock)


def load_temporal_warm_start(model, saved):
    """Upgrade legacy weights with explicitly named new modules only."""
    if any(k.startswith('reader.time_encoder.') for k in saved['model']):
        model.load_state_dict(saved['model'])
        return []
    result = model.load_state_dict(saved['model'], strict=False)
    allowed = ('reader.time_encoder.', 'reader.time_query.', 'reader.from_time_query.',
               'reader.task.', 'fact_time_norm.')
    if result.unexpected_keys or any(not k.startswith(allowed) for k in result.missing_keys):
        raise ValueError('Unexpected temporal warm-start mismatch: ' + str(result))
    return list(result.missing_keys)
