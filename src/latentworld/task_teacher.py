"""Task-supervised set encoder. No language Teacher or answer-token targets."""
import torch
from torch import nn

from .flow_data import prefix_records
from .flow_model import FeatureProjector, LatentBottleneck, make_reader


class TaskHistoryTeacher(nn.Module):
    teacher_fp32 = True

    def __init__(self, cfg, encoder):
        super().__init__()
        self.cfg = cfg
        d = cfg['dimension']
        self.adapter = FeatureProjector(cfg, encoder, d)
        layer = nn.TransformerEncoderLayer(d, cfg.get('history_heads', 8), 4 * d,
            dropout=0., activation='gelu', norm_first=True, batch_first=True)
        self.history_encoder = nn.TransformerEncoder(layer, cfg.get('history_depth', 2),
                                                     enable_nested_tensor=False)
        self.bottleneck = LatentBottleneck(cfg, d)
        self.reader = make_reader(cfg, encoder)

    @property
    def device(self):
        return self.bottleneck.queries.device

    def frozen_modules(self):
        text_model = getattr(self.adapter.encoder, 'model', None)
        return () if text_model is None else (text_model,)

    def encode_records(self, records):
        if not records or len(records) > self.cfg.get('max_history_records', 2048):
            raise ValueError('Full history exceeds record limit; truncation is forbidden')
        # Time and reference identity are content. There is no row-index position.
        with torch.autocast(self.device.type, enabled=False):
            hidden = self.history_encoder(self.adapter(records).float())
            return self.bottleneck(hidden).float()

    def forward(self, context, events, time):
        return self.encode_records(prefix_records(context, events, time))

    def freeze(self):
        self.requires_grad_(False)
        self.reader.freeze()
        self.eval()
        return self
