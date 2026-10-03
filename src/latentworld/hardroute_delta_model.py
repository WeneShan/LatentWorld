"""Actual P4 modules, exposed at the pre-head boundary for a causal ladder.

D0 preserves p4_layout. D1 changes the feature/serialization interface to the
EXACT old P4 FeatureProjectors, retaining the p4_layout object/latest selector.
D2 replaces that selector with FactReader.read_features. D3 enables the exact
TemporalReader/TemporalTeacher time additions. D4 switches similarity to the
unchanged old FactReader.head. No ELF/Candidate Transformer is substituted.
"""
import math

import torch
from torch.nn import functional as F

from .binding_model import FactReader
from .hardroute_model import HardRouteReader, HardRouteTeacher
from .real_direct_data import real_records
from .reference_data import identity_code
from .reference_model import ReferencePointer
from .temporal_model import TemporalReader, TemporalTeacher


class HardRouteReferencePointer(ReferencePointer):
    """D0: remove learned null selection, retain all other pointer operations."""
    def forward(self, batch, details=False):
        q = self.encode_object(batch['query'], batch, 'query_')
        objects = self.encode_object(batch['event_objects'], batch, 'event_')
        event_logits = (torch.einsum('bd,bed->be', q, objects) - .5) * self.object_scale.exp().clamp(max=4096)
        event_logits = (event_logits + batch['age'] * self.recency_scale.exp().clamp(max=2048)).masked_fill(~batch['event_mask'], -torch.inf)
        seen = batch['route_seen'].bool()
        null = self.null_bias.expand(len(q), 1).masked_fill(seen[:, None], -torch.inf)
        attention = torch.cat((event_logits, null), -1).softmax(-1)
        values = self.encode_location(batch['event_locations'], batch, 'event_location_')
        candidates = self.encode_location(batch['candidates'], batch, 'candidate_')
        read = torch.einsum('be,bed->bd', attention[:, :-1], values)
        logits = torch.einsum('bd,bcd->bc', read, candidates) * self.scale.exp().clamp(max=100)
        prior = batch['prior'] / batch['prior'].amax(-1, keepdim=True).clamp_min(1e-8)
        logits = logits + prior * self.tie_prior_scale.exp().clamp(max=1)
        logits = torch.where(seen[:, None], logits, prior * self.prior_scale.exp().clamp(max=100))
        logits = logits.masked_fill(~batch['candidate_mask'], -torch.inf)
        extra = dict(null_weight=(~seen).float(), attention=attention, read=read)
        return (logits, extra) if details else logits


class ActualPathReader(HardRouteReader):
    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder)
        self.family = cfg['delta_family']
        self.pointer_cfg = cfg['pointer_config']
        if self.family == 'd1':
            self.selector = ReferencePointer(self.pointer_cfg, 'p4_layout', encoder.dimension)
            # The selector's location/scoring modules are never a skip path.
            for name, param in self.selector.named_parameters():
                if not name.startswith(('object.', 'object_extra.', 'object_scale', 'recency_scale')):
                    param.requires_grad_(False)
        self.pointer_scale = torch.nn.Parameter(torch.tensor(math.log(math.sqrt(cfg['reader_hidden']))),
                                                requires_grad=self.family != 'd4')
        if self.family != 'd4':
            self.head.requires_grad_(False)
        if self.family in ('d1', 'd2'):
            for name in ('time_encoder', 'time_query', 'from_time_query', 'task'):
                getattr(self, name).requires_grad_(False)

    def set_route(self, context, events, prior):
        super().set_route(context, events, prior)
        self.context, self.events = context, events

    def query_values(self, query):
        if self.family in ('d1', 'd2'):
            return FactReader.query_values(self, query)
        return TemporalReader.query_values(self, query)

    def _selector_read(self, memory, query):
        records = real_records(self.context, self.events, self.events[-1]['time'] if self.events else 0.)
        indices = [j for j, r in enumerate(records) if r['fact'] is not None]
        facts = [r for e in self.events for r in e['records']]
        device = memory.device
        cfg, encoder = self.pointer_cfg, self.adapter.encoder
        qtext = f'{query.subject} {query.subject_label} {query.subject_category}'
        text = [f"{r['description']} {r['label']} {r['category']}" for r in facts]
        batch = dict(
            query_category=identity_code('category', query.subject_category, cfg['category_dim']).to(device)[None],
            query_semantic=encoder.pool([qtext]).float(),
            event_category=torch.stack([identity_code('category', r['category'], cfg['category_dim']) for r in facts]).to(device)[None],
            event_semantic=encoder.pool(text).float()[None])
        q = self.selector.encode_object(identity_code('object', query.subject, cfg['object_dim']).to(device)[None], batch, 'query_')
        raw_objects = torch.stack([identity_code('object', r['description'], cfg['object_dim']) for r in facts]).to(device)[None]
        objects = self.selector.encode_object(raw_objects, batch, 'event_')
        scores = (torch.einsum('bd,bed->be', q, objects) - .5) * self.selector.object_scale.exp().clamp(max=4096)
        times = memory.new_tensor([r['event_time'] for r in records if r['fact'] is not None])
        scores = scores + ((times - query.time) / max(1., query.time))[None] * self.selector.recency_scale.exp().clamp(max=2048)
        # Exact original values projection bridges the old memory/query widths.
        values = self.values(self.memory_norm(memory))[:, indices]
        return torch.einsum('be,bed->bd', scores.softmax(-1), values)[:, None].expand(-1, len(query.candidates), -1)

    def read_features(self, memory, query):
        if self.family == 'd1':
            return self._selector_read(memory, query)
        return FactReader.read_features(self, memory, query)

    def forward(self, memory, query):
        if query.subject not in self.observed_subjects:
            self.last_route = 'prior'
            return self._prior_logits(query, memory)
        self.last_route = 'observed'
        read = self.read_features(memory, query)
        if self.family == 'd4':
            return self.head(read).squeeze(-1)
        candidates = self.query_values(query)
        return (F.normalize(read, dim=-1) * F.normalize(candidates, dim=-1)).sum(-1) * self.pointer_scale.exp().clamp(max=100)


class ActualPathTeacher(HardRouteTeacher):
    reader_class = ActualPathReader

    def __init__(self, cfg, encoder, prior):
        super().__init__(cfg, encoder, prior)
        if cfg['delta_family'] in ('d1', 'd2'):
            self.fact_time_norm.requires_grad_(False)

    def fact_values(self, records):
        if self.cfg['delta_family'] in ('d1', 'd2'):
            return self.adapter(records).float()
        return TemporalTeacher.fact_values(self, records)


def build_hard_delta_model(cfg, stage, encoder=None, prior=None):
    family = stage.split('_', 1)[0]
    if family == 'd0':
        return HardRouteReferencePointer(cfg, 'p4_layout', cfg['semantic_dim'])
    if family not in ('d1', 'd2', 'd3', 'd4'):
        raise ValueError('Unknown actual-path stage: ' + stage)
    core = dict(cfg['direct_config'], delta_family=family, pointer_config=cfg)
    return ActualPathTeacher(core, encoder, prior)
