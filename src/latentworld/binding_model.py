"""Evidence-tuple / Reader diagnosis; no LLM, graph memory or Flow targets."""
import math

import torch
from torch import nn

from .flow_data import prefix_records, query_records
from .flow_model import FeatureProjector, LatentBottleneck, MemoryReader


def fact_records(context, events, now):
    # Reuse the strict public-evidence boundary; never accept queries or labels.
    prefix_records(context, events, now)
    records = []
    for event in events:
        features = [event['time'] / 100., float(event['exhaustive']),
                    event['detection_probability'], 1., 0., 0., 0., 0.]
        for obj in event['records']:
            fact = dict(subject=obj['description'], relation=obj['relation'],
                        location=event['location'], time=event['time'],
                        reliability=event['detection_probability'], exhaustive=event['exhaustive'])
            text = (f"{fact['subject'].replace('_', ' ')} --{fact['relation']}--> {fact['location']}"
                    f" @ time {fact['time']:g}; detection probability {fact['reliability']:g};"
                    f" exhaustive {str(fact['exhaustive']).lower()}")
            records.append(dict(text=text, features=features, fact=fact, event_time=event['time']))
        if not event['records']:
            records.append(dict(text=f"Inspected {event['location']} @ time {event['time']:g}; no detections",
                                features=features, fact=None, event_time=event['time']))
    # Empty observed history is evidence content. It differs from the zero-memory intervention.
    return records or [dict(text='No observations have been obtained', features=[0.] * 8, fact=None, event_time=None)]


def binding_query_records(query):
    records = query_records(query)
    for record in records:
        record['text'] += f"; now {query.time:g}"
        if query.at_time is not None:
            record['text'] += f"; at time {query.at_time:g}"
        if query.from_time is not None:
            record['text'] += f"; from time {query.from_time:g}"
    return records


class FactReader(MemoryReader):
    """Queries control retrieval, including a fixed zero-valued no-match option.

    Single-key softmax always equals one, so an unmodified attention-only reader
    cannot distinguish candidates when the direct history contains one fact.
    The null alternative fixes that degeneracy without a query-to-head path.
    Its log(K) weight keeps the no-match prior stable as the memory length changes.
    The head preserves retrieval amplitude instead of normalizing it away.
    """
    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder)
        width = cfg['reader_hidden']
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    query_records = staticmethod(binding_query_records)

    def query_values(self, query):
        return self.adapter(self.query_records(query)).float()

    def read_features(self, memory, query):
        """Expose the exact existing attention output before the final head."""
        with torch.autocast(memory.device.type, enabled=False):
            q = self.query_values(query)
            values = self.memory_norm(memory.float())
            count = values.shape[1]
            if count < 1:
                raise ValueError('Reader requires evidence or the empty-history token')
            values = torch.cat((values, torch.zeros_like(values[:, :1])), 1)
            keys, values = self.keys(values), self.values(values)
            mask = q.new_zeros((q.shape[1], count + 1))
            mask[:, -1] = math.log(count)
            read = torch.zeros_like(q)
            for attention in self.attention:
                read, _ = attention(self.query_norm(q + read), keys, values,
                                    attn_mask=mask, need_weights=False)
            return read

    def forward(self, memory, query):
        return self.head(self.read_features(memory, query)).squeeze(-1)


class BindingTeacher(nn.Module):
    """The compression switch is the only architectural change between steps 1/3."""
    teacher_fp32 = True
    reader_class = FactReader

    def __init__(self, cfg, encoder, compressed=False):
        super().__init__()
        self.cfg = cfg
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])
        self.bottleneck = LatentBottleneck(cfg, cfg['dimension'])
        self.reader = self.reader_class(cfg, encoder)
        self.set_compression(compressed)

    def set_compression(self, compressed):
        self.compressed = bool(compressed)
        self.bottleneck.requires_grad_(self.compressed)

    def encode_records(self, records):
        if not records or len(records) > self.cfg['max_history_records']:
            raise ValueError('Invalid evidence length; truncation is forbidden')
        device = self.bottleneck.queries.device
        with torch.autocast(device.type, enabled=False):
            facts = self.fact_values(records)
            return self.bottleneck(facts).float() if self.compressed else facts

    def fact_values(self, records):
        return self.adapter(records).float()

    def forward(self, context, events, now):
        return self.encode_records(fact_records(context, events, now))

    def frozen_modules(self):
        value = getattr(self.adapter.encoder, 'model', None)
        return () if value is None else (value,)
