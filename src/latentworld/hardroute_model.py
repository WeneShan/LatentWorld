"""Actual P4 Direct model with an observation-prefix hard fallback route."""

from collections import Counter

import torch

from .real_direct_data import real_query_records, real_records
from .temporal_model import TemporalReader, TemporalTeacher


class HardRouteReader(TemporalReader):
    """Keep the original Reader for seen objects; use the fitted prior otherwise.

    The route is populated only by ``HardRouteTeacher.forward`` from the public
    observation prefix.  No simulator labels, next-step truth, or hidden object
    IDs enter the decision.  A zero-valued dependency on memory keeps the
    prior-only listwise loss differentiable without training the fixed prior.
    """

    query_records = staticmethod(real_query_records)

    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder)
        self.prior = {}
        self.observed_subjects = set()
        self.candidate_categories = {}
        self.last_route = None

    def set_route(self, context, events, prior):
        self.prior = prior
        self.observed_subjects = {
            record['description']
            for event in events
            for record in event['records']
        }
        self.candidate_categories = {
            node['id']: node['category']
            for node in context['nodes']
            if node['type'] == 'furniture'
        }
        self.last_route = None

    def _prior_logits(self, query, memory):
        category_counts = self.prior.get(query.subject_category, {})
        multiplicity = Counter(self.candidate_categories.get(candidate, '')
                               for candidate in query.candidates)
        values = [category_counts.get(self.candidate_categories.get(candidate, ''), 0)
                  / max(1, multiplicity[self.candidate_categories.get(candidate, '')])
                  for candidate in query.candidates]
        if not any(values):
            # This is a legitimate fitted-prior miss. Keep all candidates tied
            # rather than inventing an answer from the query list position.
            values = [0.] * len(query.candidates)
        logits = memory.new_tensor(values).view(1, -1)
        return logits + memory.sum() * 0.

    def forward(self, memory, query):
        if query.subject not in self.observed_subjects:
            self.last_route = 'prior'
            return self._prior_logits(query, memory)
        self.last_route = 'observed'
        return super().forward(memory, query)


class HardRouteTeacher(TemporalTeacher):
    """The P4 Direct path with only the learned fallback selection replaced."""

    reader_class = HardRouteReader

    def __init__(self, cfg, encoder, prior):
        super().__init__(cfg, encoder, compressed=False)
        self.prior = prior

    def set_compression(self, compressed):
        if compressed:
            raise ValueError('Hard-route Direct diagnostic forbids compression')
        super().set_compression(False)

    def forward(self, context, events, now):
        self.reader.set_route(context, events, self.prior)
        return self.encode_records(real_records(context, events, now))
