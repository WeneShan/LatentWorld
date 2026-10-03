"""Simultaneous old/new time questions on one unchanged evidence memory."""
from .binding_data import RenamingBindingSampler, sightings


class TemporalBindingSampler(RenamingBindingSampler):
    def __init__(self, bank, tasks, seed):
        super().__init__(bank, tasks, seed)
        self.temporal_counts = dict(earlier_known=0, latest_known=0, unknown=0)

    def temporal_batch(self, item, subject):
        seen = sightings(item, subject)
        if len(seen) < 2 or seen[-2][1] == seen[-1][1]:
            raise ValueError('Temporal contrast needs a same-object location conflict')
        times = [item['events'][i]['time'] for i, _ in seen[-2:]]
        known = [next((q, p) for q, p in item['examples'] if q.kind == 'observed_at'
                      and q.subject == subject and q.at_time == t) for t in times]
        unknown = [(q, p) for q, p in item['examples'] if q.kind == 'observed_at' and p == ('unknown',)]
        if not unknown:
            raise ValueError('Temporal contrast needs unknown supervision too')
        # Prefer a seen object at a missing time where that stratum is possible.
        seen_unknown = [x for x in unknown if sightings(item, x[0].subject)]
        selected = [self.rng.choice(seen_unknown or unknown), self.rng.choice(unknown)]
        self.temporal_counts['earlier_known'] += 1
        self.temporal_counts['latest_known'] += 1
        self.temporal_counts['unknown'] += 2
        return known, selected

    def state_dict(self):
        return dict(super().state_dict(), temporal_counts=dict(self.temporal_counts), temporal_version=1)

    def load_state_dict(self, value):
        if value.get('temporal_version') != 1:
            raise ValueError('Missing temporal sampler resume state')
        super().load_state_dict(value)
        self.temporal_counts = dict(value['temporal_counts'])
