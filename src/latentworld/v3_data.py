"""Evidence-only alignment and balanced, resumable trajectory supervision."""
from collections import defaultdict
import random

from .data import locations
from .flow_data import Query, current_query, layout_records, observation_records, validate_observation

HISTORY_KINDS = ('last_seen', 'observed_at', 'observed_location_changed')


def history_buckets(public, prefix):
    """Finite legal query pools; no hidden labels, invented objects or zero intervals.

    Known/unknown time queries use the same time/interval pool. The subject
    vocabulary consists only of past/current public requests and observations.
    """
    events = [s['observation'] for s in public['steps'][:prefix]]
    pools = {kind: {'known': [], 'unknown': []} for kind in HISTORY_KINDS}
    if not events:
        return pools
    now = events[-1]['time']
    sightings = defaultdict(lambda: defaultdict(set))
    subjects = {s['query']['description'] for s in public['steps'][:min(prefix + 1, len(public['steps']))]}
    for event in events:
        validate_observation(event)
        if event['time'] > now:
            raise ValueError('Future evidence')
        for record in event['records']:
            subject = record['description']
            subjects.add(subject)
            sightings[subject][event['time']].add(event['location'])
    subjects = sorted(subjects)
    options = tuple(locations(public['context'])) + ('unknown',)

    def add(kind, subject, positives, at=None, before=None):
        bucket = 'unknown' if positives == ('unknown',) else 'known'
        candidates = ('changed', 'unchanged', 'unknown') if kind == HISTORY_KINDS[2] else options
        pools[kind][bucket].append((Query(kind, subject, candidates, now, at, before), positives))

    for subject in subjects:
        seen = sightings[subject]
        positives = tuple(sorted(seen[max(seen)])) if seen else ('unknown',)
        add('last_seen', subject, positives)
    # Bound pool construction while preserving real timestamps and class balance.
    rng = random.Random(f'{public["seed"]}:{prefix}:history-pools-v3')
    observed_pairs = [(subject, t) for subject in subjects for t in sightings[subject]]
    rng.shuffle(observed_pairs)
    for subject, t in observed_pairs[:128]:
        add('observed_at', subject, tuple(sorted(sightings[subject][t])), t)
        unknown = [s for s in subjects if t not in sightings[s]]
        if unknown:
            add('observed_at', rng.choice(unknown), ('unknown',), t)
    intervals = set()
    for subject in subjects:
        times = sorted(sightings[subject])
        for before, at in zip(times, times[1:]):
            intervals.add((before, at))
            answer = 'changed' if sightings[subject][before] != sightings[subject][at] else 'unchanged'
            add(HISTORY_KINDS[2], subject, (answer,), at, before)
    if not intervals:
        times = sorted({e['time'] for e in events})
        intervals.update(zip(times, times[1:]))
    for before, at in sorted(intervals):
        unknown = [s for s in subjects if before not in sightings[s] or at not in sightings[s]]
        if unknown:
            add(HISTORY_KINDS[2], rng.choice(unknown), ('unknown',), at, before)
    return pools


def balanced_history(public, prefix, rng):
    pools = history_buckets(public, prefix)
    examples, availability = [], {}
    for kind, buckets in pools.items():
        availability[kind] = {key: len(values) for key, values in buckets.items()}
        if not all(buckets.values()):
            continue  # caller may use a legal companion prefix; never fabricate labels
        known = buckets['known']
        if kind == HISTORY_KINDS[2]:
            changed = [x for x in known if x[1] == ('changed',)]
            unchanged = [x for x in known if x[1] == ('unchanged',)]
            choices = [bucket for bucket in (changed, unchanged) if bucket]
            known = rng.choice(choices)
        examples.extend((rng.choice(known), rng.choice(buckets['unknown'])))
    return examples, availability


def supervision(public, labels, prefix, rng):
    examples, availability = balanced_history(public, prefix, rng)
    if prefix < len(public['steps']):
        examples.insert(0, (current_query(public, prefix), tuple(labels['steps'][prefix]['positive_locations'])))
    return examples, availability


class PrefixSampler:
    """Shuffle within temporal strata, interleave strata; cover every prefix once."""
    def __init__(self, lengths, seed):
        self.lengths = list(lengths)
        self.rng = random.Random(seed)
        self.epoch, self.position, self.order = -1, 0, []

    def _renew(self):
        groups = defaultdict(list)
        for scene, length in enumerate(self.lengths):
            for prefix in range(length + 1):
                groups[min(9, prefix * 10 // (length + 1))].append((scene, prefix))
        for values in groups.values():
            self.rng.shuffle(values)
        self.order = []
        while any(groups.values()):
            keys = list(groups)
            self.rng.shuffle(keys)
            self.order.extend(groups[k].pop() for k in keys if groups[k])
        self.position = 0
        self.epoch += 1

    def next(self):
        if self.position == len(self.order):
            self._renew()
        item = self.order[self.position]
        self.position += 1
        return item

    def state_dict(self):
        return dict(lengths=self.lengths, rng=self.rng.getstate(), epoch=self.epoch,
                    position=self.position, order=self.order)

    def load_state_dict(self, state):
        if state['lengths'] != self.lengths:
            raise ValueError('Sampler dataset lengths changed')
        self.rng.setstate(state['rng'])
        self.epoch, self.position, self.order = state['epoch'], state['position'], state['order']


def alignment_examples(context, event):
    """Only public layout and this actual observation enter the alignment task."""
    records = layout_records(context) + observation_records(event)
    objects = sorted({r['description'].replace('_', ' ') for r in event['records']})
    triples = sorted({f'{r["description"].replace("_", " ")} | {r["relation"]} | {event["location"]}'
                      for r in event['records']})
    return [dict(kind=kind, records=records, question=question, answer=answer)
            for kind, question, answer in [
                ('location', 'Which location was inspected? Answer with only its location reference.', event['location']),
                ('time', 'At what time was this observation obtained? Answer with only the number.', f'{event["time"]:g}'),
                ('objects', 'List the observed object descriptions in alphabetical order, separated by semicolons. '
                 'Write none if empty.', '; '.join(objects) or 'none'),
                ('relations', 'List observed triples as object | relation | location, in alphabetical order, '
                 'separated by semicolons. Write none if empty.', '; '.join(triples) or 'none')]]
