"""Public evidence and typed queries for the v2 method; truth stays in supervision."""
from dataclasses import dataclass
import math

from .data import history_example, locations


KINDS = ('current_location', 'last_seen', 'observed_at', 'observed_location_changed')


@dataclass(frozen=True)
class Query:
    kind: str
    subject: str
    candidates: tuple
    time: float
    at_time: float = None
    from_time: float = None

    def __post_init__(self):
        object.__setattr__(self, 'candidates', tuple(self.candidates))
        if self.kind not in KINDS or not self.subject or not self.candidates:
            raise ValueError('Invalid structured query')
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError('Duplicate query candidates')
        for value in (self.time, self.at_time, self.from_time):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError('Invalid query time')
        if any(v is not None and v > self.time for v in (self.at_time, self.from_time)):
            raise ValueError('History query points into the future')
        if self.kind == 'observed_at' and self.at_time is None:
            raise ValueError('observed_at requires at_time')
        if self.kind == 'observed_location_changed' and (self.from_time is None or self.at_time is None):
            raise ValueError('Observed change requires both times')
        if self.kind == 'observed_location_changed' and self.from_time > self.at_time:
            raise ValueError('Observed change times are reversed')


def validate_observation(event):
    allowed = {'event_id', 'time', 'location', 'exhaustive', 'detection_probability', 'records'}
    if set(event) != allowed:
        raise ValueError('Observation contains unexpected or missing fields')
    if not isinstance(event['time'], (int, float)) or not math.isfinite(event['time']) or event['time'] < 0:
        raise ValueError('Invalid observation time')
    if not 0 <= event['detection_probability'] <= 1 or not isinstance(event['exhaustive'], bool):
        raise ValueError('Invalid observation reliability')
    if not isinstance(event['location'], str) or not isinstance(event['event_id'], str):
        raise ValueError('Invalid public observation reference')
    if event['exhaustive'] and event['detection_probability'] < 1:
        raise ValueError('An imperfect detector cannot assert exhaustive observation')
    for record in event['records']:
        if set(record) != {'description', 'label', 'category', 'relation'}:
            raise ValueError('Unsafe observation record')
        if not all(isinstance(v, str) for v in record.values()):
            raise ValueError('Observation descriptors must be strings')


def observation_records(event):
    validate_observation(event)
    features = [event['time'] / 100, float(event['exhaustive']), event['detection_probability'], 1., 0., 0., 0., 0.]
    records = [{'text': 'Inspected ' + event['location'], 'features': features}]
    # Canonical local serialization for the causal Teacher, independent of input list order.
    for r in sorted(event['records'], key=lambda x: tuple(x[k] for k in sorted(x))):
        records.append({'text': '%s; class %s; category %s; %s %s' %
                        (r['description'].replace('_', ' '), r['label'], r['category'], r['relation'], event['location']),
                        'features': features})
    return records


def layout_records(context):
    if set(context) != {'nodes', 'edges'}:
        raise ValueError('Only public static layout is allowed')
    records, ids = [], set()
    for node in sorted(context['nodes'], key=lambda n: n['id']):
        if set(node) != {'id', 'type', 'description', 'label', 'category'} or node['type'] not in ('house', 'floor', 'room', 'furniture'):
            raise ValueError('Layout contains non-public or object state')
        if node['id'] in ids:
            raise ValueError('Duplicate layout reference')
        ids.add(node['id'])
        records.append({'text': '%s %s %s' % (node['id'], node['type'], node['description'].replace('_', ' ')),
                        'features': [0., 0., 1., 0., 1., 0., 0., 0.]})
    for edge in sorted(context['edges'], key=lambda e: (e['source'], e['relation'], e['target'])):
        if set(edge) != {'source', 'target', 'relation'} or edge['source'] not in ids or edge['target'] not in ids:
            raise ValueError('Unsafe layout edge')
        records.append({'text': '%s %s %s' % (edge['source'], edge['relation'], edge['target']),
                        'features': [0., 0., 1., 0., 1., 0., 0., 0.]})
    return records or [{'text': 'Empty public layout', 'features': [0.] * 8}]


def prefix_records(context, events, time):
    records = layout_records(context)
    previous, seen = -1, set()
    for event in events:
        validate_observation(event)
        if event['time'] < previous or event['time'] > time or event['event_id'] in seen:
            raise ValueError('Invalid observation prefix: future, duplicate, or out-of-order event')
        previous = event['time']
        seen.add(event['event_id'])
        records.extend(observation_records(event))
    return records


def query_records(query):
    if not isinstance(query, Query):
        raise TypeError('Reader accepts a Query, not free text or truth records')
    at = query.time if query.at_time is None else query.at_time
    before = at if query.from_time is None else query.from_time
    features = [query.time / 100, at / 100, before / 100, 0., 0., 1., KINDS.index(query.kind) / 3, 0.]
    return [{'text': '%s; %s; candidate %s' % (query.kind, query.subject.replace('_', ' '), c),
             'features': features} for c in query.candidates]


def current_query(public, index):
    item = public['steps'][index]
    return Query('current_location', item['query']['description'], tuple(locations(public['context'])), item['observation']['time'])


def history_queries(events, subject, options, time):
    """Labels depend only on actual observations, including the unknown outcome."""
    for event in events:
        validate_observation(event)
        if event['time'] > time:
            raise ValueError('Future event in history supervision')
    result = []
    for old_kind, kind in [('last', 'last_seen'), ('at', 'observed_at'), ('change', 'observed_location_changed')]:
        example = history_example(events, {'description': subject}, list(options), time, old_kind)
        q = example['queries'][0]
        result.append((Query(kind, example['subject'], tuple(example['candidates']), time,
                             q['at_time'], q['from_time'] if old_kind == 'change' else None), tuple(example['positives'])))
    return result


def prefix_supervision(public, labels, prefix):
    """M[prefix] predicts the NEXT step, before its observation is available."""
    if not 0 <= prefix <= len(public['steps']):
        raise ValueError('Invalid prefix index')
    result = []
    if prefix < len(public['steps']):
        result.append((current_query(public, prefix), tuple(labels['steps'][prefix]['positive_locations'])))
    if prefix:
        events = [x['observation'] for x in public['steps'][:prefix]]
        result.extend(history_queries(events, public['steps'][prefix - 1]['query']['description'],
                                      locations(public['context']), events[-1]['time']))
    return result
