"""Real SGM current queries and deterministic rule targets, without world-state inputs."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import re

from .binding_model import binding_query_records
from .common import digest, write_json
from .data import locations
from .flow_data import Query, current_query, prefix_records
from .flow_model import location_reference_code
from .state_data import seen_locations
from .v3_metrics import prior_scores


@dataclass(frozen=True)
class RealCurrentQuery(Query):
    subject_label: str = ''
    subject_category: str = ''


def real_query(public, prefix):
    q = current_query(public, prefix)
    item = public['steps'][prefix]['query']
    return RealCurrentQuery(q.kind, q.subject, q.candidates, q.time,
                            subject_label=item['label'], subject_category=item['category'])


def real_query_records(query):
    if not isinstance(query, RealCurrentQuery) or query.kind != 'current_location':
        raise ValueError('Real-direct diagnosis accepts only a typed public current query')
    records = binding_query_records(query)
    for record in records:
        record['text'] += f'; class {query.subject_label}; category {query.subject_category}'
    return records


def real_records(context, events, now):
    prefix_records(context, events, now)  # Strict validation before serialization.
    records = []
    for node in sorted(context['nodes'], key=lambda n: n['id']):
        records.append(dict(text=f"{node['id']}; {node['type']}; {node['description'].replace('_', ' ')}; "
            f"class {node['label']}; category {node['category']}",
            features=[0., 0., 1., 0., 1., 0., 0., 0.], fact=None, event_time=None))
    for edge in sorted(context['edges'], key=lambda e: (e['source'], e['relation'], e['target'])):
        records.append(dict(text=f"{edge['source']} {edge['relation']} {edge['target']}",
            features=[0., 0., 1., 0., 1., 0., 0., 0.], fact=None, event_time=None))
    for event in events:
        features = [event['time'] / 100., float(event['exhaustive']), event['detection_probability'], 1., 0., 0., 0., 0.]
        for obj in event['records']:
            fact = dict(subject=obj['description'], relation=obj['relation'], location=event['location'],
                        time=event['time'], reliability=event['detection_probability'], exhaustive=event['exhaustive'])
            records.append(dict(text=f"{obj['description'].replace('_', ' ')}; class {obj['label']}; category {obj['category']}; "
                f"{obj['relation']} {event['location']}; t={event['time']:g}; p={event['detection_probability']:g}; "
                f"exhaustive={str(event['exhaustive']).lower()}", features=features, fact=fact, event_time=event['time']))
        if not event['records']:
            records.append(dict(text=f"Inspected {event['location']}; t={event['time']:g}; no detections", features=features,
                                fact=None, event_time=event['time']))
    return records or [dict(text='Empty public evidence', features=[0.] * 8, fact=None, event_time=None)]


def rule_targets(public, prefix, prior):
    """No labels parameter. The fixed training-fitted prior is the rule's only learned asset.

    Supervise every exact maximizer. An arbitrary first-in-list tie breaker is not a
    learnable fact under ID/order augmentation. Record its original winner separately.
    """
    q = real_query(public, prefix)
    scores = prior_scores(prior, public, prefix)
    seen = seen_locations([s['observation'] for s in public['steps'][:prefix]], q.subject)
    latest = seen[max(seen)] if seen else set()
    scale = max(max(scores), 1.)
    values = [2. * (c in latest) + v / scale for c, v in zip(q.candidates, scores)]
    targets = tuple(c for c, v in zip(q.candidates, values) if v == max(values))
    return dict(query=q, positives=targets, scores=values, prior_scores=scores,
                canonical_winner=targets[0], source='last_observed' if latest else 'category_prior')


def reference_trace(text, dimension=64):
    names = sorted(set(re.findall(r'\blocation\s+(\d+)\b', text.lower())))
    return dict(canonical_ids=[f'location {int(n):02d}' for n in names],
                encoded_reference=location_reference_code(text, dimension).tolist())


def audit_dataset(datasets, prior, output=None):
    """Lightweight structural audit; truth is inspected only by the evaluator."""
    report = dict(status='running', splits={}, samples=[], test_accessed=False,
        padding='No candidate padding: each query has a separate variable-length attention call.',
        identity='Public description denotes a matching set, not a unique simulator object ID.',
        interface_repair='Public object/furniture label and category fields are now serialized. No hidden states or IDs are inputs.')
    for data in datasets:
        counts, objects = Counter(), defaultdict(set)
        candidate_counts, positive_counts, examples = Counter(), Counter(), []
        for i in range(len(data)):
            public, labels, _ = data.load(i)
            entry = data.entries[i]
            if digest(public) != entry['observations_hash'] or digest(labels) != entry['world_hash']:
                raise ValueError('Frozen trajectory hash mismatch')
            options = locations(public['context'])
            nodes = {n['id']: n for n in public['context']['nodes']}
            if len(set(options)) != len(options) or not options:
                raise ValueError('Missing/duplicate candidate references')
            if any(re.fullmatch(r'location \d+', c) is None for c in options):
                raise ValueError('Unrecognized real location reference')
            codes = [tuple(location_reference_code(c, 64).tolist()) for c in options]
            if len(set(codes)) != len(codes):
                raise ValueError('Canonical/hash alias among distinct candidates')
            events = [s['observation'] for s in public['steps']]
            real_records(public['context'], events, events[-1]['time'])
            if any(e['location'] not in options for e in events):
                raise ValueError('Observation has a non-candidate reference')
            candidate_counts[len(options)] += 1
            counts['duplicate_furniture_descriptions'] += len(options) - len({nodes[c]['description'] for c in options})
            for p, (step, truth) in enumerate(zip(public['steps'], labels['steps'])):
                q = real_query(public, p)
                positive = truth['positive_locations']
                derived = {c for c, records in truth['world'].items() if any(r['description'] == q.subject for r in records)}
                if set(positive) != derived or not derived or not derived <= set(options):
                    raise ValueError('Candidate labels disagree with description-matching simulator truth')
                if p and events[p-1]['time'] >= q.time:
                    raise ValueError('Next-state timing boundary is not strict')
                if q.candidates != tuple(options):
                    raise ValueError('Query/candidate order mismatch')
                objects[q.subject].add(step['query']['category'])
                positive_counts[len(positive)] += 1
                counts['current_queries'] += 1
                rule = rule_targets(public, p, prior)
                counts['rule_tied_queries'] += len(rule['positives']) > 1
                counts['rule_last_observed_queries'] += rule['source'] == 'last_observed'
                if len(examples) < 5 and i == len(examples) and p == min(10 + 15 * i, len(events)-1):
                    records = real_query_records(q)
                    examples.append(dict(split=data.split, scene=public['seed'], prefix=p, query=step['query'],
                        query_time=q.time, last_input_time=events[p-1]['time'] if p else None,
                        observations=[dict(time=e['time'], location=e['location'], records=e['records'],
                                           reference=reference_trace(e['location'])) for e in events[:p][-3:]],
                        candidates=[dict(index=j, raw_id=c, canonical_id=c, description=nodes[c]['description'],
                            label=nodes[c]['label'], category=nodes[c]['category'], truth_positive=c in positive,
                            rule_positive=c in rule['positives'], query_record=records[j],
                            reference=reference_trace(records[j]['text'])) for j, c in enumerate(options)]))
        report['samples'].extend(examples)
        report['splits'][data.split] = dict(scenes=len(data), counts=dict(counts),
            candidate_count_histogram=dict(candidate_counts), positive_count_histogram=dict(positive_counts),
            descriptions_with_multiple_categories=sum(len(x) > 1 for x in objects.values()),
            description_categories={k: sorted(v) for k, v in objects.items() if len(v) > 1})
    report['status'] = 'completed'
    if output:
        write_json(output, report)
    return report
