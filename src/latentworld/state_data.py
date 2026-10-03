"""Train/validation evidence transforms; simulator truth is only a label."""
import copy
from dataclasses import replace
from collections import defaultdict

from .data import locations
from .flow_data import Query, current_query, prefix_records


def seen_locations(events, subject):
    seen = defaultdict(set)
    for event in events:
        if any(r['description'] == subject for r in event['records']):
            seen[event['time']].add(event['location'])
    return dict(seen)


def latest_pools(public, prefix):
    if not 0 <= prefix <= len(public['steps']):
        raise ValueError('Invalid observation prefix')
    events = [s['observation'] for s in public['steps'][:prefix]]
    subjects = {s['query']['description'] for s in public['steps'][:min(prefix + 1, len(public['steps']))]}
    subjects.update(r['description'] for e in events for r in e['records'])
    now = events[-1]['time'] if events else 0
    candidates = tuple(locations(public['context'])) + ('unknown',)
    pools = {'known': [], 'unknown': [], 'moved': []}
    for subject in sorted(subjects):
        seen = seen_locations(events, subject)
        target = tuple(sorted(seen[max(seen)])) if seen else ('unknown',)
        example = (Query('last_seen', subject, candidates, now), target)
        pools['known' if seen else 'unknown'].append(example)
        values = [seen[t] for t in sorted(seen)]
        if any(a != b for a, b in zip(values, values[1:])):
            pools['moved'].append(example)
    return pools


def state_supervision(public, labels, prefix, rng):
    # Crucial benchmark convention: memory sees steps[:prefix]; current target is steps[prefix].
    pools = latest_pools(public, prefix)
    examples = []
    if prefix < len(public['steps']):
        examples.append((current_query(public, prefix), tuple(labels['steps'][prefix]['positive_locations'])))
    for bucket in ('known', 'unknown'):
        choices = pools[bucket]
        if bucket == 'known' and pools['moved'] and rng.random() < .5:
            choices = pools['moved']
        if choices:
            examples.append(rng.choice(choices))
    return examples, {key: len(value) for key, value in pools.items()}


def rename_evidence(context, events, mapping):
    options = set(locations(context))
    if set(mapping) != options or set(mapping.values()) != options:
        raise ValueError('Location IDs must be renamed by a bijection over public references')
    changed_context, changed_events = copy.deepcopy(context), copy.deepcopy(events)
    for node in changed_context['nodes']:
        node['id'] = mapping.get(node['id'], node['id'])
    for edge in changed_context['edges']:
        for key in ('source', 'target'):
            edge[key] = mapping.get(edge[key], edge[key])
    for event in changed_events:
        event['location'] = mapping[event['location']]
    return changed_context, changed_events


def rename_examples(examples, mapping):
    return [(replace(q, candidates=tuple(mapping.get(c, c) for c in q.candidates)),
             tuple(mapping.get(p, p) for p in positive)) for q, positive in examples]


def augment_prefix(public, prefix, examples, rng):
    options = locations(public['context'])
    shuffled = list(options)
    rng.shuffle(shuffled)
    mapping = dict(zip(options, shuffled))
    events = [s['observation'] for s in public['steps'][:prefix]]
    context, events = rename_evidence(public['context'], events, mapping)
    return context, events, rename_examples(examples, mapping)


def replace_latest_observed_fact(context, events, subject, destination):
    """Counterfactual changes only this description's latest sighting, not co-observed objects."""
    seen = seen_locations(events, subject)
    if not seen or destination not in locations(context) or destination in seen[max(seen)]:
        raise ValueError('Choose a distinct legal latest location')
    at = max(seen)
    changed, moved = [], []
    for event in copy.deepcopy(events):
        if event['time'] == at:
            moved.extend(r for r in event['records'] if r['description'] == subject)
            event['records'] = [r for r in event['records'] if r['description'] != subject]
        changed.append(event)
    ids = {e['event_id'] for e in changed}
    event_id = 'latest-fact-counterfactual'
    while event_id in ids:
        event_id += ':new'
    original = next(e for e in events if e['time'] == at and any(r['description'] == subject for r in e['records']))
    changed.append(dict(event_id=event_id, time=at, location=destination, exhaustive=False,
                        detection_probability=original['detection_probability'], records=moved))
    changed.sort(key=lambda e: e['time'])
    prefix_records(context, changed, events[-1]['time'])
    return changed


def world_movement_flags(public, labels):
    """Evaluation-only: an identified matching object actually moved between truth snapshots.

    No object IDs or world truth are passed to a model or an observation transform.
    Newly appearing/disappearing objects alone are not called movement.
    """
    previous, moved, flags = {}, set(), []
    for step, truth in zip(public['steps'], labels['steps']):
        current = {r['object_id']: (location, r['description'])
                   for location, records in truth['world'].items() for r in records}
        moved.update(key for key, value in current.items() if key in previous and previous[key][0] != value[0])
        flags.append(any(key in moved and value[1] == step['query']['description'] for key, value in current.items()))
        previous = current
    return flags
