"""The same 64 episodes, reversible reference renaming, balanced task pools."""
import copy
from collections import Counter
from dataclasses import replace
import random

from .task_curriculum import OPTIONS, SUBJECTS, toy_examples

CURRENT = ('current_location',)
STAGE_TASKS = {
    'direct_current': CURRENT,
    'direct_sanity': CURRENT,
    'bottleneck_current': CURRENT,
    'last_seen': CURRENT + ('last_seen',),
    'observed_at': CURRENT + ('last_seen', 'observed_at'),
    'changed': CURRENT + ('last_seen', 'observed_at', 'observed_location_changed'),
}
TRAIN_STAGES = tuple(k for k in STAGE_TASKS if k != 'direct_sanity')


def rename_item(item, mapping):
    if set(mapping) != set(OPTIONS) or set(mapping.values()) != set(OPTIONS):
        raise ValueError('Location renaming must be a bijection over the existing four IDs')
    result = copy.deepcopy(item)
    for node in result['context']['nodes']:
        node['id'] = mapping.get(node['id'], node['id'])
    for edge in result['context']['edges']:
        for field in ('source', 'target'):
            edge[field] = mapping.get(edge[field], edge[field])
    for event in result['events']:
        event['location'] = mapping[event['location']]
    result['examples'] = [
        (replace(q, candidates=tuple(mapping.get(c, c) for c in q.candidates)),
         tuple(mapping.get(p, p) for p in positives)) for q, positives in item['examples']]
    return result


class BalancedBindingSampler:
    """Every update includes current and known/unknown of every active history task."""
    def __init__(self, bank, tasks, seed):
        self.keys = [kind + '/' + bucket for kind in tasks
                     for bucket in (('known',) if kind == 'current_location' else ('known', 'unknown'))]
        self.pools = {key: list(bank.pools[key]) for key in self.keys}
        if any(not p for p in self.pools.values()):
            raise ValueError('An active binding task has no legal supervision')
        self.rng = random.Random(seed)
        self.orders, self.positions = {}, {}

    def next(self):
        result = []
        for key in self.keys:
            if key not in self.orders or self.positions[key] == len(self.orders[key]):
                self.orders[key] = list(self.pools[key])
                self.rng.shuffle(self.orders[key])
                self.positions[key] = 0
            index, qi = self.orders[key][self.positions[key]]
            self.positions[key] += 1
            result.append((index, qi, key))
        return result

    def state_dict(self):
        return dict(keys=self.keys, orders=self.orders, positions=self.positions, rng=self.rng.getstate())

    def load_state_dict(self, value):
        if value['keys'] != self.keys:
            raise ValueError('Cannot resume with different active task strata')
        self.orders, self.positions = value['orders'], value['positions']
        self.rng.setstate(value['rng'])


def sightings(item, subject):
    return [(i, e['location']) for i, e in enumerate(item['events'])
            for obj in e['records'] if obj['description'] == subject]


def binding_categories(item, subject):
    observed = {s: sightings(item, s) for s in SUBJECTS}
    seen = observed[subject]
    moves = lambda values: sum(a[1] != b[1] for a, b in zip(values, values[1:]))
    result = []
    if len(seen) == 1:
        result.append('same_object_one_observation')
    elif len(seen) > 1 and not moves(seen):
        result.append('same_object_repeated_same_location')
    if moves(seen) == 1:
        result.append('same_object_moved_once')
    elif moves(seen) == 2:
        result.append('same_object_moved_twice')
    if all(observed.values()):
        moved = sum(moves(v) > 0 for v in observed.values())
        if moved == 0:
            result.append('two_objects_no_movement')
        elif moved == 1:
            result.append('two_objects_one_moves')
    return result


def change_latest_fact(item, subject, destination):
    """Change ONE observed fact, retaining query, all times and all other facts."""
    seen = sightings(item, subject)
    if not seen or destination not in OPTIONS or destination == seen[-1][1]:
        raise ValueError('Counterfactual must change an existing latest location')
    index = seen[-1][0]
    if len(item['events'][index]['records']) != 1:
        raise ValueError('Controlled counterfactual requires a single-subject event')
    result = copy.deepcopy(item)
    result['events'][index]['location'] = destination
    # Regenerate every answer from observations; retain the original candidate order.
    generated = toy_examples(result['events'])
    if len(generated) != len(result['examples']):
        raise ValueError('Counterfactual changed query coverage')
    result['examples'] = [(q, generated[i][1]) for i, (q, _) in enumerate(result['examples'])]
    return result


class RenamingBindingSampler(BalancedBindingSampler):
    """Same episodes; random bijections and balanced 12 transitions × 2 subjects.

    Each update uses a nonmoving current query and one moving counterfactual pair.
    History tasks, when enabled, keep their balanced known/unknown pools.
    """
    def __init__(self, bank, tasks, seed):
        super().__init__(bank, tasks, seed)
        self.bank = bank
        self.move_pools = {s: [] for s in SUBJECTS}
        stationary = []
        for index, qi in self.pools['current_location/known']:
            item = bank.items[index]
            q, _ = item['examples'][qi]
            seen = sightings(item, q.subject)
            if len(seen) >= 2 and seen[-2][1] != seen[-1][1]:
                self.move_pools[q.subject].append((index, qi))
            else:
                stationary.append((index, qi))
        if not stationary or not all(self.move_pools.values()):
            raise ValueError('Controlled bank lacks stationary or moving subjects')
        self.pools['current_location/known'] = stationary
        self.schedule, self.schedule_position = [], 0
        self.transition_counts, self.subject_counts = Counter(), Counter()

    def augment(self, item):
        renamed = list(OPTIONS)
        self.rng.shuffle(renamed)
        return rename_item(item, dict(zip(OPTIONS, renamed)))

    def moving_pair(self):
        if self.schedule_position == len(self.schedule):
            self.schedule = [(a, b, s) for a in OPTIONS for b in OPTIONS if a != b for s in SUBJECTS]
            self.rng.shuffle(self.schedule)
            self.schedule_position = 0
        before, after, subject = self.schedule[self.schedule_position]
        self.schedule_position += 1
        index, qi = self.rng.choice(self.move_pools[subject])
        item = self.bank.items[index]
        seen = sightings(item, subject)
        mapping = {seen[-2][1]: before, seen[-1][1]: after}
        source = [x for x in OPTIONS if x not in mapping]
        target = [x for x in OPTIONS if x not in mapping.values()]
        self.rng.shuffle(target)
        mapping.update(zip(source, target))
        a = rename_item(item, mapping)
        b = change_latest_fact(a, subject, before)
        q, positive = a['examples'][qi]
        if positive != (after,) or b['examples'][qi] != (q, (before,)):
            raise ValueError('Moving-pair query/answer mismatch')
        transition = before + ' -> ' + after
        self.transition_counts[transition] += 1
        self.subject_counts[subject] += 1
        return a, b, q, (after,), (before,), transition

    def state_dict(self):
        return dict(super().state_dict(), augmentation_version=1, schedule=self.schedule,
                    schedule_position=self.schedule_position, transition_counts=dict(self.transition_counts),
                    subject_counts=dict(self.subject_counts))

    def load_state_dict(self, value):
        if value.get('augmentation_version') != 1:
            raise ValueError('Renaming augmentation state is missing')
        super().load_state_dict(value)
        self.schedule, self.schedule_position = value['schedule'], value['schedule_position']
        self.transition_counts, self.subject_counts = Counter(value['transition_counts']), Counter(value['subject_counts'])


def moved_twice_probes(bank):
    """Derived evaluation-only third sightings; never append to the training bank."""
    result = []
    for item in bank.items:
        if item['prefix'] != 4:
            continue
        for subject in SUBJECTS:
            seen = sightings(item, subject)
            if len(seen) != 2 or seen[0][1] == seen[1][1]:
                continue
            for destination in OPTIONS:
                if destination == seen[-1][1]:
                    continue
                changed = copy.deepcopy(item)
                event = copy.deepcopy(item['events'][seen[-1][0]])
                event.update(event_id=f'probe:{subject}:{destination}:5', time=5, location=destination)
                changed['events'].append(event)
                changed.update(prefix=5, time=5, examples=toy_examples(changed['events']),
                               probe_subject=subject, probe_id=f"{item['episode']}:{subject}:{destination}")
                result.append(changed)
    return result
