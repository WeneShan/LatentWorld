"""Explicit public/privileged boundaries and v4 state-aligned supervision."""
import copy
from dataclasses import dataclass
from functools import lru_cache
import math

from .common import DATA, digest, read_json
from .data import locations
from .flow_data import Query, layout_records, validate_observation
from .state_data import rename_evidence
from pathlib import Path

SCHEMA = 'belief_v4_state_t_before_observation_v1'
SCHEMA_ID = digest(dict(schema=SCHEMA, hidden_identity=False, query='description_equivalence',
                        particles=4, targets='same_time_full_state', labels='multi_positive_membership'))


@dataclass(frozen=True)
class PublicState:
    context: dict
    time: int
    observation: dict
    query: Query


@dataclass(frozen=True)
class PrivilegedState:
    time: int
    world: dict


class PublicTrajectories:
    """Deployment loader: never opens a .labels or .graph file."""
    def __init__(self, directory=None, split='train', *, allow_test=False):
        if split not in ('train', 'val', 'test') or (split == 'test' and not allow_test):
            raise ValueError('Test split is locked until the rollout validation gate passes')
        self.directory = Path(directory or DATA / 'trajectories/pilot_v1')
        self.split = split
        self.manifest = read_json(self.directory / 'manifest.json')
        self.entries = self.manifest['splits'][split]
        self.dataset_id = digest(self.manifest)

    def __len__(self):
        return len(self.entries)

    @lru_cache(maxsize=4)
    def public(self, index):
        entry = self.entries[index]
        public = read_json(self.directory / (entry['prefix'] + '.public.json.gz'))
        layout_records(public['context'])
        if public['seed'] != entry['seed'] or len(public['steps']) != self.manifest['steps']:
            raise ValueError('Public trajectory metadata mismatch')
        if entry.get('observations_hash') and digest(public) != entry['observations_hash']:
            raise ValueError('Public trajectory hash mismatch')
        for t, step in enumerate(public['steps'], 1):
            validate_observation(step['observation'])
            if step['observation']['time'] != t:
                raise ValueError('Expected state-aligned times 1..T')
            if set(step['query']) != {'description', 'label', 'category'}:
                raise ValueError('Query contains privileged or unexpected fields')
        return public


class PrivilegedTrajectories(PublicTrajectories):
    """Training/evaluator sidecar; never passed to BeliefWorld."""
    @lru_cache(maxsize=4)
    def labels(self, index):
        entry, public = self.entries[index], self.public(index)
        labels = read_json(self.directory / (entry['prefix'] + '.labels.json.gz'))
        if labels['seed'] != public['seed'] or len(labels['steps']) != len(public['steps']):
            raise ValueError('Privileged/public trajectory mismatch')
        if entry.get('world_hash') and digest(labels) != entry['world_hash']:
            raise ValueError('Privileged trajectory hash mismatch')
        for i, truth in enumerate(labels['steps']):
            if truth['time'] != i + 1 or set(truth['world']) != set(locations(public['context'])):
                raise ValueError('Full state time/location alignment mismatch')
            query = public['steps'][i]['query']['description']
            if set(positive_locations(truth['world'], query)) != set(truth['positive_locations']):
                raise ValueError('Positive locations do not match description-equivalence truth')
        return labels

    def load(self, index, with_graph=False):
        if with_graph:
            raise ValueError('v4 never uses accumulated SGM graphs')
        return self.public(index), self.labels(index), None

    def state(self, scene, index):
        public, labels, _ = self.load(scene)
        step, truth = public['steps'][index], labels['steps'][index]
        return (PublicState(public['context'], truth['time'], step['observation'],
                            query_at(public, index)),
                PrivilegedState(truth['time'], sanitize_world(truth['world'])))


def sanitize_world(world):
    fields = {'description', 'label', 'category', 'relation'}
    result = {}
    for location, objects in world.items():
        result[location] = []
        for obj in objects:
            if set(obj) not in (fields, fields | {'object_id'}) or any(
                    not isinstance(obj.get(key), str) for key in fields):
                raise ValueError('Unsafe privileged state schema')
            result[location].append({key: obj[key] for key in sorted(fields)})
    return result


def positive_locations(world, subject):
    return tuple(sorted(loc for loc, objects in world.items()
                        if any(obj['description'] == subject for obj in objects)))


def query_at(public, index):
    step = public['steps'][index]
    return Query('current_location', step['query']['description'], tuple(locations(public['context'])),
                 step['observation']['time'])


def state_queries(context, state, primary_subject, *, rng=None, count=None, shuffle=False):
    """Many answers constrain the SAME query-independent full-world latent."""
    subjects = sorted({obj['description'] for objects in state.world.values() for obj in objects})
    others = [s for s in subjects if s != primary_subject]
    if rng is not None:
        rng.shuffle(others)
    subjects = [primary_subject] + others
    if count is not None:
        subjects = subjects[:count]
    candidates = list(locations(context))
    if shuffle:
        rng.shuffle(candidates)
    return [(Query('current_location', s, tuple(candidates), state.time),
             positive_locations(state.world, s)) for s in subjects]


def augment_state(context, state, observation, rng):
    options = locations(context)
    values = rng.sample(options, len(options))
    mapping = dict(zip(options, values))
    context, events = rename_evidence(context, [observation], mapping)
    world = {mapping[k]: copy.deepcopy(v) for k, v in state.world.items()}
    return context, PrivilegedState(state.time, world), events[0]
