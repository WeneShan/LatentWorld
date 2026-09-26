"""Trajectory access and labels constructed strictly from observation prefixes."""
import re
import random
from pathlib import Path
from .common import DATA, read_json


class Trajectories:
    def __init__(self, directory=None, split='train'):
        self.split = split
        self.directory = Path(directory or DATA / 'trajectories/v1')
        self.manifest = read_json(self.directory / 'manifest.json')
        self.entries = self.manifest['splits'][split]

    def __len__(self): return len(self.entries)

    def load(self, index, with_graph=False):
        prefix = self.directory / self.entries[index]['prefix']
        public = read_json(str(prefix) + '.public.json.gz')
        labels = read_json(str(prefix) + '.labels.json.gz')
        assert public['seed'] == labels['seed']
        assert len(public['steps']) == len(labels['steps']) == self.manifest['steps']
        graphs = read_json(str(prefix) + '.graph.json.gz') if with_graph else None
        return public, labels, graphs


def locations(context):
    return [n['id'] for n in context['nodes'] if n['type'] == 'furniture']


def state_queries(query, options, time):
    return [{'text': 'Current location of %s is %s.' % (query['description'].replace('_', ' '), option),
             'at_time': time, 'history': False} for option in options]


def history_example(events, current_query, options, time, kind=None):
    """No simulator truth argument is accepted by this function."""
    assert all(event['time'] <= time for event in events), 'Future observations in history'
    rng = random.Random('%s:%s:history' % (time, current_query['description']))
    kind = kind or ['last', 'at', 'change'][time % 3]
    seen = sorted({r['description'] for event in events for r in event['records']})
    subject = rng.choice(seen) if seen and time % 2 == 0 else current_query['description']
    name = subject.replace('_', ' ')
    sightings = {}
    for event in events:
        if any(r['description'] == subject for r in event['records']):
            sightings.setdefault(event['time'], set()).add(event['location'])
    at_time, from_time = time, time
    if kind == 'last':
        question = 'Where did you last observe %s?' % name
        positives = sorted(sightings[max(sightings)]) if sightings else ['unknown']
        candidates = options + ['unknown']
        answer = 'I last observed %s at %s.' % (name, ' and '.join(positives))
    elif kind == 'at':
        at_time = rng.choice(events)['time'] if events else time
        question = 'Where did you observe %s at step %d?' % (name, at_time)
        positives = sorted(sightings.get(at_time, [])) or ['unknown']
        candidates = options + ['unknown']
        answer = 'I observed %s at %s at step %d.' % (name, ' and '.join(positives), at_time)
    elif kind == 'change':
        times = sorted(sightings)
        if len(times) >= 2:
            from_time, at_time = times[-2:]
            positives = ['changed' if sightings[from_time] != sightings[at_time] else 'unchanged']
        else:
            positives = ['unknown']
        question = 'Did the observed location of %s change between steps %d and %d?' % (name, from_time, at_time)
        candidates = ['changed', 'unchanged', 'unknown']
        answer = 'The observed location ' + ('changed.' if positives == ['changed'] else 'did not change.')
    else:
        raise ValueError(kind)
    if positives == ['unknown']:
        answer = 'I have no observation supporting that answer.'
    queries = [{'text': question + ' Answer: ' + candidate, 'history': True,
                'at_time': at_time, 'from_time': from_time} for candidate in candidates]
    return {'kind': kind, 'question': question, 'answer': answer, 'queries': queries,
            'candidates': candidates, 'positives': positives, 'subject': subject, 'time': time}


def current_example(query, positive_locations, time):
    name = query['description'].replace('_', ' ')
    return {'kind': 'current', 'question': 'Where is %s most likely located now?' % name,
            'answer': 'I estimate %s is at %s.' % (name, ' and '.join(sorted(positive_locations))),
            'positives': list(positive_locations), 'time': time, 'subject': query['description']}


def parse_answer(text, kind):
    lower = text.lower()
    if any(phrase in lower for phrase in ['no observation', 'unknown', 'do not know', "don't know", 'not observed', 'never observed']):
        return {'unknown'}
    if kind == 'change':
        if 'unchanged' in lower or 'did not change' in lower or 'not changed' in lower: return {'unchanged'}
        if 'changed' in lower or 'has changed' in lower: return {'changed'}
        return set()
    if any(phrase in lower for phrase in ['not at location', 'not located at', 'never at location']): return set()
    return {'location %02d' % int(match) for match in re.findall(r'location\s*0*(\d+)', lower)}


def factual_score(text, example):
    parsed = parse_answer(text, example['kind'])
    target = set(example['positives'])
    # Current state can have multiple equally correct matching objects.
    correct = bool(parsed and parsed <= target) if example['kind'] == 'current' else parsed == target
    return {'correct': correct, 'parsed': sorted(parsed), 'expected': sorted(target),
            'unknown': parsed == {'unknown'}, 'parseable': bool(parsed)}
