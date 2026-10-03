"""Finite short-history fact-binding curriculum, separate from simulator data."""
from collections import defaultdict
import random

import torch

from .common import write_json
from .flow_data import Query, prefix_records
from .teacher_gates import memory_gate
from .v3_data import HISTORY_KINDS
from .v3_metrics import aggregate, check_deadline, scored_row

SUBJECTS = ('red_cup', 'blue_book')
OPTIONS = tuple(f'location {i:02d}' for i in range(4))


def toy_examples(events):
    now = events[-1]['time'] if events else 0
    sightings = {s: {} for s in SUBJECTS}
    for event in events:
        for obj in event['records']:
            sightings[obj['description']][event['time']] = event['location']
    result = []
    for subject, seen in sightings.items():
        if seen:
            result.append((Query('current_location', subject, OPTIONS, now), (seen[max(seen)],)))
        result.append((Query('last_seen', subject, OPTIONS + ('unknown',), now),
                       (seen[max(seen)],) if seen else ('unknown',)))
        for event in events:
            t = event['time']
            result.append((Query('observed_at', subject, OPTIONS + ('unknown',), now, t),
                           (seen[t],) if t in seen else ('unknown',)))
        times = [e['time'] for e in events]
        for before, at in zip(times, times[1:]):
            if before in seen and at in seen:
                answer = 'changed' if seen[before] != seen[at] else 'unchanged'
            else:
                answer = 'unknown'
            result.append((Query('observed_location_changed', subject,
                                ('changed', 'unchanged', 'unknown'), now, at, before), (answer,)))
        # Four-step episodes interleave objects: compare their actual sightings.
        for before, at in zip(sorted(seen), sorted(seen)[1:]):
            if at - before > 1:
                answer = 'changed' if seen[before] != seen[at] else 'unchanged'
                result.append((Query('observed_location_changed', subject,
                                    ('changed', 'unchanged', 'unknown'), now, at, before), (answer,)))
    return result


class ShortHistoryBank:
    """64 paired episodes; every pair differs only in the observed locations.

    All prefixes are retained. Training cycles through seven task/bucket pools,
    making known and unknown equally frequent within each history task.
    """
    def __init__(self, seed=0, count=64):
        if count < 6 or count % 2:
            raise ValueError('Short-history bank needs an even count of at least six')
        rng = random.Random(seed)
        context = dict(nodes=[dict(id=loc, type='furniture', description=desc, label=desc, category=desc)
                              for loc, desc in zip(OPTIONS, ('table', 'cabinet', 'shelf', 'counter'))], edges=[])
        self.episodes, self.items = [], []
        self.pools = defaultdict(list)
        for pair in range(count // 2):
            length = (1, 2, 4)[pair % 3]
            subjects = [0] if length == 1 else ([0, 0] if length == 2 else [0, 1, 0, 1])
            initial = rng.sample(range(4), 2)
            for variant in range(2):
                events, visits = [], [0, 0]
                for t, subject in enumerate(subjects, 1):
                    move = int(visits[subject] > 0 and pair % 2 == 0)
                    location = OPTIONS[(initial[subject] + move + variant) % 4]
                    obj = dict(description=SUBJECTS[subject], label=('cup', 'book')[subject],
                               category=('cup', 'book')[subject], relation='onTop')
                    events.append(dict(event_id=f'toy:{t}', time=t, location=location,
                                       exhaustive=False, detection_probability=.75, records=[obj]))
                    visits[subject] += 1
                episode = dict(seed=len(self.episodes), context=context, events=events)
                self.episodes.append(episode)
                for prefix in range(length + 1):
                    observed = events[:prefix]
                    prefix_records(context, observed, prefix)
                    item = dict(episode=episode['seed'], prefix=prefix, context=context,
                                events=observed, time=prefix, examples=toy_examples(observed))
                    index = len(self.items)
                    self.items.append(item)
                    for qi, (query, positives) in enumerate(item['examples']):
                        bucket = 'unknown' if positives == ('unknown',) else 'known'
                        key = query.kind + '/' + bucket
                        self.pools[key].append((index, qi))
        self.keys = ['current_location/known'] + [f'{kind}/{b}' for kind in HISTORY_KINDS for b in ('known', 'unknown')]
        if any(not self.pools[key] for key in self.keys):
            raise ValueError('Short-history curriculum lacks a required stratum')

    def sample(self, update, rng):
        key = self.keys[update % len(self.keys)]
        index, qi = rng.choice(self.pools[key])
        item = self.items[index]
        examples = [item['examples'][qi]]
        if not key.startswith('current_location'):
            current = [x for x in item['examples'] if x[0].kind == 'current_location']
            if current:
                examples.append(rng.choice(current))
        return item, examples, key

    def manifest(self):
        return dict(version='short-history-v1', episodes=self.episodes,
                    pool_sizes={key: len(self.pools[key]) for key in self.keys},
                    purpose='controlled_training_only_not_benchmark')


@torch.no_grad()
def evaluate_short_history(model, bank, output=None, deadline=None):
    was_training = model.training
    model.eval()
    rows = defaultdict(list)
    report = dict(status='running', source='teacher', full_prefixes=True,
                  split='controlled_train', rows=rows, summary={})
    try:
        memories = {}
        for item in bank.items:
            check_deadline(deadline)
            memories[item['episode'], item['prefix']] = model(item['context'], item['events'], item['time'])
        for item in bank.items:
            check_deadline(deadline)
            memory = memories[item['episode'], item['prefix']]
            variants = dict(normal=memory, zero=torch.zeros_like(memory),
                            other_scene=memories[item['episode'] ^ 1, item['prefix']],
                            row_permuted=memory.flip(1))
            for query, positives in item['examples']:
                label = 'state' if query.kind == 'current_location' else 'balanced'
                for variant, value in variants.items():
                    rows[variant].append(scored_row(model.reader(value, query), query, positives,
                                                   item['episode'], item['prefix'], label))
        by_key = {(r['scene'], r['prefix'], r['subject']): r for r in rows['normal'] if r['bank'] == 'state'}
        pairs = []
        for key, row in by_key.items():
            if key[0] % 2:
                continue
            other = by_key[key[0] + 1, key[1], key[2]]
            if row['positives'] == other['positives']:
                raise AssertionError('Controlled pair must change its observed answer')
            pairs.append(bool(row['hit'] and other['hit'] and row['top1'] != other['top1']))
        report.update(status='completed', fact_switch_accuracy=sum(pairs) / len(pairs), fact_pairs=len(pairs))
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        report['summary'] = {key: aggregate(value) for key, value in rows.items()}
        if output is not None:
            write_json(output, report)
    return report


def short_history_gate(report):
    if report.get('status') != 'completed':
        return {'passed': False, 'checks': {'complete_evaluation': False}}
    normal = report['summary']['normal']
    checks = dict(location=(normal['location_accuracy'] or 0) >= .95,
                  fact_switch=report['fact_switch_accuracy'] >= .95)
    for kind in HISTORY_KINDS:
        for bucket in ('known', 'unknown'):
            cell = normal['balanced'][kind][bucket]
            checks[kind + '/' + bucket] = cell['count'] > 0 and (cell['top1'] or 0) >= .95
    dependence = memory_gate(report)
    return dict(passed=all(checks.values()) and dependence['passed'], checks=checks,
                memory=dependence, scope='controlled_training', authorizes_flow=False)
