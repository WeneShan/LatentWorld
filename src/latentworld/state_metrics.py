"""Current/latest hard gates; arbitrary-time history is reported, never a gate."""
from collections import defaultdict
from dataclasses import replace
import random

import numpy as np
import torch

from .common import write_json
from .data import locations
from .flow_data import Query, current_query
from .state_data import (latest_pools, rename_evidence, rename_examples, replace_latest_observed_fact,
                         seen_locations, world_movement_flags)
from .teacher_gates import paired_scene_ci
from .v3_metrics import aggregate, check_deadline, evaluate_memories, prior_scores, scored_row


def current_rows(rows):
    return [r for r in rows if r['bank'] == 'state']


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def enrich_state_report(report, dataset, prior):
    """Truth-based movement annotation is kept strictly outside the model."""
    normal = current_rows(report.get('rows', {}).get('normal', []))
    indices = {entry['seed']: i for i, entry in enumerate(dataset.entries)}
    movements, baselines = {}, {'category_prior': [], 'last_observed_then_prior': []}
    random_scores = []
    for row in normal:
        public, labels, _ = dataset.load(indices[row['scene']])
        if row['scene'] not in movements:
            movements[row['scene']] = world_movement_flags(public, labels)
        prefix = row['prefix']
        row['moved_object'] = movements[row['scene']][prefix]
        query = current_query(public, prefix)
        target = tuple(row['positives'])
        scores = prior_scores(prior, public, prefix)
        seen = seen_locations([s['observation'] for s in public['steps'][:prefix]], query.subject)
        latest = seen[max(seen)] if seen else set()
        scale = max(max(scores), 1.)
        heuristic = [2. * (c in latest) + v / scale for c, v in zip(query.candidates, scores)]
        for name, values in (('category_prior', scores), ('last_observed_then_prior', heuristic)):
            baseline = scored_row(torch.tensor(values), query, target, row['scene'], prefix, 'state')
            baseline['moved_object'] = row['moved_object']
            baselines[name].append(baseline)
        n, p = len(query.candidates), len(target)
        discounts = 1 / np.log2(np.arange(n) + 2)
        random_scores.append(dict(hit=p / n, ndcg=float(p / n * discounts.sum() / discounts[:p].sum())))
    flags = {(r['scene'], r['prefix']): r['moved_object'] for r in normal}
    moved_normal = [r for r in normal if r['moved_object']]
    comparisons = {}
    for name, rows in baselines.items():
        moved = [r for r in rows if r['moved_object']]
        comparisons[name] = dict(accuracy=mean(rows, 'hit'), ndcg=mean(rows, 'ndcg'),
            accuracy_gain=paired_scene_ci(normal, rows, 'hit'), ndcg_gain=paired_scene_ci(normal, rows),
            moved_accuracy=mean(moved, 'hit'), moved_ndcg=mean(moved, 'ndcg'),
            moved_ndcg_gain=paired_scene_ci(moved_normal, moved))
    report['baseline_comparisons'] = comparisons
    report['random_expectation'] = dict(accuracy=mean(random_scores, 'hit'), ndcg=mean(random_scores, 'ndcg'))
    report['moved_objects'] = {}
    for variant, rows in report.get('rows', {}).items():
        moved = [r for r in current_rows(rows) if flags.get((r['scene'], r['prefix']), False)]
        report['moved_objects'][variant] = dict(count=len(moved), accuracy=mean(moved, 'hit'), ndcg=mean(moved, 'ndcg'))
    report.update(capability_profile='current_latest',
        movement_definition='At least one identified object matching the query moved between available truth snapshots up to the target time; evaluation labels only.',
        auxiliary_tasks=['observed_at', 'observed_location_changed'],
        expected_scenes=len(dataset), expected_state_queries=sum(len(dataset.load(i)[0]['steps']) for i in range(len(dataset))))
    return report


def evaluate_state_teacher(model, dataset, prior, output=None, *, full=True, deadline=None):
    report = evaluate_memories(model, dataset, source='teacher', prior=prior, full=full,
                               prefix_stride=None if full else model.cfg['validation_prefix_stride'],
                               perturb=True, deadline=deadline)
    enrich_state_report(report, dataset, prior)
    if output:
        write_json(output, report)
    return report


@torch.no_grad()
def reference_sanity(model, dataset, output=None, deadline=None):
    """Fixed random bijections for real houses; factorial enumeration is infeasible."""
    was_training = model.training
    model.eval()
    rows, pairs, moved_hits = [], [], []
    status = 'running'
    expected_pairs = 0
    try:
        for index in range(len(dataset)):
            public, labels, _ = dataset.load(index)
            length = len(public['steps'])
            rng = random.Random(f"state-sanity:{public['seed']}")
            for prefix in sorted({max(1, length // 2), length}):
                check_deadline(deadline)
                events = [s['observation'] for s in public['steps'][:prefix]]
                now = events[-1]['time']
                memory = model(public['context'], events, now)
                pools = latest_pools(public, prefix)
                examples = []
                if prefix < length:
                    examples.append((current_query(public, prefix), tuple(labels['steps'][prefix]['positive_locations'])))
                for key in ('known', 'unknown'):
                    choices = (pools['moved'] or pools['known']) if key == 'known' else pools['unknown']
                    if choices:
                        examples.append(rng.choice(choices))
                originals = [scored_row(model.reader(memory, q), q, y, public['seed'], prefix,
                                       'state' if q.kind == 'current_location' else 'balanced') for q, y in examples]
                for (q, _), row in zip(examples, originals):
                    if q.kind == 'last_seen' and any(q == x[0] for x in pools['moved']):
                        moved_hits.append(row['hit'])
                options = locations(public['context'])
                for transformation in range(model.cfg['sanity_permutations']):
                    check_deadline(deadline)
                    for (q, y), original in zip(examples, originals):
                        order = list(q.candidates)
                        rng.shuffle(order)
                        changed_q = replace(q, candidates=tuple(order))
                        logits = model.reader(memory, changed_q).flatten()
                        aligned = torch.stack([logits[order.index(c)] for c in q.candidates])
                        rows.append(dict(variant='candidate_order', scene=public['seed'], prefix=prefix,
                            kind=q.kind, transform=transformation, hit=float(changed_q.candidates[int(logits.argmax())] in y),
                            original_hit=original['hit'], consistent=changed_q.candidates[int(logits.argmax())] == original['top1'],
                            max_delta=float((aligned.cpu() - torch.tensor(original['logits'])).abs().max())))
                    order = list(options)
                    rng.shuffle(order)
                    mapping = dict(zip(options, order))
                    inverse = {v: k for k, v in mapping.items()}
                    context, altered = rename_evidence(public['context'], events, mapping)
                    altered_memory = model(context, altered, now)
                    for (q, y), original in zip(rename_examples(examples, mapping), originals):
                        logits = model.reader(altered_memory, q).flatten()
                        top = q.candidates[int(logits.argmax())]
                        rows.append(dict(variant='location_ids', scene=public['seed'], prefix=prefix,
                            kind=q.kind, transform=transformation, hit=float(top in y),
                            original_hit=original['hit'], consistent=inverse.get(top, top) == original['top1']))
                if prefix == length:
                    # Same query, unchanged times/layout/co-observed facts; only the latest fact changes.
                    q, y = rng.choice(pools['moved'] or pools['known'])
                    original = scored_row(model.reader(memory, q), q, y, public['seed'], prefix, 'balanced')
                    destinations = [c for c in options if c not in y]
                    expected_pairs += min(2, len(destinations))
                    for destination in rng.sample(destinations, min(2, len(destinations))):
                        changed = replace_latest_observed_fact(public['context'], events, q.subject, destination)
                        value = model(public['context'], changed, now)
                        altered = scored_row(model.reader(value, q), q, (destination,), public['seed'], prefix, 'balanced')
                        pairs.append(dict(scene=public['seed'], before=original, after=altered,
                                          hit=bool(original['hit'] and altered['hit'] and original['top1'] != altered['top1'])))
        status = 'completed'
    except TimeoutError:
        status = 'time_limit'
    finally:
        model.train(was_training)
    summary = summarize_references(rows)
    summary['by_task'] = {kind: summarize_references([r for r in rows if r['kind'] == kind])
                          for kind in ('current_location', 'last_seen')}
    summary['latest_fact_pair'] = dict(count=len(pairs), expected=expected_pairs, accuracy=mean(pairs, 'hit'))
    summary['observed_moved_latest'] = dict(count=len(moved_hits), accuracy=float(np.mean(moved_hits)) if moved_hits else None)
    report = dict(status=status, summary=summary, rows=rows, pairs=pairs,
                  permutations=model.cfg['sanity_permutations'], scope='real_validation_reference_diagnostic')
    if output:
        write_json(output, report)
    return report


def summarize_references(rows):
    summary = {}
    for variant in ('candidate_order', 'location_ids'):
        subset = [r for r in rows if r['variant'] == variant]
        summary[variant] = dict(count=len(subset), accuracy=mean(subset, 'hit'),
            original_accuracy=mean(subset, 'original_hit'), consistency=mean(subset, 'consistent'),
            max_delta=max((r.get('max_delta', 0) for r in subset), default=None))
    return summary


def state_memory_gate(report):
    rows = {k: [r for r in v if r['kind'] in ('current_location', 'last_seen')]
            for k, v in report.get('rows', {}).items()}
    required = ('normal', 'zero', 'other_scene', 'row_permuted')
    if any(not rows.get(k) for k in required):
        return dict(passed=False, checks={'complete_interventions': False})
    checks, statistics = {}, {}
    for name in required[1:]:
        ci = paired_scene_ci(rows['normal'], rows[name])
        deltas, maximum = [], 0.
        for a, b in zip(rows['normal'], rows[name]):
            x, y = np.asarray(a['logits']), np.asarray(b['logits'])
            deltas.append(float(np.sqrt(np.mean(((x - x.mean()) - (y - y.mean())) ** 2))))
            maximum = max(maximum, float(np.abs(x - y).max()))
        statistics[name] = dict(centered_rms=float(np.mean(deltas)), max_abs=maximum, ndcg_gain=ci)
    floor = statistics['row_permuted']['centered_rms']
    for name in ('zero', 'other_scene'):
        checks[name + '/logits'] = statistics[name]['centered_rms'] > max(.001, 10 * floor)
        ci = statistics[name]['ndcg_gain']['ci95'][0]
        checks[name + '/ndcg_gain'] = ci is not None and ci > 0
    checks['zero_no_query_path'] = max(r['std'] for r in rows['zero']) < 1e-6
    checks['memory_permutation'] = statistics['row_permuted']['max_abs'] < 1e-4
    return dict(passed=all(checks.values()), checks=checks, statistics=statistics)


def state_teacher_gate(report, sanity, cfg, *, full_required=True):
    """Only this current/latest profile can authorize a future Flow target."""
    normal = report.get('summary', {}).get('normal', {})
    complete = (report.get('status') == 'completed' and report.get('split') == 'val'
                and report.get('scenes') == report.get('expected_scenes'))
    if full_required:
        complete = complete and report.get('full_prefixes') is True and normal.get('state_queries') == report.get('expected_state_queries')
    checks = dict(complete_validation=bool(complete))
    accuracy = normal.get('location_accuracy')
    random_accuracy = report.get('random_expectation', {}).get('accuracy')
    checks['current_accuracy'] = accuracy is not None and random_accuracy is not None and accuracy >= max(
        cfg['minimum_location_accuracy'], random_accuracy + cfg['accuracy_margin'])
    for name in ('category_prior', 'last_observed_then_prior'):
        baseline = report.get('baseline_comparisons', {}).get(name, {})
        ci = baseline.get('ndcg_gain', {}).get('ci95', [None])[0]
        checks[name + '/accuracy'] = accuracy is not None and baseline.get('accuracy') is not None and accuracy >= baseline['accuracy'] + cfg['accuracy_margin']
        checks[name + '/ndcg'] = ci is not None and ci > 0
    for bucket in ('known', 'unknown'):
        cell = normal.get('balanced', {}).get('last_seen', {}).get(bucket, {})
        checks['last_seen/' + bucket] = cell.get('count', 0) > 0 and (cell.get('top1') or 0) >= cfg['latest_threshold']
    moved = report.get('moved_objects', {}).get('normal', {})
    prior_moved = report.get('baseline_comparisons', {}).get('category_prior', {}).get('moved_accuracy')
    checks['moved_current'] = moved.get('count', 0) > 0 and moved.get('accuracy') is not None and prior_moved is not None and moved['accuracy'] > prior_moved
    memory = state_memory_gate(report)
    checks['memory_dependence'] = memory['passed']
    summary = (sanity or {}).get('summary', {})
    checks['complete_reference_checks'] = (sanity or {}).get('status') == 'completed'
    # Latest-state success must not conceal current-location ID dependence.
    for kind in ('current_location', 'last_seen'):
        task_summary = summary.get('by_task', {}).get(kind, {})
        for variant, threshold in (('candidate_order', .99), ('location_ids', .95)):
            value = task_summary.get(variant, {})
            key = kind + '/' + variant
            checks[key + '/consistency'] = value.get('count', 0) > 0 and (value.get('consistency') or 0) >= threshold
            checks[key + '/accuracy_retained'] = (value.get('accuracy') is not None and value.get('original_accuracy') is not None
                                                 and value['accuracy'] >= value['original_accuracy'] - .02)
        delta = task_summary.get('candidate_order', {}).get('max_delta')
        checks[kind + '/candidate_order/logits'] = delta is not None and delta < 1e-4
    pairs = summary.get('latest_fact_pair', {})
    checks['latest_fact_pairs'] = pairs.get('count', 0) == pairs.get('expected') and (pairs.get('accuracy') or 0) >= .95
    moved_latest = summary.get('observed_moved_latest', {})
    checks['moved_latest'] = moved_latest.get('count', 0) > 0 and (moved_latest.get('accuracy') or 0) >= .95
    passed = all(checks.values())
    return dict(passed=passed, checks={k: bool(v) for k, v in checks.items()}, memory=memory,
                scope='full_validation' if full_required else 'periodic_validation',
                capability_profile='current_latest', supported_tasks=['current_location', 'last_seen'],
                auxiliary_tasks=['observed_at', 'observed_location_changed'],
                authorizes_flow=bool(full_required and passed))


def state_selection_key(report, gate):
    normal = report.get('summary', {}).get('normal', {})
    values = [normal.get('location_accuracy'), normal.get('ndcg')]
    if report.get('status') != 'completed' or any(v is None for v in values):
        raise ValueError('Incomplete current-state validation cannot select a checkpoint')
    return int(gate['passed']), values[0], values[1]
