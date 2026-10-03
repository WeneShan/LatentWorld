"""Matched-query interventions and exhaustive four-ID/order sanity checks."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import permutations

import numpy as np
import torch

from .binding_data import binding_categories, change_latest_fact, moved_twice_probes, rename_item
from .common import write_json
from .task_curriculum import OPTIONS
from .teacher_gates import paired_scene_ci
from .v3_metrics import aggregate, check_deadline, scored_row


def task_cells(summary, tasks):
    cells = {'current_location': summary.get('location_accuracy')}
    for kind in tasks:
        if kind != 'current_location':
            for bucket in ('known', 'unknown'):
                cells[kind + '/' + bucket] = summary['balanced'][kind][bucket]['top1']
    return cells


def active_examples(item, tasks):
    return [(q, y) for q, y in item['examples'] if q.kind in tasks]


@torch.no_grad()
def evaluate_binding(model, bank, tasks, output=None, deadline=None):
    was_training = model.training
    model.eval()
    rows = defaultdict(list)
    report = dict(status='running', scope='controlled_training', tasks=list(tasks), rows=rows)
    try:
        memories = {}
        items = [item for item in bank.items if active_examples(item, tasks)]
        for item in items:
            check_deadline(deadline)
            memories[item['episode'], item['prefix']] = model(item['context'], item['events'], item['time'])
        for item in items:
            check_deadline(deadline)
            memory = memories[item['episode'], item['prefix']]
            variants = dict(normal=memory, zero=torch.zeros_like(memory),
                            swapped=memories[item['episode'] ^ 1, item['prefix']], permuted=memory.flip(1))
            for q, y in active_examples(item, tasks):
                for variant, value in variants.items():
                    rows[variant].append(scored_row(model.reader(value, q), q, y,
                        item['episode'], item['prefix'], 'state' if q.kind == 'current_location' else 'balanced'))
        report['status'] = 'completed'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        report['summary'] = {k: aggregate(v) for k, v in rows.items()}
        if report['status'] == 'completed':
            normal = rows['normal']
            by_key = {(r['scene'], r['prefix'], r['subject']): r for r in normal if r['bank'] == 'state'}
            pairs = []
            for key, a in by_key.items():
                if key[0] % 2:
                    continue
                b = by_key[key[0] + 1, key[1], key[2]]
                if a['positives'] == b['positives']:
                    raise ValueError('Controlled facts failed to change the location answer')
                pairs.append(bool(a['hit'] and b['hit'] and a['top1'] != b['top1']))
            report['fact_pairs'] = len(pairs)
            report['fact_switch_accuracy'] = float(np.mean(pairs)) if pairs else None
            report['cells'] = task_cells(report['summary']['normal'], tasks)
            report['per_location'] = {}
            for location in OPTIONS:
                subset = [r for r in by_key.values() if location in r['positives']]
                report['per_location'][location] = dict(count=len(subset), top1=float(np.mean([r['hit'] for r in subset])) if subset else None)
            changes = {}
            for name in ('zero', 'swapped', 'permuted'):
                paired_scene_ci(rows['normal'], rows[name])
                values, maximum = [], 0.
                changed = 0
                for a, b in zip(normal, rows[name]):
                    x, y = np.asarray(a['logits']), np.asarray(b['logits'])
                    values.append(float(np.sqrt(np.mean(((x - x.mean()) - (y - y.mean())) ** 2))))
                    maximum = max(maximum, float(np.abs(x - y).max()))
                    changed += a['top1'] != b['top1']
                changes[name] = dict(centered_rms=float(np.mean(values)), max_abs=maximum,
                                     changed_top1=changed, queries=len(normal))
            report['interventions'] = changes
            report['zero_candidate_std'] = max(r['std'] for r in rows['zero'])
            report['ndcg_over_zero'] = paired_scene_ci(normal, rows['zero'])
        if output:
            write_json(output, report)
    return report


def binding_gate(report, previous=None, threshold=.95, maximum_regression=.02, current_threshold=None):
    if report.get('status') != 'completed':
        return dict(passed=False, checks={'complete': False}, authorizes_flow=False)
    required = {'current_location'} | {kind + '/' + bucket for kind in report['tasks']
                 if kind != 'current_location' for bucket in ('known', 'unknown')}
    checks = {'complete_task_cells': set(report['cells']) == required}
    checks.update({key: report['cells'].get(key) is not None and report['cells'][key] >= threshold
                   for key in required})
    checks['current_location'] = (report['cells'].get('current_location') or 0) >= (current_threshold or threshold)
    for key, value in report['per_location'].items():
        checks['location/' + key] = value['count'] > 0 and value['top1'] >= threshold
    checks['paired_fact_change'] = report['fact_pairs'] > 0 and report['fact_switch_accuracy'] >= threshold
    for key, value in (previous or {}).items():
        checks['retain/' + key] = report['cells'].get(key) is not None and report['cells'][key] >= value - maximum_regression
    perturb = report['interventions']
    floor = perturb['permuted']['centered_rms']
    checks['memory_set_invariance'] = perturb['permuted']['max_abs'] < 1e-4
    checks['zero_has_no_query_path'] = report['zero_candidate_std'] < 1e-6
    for name in ('zero', 'swapped'):
        checks[name + '_logits'] = perturb[name]['centered_rms'] > max(.001, 10 * floor)
        checks[name + '_accuracy_drop'] = report['summary']['normal']['location_accuracy'] - report['summary'][name]['location_accuracy'] >= .05
    checks['ndcg_over_zero'] = (report['ndcg_over_zero']['ci95'][0] or 0) > 0
    return dict(passed=all(checks.values()), checks={k: bool(v) for k, v in checks.items()},
                threshold=threshold, current_threshold=current_threshold or threshold, maximum_regression=maximum_regression,
                scope='controlled_binding_diagnostic', authorizes_flow=False)


@torch.no_grad()
def candidate_sanity(model, bank, output=None, deadline=None, limits=None):
    """24 candidate permutations and 24 bijective ID renamings; no fitting."""
    was_training = model.training
    model.eval()
    report = dict(status='running', scope='controlled_training', rows=[], permutations=24, renamings=24)
    try:
        for item in bank.items:
            examples = active_examples(item, ('current_location',))
            if not examples:
                continue
            check_deadline(deadline)
            memory = model(item['context'], item['events'], item['time'])
            reference = [model.reader(memory, q).flatten() for q, _ in examples]
            for qi, (q, y) in enumerate(examples):
                original = reference[qi]
                original_top = q.candidates[int(original.argmax())]
                for pi, order in enumerate(permutations(q.candidates)):
                    check_deadline(deadline)
                    permuted = replace(q, candidates=order)
                    logits = model.reader(memory, permuted).flatten()
                    aligned = torch.stack([logits[order.index(c)] for c in q.candidates])
                    row = scored_row(logits, permuted, y, item['episode'], item['prefix'], 'state')
                    row.update(variant='candidate_order', transform=pi, original_top1=original_top,
                               top1_position=int(logits.argmax()),
                               aligned_logit_delta=float((aligned - original).abs().max()),
                               prediction_equivariant=row['top1'] == original_top)
                    report['rows'].append(row)
            for pi, renamed in enumerate(permutations(OPTIONS)):
                check_deadline(deadline)
                mapping = dict(zip(OPTIONS, renamed))
                inverse = {v: k for k, v in mapping.items()}
                changed = rename_item(item, mapping)
                renamed_memory = model(changed['context'], changed['events'], changed['time'])
                for qi, (q, y) in enumerate(active_examples(changed, ('current_location',))):
                    logits = model.reader(renamed_memory, q).flatten()
                    original_query = examples[qi][0]
                    original_top = original_query.candidates[int(reference[qi].argmax())]
                    row = scored_row(logits, q, y, item['episode'], item['prefix'], 'state')
                    row.update(variant='location_ids', transform=pi, mapping=mapping,
                               top1_position=int(logits.argmax()), unmapped_top1=inverse[row['top1']],
                               original_top1=original_top,
                               categories=binding_categories(changed, q.subject),
                               prediction_equivariant=inverse[row['top1']] == original_top)
                    report['rows'].append(row)
        report['status'] = 'completed'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        summary = {}
        for variant in ('candidate_order', 'location_ids'):
            subset = [r for r in report['rows'] if r['variant'] == variant]
            summary[variant] = dict(
                queries=len(subset), accuracy=float(np.mean([r['hit'] for r in subset])) if subset else None,
                prediction_equivariance=float(np.mean([r['prediction_equivariant'] for r in subset])) if subset else None,
                top1_ids=dict(Counter(r['top1'] for r in subset)),
                top1_positions=dict(Counter(r['top1_position'] for r in subset)),
                max_aligned_logit_delta=max((r['aligned_logit_delta'] for r in subset if 'aligned_logit_delta' in r), default=None))
        report['summary'] = summary
        renamed_rows = [r for r in report['rows'] if r['variant'] == 'location_ids']
        report['categories'] = category_summary(renamed_rows)
        report['by_prefix'] = {str(p): score_summary([r for r in renamed_rows if r['prefix'] == p])
                               for p in sorted({r['prefix'] for r in renamed_rows})}
        expected = sum(len(active_examples(item, ('current_location',))) for item in bank.items) * 24
        checks = {'complete': report['status'] == 'completed'}
        for variant, values in summary.items():
            checks[variant + '/coverage'] = values['queries'] == expected
            checks[variant + '/accuracy'] = (values['accuracy'] or 0) >= .95
            checks[variant + '/equivariance'] = (values['prediction_equivariance'] or 0) >= .95
        checks['candidate_order/logits'] = summary['candidate_order']['max_aligned_logit_delta'] is not None and summary['candidate_order']['max_aligned_logit_delta'] < 1e-5
        if limits is not None:
            checks['candidate_order/equivariance'] = (summary['candidate_order']['prediction_equivariance'] or 0) >= limits['candidate_consistency_threshold']
            checks['location_ids/accuracy'] = (summary['location_ids']['accuracy'] or 0) >= limits['renamed_threshold']
            moving = report['categories']['same_object_moved_once']
            checks['moving_location_ids/accuracy'] = moving['count'] > 0 and (moving['accuracy'] or 0) >= limits['moved_renamed_threshold']
        report['gate'] = dict(passed=all(checks.values()), checks=checks,
                              scope='controlled_binding_diagnostic', authorizes_flow=False)
        if output:
            write_json(output, report)
    return report


CATEGORIES = ('same_object_one_observation', 'same_object_repeated_same_location',
              'same_object_moved_once', 'same_object_moved_twice',
              'two_objects_no_movement', 'two_objects_one_moves')


def score_summary(rows):
    return dict(count=len(rows), accuracy=float(np.mean([r['hit'] for r in rows])) if rows else None,
                errors=sum(not r['hit'] for r in rows),
                top1_ids=dict(Counter(r['top1'] for r in rows)))


def category_summary(rows):
    # These categories overlap: object history and multi-object context are separate axes.
    return {kind: score_summary([r for r in rows if kind in r['categories']]) for kind in CATEGORIES}


@torch.no_grad()
def latest_fact_sanity(model, bank, output=None, deadline=None):
    """Change only the queried object's latest observation, all 3 alternate IDs."""
    was_training = model.training
    model.eval()
    report = dict(status='running', scope='controlled_latest_fact_counterfactual', rows=[])
    expected = len(bank.pools['current_location/known']) * (len(OPTIONS) - 1)
    try:
        for item in bank.items:
            examples = active_examples(item, ('current_location',))
            if not examples:
                continue
            check_deadline(deadline)
            memory = model(item['context'], item['events'], item['time'])
            for q, positive in examples:
                before = scored_row(model.reader(memory, q), q, positive, item['episode'], item['prefix'], 'state')
                for destination in OPTIONS:
                    if destination in positive:
                        continue
                    check_deadline(deadline)
                    changed = change_latest_fact(item, q.subject, destination)
                    altered = model(changed['context'], changed['events'], changed['time'])
                    after = scored_row(model.reader(altered, q), q, (destination,), item['episode'], item['prefix'], 'state')
                    report['rows'].append(dict(scene=item['episode'], prefix=item['prefix'], subject=q.subject,
                        before=before, after=after, categories=binding_categories(item, q.subject),
                        pair_correct=bool(before['hit'] and after['hit'] and before['top1'] != after['top1'])))
        report['status'] = 'completed'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        report['pairs'] = len(report['rows'])
        report['expected_pairs'] = expected
        report['accuracy'] = float(np.mean([r['pair_correct'] for r in report['rows']])) if report['rows'] else None
        report['passed'] = report['status'] == 'completed' and report['pairs'] == expected and (report['accuracy'] or 0) >= .95
        if output:
            write_json(output, report)
    return report


@torch.no_grad()
def evaluate_temporal_probes(model, bank, output=None, deadline=None):
    """Untrained third sightings are reported separately and do not select weights."""
    was_training = model.training
    model.eval()
    report = dict(status='running', scope='derived_evaluation_only', used_for_training=False,
                  used_for_selection=False, used_for_gate=False, rows=[])
    items = moved_twice_probes(bank)
    report['derived_prefixes'] = len(items)
    try:
        for item in items:
            for order in permutations(OPTIONS):
                check_deadline(deadline)
                changed = rename_item(item, dict(zip(OPTIONS, order)))
                memory = model(changed['context'], changed['events'], changed['time'])
                q, y = next(x for x in changed['examples'] if x[0].kind == 'current_location' and x[0].subject == item['probe_subject'])
                row = scored_row(model.reader(memory, q), q, y, item['episode'], item['prefix'], 'state')
                row.update(probe_id=item['probe_id'], categories=binding_categories(changed, q.subject))
                report['rows'].append(row)
        report['status'] = 'completed'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        report['summary'] = score_summary(report['rows'])
        report['categories'] = category_summary(report['rows'])
        if output:
            write_json(output, report)
    return report
