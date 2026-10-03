"""Identical query banks for every memory source, task metrics and quality gates."""
from collections import Counter, defaultdict
import random
import time

import numpy as np
import torch

from .common import digest, write_json
from .data import locations
from .flow_data import Query, current_query, history_queries, layout_records, observation_records
from .flow_evaluation import ndcg
from .flow_training import amp
from .v3_data import HISTORY_KINDS, balanced_history

METRIC_VERSION = 'v3-evidence-balanced-1'


def check_deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError('Stage deadline reached')


def query_bank(public, labels, prefix):
    examples = []
    if prefix < len(public['steps']):
        examples.append(('state', current_query(public, prefix), tuple(labels['steps'][prefix]['positive_locations'])))
    if prefix and prefix in {max(1, len(public['steps']) // 4), len(public['steps']) // 2,
                             3 * len(public['steps']) // 4, len(public['steps'])}:
        balanced, _ = balanced_history(public, prefix, random.Random(f'{public["seed"]}:{prefix}:val-v3'))
        examples.extend(('balanced', q, p) for q, p in balanced)
    if prefix and prefix in {len(public['steps']) // 2, len(public['steps'])}:
        events = [s['observation'] for s in public['steps'][:prefix]]
        natural = history_queries(events, public['steps'][prefix - 1]['query']['description'],
                                  locations(public['context']), events[-1]['time'])
        examples.extend(('natural', q, p) for q, p in natural)
    return examples


def fit_prior(dataset):
    """Train-only object-category / furniture-category frequency diagnostic."""
    counts = defaultdict(Counter)
    for index in range(len(dataset)):
        public, labels, _ = dataset.load(index)
        categories = {n['id']: n['category'] for n in public['context']['nodes']}
        for step, truth in zip(public['steps'], labels['steps']):
            for location in truth['positive_locations']:
                counts[step['query']['category']][categories[location]] += 1
    return {key: dict(value) for key, value in counts.items()}


def prior_scores(prior, public, prefix):
    categories = {n['id']: n['category'] for n in public['context']['nodes']}
    counts = prior.get(public['steps'][prefix]['query']['category'], {})
    # Share category mass over references; count no unseen test outcomes.
    multiplicity = Counter(categories[loc] for loc in locations(public['context']))
    return [counts.get(categories[loc], 0) / multiplicity[categories[loc]]
            for loc in locations(public['context'])]


def scored_row(logits, query, positives, scene, prefix, bank):
    logits = logits.detach().float().flatten().cpu()
    probabilities = logits.softmax(0)
    index = int(logits.argmax())
    return dict(scene=scene, prefix=prefix, bank=bank, kind=query.kind,
                bucket='unknown' if positives == ('unknown',) else 'known',
                subject=query.subject, time=query.time, at_time=query.at_time, from_time=query.from_time,
                candidates=list(query.candidates), positives=list(positives), logits=logits.tolist(),
                hit=float(query.candidates[index] in positives),
                ndcg=ndcg(logits.tolist(), [c in positives for c in query.candidates]),
                top1=query.candidates[index], mean=float(logits.mean()), std=float(logits.std(unbiased=False)),
                entropy=float(-(probabilities * probabilities.clamp_min(1e-30).log()).sum()))


def aggregate(rows):
    state = [row for row in rows if row['bank'] == 'state']
    mean = lambda rs, key: float(np.mean([r[key] for r in rs])) if rs else None
    result = {'location_accuracy': mean(state, 'hit'), 'ndcg': mean(state, 'ndcg'), 'state_queries': len(state)}
    for bank in ('balanced', 'natural'):
        result[bank] = {}
        for kind in HISTORY_KINDS:
            result[bank][kind] = {}
            for bucket in ('known', 'unknown'):
                subset = [r for r in rows if r['bank'] == bank and r['kind'] == kind and r['bucket'] == bucket]
                result[bank][kind][bucket] = {'top1': mean(subset, 'hit'), 'count': len(subset)}
    for bucket in ('known', 'unknown'):
        cells = [result['balanced'][kind][bucket]['top1'] for kind in HISTORY_KINDS]
        result['macro_' + bucket] = float(np.mean(cells)) if all(v is not None for v in cells) else None
    values = [result.get(key) for key in ('location_accuracy', 'ndcg', 'macro_known', 'macro_unknown')]
    result['quality'] = float(np.mean(values)) if all(v is not None for v in values) else None
    result['logits'] = {'mean': mean(rows, 'mean'), 'std': mean(rows, 'std'), 'entropy': mean(rows, 'entropy'),
                        'top1_histogram': dict(Counter(row['top1'] for row in rows))}
    return result


def teacher_gate(report, counterfactual_accuracy):
    normal = report['summary']['normal']
    prior = report['prior']
    checks = {'location_accuracy': (normal['location_accuracy'] or 0) >= max(.20, prior['location_accuracy'] + .05),
              'ndcg_over_prior': prior['paired_ndcg_improvement_ci95'][0] > 0,
              'counterfactual_accuracy': counterfactual_accuracy >= .95}
    for kind in HISTORY_KINDS:
        for bucket in ('known', 'unknown'):
            cell = normal['balanced'][kind][bucket]
            checks[kind + '/' + bucket] = cell['count'] > 0 and (cell['top1'] or 0) >= .80
    other = report['summary'].get('other_scene', {})
    a = [normal.get('macro_known'), normal.get('macro_unknown')]
    b = [other.get('macro_known'), other.get('macro_unknown')]
    checks['memory_dependence'] = (all(v is not None for v in a + b) and np.mean(a) - np.mean(b) >= .05)
    return {'passed': all(checks.values()), 'checks': {k: bool(v) for k, v in checks.items()},
            'counterfactual_accuracy': counterfactual_accuracy, 'metric_version': METRIC_VERSION}


def student_gate(teacher, student):
    checks = {key: (student.get(key) or 0) >= .9 * (teacher.get(key) or 0)
              for key in ('location_accuracy', 'ndcg')}
    for kind in HISTORY_KINDS:
        t = teacher['balanced'][kind]['known']['top1']
        s = student['balanced'][kind]['known']['top1']
        checks[kind] = t is not None and s is not None and s >= t - .10
    return {'passed': all(checks.values()), 'checks': checks, 'metric_version': METRIC_VERSION}


@torch.no_grad()
def teacher_memories(model, public, prefixes, deadline=None):
    result = {}
    with amp(model):
        for prefix in prefixes:
            check_deadline(deadline)
            events = [s['observation'] for s in public['steps'][:prefix]]
            result[prefix] = model(public['context'], events, events[-1]['time'] if events else 0).detach()
    return result


@torch.no_grad()
def rollout_memories(model, public, prefixes, deadline=None):
    """Another scene's actual Student memory, never substituted Teacher targets."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(public['seed'] + model.cfg['seed'])
    memory = model.reset(public['context'], generator=generator)
    result = {0: memory.detach()} if 0 in prefixes else {}
    for p in range(1, max(prefixes) + 1):
        check_deadline(deadline)
        memory = model.write(memory, public['steps'][p - 1]['observation'], generator=generator)
        if p in prefixes:
            result[p] = memory.detach()
    return result


@torch.no_grad()
def evaluate_memories(model, dataset, output=None, *, source='teacher', target_cache=None, prior=None,
                      perturb=False, full=True, deadline=None, scene_limit=None, prefix_stride=None):
    """Teacher, clean(tau=0), one-step ODE, reset-every-4, or free rollout.

    All modes predict step p using only evidence through p-1. Clean at tau=.5/.9
    is explicitly labelled target-interpolation diagnostic, never deployable.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    rows = defaultdict(list)
    prior_rows, variances, errors, sensitivities = [], [], [], []
    count = min(len(dataset), scene_limit or len(dataset))
    report = dict(status='running', source=source, split=dataset.split, dataset_id=digest(dataset.manifest),
                  metric_version=METRIC_VERSION, full_prefixes=full, scenes=0, summary={},
                  memory_statistics_reference='teacher_targets',
                  other_scene_memory_source=source if perturb else None,
                  deployable=source not in ('clean_tau_0.5', 'clean_tau_0.9'), rows=rows)
    def targets(index, public, prefixes):
        if target_cache is None:
            if source != 'teacher':
                raise ValueError('Student stage evaluation requires immutable Teacher targets')
            return teacher_memories(model, public, prefixes, deadline)
        tensor = target_cache.load(index, public, device)
        return {p: tensor[p:p + 1] for p in prefixes}
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []), amp(model):
            for index in range(count):
                check_deadline(deadline)
                public, labels, _ = dataset.load(index)
                length = len(public['steps'])
                selected = list(range(length + 1)) if full else sorted({0, length // 4, length // 2, 3 * length // 4, length})
                if not full and prefix_stride is not None:
                    if prefix_stride < 1:
                        raise ValueError('Validation prefix stride must be positive')
                    selected = sorted(set(selected) | set(range(0, length + 1, prefix_stride)))
                needed = sorted(set(selected + [max(0, p - 1) for p in selected]))
                if source in ('block4', 'rollout'):
                    needed = list(range(length + 1))
                reference = targets(index, public, needed)
                other, other_reference = None, None
                if perturb:
                    other_index = (index + 1) % len(dataset)
                    if other_index == index:
                        raise ValueError('Other-scene diagnosis requires at least two scenes')
                    other_public, _, _ = dataset.load(other_index)
                    other_reference = targets(other_index, other_public, selected)
                    if source == 'teacher':
                        other = other_reference
                    elif source == 'rollout':
                        other = rollout_memories(model, other_public, selected, deadline)
                    else:
                        raise ValueError('Perturbations currently support Teacher and free Student rollout')
                teacher_stack = torch.cat([reference[p] for p in selected])
                temporal = float(teacher_stack.var(0, unbiased=False).mean())
                variances.append(dict(scene=public['seed'], temporal_variance=temporal,
                                      total_std=float(teacher_stack.std()),
                                      cross_scene_mse=float((reference[selected[-1]] - other_reference[selected[-1]]).square().mean()) if other_reference else None))
                generator = torch.Generator(device=device).manual_seed(public['seed'] + model.cfg['seed'])
                perturb_generator = torch.Generator(device=device).manual_seed(public['seed'] + model.cfg['seed'] + 104729)
                memory = None
                traversal = range(length + 1) if source in ('block4', 'rollout') else selected
                for prefix in traversal:
                    check_deadline(deadline)
                    if source == 'teacher':
                        memory = reference[prefix]
                    elif source in ('block4', 'rollout'):
                        if prefix == 0:
                            memory = model.reset(public['context'], generator=generator)
                        else:
                            if source == 'block4' and (prefix - 1) % 4 == 0:
                                memory = reference[prefix - 1]
                            memory = model.write(memory, public['steps'][prefix - 1]['observation'], generator=generator)
                    else:
                        old = reference[prefix - 1] if prefix else torch.zeros_like(reference[0])
                        records = observation_records(public['steps'][prefix - 1]['observation']) if prefix else layout_records(public['context'])
                        evidence = model.adapter(records)
                        noise = torch.randn(old.shape, generator=generator, device=device) * model.cfg['noise_sigma']
                        if source.startswith('clean'):
                            tau = float(source.split('_')[-1]) if source.startswith('clean_tau_') else 0.
                            noisy = tau * reference[prefix] + (1 - tau) * noise
                            memory = model.writer.predict_clean(old, evidence, noisy, old.new_tensor([tau]), initialize=prefix == 0)
                        elif source == 'ode':
                            # sample expects unit noise and applies sigma internally
                            memory = model.writer.sample(old, evidence, noise=noise / model.cfg['noise_sigma'], initialize=prefix == 0)
                        else:
                            raise ValueError('Unknown memory source: ' + source)
                    if prefix not in selected:
                        continue
                    if source != 'teacher':
                        mse = float((memory - reference[prefix]).square().mean())
                        errors.append(dict(scene=public['seed'], prefix=prefix, mse=mse,
                                           mse_over_temporal_variance=mse / max(temporal, 1e-12)))
                    variants = {'normal': memory}
                    if perturb:
                        variants.update(zero=torch.zeros_like(memory), other_scene=other[prefix],
                                        random=torch.randn(memory.shape, generator=perturb_generator, device=device) * memory.std() + memory.mean(),
                                        row_permuted=memory[:, torch.randperm(memory.shape[1], generator=perturb_generator, device=device)])
                    for bank, query, positives in query_bank(public, labels, prefix):
                        normal_logits = None
                        for variant, value in variants.items():
                            logits = model.reader(value, query).float()
                            row = scored_row(logits, query, positives, public['seed'], prefix, bank)
                            rows[variant].append(row)
                            if variant == 'normal':
                                normal_logits = logits
                            else:
                                sensitivities.append(dict(variant=variant, bank=bank, kind=query.kind,
                                    max_abs_logit_delta=float((logits - normal_logits).abs().max()),
                                    rank_changed=not torch.equal(logits.argsort(-1), normal_logits.argsort(-1))))
                        if bank == 'state':
                            scores = prior_scores(prior or {}, public, prefix)
                            p = scored_row(torch.tensor(scores), query, positives, public['seed'], prefix, bank)
                            p['random_accuracy'] = len(positives) / len(query.candidates)
                            p['model_ndcg'] = rows['normal'][-1]['ndcg']
                            prior_rows.append(p)
                report['scenes'] += 1
                print('METRICS', source, dataset.split, report['scenes'], '/', count, flush=True)
        report['status'] = 'completed'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        model.train(was_training)
        report['summary'] = {key: aggregate(value) for key, value in rows.items()}
        report['memory_statistics'], report['memory_errors'], report['sensitivities'] = variances, errors, sensitivities
        if prior_rows:
            deltas = defaultdict(list)
            for row in prior_rows:
                deltas[row['scene']].append(row['model_ndcg'] - row['ndcg'])
            values = np.asarray([np.mean(v) for v in deltas.values()])
            rng = np.random.default_rng(0)
            means = values[rng.integers(0, len(values), (1000, len(values)))].mean(1)
            report['prior'] = dict(location_accuracy=float(np.mean([r['hit'] for r in prior_rows])),
                                  ndcg=float(np.mean([r['ndcg'] for r in prior_rows])),
                                  random_accuracy=float(np.mean([r['random_accuracy'] for r in prior_rows])),
                                  paired_ndcg_improvement_ci95=np.quantile(means, [.025, .975]).tolist())
        if output is not None:
            write_json(output, report)
    return report


def counterfactual_examples(public):
    options = locations(public['context'])
    subject = public['steps'][0]['query']['description']
    query = Query('last_seen', subject, tuple(options) + ('unknown',), 1)
    for location in options[:2]:
        event = dict(event_id='controlled:1', time=1, location=location, exhaustive=False,
                     detection_probability=.75, records=[dict(description=subject, label='object',
                     category='object', relation='onTop')])
        yield public['context'], [event], query, (location,)


@torch.no_grad()
def counterfactual_check(model, dataset, count=10, deadline=None):
    rows = []
    was_training = model.training
    model.eval()
    try:
        with amp(model):
            for i in range(min(count, len(dataset))):
                public, _, _ = dataset.load(i)
                for context, events, query, positives in counterfactual_examples(public):
                    check_deadline(deadline)
                    memory = model(context, events, 1)
                    rows.append(scored_row(model.reader(memory, query), query, positives, public['seed'], 1, 'controlled'))
    finally:
        model.train(was_training)
    return {'accuracy': float(np.mean([r['hit'] for r in rows])), 'rows': rows,
            'same_query_different_facts': True}
