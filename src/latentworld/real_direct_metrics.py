"""Train/val current-state scores, rule agreement and tie-aware reference tests."""
from collections import defaultdict
from dataclasses import replace
import random

import numpy as np
import torch

from .common import digest, write_json
from .real_direct_data import real_query, rule_targets
from .state_data import rename_evidence, rename_examples, world_movement_flags
from .state_metrics import state_memory_gate
from .teacher_gates import paired_scene_ci
from .v3_metrics import aggregate, check_deadline, scored_row


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def top_set(values, candidates, tolerance=1e-5):
    return {c for c, value in zip(candidates, values) if float(max(values) - value) <= tolerance}


def current_summary(rows):
    result = aggregate(rows)
    result.update(rule_agreement=mean(rows, 'rule_agreement'), rule_exact_agreement=mean(rows, 'rule_exact_agreement'),
                  tied_top_fraction=mean(rows, 'tied_top'), top_margin=mean(rows, 'top_margin'))
    moved = [r for r in rows if r['moved_object']]
    result['moved_objects'] = dict(count=len(moved), accuracy=mean(moved, 'hit'), ndcg=mean(moved, 'ndcg'))
    for source in ('last_observed', 'category_prior'):
        selected = [r for r in rows if r['rule_source'] == source]
        result[source + '_queries'] = dict(count=len(selected), accuracy=mean(selected, 'hit'),
                                          rule_agreement=mean(selected, 'rule_agreement'))
    return result


@torch.no_grad()
def evaluate_direct(model, dataset, prior, output=None, *, full=True, controls=False, deadline=None):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    rows, baselines, references = defaultdict(list), defaultdict(list), []
    report = dict(status='running', split=dataset.split, full_prefixes=full, scenes=0,
        expected_scenes=len(dataset), expected_queries=sum(len(dataset.load(i)[0]['steps']) for i in range(len(dataset))),
        dataset_id=digest(dataset.manifest), rows=rows, baselines=baselines, references=references,
        summary={}, controls=controls, flow_started=False, test_accessed=False)
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            for i in range(len(dataset)):
                public, labels, _ = dataset.load(i)
                moved = world_movement_flags(public, labels)
                length = len(public['steps'])
                prefixes = range(length) if full else sorted(set(range(0, length, model.cfg['validation_prefix_stride'])) | {length-1})
                other = dataset.load((i + 1) % len(dataset))[0] if controls else None
                if controls and len(dataset) < 2:
                    raise ValueError('Memory swap requires another scene')
                for prefix in prefixes:
                    check_deadline(deadline)
                    q = real_query(public, prefix)
                    target = tuple(labels['steps'][prefix]['positive_locations'])
                    events = [s['observation'] for s in public['steps'][:prefix]]
                    now = events[-1]['time'] if events else 0
                    memory = model(public['context'], events, now)
                    rule = rule_targets(public, prefix, prior)
                    memories = {'normal': memory}
                    if controls:
                        before = [s['observation'] for s in other['steps'][:prefix]]
                        alternate = model(other['context'], before, before[-1]['time'] if before else 0)
                        generator = torch.Generator(device=device).manual_seed(public['seed'] * 1009 + prefix)
                        memories.update(zero=torch.zeros_like(memory), other_scene=alternate,
                            random=torch.randn(memory.shape, generator=generator, device=device), row_permuted=memory.flip(1))
                    for name, value in memories.items():
                        logits = model.reader(value, q)
                        row = scored_row(logits, q, target, public['seed'], prefix, 'state')
                        values = sorted(row['logits'], reverse=True)
                        row.update(rule_agreement=float(row['top1'] in rule['positives']),
                            rule_exact_agreement=float(row['top1'] == rule['canonical_winner']), rule_source=rule['source'],
                            rule_targets=list(rule['positives']), moved_object=moved[prefix],
                            top_margin=values[0] - values[1] if len(values) > 1 else 0.,
                            tied_top=len(top_set(row['logits'], q.candidates)) > 1)
                        rows[name].append(row)
                    for name, values in (('category_prior', rule['prior_scores']), ('last_observed_then_prior', rule['scores'])):
                        baselines[name].append(scored_row(torch.tensor(values), q, target, public['seed'], prefix, 'state'))
                    if controls and prefix in {0, length // 2, length - 1}:
                        original = rows['normal'][-1]
                        rng = random.Random(f'{public["seed"]}:{prefix}:direct-references')
                        for trial in range(model.cfg['sanity_permutations']):
                            order = list(q.candidates)
                            rng.shuffle(order)
                            permuted_q = replace(q, candidates=tuple(order))
                            permuted = model.reader(memory, permuted_q).flatten().cpu().tolist()
                            aligned = [permuted[order.index(c)] for c in q.candidates]
                            references.append(dict(kind='candidate_order', scene=public['seed'], prefix=prefix, trial=trial,
                                max_delta=float(np.max(np.abs(np.array(aligned) - original['logits']))),
                                top1_consistent=order[int(np.argmax(permuted))] == original['top1'],
                                top_set_consistent=top_set(aligned, q.candidates) == top_set(original['logits'], q.candidates)))
                            mapping = dict(zip(q.candidates, order))
                            context, renamed_events = rename_evidence(public['context'], events, mapping)
                            renamed_q, renamed_target = rename_examples([(q, target)], mapping)[0]
                            renamed_memory = model(context, renamed_events, now)
                            renamed_logits = model.reader(renamed_memory, renamed_q).flatten().cpu().tolist()
                            # Candidate indices are unchanged while their references are renamed bijectively.
                            predicted = int(np.argmax(renamed_logits))
                            references.append(dict(kind='location_ids', scene=public['seed'], prefix=prefix, trial=trial,
                                original_hit=original['hit'], hit=float(renamed_q.candidates[predicted] in renamed_target),
                                top1_consistent=q.candidates[predicted] == original['top1'],
                                top_set_consistent=top_set(renamed_logits, q.candidates) == top_set(original['logits'], q.candidates)))
                report['scenes'] += 1
                if i % 10 == 0 or i + 1 == len(dataset):
                    print('DIRECT EVAL', dataset.split, i + 1, '/', len(dataset), flush=True)
        report['status'] = 'completed'
    except TimeoutError:
        report['status'] = 'time_limit'
    finally:
        model.train(was_training)
    report['summary'] = {k: current_summary(v) for k, v in rows.items()}
    report['baseline_comparisons'] = {k: dict(accuracy=mean(v, 'hit'), ndcg=mean(v, 'ndcg'),
        accuracy_gain=paired_scene_ci(rows['normal'], v, 'hit'), ndcg_gain=paired_scene_ci(rows['normal'], v))
        for k, v in baselines.items()}
    report['reference_summary'] = {}
    for kind in ('candidate_order', 'location_ids'):
        subset = [r for r in references if r['kind'] == kind]
        report['reference_summary'][kind] = dict(count=len(subset), top1_consistency=mean(subset, 'top1_consistent'),
            top_set_consistency=mean(subset, 'top_set_consistent'),
            max_delta=max((r.get('max_delta', 0.) for r in subset), default=None),
            accuracy=mean(subset, 'hit') if kind == 'location_ids' else None,
            original_accuracy=mean(subset, 'original_hit') if kind == 'location_ids' else None)
    if output:
        write_json(output, report)
    return report


def diagnostic_gate(train, val, objective):
    complete = all(r.get('status') == 'completed' and r.get('full_prefixes') is True
        and r.get('scenes') == r.get('expected_scenes')
        and r.get('summary', {}).get('normal', {}).get('state_queries') == r.get('expected_queries') for r in (train, val))
    checks = dict(complete_train_val=complete)
    if objective == 'rule_imitation':
        for name, result in (('train', train), ('val', val)):
            checks[name + '/rule_agreement'] = (result['summary']['normal']['rule_agreement'] or 0) >= .95
    else:
        score = val['summary']['normal']['location_accuracy']
        for name in ('category_prior', 'last_observed_then_prior'):
            base = val['baseline_comparisons'][name]
            checks[name + '/accuracy'] = score is not None and base['accuracy'] is not None and (
                score > base['accuracy'] if name == 'category_prior' else score >= base['accuracy'])
            lower = base['ndcg_gain']['ci95'][0]
            checks[name + '/ndcg'] = lower is not None and lower > 0
        checks['memory_dependence'] = state_memory_gate(val)['passed']
    reference = val.get('reference_summary', {}).get('candidate_order', {})
    checks['candidate_scores_equivariant'] = reference.get('count', 0) > 0 and reference.get('max_delta', 1.) < 1e-4
    return dict(passed=all(checks.values()), checks={k: bool(v) for k, v in checks.items()}, objective=objective,
                scope='real_direct_diagnostic', authorizes_flow=False,
                note='Experiment completion is separate from diagnostic success. No downstream training is authorized.')


def selection_key(report, objective):
    if report['status'] != 'completed':
        raise ValueError('Incomplete validation cannot select a checkpoint')
    scores = report['summary']['normal']
    return (scores['rule_agreement'], scores['ndcg']) if objective == 'rule_imitation' else (scores['location_accuracy'], scores['ndcg'])
