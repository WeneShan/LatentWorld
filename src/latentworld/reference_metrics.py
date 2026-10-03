"""Rule-primary evaluation, candidate equivariance and actual-history interventions."""
import hashlib
import math
from pathlib import Path
import random
import time
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from .common import digest, read_json, write_json
from .reference_data import collate, paired_destination
from .state_data import rename_evidence, replace_latest_observed_fact


def check_deadline(deadline):
    if deadline is not None and time.time() > deadline:
        raise TimeoutError('Reference ladder stage deadline')


def direct_logits(model, corpus, indices, *, rename=False, permutation=False,
                  intervention='normal', seed=0, deadline=None):
    """The final P4 boundary uses the existing COMPLETE Direct Reader, no pointer skip."""
    rows = []
    device = next(model.parameters()).device
    rng = random.Random(seed)
    for index in indices:
        check_deadline(deadline)
        ex = corpus.examples[index]
        scene, p = corpus.scenes[ex['scene']], ex['prefix']
        q, positives = ex['rule']['query'], ex['rule']['positives']
        context = scene['public']['context']
        events = scene['events'][:p]
        if intervention == 'other_scene':
            other = corpus.scenes[(ex['scene'] + 1) % len(corpus.scenes)]
            context, events = other['public']['context'], other['events'][:p]
        if intervention == 'paired':
            destination, _ = paired_destination(scene, p, q.subject)
            events = replace_latest_observed_fact(context, events, q.subject, destination)
            positives = (destination,)
        options = list(q.candidates)
        mapping = dict(zip(options, options))
        if rename:
            names = options.copy()
            rng.shuffle(names)
            mapping = dict(zip(options, names))
            context, events = rename_evidence(context, events, mapping)
        order = list(range(len(options)))
        if permutation:
            rng.shuffle(order)
        query = replace(q, candidates=tuple(mapping[options[j]] for j in order))
        memory = model(context, events, events[-1]['time'] if events else 0)
        if intervention == 'zero':
            memory = torch.zeros_like(memory)
        if intervention == 'shuffle':
            # RealDirect validates ordered evidence. Shuffle the resulting event/layout
            # set instead, with its already-bound time/content retained in every row.
            sequence = list(range(memory.shape[1]))
            rng.shuffle(sequence)
            memory = memory[:, sequence]
        logits = model.reader(memory, query).reshape(-1)
        # After an ID-renaming intervention, logits are indexed by the
        # renamed public references.  Remap the rule positives as well; using
        # the pre-rename strings would make every correct pointer look wrong.
        renamed_positives = tuple(mapping.get(p, p) for p in positives)
        meta = dict(index=index, scene=scene['public']['seed'], prefix=p, source=ex['rule']['source'],
                    candidates=[mapping[options[j]] for j in order], positives=list(renamed_positives), groups=ex['groups'])
        rows.append((logits, meta))
    return rows


def pack_row(logits, meta):
    values = logits.detach().float().cpu().tolist()
    peak = max(values)
    prediction = meta['candidates'][values.index(peak)]
    top = [c for c, s in zip(meta['candidates'], values) if peak - s <= 1e-5]
    return dict(meta, logits=values, prediction=prediction, top_set=top,
                rule_agreement=prediction in meta['positives'])


@torch.no_grad()
def evaluate(model, corpus, indices=None, *, rename=False, permutation=False, intervention='normal',
             seed=0, deadline=None, batch_size=64):
    indices = list(range(len(corpus))) if indices is None else list(indices)
    was_training = model.training
    model.eval()
    rows = []
    device = next(model.parameters()).device
    try:
        if corpus.stage == 'p4_direct':
            for start in range(0, len(indices), 32):
                rows.extend(pack_row(logits, meta) for logits, meta in direct_logits(model, corpus,
                    indices[start:start + 32], rename=rename, permutation=permutation, intervention=intervention,
                    seed=seed + start, deadline=deadline))
        else:
            rng = random.Random(seed)
            for start in range(0, len(indices), batch_size):
                check_deadline(deadline)
                items = [corpus.item(i, rename=rename, permutation=permutation, intervention=intervention, rng=rng)
                         for i in indices[start:start + batch_size]]
                batch, _, metadata = collate(items, device)
                logits, details = model(batch, details=True)
                for i, meta in enumerate(metadata):
                    row = pack_row(logits[i, :len(meta['candidates'])], meta)
                    if 'null_weight' in details:
                        row['null_weight'] = float(details['null_weight'][i])
                    rows.append(row)
    finally:
        model.train(was_training)
    return rows



def cached_direct_evaluation(model, corpus, indices, cache_root, model_id, *, name,
                             deadline=None, chunk_size=64, seed=0, **kwargs):
    """Atomic, resumable evaluation chunks; preserve the original 32-query RNG blocks."""
    if corpus.stage != 'p4_direct' or chunk_size < 32 or chunk_size % 32:
        raise ValueError('Direct evaluation chunks must align to 32-query RNG blocks')
    indices = list(range(len(corpus))) if indices is None else list(indices)
    signature = dict(version=1, model_id=model_id, split=corpus.dataset.split,
                     dataset_id=digest(corpus.dataset.manifest), prior_id=digest(corpus.prior),
                     indices=indices, seed=seed, chunk_size=chunk_size, options=kwargs)
    folder = Path(cache_root) / digest(signature)
    folder.mkdir(parents=True, exist_ok=True)
    header = folder / 'manifest.json'
    if header.exists() and read_json(header) != signature:
        raise ValueError('Evaluation cache identity mismatch')
    write_json(header, signature)
    rows = []
    for start in range(0, len(indices), chunk_size):
        check_deadline(deadline)
        selected = indices[start:start + chunk_size]
        path = folder / f'{start:06d}.json.gz'
        if path.exists():
            chunk = read_json(path)
            if (chunk['indices'] != selected or chunk['rows_id'] != digest(chunk['rows'])
                    or [r['index'] for r in chunk['rows']] != selected):
                raise ValueError('Corrupt or mismatched evaluation chunk')
            part = chunk['rows']
        else:
            part = evaluate(model, corpus, selected, seed=seed + start, deadline=deadline, **kwargs)
            write_json(path, dict(indices=selected, rows=part, rows_id=digest(part)))
        rows.extend(part)
        progress = dict(name=name, completed_queries=len(rows), total_queries=len(indices),
                        model_id=model_id, cache=str(folder), complete=len(rows) == len(indices))
        write_json(Path(cache_root).parent / 'evaluation_progress.json', progress)
        if len(rows) % 512 == 0 or len(rows) == len(indices):
            print('EVALUATE', name, len(rows), '/', len(indices), flush=True)
    return rows


def summary(rows):
    def group(part):
        return dict(count=len(part), rule_agreement=sum(r['rule_agreement'] for r in part) / len(part) if part else None)
    answer = group(rows)
    answer['groups'] = {name: group([r for r in rows if r['groups'].get(name)]) for name in (
        'observed_once', 'repeated_same', 'moved_once', 'moved', 'multiple_objects_no_movement',
        'multiple_objects_query_moves', 'unseen')}
    answer['sources'] = {name: group([r for r in rows if r['source'] == name]) for name in ('last_observed', 'category_prior')}
    answer['top1_histogram'] = dict(Counter(r['prediction'] for r in rows))
    answer['tied_top_fraction'] = sum(len(r['top_set']) > 1 for r in rows) / max(1, len(rows))
    answer['mean_logit_std'] = float(np.mean([np.std(r['logits']) for r in rows])) if rows else None
    entropy = []
    for row in rows:
        p = np.exp(np.array(row['logits']) - max(row['logits']))
        p /= p.sum()
        entropy.append(float(-(p * np.log(p.clip(1e-30))).sum()))
    answer['mean_entropy'] = float(np.mean(entropy)) if rows else None
    return answer


def equivariance(original, changed):
    right = {r['index']: r for r in changed}
    errors, top, strict, agreement = [], [], [], []
    for row in original:
        other = right[row['index']]
        scores = dict(zip(other['candidates'], other['logits']))
        errors.append(max(abs(s - scores[c]) for c, s in zip(row['candidates'], row['logits'])))
        top.append(set(row['top_set']) == set(other['top_set']))
        strict.append(row['prediction'] == other['prediction'])
        agreement.append(other['rule_agreement'])
    return dict(count=len(original), aligned_max_abs_delta=max(errors, default=0.),
                top_set_consistency=float(np.mean(top)), strict_top1_consistency=float(np.mean(strict)),
                rule_agreement=float(np.mean(agreement)))


def intervention_comparison(normal, changed):
    right = {r['index']: r for r in changed}
    groups = {}
    for name, rows in [('all', normal), ('observed', [r for r in normal if r['source'] == 'last_observed'])]:
        differences, by_scene = [], {}
        for row in rows:
            other = right[row['index']]
            d = float(row['rule_agreement']) - float(other['rule_agreement'])
            differences.append(d)
            by_scene.setdefault(row['scene'], []).append(d)
        values = np.array([np.mean(v) for v in by_scene.values()])
        rng = np.random.default_rng(314)
        boot = [float(rng.choice(values, len(values)).mean()) for _ in range(1000)] if len(values) else [0.]
        groups[name] = dict(count=len(rows), agreement_gain=float(np.mean(differences)) if differences else None,
                           paired_scene_ci95=np.quantile(boot, [.025, .975]).tolist())
    return groups


def gate_report(stage, train, val, candidate, renamed, interventions=None, paired=None):
    thresholds = dict(p1_tiny=(1., 0.), p2_reference=(.99, .95), p3_latest=(.98, .95),
                      p4_category=(.95, .95), p4_t5=(.95, .95), p4_layout=(.95, .95), p4_direct=(.95, .95))
    a, b = thresholds[stage]
    checks = {'train_rule': train['rule_agreement'] >= a,
              'candidate_scores': candidate['aligned_max_abs_delta'] <= 1e-4,
              'candidate_top_set': candidate['top_set_consistency'] >= (1. if stage == 'p1_tiny' else .999),
              'id_renamed_rule': renamed['rule_agreement'] >= (1. if stage == 'p1_tiny' else b)}
    if stage != 'p1_tiny':
        checks['val_rule'] = val['rule_agreement'] >= b
    if stage not in ('p1_tiny', 'p2_reference'):
        checks['moved_rule'] = (val['groups']['moved']['rule_agreement'] or 0.) >= .95
        checks['renamed_moved_rule'] = (renamed['groups']['moved']['rule_agreement'] or 0.) >= .95
        checks['latest_fact_pair'] = paired is not None and paired['both_correct'] >= .95
        checks['shuffle_scores'] = interventions['shuffle_equivariance']['aligned_max_abs_delta'] <= 1e-4
        for kind in ('zero', 'other_scene'):
            evidence = interventions[kind + '_comparison']['observed']
            checks[kind + '_dependence'] = (evidence['agreement_gain'] or 0) >= .05 and evidence['paired_scene_ci95'][0] > 0
    return dict(passed=all(checks.values()), checks=checks, thresholds=dict(train=a, val=b),
                authorizes_flow=False, candidate_tie_policy='Compare aligned scores and complete top sets; strict top-1 reported separately.')


def final_evaluation(model, train_data, val_data, stage, output, deadline, tiny_indices=None):
    model_id = None
    if stage == 'p4_direct':
        from .flow_artifacts import model_state, state_id
        model_id = state_id(model_state(model), dict(stage=stage, config=model.cfg,
            evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    def scored(name, corpus, indices=None, **kwargs):
        if model_id is None:
            return evaluate(model, corpus, indices, deadline=deadline, **kwargs)
        rows = cached_direct_evaluation(model, corpus, indices, output / 'evaluation_cache',
                                        model_id, name=name, deadline=deadline, **kwargs)
        write_json(output / ('partial_' + name + '.json'), dict(complete=True, model_id=model_id,
            summary=summary(rows), gate=None, note='One completed evaluation bank; not a completed stage gate.'))
        return rows
    # Val first produces a useful complete result even if the larger train bank
    # later needs another allocation. Neither bank changes checkpoint selection.
    val_rows = [] if stage == 'p1_tiny' else scored('val', val_data)
    train_rows = scored('train', train_data, tiny_indices)
    eval_data, normal = (train_data, train_rows) if stage == 'p1_tiny' else (val_data, val_rows)
    ids = [r['index'] for r in normal]
    candidate_rows = scored('candidate_permutation', eval_data, ids, permutation=True, seed=901)
    renamed_rows = scored('id_renamed', eval_data, ids, rename=True, seed=1931)
    result = dict(stage=stage, train=summary(train_rows), val=summary(val_rows),
                  candidate_permutation=equivariance(normal, candidate_rows), id_renamed=summary(renamed_rows),
                  interventions=None, paired=None, simulator_truth_used_for_selection=False)
    all_rows = dict(train=train_rows, val=val_rows, candidate_permutation=candidate_rows, id_renamed=renamed_rows)
    if stage not in ('p1_tiny', 'p2_reference'):
        interventions = {}
        for kind in ('zero', 'other_scene', 'shuffle'):
            rows = scored(kind, eval_data, ids, intervention=kind, seed=1943)
            all_rows[kind] = rows
            interventions[kind] = summary(rows)
            if kind != 'shuffle':
                interventions[kind + '_comparison'] = intervention_comparison(normal, rows)
            else:
                interventions['shuffle_equivariance'] = equivariance(normal, rows)
        paired_ids = [r['index'] for r in normal if r['source'] == 'last_observed']
        paired_rows = scored('paired', eval_data, paired_ids, intervention='paired')
        before = {r['index']: r for r in normal}
        result['paired'] = dict(count=len(paired_rows), both_correct=sum(r['rule_agreement'] and before[r['index']]['rule_agreement'] for r in paired_rows) / max(1, len(paired_rows)))
        all_rows['paired'] = paired_rows
        result['interventions'] = interventions
    result['gate'] = gate_report(stage, result['train'], result['val'], result['candidate_permutation'],
                                result['id_renamed'], result['interventions'], result['paired'])
    write_json(output / 'rows.json.gz', all_rows)
    write_json(output / 'evaluation.json', result)
    return result


def truth_diagnostic(run, train_data, val_data):
    """Only now consult simulator truth; do not train, reselect, or gate a model."""
    from .common import read_json
    rows = read_json(run / 'p4_direct/rows.json.gz')
    result = dict(test_accessed=False, secondary_only=True, gate=None, splits={})
    for split, data in [('train', train_data), ('val', val_data)]:
        samples = []
        for row in rows[split]:
            ex = data.examples[row['index']]
            _, labels, _ = data.dataset.load(ex['scene'])
            positives = labels['steps'][ex['prefix']]['positive_locations']
            relevance = [c in positives for c in row['candidates']]
            order = sorted(range(len(relevance)), key=lambda j: -row['logits'][j])
            dcg = sum(relevance[j] / math.log2(k + 2) for k, j in enumerate(order))
            idcg = sum(1 / math.log2(k + 2) for k in range(sum(relevance)))
            samples.append(dict(scene=row['scene'], prefix=row['prefix'],
                truth_accuracy=row['prediction'] in positives, truth_ndcg=dcg / idcg if idcg else 0.,
                rule_agreement=row['rule_agreement']))
        result['splits'][split] = dict(count=len(samples), truth_accuracy=float(np.mean([r['truth_accuracy'] for r in samples])),
            truth_ndcg=float(np.mean([r['truth_ndcg'] for r in samples])), rule_agreement=float(np.mean([r['rule_agreement'] for r in samples])))
    return result
