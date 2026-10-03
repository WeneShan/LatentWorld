"""One new module/task at a time; preserve previous tasks and fail closed."""
from itertools import combinations
from pathlib import Path
import json
import random
import time

import torch

from .binding_data import BalancedBindingSampler, RenamingBindingSampler, STAGE_TASKS
from .binding_losses import paired_fact_change_loss, temporal_pair_loss
from .binding_metrics import (binding_gate, candidate_sanity, evaluate_binding,
                              evaluate_temporal_probes, latest_fact_sanity)
from .common import write_json
from .flow_artifacts import atomic_save, model_state, restore_rng, rng_state, state_id
from .flow_model import task_losses
from .v3_metrics import check_deadline


def gradient_probe(model, bank, tasks, deadline=None):
    """Task gradient cosines on the SAME short prefixes, not a causal verdict."""
    eligible = []
    for item in bank.items:
        groups = {kind: [p for q, p in item['examples'] if q.kind == kind] for kind in tasks}
        if all(groups.values()) and all(kind == 'current_location' or
                (any(p == ('unknown',) for p in groups[kind]) and
                 any(p != ('unknown',) for p in groups[kind])) for kind in tasks):
            eligible.append(item)
    rng = random.Random(8128)
    rng.shuffle(eligible)
    eligible = eligible[:8]
    if not eligible:
        return {'status': 'unavailable', 'reason': 'No shared legal probe prefixes'}
    names = ('adapter.project.2.weight', 'reader.keys.weight')
    parameters = [dict(model.named_parameters())[name] for name in names]
    vectors, losses = {}, {}
    was_training = model.training
    model.eval()
    try:
        for kind in tasks:
            total = None
            for item in eligible:
                check_deadline(deadline)
                memory = model(item['context'], item['events'], item['time'])
                examples = [(q, p) for q, p in item['examples'] if q.kind == kind]
                if kind != 'current_location':
                    examples = [next(x for x in examples if (x[1] == ('unknown',)) == unknown)
                                for unknown in (False, True)]
                parts = task_losses(model.reader, memory, examples)
                value = (parts['state'] + parts['history']) / len(eligible)
                total = value if total is None else total + value
            gradients = torch.autograd.grad(total, parameters, allow_unused=True)
            vectors[kind] = torch.cat([torch.zeros_like(p).flatten() if g is None else g.detach().flatten()
                                       for p, g in zip(parameters, gradients)])
            losses[kind] = float(total.detach())
        norms = {k: float(v.norm()) for k, v in vectors.items()}
        cosines = {}
        for a, b in combinations(tasks, 2):
            denom = norms[a] * norms[b]
            cosines[a + '/' + b] = float(torch.dot(vectors[a], vectors[b]) / denom) if denom > 1e-12 else None
        return dict(status='completed', losses=losses, gradient_norms=norms, cosines=cosines,
                    parameter_subset=list(names), prefixes=[(i['episode'], i['prefix']) for i in eligible],
                    interpretation='Shared-prefix balanced gradient diagnostic; negative cosine alone does not establish the cause.')
    finally:
        model.train(was_training)


def read_binding_checkpoint(path):
    result = torch.load(path, map_location='cpu')
    if result.get('format') != 'binding-diagnostic-v1' or result.get('authorizes_flow') is not False:
        raise ValueError('Not a binding-diagnostic checkpoint')
    return result


def brief(report):
    return {k: v for k, v in report.items() if k != 'rows'}


def train_binding(model, bank, output, phase, deadline, provenance, previous_cells=None, resume=False,
                  tasks=None, previous_temporal=None):
    output, cfg = Path(output), model.cfg
    tasks = tuple(tasks) if tasks is not None else STAGE_TASKS[phase]
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    augmented = cfg.get('rename_augmentation', False)
    temporal = cfg.get('temporal_supervision', False)
    temporal_acceptance = cfg.get('temporal_acceptance', False)
    sampler_type = RenamingBindingSampler if augmented else BalancedBindingSampler
    if temporal:
        from .temporal_data import TemporalBindingSampler
        if not augmented or 'observed_at' not in tasks:
            raise ValueError('Temporal supervision requires observed_at and ID augmentation')
        sampler_type = TemporalBindingSampler
    sampler = sampler_type(bank, tasks, cfg['seed'])
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['adapter_lr'], weight_decay=cfg['weight_decay'])
    device = next(model.parameters()).device
    completed, best_key = 0, (-1, -1., -1.)
    pending, pending_final, selected_started = False, False, False
    last_report, metrics, gate = None, {}, None
    last_sanity, last_fact = None, None
    last_temporal, last_temporal_rename = None, None
    if resume:
        saved = read_binding_checkpoint(output / 'checkpoint.pt')
        if (saved['config'] != cfg or saved['provenance'] != provenance or saved['phase'] != phase
                or saved['compressed'] != model.compressed or saved['previous_cells'] != previous_cells
                or saved['tasks'] != list(tasks) or saved.get('previous_temporal') != previous_temporal):
            raise ValueError('Binding resume provenance/phase/config mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        restore_rng(saved['rng'])
        completed, best_key = saved['updates'], tuple(saved['best_key'])
        pending, pending_final = saved['pending_validation'], saved['pending_final']
        last_report, metrics = saved['validation'], saved['metrics']
        last_sanity, last_fact = saved.get('candidate_sanity'), saved.get('latest_fact_sanity')
        last_temporal, last_temporal_rename = saved.get('temporal'), saved.get('temporal_renaming')
    began = time.time()
    training_end = began + .75 * max(0, deadline - began)
    status = 'running'

    def save(best=False):
        weights = model_state(model)
        payload = dict(format='binding-diagnostic-v1', authorizes_flow=False, phase=phase,
            config=cfg, provenance=provenance, compressed=model.compressed, tasks=list(tasks),
            model=weights, model_id=state_id(weights, dict(config=cfg, compressed=model.compressed)),
            optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), rng=rng_state(device),
            updates=completed, best_key=list(best_key), pending_validation=pending,
            pending_final=pending_final, validation=brief(last_report) if last_report else None,
            metrics=metrics, previous_cells=previous_cells, previous_temporal=previous_temporal)
        payload.update(candidate_sanity=brief(last_sanity) if last_sanity else None,
                       latest_fact_sanity=brief(last_fact) if last_fact else None,
                       temporal=last_temporal,
                       temporal_renaming=brief(last_temporal_rename) if last_temporal_rename else None)
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), payload)

    def quality(report):
        nonlocal last_temporal
        result = binding_gate(report, previous_cells, cfg['binding_threshold'], cfg['maximum_task_regression'],
                              current_threshold=cfg.get('current_threshold'))
        if temporal_acceptance:
            from .temporal_metrics import temporal_breakdown
            last_temporal = temporal_breakdown(report, bank, cfg['temporal_threshold'])
            result['checks'].update({'temporal/' + k: v for k, v in last_temporal['gate']['checks'].items()})
            for key, value in (previous_temporal or {}).items():
                current = last_temporal['cells'].get(key)
                result['checks']['temporal_retain/' + key] = current is not None and current >= value - cfg['maximum_task_regression']
            result['passed'] = all(result['checks'].values())
        return result

    def temporal_id_gate(gate, path, final=False):
        nonlocal last_temporal_rename
        if not temporal_acceptance:
            return gate
        from .temporal_metrics import temporal_renaming_sanity
        # Exhaustive renamed history reads only after original checks pass, or at final diagnosis.
        if gate['passed'] or final:
            last_temporal_rename = temporal_renaming_sanity(model, bank, path, deadline, cfg['temporal_threshold'])
            if last_temporal_rename['status'] != 'completed':
                raise TimeoutError('Temporal ID acceptance evaluation incomplete')
        else:
            last_temporal_rename = dict(status='not_measured', reason='Original/current gates have not passed',
                                       gate={'passed': False})
        gate['checks']['temporal_location_ids'] = last_temporal_rename['gate']['passed']
        gate['passed'] = all(gate['checks'].values())
        return gate

    def augmentation_gate(gate, sanity, facts):
        if sanity['status'] != 'completed' or facts['status'] != 'completed':
            raise TimeoutError('Augmentation acceptance evaluation incomplete')
        gate['checks'].update(candidate_sanity=sanity['gate']['passed'], latest_fact_change=facts['passed'])
        gate['passed'] = all(gate['checks'].values())
        return gate

    def validate_now():
        nonlocal pending, last_report, best_key, last_sanity, last_fact
        pending = True
        save()
        last_report = evaluate_binding(model, bank, tasks, output / f'validation_{completed:06d}.json', deadline)
        if last_report['status'] != 'completed':
            raise TimeoutError('Binding validation incomplete')
        candidate_gate = quality(last_report)
        cells = list(last_report['cells'].values())
        if augmented:
            last_sanity = candidate_sanity(model, bank, output / f'sanity_{completed:06d}.json.gz', deadline, limits=cfg)
            last_fact = latest_fact_sanity(model, bank, output / f'fact_change_{completed:06d}.json.gz', deadline)
            candidate_gate = augmentation_gate(candidate_gate, last_sanity, last_fact)
            cells += [last_sanity['summary']['location_ids']['accuracy'],
                      last_sanity['categories']['same_object_moved_once']['accuracy'], last_fact['accuracy']]
        if temporal_acceptance:
            cells += list(last_temporal['cells'].values())
            candidate_gate = temporal_id_gate(candidate_gate, output / f'temporal_rename_{completed:06d}.json.gz')
            if last_temporal_rename['status'] == 'completed':
                cells += list(last_temporal_rename['cells'].values())
            write_json(output / f'temporal_{completed:06d}.json', last_temporal)
        if any(value is None for value in cells):
            raise ValueError('Active task has missing evaluation strata')
        key = (int(candidate_gate['passed']), min(cells), sum(cells) / len(cells))
        last_report['gate'] = candidate_gate
        pending = False
        if key > best_key:
            best_key = key
            save(best=True)
        save()
        print('BINDING VALIDATION', phase, completed, last_report['cells'], 'pass', candidate_gate['passed'], flush=True)
        if augmented:
            print('RENAME VALIDATION', phase, completed, 'overall/moving/pair',
                  last_sanity['summary']['location_ids']['accuracy'],
                  last_sanity['categories']['same_object_moved_once']['accuracy'], last_fact['accuracy'], flush=True)
        if temporal_acceptance:
            print('TEMPORAL VALIDATION', phase, completed, last_temporal['cells'],
                  'renaming', last_temporal_rename['status'], flush=True)
        return candidate_gate['passed']

    try:
        model.train()
        if not resume:
            write_json(output / 'gradient_before.json', gradient_probe(model, bank, tasks, deadline))
        passed = validate_now() if (pending or completed == 0) else False
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while not pending_final and not passed and completed < cfg['stage_updates'][phase] and time.time() < training_end:
                check_deadline(deadline)
                optimizer.zero_grad(set_to_none=True)
                selected = sampler.next()
                grouped = {}
                for index, qi, key in selected:
                    grouped.setdefault(index, []).append((qi, key))
                values, base_total = {}, 0.
                for index, examples in grouped.items():
                    item = bank.items[index]
                    if augmented:
                        item = sampler.augment(item)
                    memory = model(item['context'], item['events'], item['time'])
                    loss = memory.sum() * 0
                    for qi, key in examples:
                        query, positives = item['examples'][qi]
                        parts = task_losses(model.reader, memory, [(query, positives)])
                        value = parts['state'] + parts['history']  # BCE + pairwise rank
                        weight = (1. if query.kind == 'current_location' and not augmented else .5) / len(tasks)
                        if temporal and query.kind == 'observed_at':
                            weight *= .5  # Other half comes from same-memory old/new + balanced unknowns.
                        loss = loss + value * weight
                        values[key] = float(value.detach())
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite binding loss')
                    base_total += float(loss.detach())
                    loss.backward()
                extra_total = 0.
                if augmented:
                    a, b, q, positive_a, positive_b, transition = sampler.moving_pair()
                    ma = model(a['context'], a['events'], a['time'])
                    mb = model(b['context'], b['events'], b['time'])
                    pair = paired_fact_change_loss(model.reader(ma, q), model.reader(mb, q), q, positive_a, positive_b)
                    la = task_losses(model.reader, ma, [(q, positive_a)])['state']
                    lb = task_losses(model.reader, mb, [(q, positive_b)])['state']
                    extra = .5 / len(tasks) * ((la + lb) / 2 + cfg['pair_weight'] * pair)
                    if temporal:
                        known, unknown = sampler.temporal_batch(a, q.subject)
                        (qa, ya), (qb, yb) = known
                        # Both past-time questions read the SAME memory tensor and evidence history.
                        time_pair = temporal_pair_loss(model.reader(ma, qa), model.reader(ma, qb), qa, qb, ya, yb)
                        known_loss = task_losses(model.reader, ma, known)['history']
                        unknown_loss = task_losses(model.reader, ma, unknown)['history']
                        time_loss = .5 / len(tasks) * ((known_loss + unknown_loss) / 2
                                                      + cfg['temporal_pair_weight'] * time_pair)
                        extra = extra + time_loss
                    if not torch.isfinite(extra):
                        raise FloatingPointError('Non-finite paired fact-change loss')
                    extra.backward()
                    extra_total = float(extra.detach())
                norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['grad_clip'], error_if_nonfinite=True)
                if any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()):
                    raise RuntimeError('Frozen T5 received gradients')
                optimizer.step()
                completed += 1
                metrics = dict(update=completed, grad_norm=float(norm), seconds=time.time() - began,
                               losses=values, total=extra_total + base_total)
                if augmented:
                    metrics.update(pair_loss=float(pair.detach()), moving_loss=float(la.detach()),
                        counterfactual_loss=float(lb.detach()), transition=transition,
                        transition_counts=dict(sampler.transition_counts), subject_counts=dict(sampler.subject_counts))
                if temporal:
                    metrics.update(temporal_pair_loss=float(time_pair.detach()),
                                   temporal_known_loss=float(known_loss.detach()),
                                   temporal_unknown_loss=float(unknown_loss.detach()),
                                   temporal_counts=dict(sampler.temporal_counts))
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                if completed % cfg['validation_every'] == 0 or completed == cfg['stage_updates'][phase]:
                    passed = validate_now()
                if completed % cfg['checkpoint_every'] == 0:
                    save()
                    print('BINDING TRAIN', phase, completed, metrics['total'], flush=True)
                write_json(output / 'status.json', dict(status='running', phase=phase, updates=completed, metrics=metrics))
            pending_final = True
            save()  # keep the latest optimizer paired with its own weights
            selected_started = True
            selected = read_binding_checkpoint(output / 'best.pt')
            model.load_state_dict(selected['model'])
            model.eval()
            report = evaluate_binding(model, bank, tasks, output / 'selected_validation.json', deadline)
            if report['status'] != 'completed':
                raise TimeoutError('Final binding evaluation incomplete')
            gate = quality(report)
            if augmented:
                last_sanity = candidate_sanity(model, bank, output / 'candidate_sanity.json', deadline, limits=cfg)
                last_fact = latest_fact_sanity(model, bank, output / 'latest_fact_sanity.json', deadline)
                gate = augmentation_gate(gate, last_sanity, last_fact)
                if cfg.get('evaluate_length_probes', True):
                    probes = evaluate_temporal_probes(model, bank, output / 'temporal_probes.json', deadline)
                    if probes['status'] != 'completed':
                        raise TimeoutError('Derived temporal probe report incomplete')
            elif gate['passed'] and phase != 'direct_current':
                sanity = candidate_sanity(model, bank, output / 'candidate_sanity.json', deadline)
                if sanity['status'] != 'completed':
                    raise TimeoutError('Final candidate sanity check incomplete')
                gate['checks']['candidate_sanity'] = sanity['gate']['passed']
                gate['passed'] = gate['passed'] and sanity['gate']['passed']
            elif not gate['passed'] and phase == 'direct_current':
                # Diagnose bias even when step 1 fails; this cannot permit step 3.
                candidate_sanity(model, bank, output / 'candidate_sanity_failed_stage.json', deadline)
            gate = temporal_id_gate(gate, output / 'temporal_renaming.json.gz', final=True)
            if temporal_acceptance:
                write_json(output / 'temporal.json', last_temporal)
            write_json(output / 'gradient_after.json', gradient_probe(model, bank, tasks, deadline))
            selected.update(quality_gate=gate, selected_validation=brief(report),
                            candidate_sanity=brief(last_sanity) if last_sanity else None,
                            latest_fact_sanity=brief(last_fact) if last_fact else None,
                            temporal=last_temporal,
                            temporal_renaming=brief(last_temporal_rename) if last_temporal_rename else None)
            atomic_save(output / 'best.pt', selected)
            write_json(output / 'gate.json', gate)
            status = 'completed' if gate['passed'] else 'quality_gate_failed'
    except TimeoutError as exc:
        status = 'time_limit'
        if not selected_started:
            save()
        write_json(output / 'failure.json', {'error': str(exc)})
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', {'error': str(exc)})
        raise
    finally:
        result = dict(status=status, phase=phase, tasks=list(tasks), updates=completed, gate=gate,
                      authorizes_flow=False, best_key=list(best_key), seconds=time.time() - began,
                      pending_validation=pending, pending_final=pending_final, metrics=metrics)
        write_json(output / 'status.json', result)
    return result
