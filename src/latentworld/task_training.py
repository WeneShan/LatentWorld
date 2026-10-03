"""Bounded task-history training with resumable, fail-closed stage gates."""
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .common import digest, write_json
from .flow_artifacts import (asset_identity, atomic_save, model_state, read_checkpoint,
                             restore_rng, rng_state, source_manifest, state_id)
from .flow_data import layout_records, observation_records
from .flow_model import task_losses
from .flow_training import TargetCache, amp, optimizer_for, weighted
from .task_curriculum import ShortHistoryBank, evaluate_short_history, short_history_gate
from .teacher_gates import memory_gate
from .v3_data import HISTORY_KINDS, PrefixSampler, balanced_history, supervision
from .v3_metrics import counterfactual_check, evaluate_memories, fit_prior, teacher_gate
from .v3_training import LoadedTrajectories


def complete_validation(report, dataset):
    expected = sum(len(dataset.load(i)[0]['steps']) for i in range(len(dataset)))
    return (report.get('status') == 'completed' and report.get('split') == 'val'
            and report.get('full_prefixes') is True and report.get('scenes') == len(dataset)
            and report.get('summary', {}).get('normal', {}).get('state_queries') == expected)


def full_teacher_gate(report, controlled_accuracy, dataset):
    if not complete_validation(report, dataset):
        return dict(passed=False, checks={'complete_validation': False},
                    scope='full_validation', authorizes_flow=False)
    task, dependence = teacher_gate(report, controlled_accuracy), memory_gate(report)
    passed = task['passed'] and dependence['passed']
    return dict(passed=passed, task=task, memory=dependence, scope='full_validation', authorizes_flow=passed)


def retention_gate(teacher, report, dataset):
    """ODE and free rollout must both retain all six history strata."""
    checks = {'complete_validation': complete_validation(report, dataset)}
    student = report.get('summary', {}).get('normal', {})
    for key in ('location_accuracy', 'ndcg'):
        t, s = teacher.get(key), student.get(key)
        checks[key] = t is not None and t > 0 and s is not None and s >= .9 * t
    for kind in HISTORY_KINDS:
        for bucket in ('known', 'unknown'):
            t = teacher.get('balanced', {}).get(kind, {}).get(bucket, {})
            s = student.get('balanced', {}).get(kind, {}).get(bucket, {})
            checks[kind + '/' + bucket] = (t.get('count', 0) > 0 and s.get('count', 0) == t['count']
                and t.get('top1') is not None and s.get('top1') is not None and s['top1'] >= t['top1'] - .10)
    return dict(passed=all(checks.values()), checks=checks, scope='full_validation', source=report.get('source'))


def selection_key(report, gate=None):
    normal = report.get('summary', {}).get('normal', {})
    cells = [normal.get('balanced', {}).get(k, {}).get(b, {}).get('top1')
             for k in HISTORY_KINDS for b in ('known', 'unknown')]
    if report.get('status') != 'completed' or any(v is None for v in cells) or normal.get('quality') is None:
        raise ValueError('Incomplete task/stratum metrics cannot select a checkpoint')
    return (int(bool(gate and gate['passed'])), min(cells), normal['quality'])


def compact(report):
    return {k: v for k, v in report.items() if k not in ('rows', 'sensitivities', 'memory_errors')}


def train_task_stage(model, dataset_dir, output, phase, updates, deadline, *, resume=False,
                     cache_dir=None, target_space_id=None, teacher_metrics=None):
    if model.cfg.get('teacher_backend') != 'task_history' or phase not in ('toy', 'teacher', 'student', 'rollout'):
        raise ValueError('Task-history phase/backend mismatch')
    cfg, output = model.cfg, Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    teacher_phase = phase in ('toy', 'teacher')
    device = next(model.parameters()).device
    train, val = LoadedTrajectories(dataset_dir, 'train'), LoadedTrajectories(dataset_dir, 'val')
    prior = fit_prior(train)
    bank = ShortHistoryBank(cfg['seed'], cfg.get('toy_episodes', 64)) if phase == 'toy' else None
    if bank:
        write_json(output / 'curriculum.json', bank.manifest())
    sampler = PrefixSampler([len(train.load(i)[0]['steps']) for i in range(len(train))], cfg['seed'])
    optimizer = optimizer_for(model)
    cache = TargetCache(cache_dir, train, target_space_id) if not teacher_phase else None
    val_cache = TargetCache(cache_dir, val, target_space_id) if not teacher_phase else None
    provenance = dict(dataset_id=digest(train.manifest), asset_identity=asset_identity(cfg), sources=source_manifest())
    rng = random.Random(cfg['seed'] + 421)
    completed, best_key = 0, (-1, -1., -1.)
    position, memory = dict(scene=0, prefix=0), None
    pending, pending_final, validation, metrics = False, False, None, {}
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', phase)
        if saved['config'] != cfg or any(saved[k] != v for k, v in provenance.items()):
            raise ValueError('Task-history resume provenance/config mismatch')
        if not teacher_phase and saved['target_space_id'] != target_space_id:
            raise ValueError('Task-history resume target space mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rng.setstate(saved['supervision_rng'])
        restore_rng(saved['rng'])
        completed, best_key = saved['updates'], tuple(saved['best_key'])
        position, memory = saved['position'], saved['memory']
        memory = memory.to(device) if memory is not None else None
        pending, pending_final = saved['pending_validation'], saved['pending_final']
        validation, metrics = saved['validation'], saved['metrics']
    write_json(output / 'run.json', dict(phase=phase, config=cfg, **provenance))
    companions = []
    if phase == 'teacher':
        for i in range(len(train)):
            public, _, _ = train.load(i)
            for p in (len(public['steps']) // 2, len(public['steps'])):
                examples, _ = balanced_history(public, p, random.Random(0))
                if len(examples) == 6:
                    companions.append((i, p))
        if not companions:
            raise ValueError('No legal balanced companion prefix exists')
    model.train()
    began, status, gate, selection_started = time.time(), 'running', None, False
    training_end = began + cfg.get('training_fraction', .70) * max(0, deadline - began)

    def save(best=False):
        weights = model_state(model)
        identity = state_id(weights, {'config': cfg, 'assets': provenance['asset_identity']}) if teacher_phase else target_space_id
        payload = dict(format_version=3, phase=phase, config=cfg, model=weights, target_space_id=identity,
            optimizer=optimizer.state_dict(), updates=completed, sampler=sampler.state_dict(),
            supervision_rng=rng.getstate(), rng=rng_state(device), best_key=list(best_key),
            position=position.copy(), memory=memory.detach().cpu() if memory is not None else None,
            pending_validation=pending, pending_final=pending_final,
            validation=compact(validation) if validation else None, metrics=metrics, **provenance)
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), payload)

    def validate_now():
        nonlocal validation, pending, best_key
        pending = True
        save()  # recovery restarts interrupted evaluation before another update
        if bank:
            validation = evaluate_short_history(model, bank, deadline=deadline)
            candidate_gate = short_history_gate(validation)
        else:
            validation = evaluate_memories(model, val, source='teacher' if teacher_phase else
                ('ode' if phase == 'student' else 'rollout'), target_cache=val_cache,
                prior=prior, full=False, prefix_stride=5, perturb=teacher_phase, deadline=deadline)
            if validation['status'] != 'completed':
                raise TimeoutError('Periodic validation did not finish')
            if teacher_phase:
                controlled = counterfactual_check(model, val, count=len(val), deadline=deadline)
                task, dependence = teacher_gate(validation, controlled['accuracy']), memory_gate(validation)
                candidate_gate = {'passed': task['passed'] and dependence['passed'], 'task': task, 'memory': dependence}
                validation['controlled'] = controlled
            else:
                candidate_gate = None
        if validation['status'] != 'completed':
            raise TimeoutError('Short-history validation did not finish')
        key = selection_key(validation, candidate_gate)
        validation['selection_gate'] = candidate_gate
        pending = False
        if key > best_key:
            best_key = key
            save(best=True)
        write_json(output / f'validation_{completed:06d}.json', validation)
        save()
        return bool(candidate_gate and candidate_gate['passed'])

    try:
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            resumed_pass = validate_now() if pending else False
            toy_passed = bool(bank and resumed_pass)
            while not pending_final and not toy_passed and completed < updates and time.time() < training_end:
                optimizer.zero_grad(set_to_none=True)
                availability = {}
                with amp(model):
                    if bank:
                        item, examples, pool = bank.sample(completed, rng)
                        i, p = item['episode'], item['prefix']
                        latent = model(item['context'], item['events'], item['time'])
                        losses = task_losses(model.reader, latent, examples)
                        losses.pop('kd')
                        availability = {'pool': pool}
                    else:
                        i, p = (position['scene'] % len(train), position['prefix']) if phase == 'rollout' else sampler.next()
                        public, labels, _ = train.load(i)
                        if teacher_phase:
                            events = [s['observation'] for s in public['steps'][:p]]
                            latent = model(public['context'], events, events[-1]['time'] if events else 0)
                            examples, availability = supervision(public, labels, p, rng)
                            losses = task_losses(model.reader, latent, examples)
                            losses.pop('kd')
                            missing = set(HISTORY_KINDS) - {q.kind for q, _ in examples}
                            if missing:
                                ci, cp = rng.choice(companions)
                                companion, _, _ = train.load(ci)
                                ce = [s['observation'] for s in companion['steps'][:cp]]
                                cm = model(companion['context'], ce, ce[-1]['time'])
                                cx, _ = balanced_history(companion, cp, rng)
                                extra = task_losses(model.reader, cm, [(q, y) for q, y in cx if q.kind in missing])
                                n = len(HISTORY_KINDS) - len(missing)
                                losses['history'] = (losses['history'] * n + extra['history'] * len(missing)) / 3
                        elif phase == 'student':
                            targets = cache.load(i, public, device)
                            old = targets[p - 1:p] if p else torch.zeros_like(targets[:1])
                            records = observation_records(public['steps'][p - 1]['observation']) if p else layout_records(public['context'])
                            flow, latent = model.writer.flow_loss(old, model.adapter(records), targets[p:p + 1], initialize=p == 0)
                            examples, availability = supervision(public, labels, p, rng)
                            losses = task_losses(model.reader, latent, examples, targets[p:p + 1])
                            losses['flow'] = flow
                        else:
                            targets, terms = cache.load(i, public, device), []
                            if p == 0:
                                memory = model.reset(public['context'])
                                examples, _ = supervision(public, labels, 0, rng)
                                item_losses = task_losses(model.reader, memory, examples)
                                item_losses.pop('kd')
                                item_losses['rollout'] = F.mse_loss(memory, targets[:1])
                                terms.append(item_losses)
                            if memory is None:
                                raise ValueError('Rollout continuation requires its own saved memory')
                            end = min(p + cfg['unroll'], len(public['steps']))
                            for t in range(p, end):
                                memory = model.write(memory, public['steps'][t]['observation'])
                                examples, availability = supervision(public, labels, t + 1, rng)
                                item_losses = task_losses(model.reader, memory, examples)
                                item_losses.pop('kd')
                                item_losses['rollout'] = F.mse_loss(memory, targets[t + 1:t + 2])
                                terms.append(item_losses)
                            losses = {k: torch.stack([v[k] for v in terms]).mean() for k in terms[0]}
                            position = dict(scene=position['scene'] + int(end == len(public['steps'])),
                                            prefix=0 if end == len(public['steps']) else end)
                    loss = weighted(losses, cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite task-history loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                     cfg['grad_clip'], error_if_nonfinite=True)
                if teacher_phase and any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()):
                    raise RuntimeError('Frozen text encoder received gradients')
                optimizer.step()
                if memory is not None:
                    memory = memory.detach() if position['prefix'] else None
                completed += 1
                metrics = dict(update=completed, total=float(loss.detach()), grad_norm=float(norm),
                    seconds=time.time() - began, scene=i, prefix=p, availability=availability,
                    **{k: float(v.detach()) for k, v in losses.items()})
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                frequency = cfg.get('toy_validation_every', 100) if bank else cfg.get('validation_every', 500)
                if completed % frequency == 0 or completed == updates:
                    passed = validate_now()
                    toy_passed = bool(bank and passed)
                if completed % cfg.get('checkpoint_every', 25) == 0:
                    save()
                    print('TASK', phase, completed, metrics['total'], flush=True)
                write_json(output / 'status.json', dict(status='running', phase=phase, updates=completed, metrics=metrics))
            if not (output / 'best.pt').exists():
                validate_now()
            pending_final = True
            save()  # latest model/optimizer pair stays intact while best is evaluated
            selection_started = True
            selected = read_checkpoint(output / 'best.pt', phase)
            model.load_state_dict(selected['model'])
            model.eval()
            if bank:
                validation = evaluate_short_history(model, bank, output / 'selected_validation.json', deadline)
                gate = short_history_gate(validation)
                gate.setdefault('checks', {})['finite_nonzero_gradient'] = metrics.get('grad_norm', 0) > 0
                gate['passed'] = gate['passed'] and gate['checks']['finite_nonzero_gradient']
            else:
                validation = evaluate_memories(model, val, output / 'selected_validation.json',
                    source='teacher' if teacher_phase else ('ode' if phase == 'student' else 'rollout'),
                    target_cache=val_cache, prior=prior, full=True, perturb=teacher_phase, deadline=deadline)
                if not complete_validation(validation, val):
                    raise TimeoutError('Final full validation did not finish; downstream stages remain locked')
                if teacher_phase:
                    controlled = counterfactual_check(model, val, count=len(val), deadline=deadline)
                    write_json(output / 'counterfactual.json', controlled)
                    gate = full_teacher_gate(validation, controlled['accuracy'], val)
                else:
                    gate = retention_gate(teacher_metrics, validation, val)
                    if phase == 'student' and gate['passed']:
                        clean = evaluate_memories(model, val, output / 'clean_validation.json', source='clean',
                            target_cache=val_cache, prior=prior, full=True, deadline=deadline)
                        if not complete_validation(clean, val):
                            raise TimeoutError('Pure-noise clean evaluation did not finish')
            if validation['status'] != 'completed':
                raise TimeoutError('Final short-history evaluation did not finish')
            status = 'completed' if gate['passed'] else 'quality_gate_failed'
            write_json(output / 'gate.json', gate)
            selected['quality_gate'], selected['final_validation'] = gate, compact(validation)
            atomic_save(output / 'best.pt', selected)
    except TimeoutError as exc:
        status = 'time_limit'
        if not selection_started:
            save()
        write_json(output / 'failure.json', {'error': str(exc)})
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', {'error': str(exc)})
        raise
    finally:
        result = dict(status=status, phase=phase, updates=completed, best_key=list(best_key),
            pending_validation=pending, pending_final=pending_final, gate=gate,
            seconds=time.time() - began, metrics=metrics)
        write_json(output / 'status.json', result)
    return result
