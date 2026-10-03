"""Real SGM Teacher-only training with current/latest selection and validation."""
import json
from pathlib import Path
import random
import time

import torch

from .common import write_json
from .flow_artifacts import (atomic_save, model_state, read_checkpoint, restore_rng,
                             rng_state, state_id)
from .flow_model import task_losses
from .flow_training import optimizer_for
from .state_data import augment_prefix, state_supervision
from .state_metrics import evaluate_state_teacher, reference_sanity, state_selection_key, state_teacher_gate
from .task_training import compact
from .v3_data import PrefixSampler
from .v3_metrics import check_deadline, fit_prior
from .v3_training import LoadedTrajectories


def train_state_teacher(model, dataset_dir, output, deadline, provenance, resume=False):
    cfg, output = model.cfg, Path(output)
    if cfg.get('teacher_backend') != 'state_history' or cfg.get('temporal_pair_weight') != 0:
        raise ValueError('This mainline trains only current_location and last_seen')
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    train, val = LoadedTrajectories(dataset_dir, 'train'), LoadedTrajectories(dataset_dir, 'val')
    prior = fit_prior(train)
    sampler = PrefixSampler([len(train.load(i)[0]['steps']) for i in range(len(train))], cfg['seed'])
    rng = random.Random(cfg['seed'] + 421)
    optimizer = optimizer_for(model)
    completed, best_key = 0, (-1, -1., -1.)
    pending, pending_final, selected_started = False, False, False
    validation, sanity, metrics, gate = None, None, {}, None
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', 'teacher')
        if saved['config'] != cfg or saved['provenance'] != provenance:
            raise ValueError('Current/latest resume provenance/config mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rng.setstate(saved['supervision_rng'])
        restore_rng(saved['rng'])
        completed, best_key = saved['updates'], tuple(saved['best_key'])
        pending, pending_final = saved['pending_validation'], saved['pending_final']
        validation, sanity, metrics = saved['validation'], saved['reference_sanity'], saved['metrics']
    began, status = time.time(), 'running'
    training_end = began + cfg['training_fraction'] * max(0, deadline - began)

    def save(best=False):
        weights = model_state(model)
        payload = dict(format_version=3, phase='teacher', config=cfg, model=weights,
            target_space_id=state_id(weights, dict(config=cfg, assets=provenance['asset_identity'])),
            optimizer=optimizer.state_dict(), updates=completed, sampler=sampler.state_dict(),
            supervision_rng=rng.getstate(), rng=rng_state(device), best_key=list(best_key),
            pending_validation=pending, pending_final=pending_final, metrics=metrics,
            validation=compact(validation) if validation else None,
            reference_sanity={k: v for k, v in sanity.items() if k not in ('rows', 'pairs')} if sanity else None,
            provenance=provenance, dataset_id=provenance['dataset_id'], asset_identity=provenance['asset_identity'],
            capability_profile='current_latest', supported_tasks=['current_location', 'last_seen'],
            quality_gate=dict(passed=False, authorizes_flow=False, scope='pending_full_validation',
                              capability_profile='current_latest'))
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), payload)

    def validate_now():
        nonlocal pending, validation, sanity, best_key
        pending = True
        save()
        validation = evaluate_state_teacher(model, val, prior, output / f'validation_{completed:06d}.json.gz',
                                             full=False, deadline=deadline)
        if validation['status'] != 'completed':
            raise TimeoutError('Periodic current/latest evaluation incomplete')
        sanity = reference_sanity(model, val, output / f'references_{completed:06d}.json.gz', deadline)
        if sanity['status'] != 'completed':
            raise TimeoutError('Periodic reference evaluation incomplete')
        provisional = state_teacher_gate(validation, sanity, cfg, full_required=False)
        validation['selection_gate'] = provisional
        key = state_selection_key(validation, provisional)
        pending = False
        if key > best_key:
            best_key = key
            save(best=True)
        save()
        print('STATE VALIDATION', completed, 'accuracy/ndcg', key[1:],
              'provisional gate', provisional['passed'],
              'last_seen', validation['summary']['normal']['balanced']['last_seen'], flush=True)

    try:
        model.train()
        if pending or completed == 0:
            validate_now()
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while not pending_final and completed < cfg['stage_updates']['teacher'] and time.time() < training_end:
                check_deadline(deadline)
                optimizer.zero_grad(set_to_none=True)
                index, prefix = sampler.next()
                public, labels, _ = train.load(index)
                examples, availability = state_supervision(public, labels, prefix, rng)
                context, events, examples = augment_prefix(public, prefix, examples, rng)
                memory = model(context, events, events[-1]['time'] if events else 0)
                losses = task_losses(model.reader, memory, examples)
                loss = cfg['state_weight'] * losses['state'] + cfg['history_weight'] * losses['history']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite current/latest loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                      cfg['grad_clip'], error_if_nonfinite=True)
                if any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()):
                    raise RuntimeError('Frozen text encoder received gradients')
                optimizer.step()
                completed += 1
                metrics = dict(update=completed, scene=index, prefix=prefix, sampler_epoch=sampler.epoch,
                    total=float(loss.detach()), state=float(losses['state'].detach()),
                    last_seen=float(losses['history'].detach()), grad_norm=float(norm),
                    seconds=time.time() - began, availability=availability)
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                if completed % cfg['validation_every'] == 0 or completed == cfg['stage_updates']['teacher']:
                    validate_now()
                if completed % cfg['checkpoint_every'] == 0:
                    save()
                    print('STATE TRAIN', completed, metrics['total'], 'epoch', sampler.epoch, flush=True)
                write_json(output / 'status.json', dict(status='running', updates=completed, metrics=metrics,
                                                       capability_profile='current_latest'))
            # Evaluate the final partial interval before selecting, unless resuming final evaluation.
            if not pending_final and completed % cfg['validation_every']:
                validate_now()
            pending_final = True
            save()  # Preserve the latest matching weights/optimizer before loading selected weights.
            selected_started = True
            selected = read_checkpoint(output / 'best.pt', 'teacher')
            model.load_state_dict(selected['model'])
            validation = evaluate_state_teacher(model, val, prior, output / 'selected_validation.json.gz',
                                                 full=True, deadline=deadline)
            if validation['status'] != 'completed':
                raise TimeoutError('Full real-SGM validation incomplete')
            sanity = reference_sanity(model, val, output / 'reference_sanity.json.gz', deadline)
            if sanity['status'] != 'completed':
                raise TimeoutError('Final real-SGM reference checks incomplete')
            gate = state_teacher_gate(validation, sanity, cfg)
            selected.update(quality_gate=gate, final_validation=compact(validation),
                            reference_sanity={k: v for k, v in sanity.items() if k not in ('rows', 'pairs')})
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
        result = dict(status=status, phase='teacher', capability_profile='current_latest',
                      updates=completed, gate=gate, pending_validation=pending, pending_final=pending_final,
                      seconds=time.time() - began, metrics=metrics, best_key=list(best_key),
                      flow_started=False, test_accessed=False)
        write_json(output / 'status.json', result)
    return result
