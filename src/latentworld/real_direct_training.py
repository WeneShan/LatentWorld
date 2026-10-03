"""Two independent current-only objectives from the same controlled warm start."""
import json
from pathlib import Path
import random
import time

import torch

from .common import read_json, write_json
from .flow_artifacts import atomic_save, model_state, read_checkpoint, restore_rng, rng_state
from .flow_model import task_losses
from .flow_training import optimizer_for
from .real_direct_data import real_query, rule_targets
from .real_direct_metrics import diagnostic_gate, evaluate_direct, selection_key
from .state_data import augment_prefix
from .v3_data import PrefixSampler
from .v3_metrics import check_deadline
from .v3_training import LoadedTrajectories


def compact(report):
    return {k: v for k, v in report.items() if k not in ('rows', 'baselines', 'references')}


def train_direct(model, dataset_dir, output, objective, deadline, provenance, prior, resume=False):
    if objective not in ('direct_current', 'rule_imitation') or model.compressed:
        raise ValueError('Only the two authorized direct-current objectives are available')
    cfg, output = model.cfg, Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    train, val = [LoadedTrajectories(dataset_dir, split) for split in ('train', 'val')]
    # Current targets exist at prefixes 0..T-1. There is no final-prefix history task.
    sampler = PrefixSampler([len(train.load(i)[0]['steps']) - 1 for i in range(len(train))], cfg['seed'])
    rng, optimizer = random.Random(cfg['seed'] + 421), optimizer_for(model)
    device = next(model.parameters()).device
    completed, best_key, metrics = 0, (-1., -1.), {}
    pending, pending_final, selected_started = False, False, False
    validation = {}
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', 'direct_diagnostic')
        if saved['config'] != cfg or saved['provenance'] != provenance or saved['objective'] != objective:
            raise ValueError('Direct diagnostic resume configuration/provenance mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rng.setstate(saved['supervision_rng'])
        restore_rng(saved['rng'])
        completed, best_key = saved['updates'], tuple(saved['best_key'])
        pending, pending_final = saved['pending_validation'], saved['pending_final']
        validation, metrics = saved['validation'], saved['metrics']
    began = time.time()
    train_end = began + cfg['training_fraction'] * max(0, deadline - began)
    status, gate = 'running', None

    def save(best=False):
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), dict(
            format_version=3, phase='direct_diagnostic', objective=objective, config=cfg,
            model=model_state(model), optimizer=optimizer.state_dict(), updates=completed,
            sampler=sampler.state_dict(), supervision_rng=rng.getstate(), rng=rng_state(device),
            pending_validation=pending, pending_final=pending_final, best_key=list(best_key), metrics=metrics,
            validation={k: compact(v) for k, v in validation.items()}, provenance=provenance,
            compressed=False, quality_gate=dict(passed=False, authorizes_flow=False, scope='direct_diagnostic')))

    def validate_now():
        nonlocal validation, best_key, pending
        pending = True
        save()
        for data in (train, val):
            result = evaluate_direct(model, data, prior, output / f'{data.split}_{completed:06d}.json.gz',
                                     full=False, controls=False, deadline=deadline)
            if result['status'] != 'completed':
                raise TimeoutError('Direct periodic train/val evaluation incomplete')
            validation[data.split] = result
        key = selection_key(validation['val'], objective)
        pending = False
        if key > best_key:
            best_key = key
            save(True)
        save()
        print('DIRECT VALIDATION', objective, completed,
              {split: {k: r['summary']['normal'][k] for k in ('location_accuracy', 'ndcg', 'rule_agreement', 'tied_top_fraction')}
               for split, r in validation.items()}, flush=True)

    try:
        model.train()
        if pending or completed == 0:
            validate_now()
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while not pending_final and completed < cfg['stage_updates'][objective] and time.time() < train_end:
                check_deadline(deadline)
                index, prefix = sampler.next()
                public, labels, _ = train.load(index)
                q = real_query(public, prefix)
                target = (tuple(labels['steps'][prefix]['positive_locations']) if objective == 'direct_current'
                          else rule_targets(public, prefix, prior)['positives'])
                context, events, examples = augment_prefix(public, prefix, [(q, target)], rng)
                optimizer.zero_grad(set_to_none=True)
                memory = model(context, events, events[-1]['time'] if events else 0)
                loss = task_losses(model.reader, memory, examples)['state']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite direct-current loss')
                loss.backward()
                if any(p.grad is not None for p in model.bottleneck.parameters()):
                    raise RuntimeError('Bottleneck was used by a direct diagnostic')
                if any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()):
                    raise RuntimeError('Frozen text encoder received gradients')
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                completed += 1
                metrics = dict(update=completed, scene=index, prefix=prefix, loss=float(loss.detach()), grad_norm=float(norm),
                               sampler_epoch=sampler.epoch, seconds=time.time() - began, objective=objective)
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                if completed % cfg['validation_every'] == 0 or completed == cfg['stage_updates'][objective]:
                    validate_now()
                if completed % cfg['checkpoint_every'] == 0:
                    save()
                    print('DIRECT TRAIN', objective, completed, metrics, flush=True)
                write_json(output / 'status.json', dict(status='running', updates=completed, metrics=metrics))
            if not pending_final and completed % cfg['validation_every']:
                validate_now()
            pending_final = True
            save()
            selected_started = True
            selected = read_checkpoint(output / 'best.pt', 'direct_diagnostic')
            model.load_state_dict(selected['model'])
            final = {}
            for data in (train, val):
                final[data.split] = evaluate_direct(model, data, prior, output / f'selected_{data.split}.json.gz',
                    full=True, controls=data.split == 'val', deadline=deadline)
                if final[data.split]['status'] != 'completed':
                    raise TimeoutError('Full direct train/val evaluation incomplete')
            gate = diagnostic_gate(final['train'], final['val'], objective)
            selected.update(diagnostic_gate=gate, final_metrics={k: compact(v) for k, v in final.items()})
            atomic_save(output / 'best.pt', selected)
            write_json(output / 'gate.json', gate)
            # A negative scientific result is still complete; it must not suppress the other objective.
            status = 'completed'
    except TimeoutError as exc:
        status = 'time_limit'
        if not selected_started:
            save()
        write_json(output / 'failure.json', dict(error=str(exc)))
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', dict(error=str(exc)))
        raise
    finally:
        result = dict(status=status, objective=objective, updates=completed, gate=gate, seconds=time.time()-began,
            best_key=list(best_key), metrics=metrics, pending_validation=pending, pending_final=pending_final,
            compressed=False, flow_started=False, test_accessed=False)
        write_json(output / 'status.json', result)
    return result
