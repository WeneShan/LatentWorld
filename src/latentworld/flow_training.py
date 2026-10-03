"""Teacher -> immutable target cache -> one-step Student -> recurrent rollout."""
from contextlib import nullcontext
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .common import digest, read_json, write_json
from .data import Trajectories
from .flow_artifacts import (FORMAT, asset_identity, atomic_save, load_teacher_state, model_state,
                             read_checkpoint, require_flow_target, restore_rng, rng_state, source_manifest, state_id)
from .flow_data import layout_records, observation_records, prefix_supervision
from .flow_model import task_losses


class ValidationDeadline(TimeoutError):
    pass


def amp(model):
    device = next(model.parameters()).device
    if getattr(model, 'teacher_fp32', False):
        return torch.autocast(device.type, enabled=False)
    # Self-conditioning mixes no_grad and differentiable forwards of the same
    # weights. Cached BF16 casts from no_grad break checkpoint recomputation
    # (and can drop weight gradients). Keep the casts local to each forward.
    # CPU BF16 lets the same contract be checked without a GPU allocation.
    return (torch.autocast(device.type, dtype=torch.bfloat16, cache_enabled=False)
            if model.cfg.get('bf16') and device.type in ('cuda', 'cpu') else nullcontext())


def weighted(losses, cfg):
    return sum(value * cfg.get(name + '_weight', 1.) for name, value in losses.items())


def teacher_loss(model, public, labels, prefix):
    events = [x['observation'] for x in public['steps'][:prefix]]
    time_value = events[-1]['time'] if events else 0
    memory = model(public['context'], events, time_value)
    losses = task_losses(model.reader, memory, prefix_supervision(public, labels, prefix))
    losses.pop('kd')
    return weighted(losses, model.cfg), losses


def one_step_loss(model, public, labels, targets, prefix):
    old = torch.zeros_like(targets[0:1]) if prefix == 0 else targets[prefix - 1:prefix]
    records = layout_records(public['context']) if prefix == 0 else observation_records(public['steps'][prefix - 1]['observation'])
    flow, predicted = model.writer.flow_loss(old, model.adapter(records), targets[prefix:prefix + 1], initialize=prefix == 0)
    losses = task_losses(model.reader, predicted, prefix_supervision(public, labels, prefix), targets[prefix:prefix + 1])
    losses['flow'] = flow
    return weighted(losses, model.cfg), losses


def rollout_loss(model, public, labels, targets, start, memory=None):
    end = min(start + model.cfg['unroll'], len(public['steps']))
    terms = []
    if start == 0:
        memory = model.reset(public['context'])
        examples = prefix_supervision(public, labels, 0)
        losses = task_losses(model.reader, memory, examples)
        losses.pop('kd')
        losses['rollout'] = F.mse_loss(memory, targets[0:1])
        terms.append(losses)
    elif memory is None:
        raise ValueError('Continuing a rollout requires its previous Student memory')
    for index in range(start, end):
        memory = model.write(memory, public['steps'][index]['observation'])
        losses = task_losses(model.reader, memory, prefix_supervision(public, labels, index + 1))
        losses.pop('kd')
        losses['rollout'] = F.mse_loss(memory, targets[index + 1:index + 2])
        terms.append(losses)
    merged = {key: torch.stack([term[key] for term in terms]).mean() for key in terms[0]}
    return weighted(merged, model.cfg), merged, memory, end


def optimizer_for(model):
    backbone, heads = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if '.backbone.' in name else heads).append(p)
    return torch.optim.AdamW([{'params': backbone, 'lr': model.cfg['backbone_lr']},
                             {'params': heads, 'lr': model.cfg['adapter_lr']}],
                            weight_decay=model.cfg['weight_decay'])


@torch.no_grad()
def validate(model, dataset, phase, deadline=None):
    values = []
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    # Validation never advances training RNG streams.
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices), amp(model):
            torch.manual_seed(model.cfg['seed'] + 7919)
            for i in range(min(len(dataset), model.cfg.get('validation_scenes', 2))):
                if deadline is not None and time.time() >= deadline:
                    raise ValidationDeadline('Resume the interrupted validation before the next update')
                public, labels, _ = dataset.load(i)
                if phase == 'teacher':
                    for prefix in sorted({0, len(public['steps']) // 2, len(public['steps'])}):
                        if deadline is not None and time.time() >= deadline:
                            raise ValidationDeadline('Teacher validation reached allocation buffer')
                        loss, _ = teacher_loss(model, public, labels, prefix)
                        values.append(float(loss))
                else:
                    memory = model.reset(public['context'])
                    for prefix in range(len(public['steps']) + 1):
                        if deadline is not None and time.time() >= deadline:
                            raise ValidationDeadline('Student validation reached allocation buffer')
                        losses = task_losses(model.reader, memory, prefix_supervision(public, labels, prefix))
                        values.append(float(losses['state'] + losses['history']))
                        if prefix < len(public['steps']):
                            memory = model.write(memory, public['steps'][prefix]['observation'])
    finally:
        model.train(was_training)
    if not values:
        raise ValueError('Validation split is empty')
    score = sum(values) / len(values)
    if not torch.isfinite(torch.tensor(score)):
        raise FloatingPointError('Non-finite validation loss')
    return score


class TargetCache:
    def __init__(self, directory, dataset, target_space_id):
        self.directory = Path(directory)
        self.dataset = dataset
        self.manifest = read_json(self.directory / 'manifest.json')
        if self.manifest.get('status') != 'completed':
            raise ValueError('Target cache is incomplete')
        if self.manifest['target_space_id'] != target_space_id:
            raise ValueError('Target cache belongs to a different frozen Teacher/Reader')
        if self.manifest['dataset_id'] != digest(dataset.manifest):
            raise ValueError('Target cache dataset mismatch')
        self.last = None

    def load(self, index, public, device):
        entry = self.dataset.entries[index]
        key = entry['prefix']
        public_id = digest(public)
        if self.last is None or self.last[0] != key:
            metadata = self.manifest['entries'][key]
            saved = torch.load(self.directory / metadata['file'], map_location='cpu')
            if saved['target_space_id'] != self.manifest['target_space_id'] or saved['public_id'] != public_id:
                raise ValueError('Target prefix provenance mismatch')
            expected = (len(public['steps']) + 1, *self.manifest['memory_shape'])
            if tuple(saved['memories'].shape) != expected or not torch.isfinite(saved['memories']).all():
                raise ValueError('Invalid target memory tensor')
            if state_id({'memories': saved['memories']}, {'public_id': saved['public_id']}) != metadata['content_id']:
                raise ValueError('Target cache content checksum mismatch')
            self.last = (key, saved['memories'], public_id)
        if self.last[2] != public_id:
            raise ValueError('Target prefix provenance mismatch')
        return self.last[1].to(device)


@torch.no_grad()
def cache_teacher(model, teacher_saved, dataset_dir, output, splits=('train', 'val'), resume=False, deadline=None):
    if teacher_saved['phase'] != 'teacher' or 'target_space_id' not in teacher_saved:
        raise ValueError('A trained Teacher checkpoint is required')
    if teacher_saved['format_version'] == 3 and not teacher_saved.get('quality_gate', {}).get('passed'):
        raise ValueError('v3 Teacher has not passed its quality gate')
    if teacher_saved.get('quality_gate', {}).get('authorizes_flow') is False:
        raise ValueError('Teacher-only pilot cannot create a production Flow target cache')
    if model.cfg.get('teacher_backend') == 'task_history':
        require_flow_target(teacher_saved)
    identity = state_id(model_state(model), {'config': model.cfg, 'assets': teacher_saved['asset_identity']})
    if identity != teacher_saved['target_space_id']:
        raise ValueError('Teacher weights/config do not match the frozen target space')
    output = Path(output)
    path = output / 'manifest.json'
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'format_version': teacher_saved['format_version'], 'status': 'running', 'target_space_id': teacher_saved['target_space_id'],
                'dataset_id': digest(Trajectories(dataset_dir, splits[0]).manifest),
                'memory_shape': [model.cfg['slots'], model.cfg['dimension']], 'splits': list(splits), 'entries': {}}
    if resume and path.exists():
        previous = read_json(path)
        for key in ('target_space_id', 'dataset_id', 'memory_shape', 'splits'):
            if previous[key] != manifest[key]:
                raise ValueError('Cannot resume cache with different ' + key)
        manifest = previous
        manifest['status'] = 'running'
        manifest.pop('error', None)
    model.freeze()
    write_json(path, manifest)
    try:
        for split in splits:
            dataset = Trajectories(dataset_dir, split)
            for i, entry in enumerate(dataset.entries):
                key = entry['prefix']
                if key in manifest['entries'] and (output / manifest['entries'][key]['file']).exists():
                    continue
                public, _, _ = dataset.load(i)
                memories, events = [], []
                with amp(model):
                    memories.append(model(public['context'], events, 0)[0].cpu())
                    for item in public['steps']:
                        if deadline is not None and time.time() >= deadline:
                            raise TimeoutError('Cache stopped for allocation completion buffer; resume reuses completed scenes')
                        events.append(item['observation'])
                        memories.append(model(public['context'], events, events[-1]['time'])[0].cpu())
                tensor = torch.stack(memories).float()
                if not torch.isfinite(tensor).all():
                    raise FloatingPointError('Non-finite Teacher cache')
                filename = key + '.pt'
                public_id = digest(public)
                atomic_save(output / filename, {'memories': tensor, 'public_id': public_id,
                                                'target_space_id': manifest['target_space_id']})
                manifest['entries'][key] = {'file': filename, 'prefixes': len(memories),
                    'content_id': state_id({'memories': tensor}, {'public_id': public_id})}
                write_json(path, manifest)
                print('CACHE', key, len(memories), flush=True)
        manifest['status'] = 'completed'
    except BaseException as exc:
        manifest.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        write_json(path, manifest)
    return manifest


def train_stage(model, dataset_dir, output, phase, updates, resume=False, cache_dir=None,
                target_space_id=None, deadline=None):
    if model.cfg.get('format_version') == 3:
        raise ValueError('Use latentworld.cli v3 for v3 training and quality gates')
    if phase not in ('teacher', 'student', 'rollout') or updates < 1:
        raise ValueError('Invalid training stage or update count')
    cfg, output = model.cfg, Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    if resume and not (output / 'checkpoint.pt').exists():
        raise FileNotFoundError('Resume requires checkpoint.pt')
    output.mkdir(parents=True, exist_ok=True)
    train_data, val_data = Trajectories(dataset_dir, 'train'), Trajectories(dataset_dir, 'val')
    if not len(train_data) or not len(val_data):
        raise ValueError('Training and validation splits must be nonempty')
    dataset_id = digest(train_data.manifest)
    cache = TargetCache(cache_dir, train_data, target_space_id) if phase != 'teacher' else None
    optimizer = optimizer_for(model)
    position, memory, completed, best = {'scene': 0, 'prefix': 0}, None, 0, float('inf')
    pending_validation = False
    device = next(model.parameters()).device
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', phase)
        if saved['config'] != cfg or saved['dataset_id'] != dataset_id:
            raise ValueError('Resume config/dataset mismatch')
        if phase != 'teacher' and saved['target_space_id'] != target_space_id:
            raise ValueError('Resume target space mismatch')
        (load_teacher_state(model, saved['model']) if phase == 'teacher' else model.load_state_dict(saved['model']))
        optimizer.load_state_dict(saved['optimizer'])
        position, memory = saved['position'], saved['memory']
        if memory is not None:
            memory = memory.to(device)
        completed, best = saved['updates'], saved['best_validation']
        pending_validation = saved.get('pending_validation', False)
        restore_rng(saved['rng'])
    model.train()
    provenance = {'dataset_id': dataset_id, 'asset_identity': asset_identity(), 'sources': source_manifest()}
    write_json(output / 'run.json', {'phase': phase, 'config': cfg, **provenance})
    started, metrics, status = time.monotonic(), {}, 'running'

    def save(validation=None, best_path=False):
        state = model_state(model)
        identity = state_id(state, {'config': cfg, 'assets': provenance['asset_identity']}) if phase == 'teacher' else target_space_id
        payload = {'format_version': FORMAT, 'phase': phase, 'config': cfg, 'model': state,
                   'target_space_id': identity, 'optimizer': optimizer.state_dict(), 'updates': completed,
                   'position': position.copy(), 'memory': None if memory is None else memory.detach().cpu(),
                   'pending_validation': pending_validation,
                   'best_validation': best, 'validation': validation, 'rng': rng_state(device), **provenance}
        atomic_save(output / ('best.pt' if best_path else 'checkpoint.pt'), payload)

    def validate_and_save():
        nonlocal pending_validation, best
        pending_validation = True
        score = validate(model, val_data, phase, deadline=deadline)
        pending_validation = False
        metrics['validation'] = score
        if score < best:
            best = score
            save(score, best_path=True)

    try:
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            if pending_validation:
                validate_and_save()
                log.write(json.dumps({'update': completed, 'resumed_validation': True,
                                      'validation': metrics['validation']}) + '\n')
                log.flush()
                save(metrics['validation'])
            while completed < updates:
                if deadline is not None and time.time() >= deadline:
                    status = 'time_limit'
                    break
                optimizer.zero_grad(set_to_none=True)
                if phase == 'rollout':
                    index = position['scene'] % len(train_data)
                    public, labels, _ = train_data.load(index)
                    targets = cache.load(index, public, device)
                    with amp(model):
                        loss, losses, memory, end = rollout_loss(model, public, labels, targets, position['prefix'], memory)
                    next_position = {'scene': position['scene'], 'prefix': end}
                    if end == len(public['steps']):
                        next_position = {'scene': position['scene'] + 1, 'prefix': 0}
                else:
                    index = random.randrange(len(train_data))
                    public, labels, _ = train_data.load(index)
                    prefix = random.randrange(len(public['steps']) + 1)
                    with amp(model):
                        if phase == 'teacher':
                            loss, losses = teacher_loss(model, public, labels, prefix)
                        else:
                            targets = cache.load(index, public, device)
                            loss, losses = one_step_loss(model, public, labels, targets, prefix)
                    next_position = {'scene': index, 'prefix': prefix}
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss in ' + phase)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                     cfg['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                completed += 1
                position = next_position
                if memory is not None:
                    memory = memory.detach() if position['prefix'] else None
                metrics = {key: float(value.detach()) for key, value in losses.items()}
                metrics.update(update=completed, total=float(loss.detach()), grad_norm=float(norm),
                               seconds=time.monotonic() - started)
                if completed % cfg.get('validation_every', 200) == 0 or completed == updates:
                    validate_and_save()
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                print(phase.upper(), json.dumps(metrics), flush=True)
                if completed % cfg.get('checkpoint_every', 25) == 0 or completed == updates:
                    save(metrics.get('validation'))
                write_json(output / 'status.json', {'status': 'running', 'phase': phase, 'updates': completed, 'metrics': metrics})
            if completed >= updates:
                status = 'completed'
            save(metrics.get('validation'))
    except ValidationDeadline:
        status = 'time_limit'
        save(metrics.get('validation'))
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', {'error': str(exc), 'updates': completed})
        raise
    finally:
        write_json(output / 'status.json', {'status': status, 'phase': phase, 'updates': completed,
                                          'pending_validation': pending_validation,
                                          'metrics': metrics, 'seconds': time.monotonic() - started})
    return {'status': status, 'updates': completed, 'metrics': metrics}
