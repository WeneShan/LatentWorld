"""Real-size GPU probes, isolated from all formal training checkpoints."""
import argparse
from pathlib import Path
import resource
import time

import torch

from .cli import require_allocation
from .common import digest, read_json, write_json
from .data import Trajectories
from .flow_artifacts import (atomic_save, build_teacher, model_state, state_id,
                             student_from_teacher)
from .flow_data import prefix_records
from .flow_training import amp, one_step_loss, optimizer_for, rollout_loss, teacher_loss
from .training import seed_all


def data_bounds(directory):
    maximum, selected, train_maximum = 0, 0, 0
    for split in ('train', 'val'):
        data = Trajectories(directory, split)
        for index in range(len(data)):
            public, labels, _ = data.load(index)
            entry = data.entries[index]
            if digest(public) != entry['observations_hash'] or digest(labels) != entry['world_hash']:
                raise ValueError('Trajectory content differs from its manifest')
            events = [step['observation'] for step in public['steps']]
            length = len(prefix_records(public['context'], events, events[-1]['time']))
            maximum = max(maximum, length)
            if split == 'train' and length > train_maximum:
                train_maximum, selected = length, index
    if not maximum or maximum > 32768:
        raise ValueError('Invalid full-history sequence length')
    return {'max_prefix_records': maximum, 'longest_train_index': selected,
            'longest_train_records': train_maximum}


def measure(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    result = function()
    torch.cuda.synchronize()
    return result, {'seconds': time.monotonic() - started,
                    'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'peak_host_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def update(model, optimizer, function, gradient_parameters):
    optimizer.zero_grad(set_to_none=True)
    with amp(model):
        loss = function()
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite preflight loss')
    loss.backward()
    for parameter in gradient_parameters:
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or not parameter.grad.abs().sum() > 0:
            raise RuntimeError('Missing/non-finite preflight input or trainable gradient')
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                         model.cfg['grad_clip'], error_if_nonfinite=True)
    optimizer.step()
    return {'loss': float(loss.detach()), 'grad_norm': float(norm)}


def teacher_probe(cfg, directory, output):
    device = torch.device('cuda')
    bounds = data_bounds(directory)
    public, labels, _ = Trajectories(directory, 'train').load(bounds['longest_train_index'])
    model, loading = measure(lambda: build_teacher(cfg, device))
    records = {'loading': loading, 'bounds': bounds, 'glm': []}
    for length in sorted({256, 701, bounds['max_prefix_records']}):
        def check_inputs():
            x = torch.randn(1, length, model.llm.dimension, device=device, requires_grad=True)
            hidden = model.llm(x)
            hidden[:, :, :32].square().mean().backward()
            if not torch.isfinite(hidden).all() or x.grad is None or not torch.isfinite(x.grad).all() or not x.grad.abs().sum() > 0:
                raise RuntimeError('GLM hidden states/input gradients failed')
            if any(p.grad is not None for p in model.llm.parameters()):
                raise RuntimeError('Frozen GLM received parameter gradients')
            return list(hidden.shape)
        shape, metrics = measure(check_inputs)
        records['glm'].append({'length': length, 'shape': shape, **metrics})
    model.train()
    optimizer = optimizer_for(model)
    loss_result, timing = measure(lambda: update(model, optimizer,
        lambda: teacher_loss(model, public, labels, len(public['steps']) - 1)[0],
        [model.adapter.project[0].weight, model.bottleneck.queries,
         model.reader.backbone.blocks[0].attn.qkv.weight]))
    if any(p.grad is not None for p in model.llm.parameters()):
        raise RuntimeError('Teacher update changed the GLM gradient contract')
    records['teacher_update'] = {**loss_result, **timing}
    optimizer.zero_grad(set_to_none=True)
    model.freeze()
    with torch.no_grad(), amp(model):
        events, targets = [], [model(public['context'], [], 0)[0].cpu()]
        for step in public['steps'][:cfg['unroll']]:
            events.append(step['observation'])
            targets.append(model(public['context'], events, events[-1]['time'])[0].cpu())
    state = model_state(model)
    payload = {'phase': 'teacher', 'config': cfg, 'model': state,
               'target_space_id': state_id(state, cfg), 'scope': 'preflight_only',
               'public': public, 'labels': labels, 'targets': torch.stack(targets).float()}
    atomic_save(output.parent / 'student_probe_input.pt', payload)
    return records


def student_probe(cfg, output):
    saved = torch.load(output.parent / 'student_probe_input.pt', map_location='cpu')
    if saved['config'] != cfg or saved['scope'] != 'preflight_only':
        raise ValueError('Wrong preflight Teacher package')
    from .model import TextEncoder
    device = torch.device('cuda')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    model, loading = measure(lambda: student_from_teacher(saved, device, encoder))
    model.train()
    optimizer = optimizer_for(model)
    targets = saved['targets'].to(device)
    public, labels = saved['public'], saved['labels']
    frozen_id = state_id(model.reader.state_dict(), {})
    parameters = [model.adapter.project[0].weight, model.writer.backbone.blocks[0].attn.qkv.weight]
    one_step, one_timing = measure(lambda: update(model, optimizer,
        lambda: one_step_loss(model, public, labels, targets, cfg['unroll'])[0], parameters))
    recurrent, recurrent_timing = measure(lambda: update(model, optimizer,
        lambda: rollout_loss(model, public, labels, targets, 0)[0], parameters))
    if state_id(model.reader.state_dict(), {}) != frozen_id or any(p.grad is not None for p in model.reader.parameters()):
        raise RuntimeError('Frozen Reader changed during Student optimization')
    return {'loading': loading, 'one_step_update': {**one_step, **one_timing},
            'rollout_update': {**recurrent, **recurrent_timing},
            'unroll': cfg['unroll'], 'ode_steps': cfg['ode_steps'], 'frozen_reader_verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=['teacher', 'student'], required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    allocation = require_allocation()
    cfg, output = read_json(args.config), Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This run requires BF16 on the allocated GPU')
    seed_all(cfg['seed'])
    report = {'status': 'running', 'part': args.part, 'gpu': torch.cuda.get_device_name(),
              'torch': torch.__version__, **allocation}
    write_json(output, report)
    try:
        report['measurements'] = (teacher_probe(cfg, args.dataset, output) if args.part == 'teacher'
                                  else student_probe(cfg, output))
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=repr(exc))
        raise
    finally:
        write_json(output, report)
    print('PREFLIGHT', args.part, 'passed', flush=True)


if __name__ == '__main__':
    main()
