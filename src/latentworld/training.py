"""Trajectory TBPTT; losses backpropagate through recurrent writes."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import read_json, write_json
from .data import Trajectories, current_example, history_example, locations, state_queries
from .model import LatentWorld, TextEncoder


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def labels_for(candidates, positives, device):
    return torch.tensor([[float(c in positives) for c in candidates]], device=device)


def build_model(cfg, variant, device, pretrained=True):
    seed_all(cfg['seed'])
    encoder = TextEncoder(device)
    model = LatentWorld(cfg, encoder, variant)
    source = model.load_pretrained() if pretrained else None
    model.to(device)
    return model, source


def window_loss(model, public, labels, graphs, start, memory, events):
    cfg = model.cfg
    end = min(start + cfg['unroll'], len(public['steps']))
    options = locations(public['context'])
    state_loss = memory.new_zeros(()) if memory is not None else torch.zeros((), device=model.device)
    for index in range(start, end):
        item, truth = public['steps'][index], labels['steps'][index]
        t = item['observation']['time']
        logits = model.read_graph(memory, state_queries(item['query'], options, t), t,
                                  graphs[index]['before'] if graphs is not None else None)
        state_loss = state_loss + F.binary_cross_entropy_with_logits(logits.float(), labels_for(options, truth['positive_locations'], model.device))
        memory = model.write(memory, item['observation'])
        events.append(item['observation'])
    state_loss = state_loss / (end - start)
    graph = graphs[end - 1]['after'] if graphs is not None else None
    history = history_example(events, item['query'], options, t)
    history_logits = model.read_graph(memory, history['queries'], t, graph)
    history_loss = F.binary_cross_entropy_with_logits(history_logits.float(), labels_for(history['candidates'], history['positives'], model.device))
    language_loss = state_loss.new_zeros(())
    if model.variant != 'no_language':
        example = current_example(item['query'], truth['positive_locations'], t) if (start // cfg['unroll']) % 4 == 0 else history
        question = 'At step %d: %s' % (t, example['question'])
        language_loss = model.language_loss(memory, question, example['answer'], graph)
    total = state_loss + cfg['history_weight'] * history_loss + cfg['language_weight'] * language_loss
    metrics = {'state': float(state_loss.detach()), 'history': float(history_loss.detach()),
               'language': float(language_loss.detach()), 'total': float(total.detach())}
    return total, memory, metrics


def optimizer_for(model):
    groups = [[], []]
    for name, parameter in model.named_parameters():
        groups[0 if name.startswith('backbone.') else 1].append(parameter)
    return torch.optim.AdamW([{'params': groups[0], 'lr': model.cfg['backbone_lr']},
                             {'params': groups[1], 'lr': model.cfg['adapter_lr']}], weight_decay=model.cfg['weight_decay'])


def save_training(path, model, optimizer, position, memory, events):
    tmp = Path(str(path) + '.tmp')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'config': model.cfg, 'variant': model.variant, 'position': position,
        'memory': None if memory is None else memory.detach().cpu(), 'events': events,
        'random': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if model.device.type == 'cuda' else None}, tmp)
    tmp.replace(path)


def train(cfg, variant, dataset_dir, output, updates, resume=False, deadline=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / 'checkpoint.pt'
    if checkpoint_path.exists() and not resume: raise FileExistsError(checkpoint_path)
    device = torch.device('cuda')
    dataset = Trajectories(dataset_dir, 'train')
    model, source = build_model(cfg, variant, device)
    model.train()
    optimizer = optimizer_for(model)
    position = {'epoch': 0, 'scene': 0, 'window': 0, 'update': 0}
    resume_memory, resume_events = None, []
    if resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device)
        assert saved['variant'] == variant and saved['config'] == cfg
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        position = saved['position']
        resume_memory, resume_events = saved['memory'], saved['events']
        random.setstate(saved['random']); np.random.set_state(saved['numpy'])
        torch.set_rng_state(saved['torch'].cpu())
        if saved['cuda'] is not None: torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda']])
    write_json(output / 'model_info.json', {'config': cfg, 'variant': variant, 'initialization': source,
        'parameters': sum(p.numel() for p in model.parameters()), 'requested_updates': updates,
        'persistent_memory_bytes_fp32': cfg['slots'] * cfg['dimension'] * 4})
    csv_path = output / 'training.csv'
    stream = csv_path.open('a' if resume else 'w', newline='')
    writer = csv.DictWriter(stream, fieldnames=['update', 'epoch', 'scene', 'window', 'state', 'history', 'language', 'total', 'grad_norm', 'seconds'])
    if not resume: writer.writeheader()
    started, completed, accumulation = time.monotonic(), position['update'], 0
    optimizer.zero_grad(set_to_none=True)
    metrics = {}
    stop_reason = 'updates'
    memory, events = resume_memory, resume_events
    try:
        for epoch in range(position['epoch'], cfg['epochs']):
            order = list(range(len(dataset)))
            random.Random(cfg['seed'] + epoch).shuffle(order)
            scene_start = position['scene'] if epoch == position['epoch'] else 0
            for scene_index in range(scene_start, len(order)):
                public, labels, graphs = dataset.load(order[scene_index], with_graph=variant == 'explicit')
                continuing = epoch == position['epoch'] and scene_index == position['scene'] and position['window'] > 0
                begin = position['window'] if continuing else 0
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']):
                    if not continuing:
                        memory, events = model.reset(public['context']), []
                    elif memory is not None:
                        memory = memory.to(device)
                for start in range(begin, len(public['steps']), cfg['unroll']):
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']):
                        loss, memory, metrics = window_loss(model, public, labels, graphs, start, memory, events)
                    if not torch.isfinite(loss): raise FloatingPointError(str(metrics))
                    (loss / cfg['accumulate']).backward()
                    if memory is not None: memory = memory.detach()
                    accumulation += 1
                    next_window = min(start + cfg['unroll'], len(public['steps']))
                    if accumulation == cfg['accumulate']:
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
                        optimizer.step(); optimizer.zero_grad(set_to_none=True)
                        accumulation = 0; completed += 1
                        next_position = {'epoch': epoch, 'scene': scene_index, 'window': next_window, 'update': completed}
                        writer.writerow({**next_position, **metrics, 'grad_norm': float(norm), 'seconds': time.monotonic() - started})
                        stream.flush()
                        if completed % 10 == 0: print(variant, completed, metrics, flush=True)
                        if completed % max(10, updates // 10) == 0 or completed >= updates:
                            save_training(checkpoint_path, model, optimizer, next_position, memory, events)
                        if completed >= updates or (deadline and time.time() >= deadline):
                            stop_reason = 'updates' if completed >= updates else 'budget'
                            save_training(checkpoint_path, model, optimizer, next_position, memory, events)
                            write_json(output / 'status.json', {'status': 'completed' if completed >= updates else 'budget_exhausted',
                                       'updates': completed, 'requested_updates': updates, 'seconds': time.monotonic() - started,
                                       'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'last_losses': metrics})
                            return
                # Next scene gets a fresh memory. No sequence gradients cross boundaries.
            position = {'epoch': epoch + 1, 'scene': 0, 'window': 0, 'update': completed}
        raise RuntimeError('Epoch limit reached before requested update count; budget calculation is wrong')
    finally:
        stream.close()


def benchmark(cfg, variant, dataset_dir, output, windows=8):
    model, source = build_model(cfg, variant, torch.device('cuda'))
    model.train()
    optimizer = optimizer_for(model)
    dataset = Trajectories(dataset_dir, 'train')
    public, labels, graphs = dataset.load(0, with_graph=variant == 'explicit')
    samples = []
    memory, events = None, []
    for number in range(windows):
        start = (number * cfg['unroll']) % len(public['steps'])
        if start == 0:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']): memory = model.reset(public['context'])
            events = []
        torch.cuda.synchronize(); began = time.monotonic()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']):
            loss, memory, metrics = window_loss(model, public, labels, graphs, start, memory, events)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        if memory is not None: memory = memory.detach()
        torch.cuda.synchronize()
        samples.append(time.monotonic() - began)
    model.eval()
    last_index = min(start + cfg['unroll'], len(public['steps'])) - 1
    item = public['steps'][last_index]
    query_time = item['observation']['time']
    graph = graphs[last_index]['after'] if graphs is not None else None
    queries = state_queries(item['query'], locations(public['context']), query_time)
    latencies = {}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['bf16']):
        operations = {'read_graph': lambda: model.read_graph(memory, queries, query_time, graph)}
        if variant != 'explicit': operations['write'] = lambda: model.write(memory, item['observation'])
        for name, operation in operations.items():
            operation()  # Warm text-encoding caches before timing.
            torch.cuda.synchronize()
            began = time.monotonic()
            for _ in range(5): operation()
            torch.cuda.synchronize()
            latencies[name + '_milliseconds'] = (time.monotonic() - began) * 1000 / 5
    write_json(output, {'variant': variant, 'seconds_per_window': samples,
               'estimated_seconds_per_update': float(np.mean(samples[1:])) * cfg['accumulate'],
               'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'source': source, 'last_losses': metrics,
               'cached_text_inference_latency': latencies,
               'context_tokens_at_probe': len(graph) if graph is not None else cfg['slots'],
               'backbone_parameters': sum(p.numel() for p in model.backbone.parameters()),
               'model_parameters_excluding_frozen_encoder': sum(p.numel() for p in model.parameters())})
    torch.save({'model': model.state_dict(), 'config': cfg, 'variant': variant}, Path(output).with_suffix('.pt'))
