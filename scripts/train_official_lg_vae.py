#!/usr/bin/env python
"""Official LG-VAE on SGM Agent graphs. Reconstruction only; never launches Flow."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.deps/lg_vae')]

import torch
from loguru import logger
from torch_geometric.data import Batch
from latentworld.lg_vae_sgm import (
    COMMIT, UPSTREAM, NODE_TYPES, build_model, graph_data, evaluate, loss_fn,
)
from latentworld.sgm_graph_snapshot_v21 import make_swap

STOP = False


def stop(*_):
    global STOP
    STOP = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def official_revision():
    """Accept either the original checkout or a hash-verified vendored snapshot."""
    provenance = UPSTREAM / 'PROVENANCE.json'
    if (UPSTREAM / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    elif provenance.is_file():
        commit = json.loads(provenance.read_text())['commit']
    else:
        raise ValueError('Official source needs its git checkout or vendored provenance manifest')
    if commit != COMMIT:
        raise ValueError('Unexpected official source revision')
    if provenance.is_file():
        manifest = json.loads(provenance.read_text())
        if manifest['commit'] != COMMIT:
            raise ValueError('Vendored provenance revision mismatch')
        required = {str(p.relative_to(UPSTREAM)) for p in (UPSTREAM/'models').rglob('*.py')}
        required.add('datasets/utils.py')
        if not required <= manifest['files'].keys():
            raise ValueError('Vendored manifest misses required model/transform files')
        for name, expected in manifest['files'].items():
            if sha(UPSTREAM/name) != expected:
                raise ValueError(f'Vendored source hash mismatch: {name}')
    return commit


def json_write(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def checkpoint(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log(out, record):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (out / 'progress.jsonl').open('a') as f:
        f.write(line + '\n')


def load_rows(root, cfg):
    result, files = {}, {}
    policy = cfg.get('snapshot_selection', 'preflight')
    if policy not in ('preflight', 'all'):
        raise ValueError(f'Unknown snapshot selection: {policy}')
    for split, count in (('train', cfg['train_scenes']), ('val', cfg['val_scenes'])):
        paths = sorted((root / split).glob('scene_*.pt'))[:count]
        if len(paths) != count:
            raise ValueError(f'Insufficient {split} scenes')
        result[split] = []
        for path in paths:
            rows = torch.load(path, map_location='cpu', weights_only=False)
            if policy == 'preflight':
                # Preserve the original 8-graph diagnostic selection.
                selected = [next((r for r in rows[len(rows)//2:] if make_swap(r, seed=41)), None)]
                if selected[0] is None:
                    raise ValueError(f'No eligible snapshot in {path}')
            else:
                expected = cfg['snapshots_per_scene']
                if len(rows) != expected or [r['step'] for r in rows] != list(range(1, expected + 1)):
                    raise ValueError(f'Incomplete/out-of-order trajectory: {path}')
                if len({r['scene'] for r in rows}) != 1:
                    raise ValueError(f'Mixed scenes in trajectory: {path}')
                selected = rows
            for row in selected:
                if row.get('test_accessed', True) or row.get('augmentation'):
                    raise ValueError('Invalid provenance')
                # Only fields used by this topology experiment remain resident.
                result[split].append({
                    'scene': row['scene'], 'step': row['step'], 'test_accessed': False,
                    'graph': {'nodes': [{k: n[k] for k in ('key', 'type')} for n in row['graph']['nodes']],
                              'edges': [{k: e[k] for k in ('source', 'target', 'relation')}
                                        for e in row['graph']['edges']]}})
            files[str(path)] = {'sha256': sha(path), 'scene': selected[0]['scene'],
                                'steps': [r['step'] for r in selected]}
    return result, files


def stratified_indices(rows, limit):
    """Evenly spaced times per scene for *intermediate train* diagnostics only."""
    if not limit or limit >= len(rows):
        return list(range(len(rows)))
    by_scene = {}
    for i, row in enumerate(rows):
        by_scene.setdefault(row['scene'], []).append(i)
    if limit < len(by_scene):
        raise ValueError('Intermediate train probe must include every scene')
    per_scene, remainder = divmod(limit, len(by_scene))
    selected = []
    for j, scene_rows in enumerate(by_scene.values()):
        count = min(len(scene_rows), per_scene + int(j < remainder))
        positions = ([0] if count == 1 else
                     [round(i * (len(scene_rows) - 1) / (count - 1)) for i in range(count)])
        selected.extend(scene_rows[i] for i in positions)
    return selected


class EpochBatches:
    """Cover every snapshot exactly once per epoch; serializable mid-epoch state."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size = size, batch_size
        self.rng = random.Random(seed)
        self.order = list(range(size))
        self.rng.shuffle(self.order)
        self.position = self.epochs = self.presentations = 0

    def next(self):
        if self.position == self.size:
            self.epochs += 1
            self.rng.shuffle(self.order)
            self.position = 0
        chosen = self.order[self.position:self.position + self.batch_size]
        self.position += len(chosen)
        self.presentations += len(chosen)
        return chosen

    def state_dict(self):
        return {'size': self.size, 'batch_size': self.batch_size, 'order': self.order.copy(),
                'position': self.position, 'epochs': self.epochs, 'presentations': self.presentations,
                'rng': self.rng.getstate()}

    def load_state_dict(self, state):
        if state['size'] != self.size or state['batch_size'] != self.batch_size:
            raise ValueError('Sampler dimensions changed')
        self.order = state['order'].copy()
        self.position, self.epochs, self.presentations = state['position'], state['epochs'], state['presentations']
        self.rng.setstate(state['rng'])


def checkpoint_score(metrics, split):
    if split not in ('train', 'val'):
        raise ValueError('Checkpoint selection must use train or val, never test')
    return (metrics[split]['whole_graph_accuracy'], metrics[split]['all']['f1'])


def export_indices(count, limit=None):
    if limit is None or limit >= count:
        return set(range(count))
    if limit < 1:
        return set()
    return {round(i * (count - 1) / max(1, limit - 1)) for i in range(limit)}


def prepare_data(rows, relations, cfg, out):
    """Reuse spectral preprocessing only for exactly identical encoder inputs.

    Duplicate snapshots retain their sampling weight and their separate row registry.
    Cache keys include ordered node types, ordered edge endpoints and relation labels.
    Train and validation caches are separate. No graph/name matching across splits.
    """
    from latentworld.lg_vae_sgm import official_modules
    _, transforms = official_modules()
    spectral = transforms.Transform(True, False, True, cfg['num_vecs'])
    orbit = transforms.OrbitTransform()
    data, registries = {}, {}
    audit = {'test_accessed': False, 'multiple_edges_or_self_edges': 'rejected', 'splits': {},
             'unique_encoder_inputs': {}, 'tensor_bytes': {}}
    for split, split_rows in rows.items():
        data[split], registries[split], audit['splits'][split] = [], [], []
        cache = {}
        for i, row in enumerate(split_rows):
            d, keys = graph_data(row, relations, spectral=False)
            digest = hashlib.sha256()
            for tensor in (d.x, d.edge_index, d.edge_labels):
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
            key = digest.hexdigest()
            if key not in cache:
                d = orbit(spectral(d))
                transforms.pop_preprocess_times(d)
                cache[key] = d
            else:
                d = cache[key]
            data[split].append(d)
            registries[split].append(keys)
            audit['splits'][split].append({
                'scene': row['scene'], 'step': row['step'], 'nodes': d.num_nodes,
                'edges': d.edge_index.shape[1], 'q': float(d.q), 'encoder_input_sha256': key,
                'node_latent_float32_bytes': d.num_nodes * cfg['latent_dim'] * 4,
                'registry_json_bytes': len(json.dumps(keys).encode()), 'q_float32_bytes': 4})
            if i == 0 or (i + 1) % 1000 == 0 or i + 1 == len(split_rows):
                log(out, {'stage': 'preprocessing', 'split': split, 'processed': i + 1,
                          'total': len(split_rows), 'unique_encoder_inputs': len(cache)})
        audit['unique_encoder_inputs'][split] = len(cache)
        audit['tensor_bytes'][split] = sum(v.numel() * v.element_size()
            for d in cache.values() for _, v in d if isinstance(v, torch.Tensor))
    return data, registries, audit


def learning_rate(cfg, step):
    if step < cfg['warmup']:
        return cfg['lr'] * step / cfg['warmup']
    ratio = min(1., (step - cfg['warmup']) / (cfg['decay_updates'] - cfg['warmup']))
    return cfg['min_lr'] + .5 * (1 + math.cos(math.pi * ratio)) * (cfg['lr'] - cfg['min_lr'])


def validate_budget_extension(previous, current):
    """Only a larger stopping budget may change the continued experiment."""
    old, new = previous['config'], current['config']
    if new['updates'] <= old['updates']:
        raise ValueError('Extension must increase the total update budget')
    if {k: v for k, v in old.items() if k != 'updates'} != {
            k: v for k, v in new.items() if k != 'updates'}:
        raise ValueError('Budget extension cannot change model, loss, data or LR schedule')
    # The driver adds continuation/provenance handling; model/loss source must match.
    driver = 'scripts/train_official_lg_vae.py'
    if {k: v for k, v in previous['code'].items() if k != driver} != {
            k: v for k, v in current['code'].items() if k != driver}:
        raise ValueError('Model/preprocessing source changed during budget extension')
    metadata = {'config', 'code', 'fingerprint', 'initialization',
                'differences_from_tpu_recipe', 'budget_extension'}
    if {k: v for k, v in previous.items() if k not in metadata} != {
            k: v for k, v in current.items() if k not in metadata}:
        raise ValueError('Data or evaluation protocol changed during budget extension')
    if previous.get('test_accessed', True) or previous.get('flow_started', True):
        raise ValueError('Extension requires a reconstruction-only train/val source')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=ROOT / 'configs/lg_vae_sgm_reconstruction.json')
    p.add_argument('--artifacts', type=Path, default=ROOT.parent / 'dataset/latentworld/sgm_agent_graph_memory_v1')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--updates', type=int)
    p.add_argument('--max-seconds', type=int, default=7200)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--extend-from', type=Path,
                   help='Continue checkpoint/optimizer/sampler in a NEW output, changing only updates')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.updates is not None:
        cfg['updates'] = args.updates
    torch.set_num_threads(cfg['cpu_threads'])
    logger.remove()
    logger.add(sys.stderr, level='WARNING')
    if args.device.startswith('cuda') and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU execution requires a verified Slurm allocation')
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGUSR1, stop)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise ValueError('Use a new output directory; --resume is explicit')
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and args.extend_from is None and (out / 'protocol.json').exists():
        saved = json.loads((out / 'protocol.json').read_text())
        if 'budget_extension' in saved:
            args.extend_from = Path(saved['budget_extension']['source_run'])
    extension_source = args.extend_from.resolve() if args.extend_from else None
    if extension_source == out:
        raise ValueError('Budget extension must preserve the original output directory')
    started = time.monotonic()
    json_write(out / 'status.json', {'stage': 'loading_data', 'flow_started': False})
    rows, files = load_rows(args.artifacts, cfg)
    probe_indices = stratified_indices(rows['train'], cfg.get('intermediate_train_graphs'))
    source_records = {split: [{'scene': r['scene'], 'step': r['step']} for r in rs]
                      for split, rs in rows.items()}
    selection_split = cfg.get('checkpoint_split', 'train')
    relations = sorted({e['relation'] for r in rows['train'] for e in r['graph']['edges']})
    commit = official_revision()
    code_paths = [Path(__file__), ROOT / 'src/latentworld/lg_vae_sgm.py']
    code_paths += sorted((UPSTREAM / 'models').rglob('*.py')) + [UPSTREAM / 'datasets/utils.py']
    protocol = {
        'schema': cfg['schema'], 'config': cfg, 'files': files, 'relations': relations,
        'official_repository': 'https://github.com/asiraudin/LG-Flow', 'official_commit': commit,
        'code': {str(f.relative_to(ROOT)): sha(f) for f in code_paths},
        'test_accessed': False, 'flow_started': False,
        'decoder_side_information': ['node count / row registry', 'one magnetic charge scalar q'],
        'targets': ['all directed non-diagonal adjacency entries', 'edge relation classes', 'node types'],
        'excluded_targets': ['history attributes', 'node names', 'simulator truth'],
        'graph_counts': {split: len(rs) for split, rs in rows.items()},
        'checkpoint_selection': {'split': selection_split,
                                 'priority': ['whole_graph_accuracy', 'all_edge_f1']},
        'intermediate_train_probe_indices': probe_indices,
        'final_evaluation': 'all selected train and val snapshots, three evaluation seeds',
        'initialization': 'random (official recipe); no tiny checkpoint warm start',
        'differences_from_tpu_recipe': [
            'SGM graph dataset and relation one-hot inputs',
            f"{len(rows['train'])} train / {len(rows['val'])} val snapshots; seed {cfg['seed']}",
            f"batch {cfg['batch_graphs']} instead of 256; FP32 instead of mixed precision",
            f"{cfg['updates']} update limit; {cfg['decay_updates']}-step LR decay",
            'fix missing F import; lazy unused RMSNorm for torch 2.3 compatibility',
            'own transparent metrics/runner; no wandb or official test loader'],
    }
    extension_state = None
    cache_fingerprint = None
    if extension_source is not None:
        old_protocol = json.loads((extension_source / 'protocol.json').read_text())
        validate_budget_extension(old_protocol, protocol)
        extension_state = torch.load(extension_source / 'checkpoint.pt', map_location='cpu', weights_only=False)
        if extension_state['fingerprint'] != old_protocol['fingerprint']:
            raise ValueError('Extension source checkpoint provenance mismatch')
        if not 0 < extension_state['update'] < cfg['updates']:
            raise ValueError('Invalid continuation update')
        cache_fingerprint = old_protocol.get('budget_extension', {}).get(
            'cache_fingerprint', old_protocol['fingerprint'])
        protocol['initialization'] = 'continued model, AdamW state, sampler and RNG from source checkpoint'
        protocol['budget_extension'] = {
            'source_run': str(extension_source), 'source_update': extension_state['update'],
            'source_protocol_sha256': sha(extension_source / 'protocol.json'),
            'source_checkpoint_sha256': sha(extension_source / 'checkpoint.pt'),
            'source_best_sha256': sha(extension_source / 'best.pt'),
            'cache_fingerprint': cache_fingerprint,
            'scheduler': 'original absolute-step schedule, no restart; holds min_lr after decay',
            'checkpoint_selection': 'best across source and continued updates on unchanged validation set',
        }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['fingerprint'] = fingerprint
    if (out / 'protocol.json').exists() and json.loads((out / 'protocol.json').read_text()) != protocol:
        raise ValueError('Resume protocol mismatch')
    json_write(out / 'protocol.json', protocol)
    json_write(out / 'status.json', {'stage': 'preprocessing', 'flow_started': False})
    cache_path = out / 'prepared_data.pt'
    if extension_source is not None and not cache_path.exists():
        original_cache = extension_source / 'prepared_data.pt'
        if not original_cache.is_file():
            raise ValueError('Budget extension requires original preprocessing cache')
        # Read-only reuse; never rewrite the source cache or checkpoint.
        cache_path.symlink_to(original_cache.resolve())
    if (args.resume or extension_source is not None) and cache_path.exists():
        prepared = torch.load(cache_path, map_location='cpu', weights_only=False)
        if prepared['fingerprint'] != (cache_fingerprint or fingerprint):
            raise ValueError('Preprocessing cache provenance mismatch')
        data, registries, audit = prepared['data'], prepared['registries'], prepared['audit']
        del prepared
    else:
        data, registries, audit = prepare_data(rows, relations, cfg, out)
        if cfg.get('cache_preprocessing', False):
            checkpoint(cache_path, {'fingerprint': fingerprint, 'data': data,
                                   'registries': registries, 'audit': audit})
    json_write(out / 'data_audit.json', audit)
    del rows
    import gc
    gc.collect()
    intermediate_data = {'train': [data['train'][i] for i in probe_indices], 'val': data['val']}
    model = build_model(cfg, relations).to(device)
    groups = [
        {'params': [p for p in model.parameters() if p.dim() >= 2], 'weight_decay': cfg['weight_decay']},
        {'params': [p for p in model.parameters() if p.dim() < 2], 'weight_decay': 0.},
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg['lr'], betas=(.9, .95), fused=device.type == 'cuda')
    sampler = (EpochBatches(len(data['train']), cfg['batch_graphs'], cfg['seed'])
               if cfg.get('sampling', 'random') == 'epoch_shuffle' else None)
    start, best, exact_streak = 0, (-1., -1.), 0
    if args.resume or extension_state is not None:
        state = (torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=False)
                 if args.resume else extension_state)
        expected = fingerprint if args.resume else old_protocol['fingerprint']
        if state['fingerprint'] != expected:
            raise ValueError('Checkpoint provenance mismatch')
        if not args.resume:
            old_best = torch.load(extension_source / 'best.pt', map_location='cpu', weights_only=False)
            if old_best['fingerprint'] != expected:
                raise ValueError('Extension source best-checkpoint provenance mismatch')
            old_best['fingerprint'] = fingerprint
            checkpoint(out / 'best.pt', old_best)
            del old_best
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, best, exact_streak = state['update'], tuple(state['best']), state['exact_streak']
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if sampler is not None:
            sampler.load_state_dict(state['sampler'])
        if not args.resume:
            # Save an immediately resumable local copy before any further updates.
            checkpoint(out / 'checkpoint.pt', {**state, 'fingerprint': fingerprint})
        del state
    del extension_state
    log(out, {'stage': 'training_started', 'parameters': sum(p.numel() for p in model.parameters()),
              'device': str(device), 'job_id': os.environ.get('SLURM_JOB_ID'),
              'step_id': os.environ.get('SLURM_STEP_ID'), 'train_graphs': len(data['train']),
              'val_graphs': len(data['val']), 'max_updates': cfg['updates'], 'flow_started': False,
              'start_update': start, 'start_lr': learning_rate(cfg, start),
              'graph_presentations': sampler.presentations if sampler is not None else None,
              'intermediate_train_graphs': len(intermediate_data['train']),
              'checkpoint_selection_split': selection_split})
    json_write(out / 'status.json', {'stage': 'training', 'flow_started': False})
    for step in range(start, cfg['updates']):
        model.train()
        chosen = ([data['train'][i] for i in sampler.next()] if sampler is not None else
                  random.sample(data['train'], min(cfg['batch_graphs'], len(data['train']))))
        batch = Batch.from_data_list(chosen).to(device)
        lr = learning_rate(cfg, step)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, loss_stats = loss_fn(model, batch, cfg['kl_weight'],
                                  cfg.get('hard_edge_weight', 0.),
                                  cfg.get('hard_negatives_per_positive', 1.))
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite loss')
        loss.backward()
        grad = torch.linalg.vector_norm(torch.stack([
            p.grad.detach().norm() for p in model.parameters() if p.grad is not None]))
        if not torch.isfinite(grad) or grad == 0:
            raise FloatingPointError('Non-finite or zero gradient')
        # Upstream main_ae does not clip gradients despite its YAML option.
        optimizer.step()
        elapsed = time.monotonic() - started
        if step == start or (step + 1) % cfg.get('log_every', 25) == 0:
            presentations = sampler.presentations if sampler is not None else (step + 1) * len(chosen)
            log(out, {'update': step + 1, 'graph_presentations': presentations,
                      'equivalent_epochs': presentations / len(data['train']),
                      **loss_stats, 'gradient_norm': float(grad), 'lr': lr, 'elapsed_seconds': elapsed,
                      'gpu_peak_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0})
        interrupted = STOP or elapsed >= args.max_seconds
        if (step + 1) % cfg['evaluate_every'] == 0 or step + 1 == cfg['updates'] or interrupted:
            metrics = {split: evaluate(model, ds, device, cfg['batch_graphs'])
                       for split, ds in intermediate_data.items()}
            score = checkpoint_score(metrics, selection_split)
            exact_streak = exact_streak + 1 if score[0] == 1. else 0
            if score > best:
                best = score
                checkpoint(out / 'best.pt', {'model': model.state_dict(), 'update': step + 1,
                           'fingerprint': fingerprint, 'metrics': metrics})
            checkpoint(out / 'checkpoint.pt', {
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'update': step + 1,
                'best': best, 'exact_streak': exact_streak, 'fingerprint': fingerprint,
                'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                'sampler': sampler.state_dict() if sampler is not None else None})
            json_write(out / 'latest_metrics.json', {'update': step + 1, **metrics})
            log(out, {'update': step + 1, 'evaluation': metrics})
            if interrupted:
                json_write(out / 'status.json', {'stage': 'interrupted_checkpoint_saved',
                           'update': step + 1, 'flow_started': False})
                return 75
            if cfg['early_stop_exact_evaluations'] > 0 and exact_streak >= cfg['early_stop_exact_evaluations']:
                break
    best_state = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_state['model'])
    model.eval()
    json_write(out / 'status.json', {'stage': 'final_evaluation', 'flow_started': False,
                                    'checkpoint_update': best_state['update']})
    final = {'checkpoint_update': best_state['update'], 'flow_started': False, 'test_accessed': False,
             'checkpoint_selection_split': selection_split,
             'graph_counts': {split: len(ds) for split, ds in data.items()},
             'scope': 'SGM topology + relation types + node types; excludes history attributes',
             'seeded_evaluations': {}}
    if 'budget_extension' in protocol:
        final['budget_extension'] = protocol['budget_extension']
        final['total_updates_completed'] = step + 1
    for eval_seed in (1501, 1502, 1503):
        log(out, {'stage': 'final_evaluation', 'seed': eval_seed,
                  'graph_counts': final['graph_counts']})
        final['seeded_evaluations'][str(eval_seed)] = {
            split: evaluate(model, ds, device, cfg['batch_graphs'], eval_seed) for split, ds in data.items()}
    final['zero_latent'] = {split: evaluate(model, ds, device, cfg['batch_graphs'], intervention='zero')
                            for split, ds in data.items()}
    # Persist a self-contained latent archive and reconstruct without input graph/PE.
    torch.manual_seed(1501)
    archive, recon = {}, {}
    with torch.no_grad():
        for split, ds in data.items():
            archive[split], recon[split] = [], []
            for start_idx in range(0, len(ds), cfg['batch_graphs']):
                batch = Batch.from_data_list(ds[start_idx:start_idx + cfg['batch_graphs']]).to(device)
                z = model.encode(batch).mode()
                for local in range(batch.num_graphs):
                    begin, end = int(batch.ptr[local]), int(batch.ptr[local + 1])
                    index = start_idx + local
                    archive[split].append({**source_records[split][index],
                                           'z': z[begin:end].cpu(), 'q': batch.q[local].cpu(),
                                           'registry': registries[split][index]})
    checkpoint(out / 'latents_only.pt', archive)
    del archive
    reloaded = torch.load(out / 'latents_only.pt', map_location='cpu', weights_only=False)
    from latentworld.lg_vae_sgm import GraphMetrics, targets
    reload_metrics = {}
    final['reconstructed_graph_example_indices'] = {}
    with torch.no_grad():
        for split, items in reloaded.items():
            metric = GraphMetrics()
            selected_exports = export_indices(len(items), cfg.get('reconstruction_examples_per_split'))
            final['reconstructed_graph_example_indices'][split] = sorted(selected_exports)
            for i, item in enumerate(items):
                z = item['z'].to(device)
                edge_logits, node_logits, _, _ = model.decode(
                    z, torch.zeros(len(z), dtype=torch.long, device=device), item['q'].view(1).to(device))
                pred, node_pred = edge_logits[0].argmax(-1).cpu(), node_logits.argmax(-1).cpu()
                truth = Batch.from_data_list([data[split][i]])
                metric.add(pred, targets(truth)[0], node_pred, truth.x[:, 0])
                if i not in selected_exports:
                    continue
                keys = item['registry']
                reconstructed_edges = [
                    {'source': keys[s], 'target': keys[t], 'relation': relations[int(pred[s,t])-1]}
                    for s, t in ((pred > 0) & ~torch.eye(len(z), dtype=torch.bool)).nonzero().tolist()]
                recon[split].append({**source_records[split][i], 'registry': keys,
                                    'node_types': [NODE_TYPES[j] for j in node_pred.tolist()],
                                    'edges': reconstructed_edges})
            reload_metrics[split] = metric.result()
    final['latents_only_reload_reconstruction'] = reload_metrics
    final['reconstruction_passed'] = all(
        result[selection_split]['whole_graph_accuracy'] >= .95 and result[selection_split]['dynamic']['f1'] >= .99
        for result in final['seeded_evaluations'].values())
    if cfg.get('snapshot_selection', 'preflight') == 'preflight':
        final['tiny_reconstruction_passed'] = final['reconstruction_passed']
    final['history_reconstruction_verified'] = False
    json_write(out / 'reconstructed_graphs.json', recon)
    json_write(out / 'results.json', final)
    json_write(out / 'status.json', {'stage': 'completed', 'reconstruction_passed': final['reconstruction_passed'],
                                   'flow_started': False})
    log(out, {'stage': 'completed', 'results': str(out / 'results.json'),
              'reconstruction_passed': final['reconstruction_passed']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
