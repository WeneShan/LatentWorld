#!/usr/bin/env python
"""Latent-refinement distillation with joint or encoder-only optimization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae'), str(ROOT/'scripts')]
import torch
from torch_geometric.data import Batch
from loguru import logger
from latentworld.lg_vae_sgm import build_model
from latentworld.lg_vae_refinement import joint_loss, summarize_stats, evaluate_feedforward
from train_official_lg_vae import EpochBatches, stratified_indices, learning_rate, checkpoint, json_write, log, sha

STOP = False


def stop(*_):
    global STOP
    STOP = True


def load_source(source, cfg):
    status = json.loads((source/'status.json').read_text())
    result = json.loads((source/'results.json').read_text())
    protocol = json.loads((source/'protocol.json').read_text())
    if status['stage'] != 'completed' or result.get('flow_started', True) or result.get('test_accessed', True):
        raise ValueError('Source must be a completed reconstruction-only train/val run')
    if result.get('total_updates_completed') != cfg['expected_source_updates']:
        raise ValueError('Required budget continuation has not completed; no fallback source allowed')
    if protocol['graph_counts'] != cfg['expected_graph_counts']:
        raise ValueError('Source graph counts differ from the agreed dataset')
    if protocol.get('test_accessed', True) or protocol.get('flow_started', True):
        raise ValueError('Invalid source provenance')
    for name, digest in protocol['code'].items():
        if (name.startswith('vendor/') or name == 'src/latentworld/lg_vae_sgm.py') and sha(ROOT/name) != digest:
            raise ValueError(f'Model/data adapter source changed: {name}')
    saved = torch.load(source/'best.pt', map_location='cpu', weights_only=False)
    prepared = torch.load(source/'prepared_data.pt', map_location='cpu', weights_only=False, mmap=True)
    cache_fp = protocol.get('budget_extension', {}).get('cache_fingerprint', protocol['fingerprint'])
    if saved['fingerprint'] != protocol['fingerprint'] or prepared['fingerprint'] != cache_fp:
        raise ValueError('Source checkpoint/cache provenance mismatch')
    if set(prepared['data']) != {'train', 'val'}:
        raise ValueError('Prepared data must contain train/val only')
    for split, count in cfg['expected_graph_counts'].items():
        records = prepared['audit']['splits'][split]
        if not (len(prepared['data'][split]) == len(records) == len(prepared['registries'][split]) == count):
            raise ValueError('Source row counts disagree')
        for d, r, registry in zip(prepared['data'][split], records, prepared['registries'][split]):
            if d.num_nodes != r['nodes'] or d.num_nodes != len(registry) or len(set(registry)) != len(registry):
                raise ValueError('Latent row/registry mismatch')
    train_scenes = {r['scene'] for r in prepared['audit']['splits']['train']}
    val_scenes = {r['scene'] for r in prepared['audit']['splits']['val']}
    if train_scenes & val_scenes:
        raise ValueError('Train/validation scenes overlap')
    return protocol, saved, prepared


def score(report):
    return report['overall']['whole_graph_accuracy'], report['overall']['all']['f1']


def rng_state():
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def module_digest(module):
    """Hash parameters AND persistent/non-persistent buffers, including scalars."""
    digest = hashlib.sha256()
    for kind, tensors in [('parameter', module.named_parameters()), ('buffer', module.named_buffers())]:
        for name, tensor in tensors:
            value = tensor.detach().cpu().contiguous()
            digest.update(f'{kind}:{name}:{value.dtype}:{tuple(value.shape)}'.encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def configure_optimizer(model, cfg, device):
    train_decoder = cfg.get('train_decoder', True)
    if not isinstance(train_decoder, bool):
        raise ValueError('train_decoder must be a boolean')
    model.encoder.requires_grad_(True)
    model.decoder.requires_grad_(train_decoder)
    if not train_decoder:
        model.decoder.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{'params': [p for p in params if p.dim() >= 2], 'weight_decay': cfg['weight_decay']},
              {'params': [p for p in params if p.dim() < 2], 'weight_decay': 0.}]
    return torch.optim.AdamW(groups, lr=cfg['lr'], betas=(.9, .95), fused=device.type == 'cuda')


def training_mode(model, train_decoder):
    model.train()
    if not train_decoder:
        # Freezing weights alone would not freeze BatchNorm statistics/dropout.
        model.decoder.eval()


def check_frozen_decoder(model, initial_digest):
    if any(p.requires_grad or p.grad is not None for p in model.decoder.parameters()):
        raise AssertionError('Frozen decoder has trainable parameters or gradients')
    if any(m.training for m in model.decoder.modules()):
        raise AssertionError('Frozen decoder left evaluation mode')
    current = module_digest(model.decoder)
    if current != initial_digest:
        raise AssertionError('Frozen decoder parameters/buffers changed')
    return current


def main():
    global STOP
    STOP = False
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-seconds', type=int, default=21600)
    p.add_argument('--stop-after', type=int, help='Save checkpoint after this update (preflight/recovery test)')
    args = p.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if out == source or (out.exists() and any(out.iterdir()) and not args.resume):
        raise ValueError('Use an independent new output, or explicitly --resume')
    device = torch.device(args.device)
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('A verified Slurm GPU allocation is required')
    cfg = json.loads(args.config.read_text())
    train_decoder = cfg.get('train_decoder', True)
    torch.set_num_threads(cfg['cpu_threads']); logger.remove()
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, stop)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    json_write(out/'status.json', {'stage': 'loading_source', 'flow_started': False})
    old, initial, prepared = load_source(source, cfg)
    data, registries, records = prepared['data'], prepared['registries'], prepared['audit']['splits']
    code = [Path(__file__), ROOT/'src/latentworld/lg_vae_refinement.py',
            ROOT/'src/latentworld/lg_vae_sgm.py', ROOT/'scripts/train_official_lg_vae.py']
    protocol = {'schema': cfg['schema'], 'config': cfg, 'source': str(source),
                'source_protocol_sha256': sha(source/'protocol.json'), 'source_best_sha256': sha(source/'best.pt'),
                'source_best_update': initial['update'], 'graph_counts': old['graph_counts'],
                'model_config': old['config'], 'relations': old['relations'],
                'code': {str(f.relative_to(ROOT)): sha(f) for f in code},
                'test_accessed': False, 'flow_started': False,
                'target_generation_split': 'train', 'validation': 'one encode/decode, no latent optimization',
                'control_run': False, 'history_attributes_reconstructed': False,
                'decoder_inputs': ['node latents', 'batch/registry', 'q'],
                'trainable_modules': ['encoder', 'decoder'] if train_decoder else ['encoder'],
                'decoder_frozen': not train_decoder}
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['fingerprint'] = fingerprint
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != protocol:
        raise ValueError('Resume protocol mismatch')
    json_write(out/'protocol.json', protocol)
    model = build_model(old['config'], old['relations']).to(device)
    model.load_state_dict(initial['model']); del initial
    decoder_initial_digest = module_digest(model.decoder)
    opt = configure_optimizer(model, cfg, device)
    sampler = EpochBatches(len(data['train']), cfg['batch_graphs'], cfg['seed'])
    indices = stratified_indices(records['train'], cfg['train_probe_graphs'])
    probe_data, probe_records = [data['train'][i] for i in indices], [records['train'][i] for i in indices]

    def val(seed=1501, zero=False):
        return evaluate_feedforward(model, data['val'], records['val'], device, cfg['batch_graphs'], seed, zero=zero)[0]

    update, inner_steps, graph_inner_steps, best = 0, 0, 0, (-1., -1.)
    if args.resume:
        state = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=False)
        if state['fingerprint'] != fingerprint:
            raise ValueError('Resume checkpoint mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        sampler.load_state_dict(state['sampler']); restore_rng(state['rng'])
        update, inner_steps, graph_inner_steps, best = state['update'], state['inner_steps'], state['graph_inner_steps'], tuple(state['best'])
        baseline = json.loads((out/'baseline.json').read_text())
        del state
    else:
        json_write(out/'status.json', {'stage': 'baseline_evaluation', 'flow_started': False})
        baseline = {str(seed): val(seed) for seed in cfg['evaluation_seeds']}
        json_write(out/'baseline.json', baseline)
        best = score(baseline[str(cfg['evaluation_seeds'][0])])
        checkpoint(out/'best.pt', {'model': model.state_dict(), 'update': 0, 'fingerprint': fingerprint})

    def verify_decoder():
        if not train_decoder:
            current = check_frozen_decoder(model, decoder_initial_digest)
            json_write(out/'decoder_integrity.json', {'update': update, 'decoder_unchanged': True,
                'initial_sha256': decoder_initial_digest, 'current_sha256': current})

    def save():
        verify_decoder()
        checkpoint(out/'checkpoint.pt', {'model': model.state_dict(), 'optimizer': opt.state_dict(),
            'sampler': sampler.state_dict(), 'rng': rng_state(), 'update': update, 'best': best,
            'inner_steps': inner_steps, 'graph_inner_steps': graph_inner_steps, 'fingerprint': fingerprint,
            'decoder_frozen': not train_decoder, 'decoder_initial_sha256': decoder_initial_digest})

    save()
    log(out, {'stage': 'training_started', 'update': update, 'max_updates': cfg['updates'],
              'graph_counts': old['graph_counts'], 'source_best_update': protocol['source_best_update'],
              'decoder_frozen': not train_decoder, 'trainable_modules': protocol['trainable_modules'],
              'decoder_initial_sha256': decoder_initial_digest,
              'job_id': os.getenv('SLURM_JOB_ID'), 'step_id': os.getenv('SLURM_STEP_ID'),
              'node': os.getenv('SLURMD_NODENAME'), 'flow_started': False})
    json_write(out/'status.json', {'stage': 'training', 'flow_started': False})
    while update < cfg['updates']:
        training_mode(model, train_decoder)
        batch = Batch.from_data_list([data['train'][i] for i in sampler.next()]).to(device)
        for group in opt.param_groups:
            group['lr'] = learning_rate(cfg, update)
        opt.zero_grad(set_to_none=True)
        loss, raw = joint_loss(model, batch, cfg, split='train')
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite joint loss')
        loss.backward()
        norms = {}
        for name, module in [('encoder', model.encoder), ('decoder', model.decoder)]:
            grads = [p.grad.norm() for p in module.parameters() if p.grad is not None]
            if name == 'decoder' and not train_decoder:
                if grads:
                    raise AssertionError('Frozen decoder received gradients')
                norms['decoder_gradient_norm'] = 0.
                continue
            norm = torch.linalg.vector_norm(torch.stack(grads)) if grads else torch.tensor(0.)
            if not torch.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f'Invalid {name} gradient')
            norms[name+'_gradient_norm'] = float(norm)
        opt.step()
        update += 1; inner_steps += raw['inner_steps']; graph_inner_steps += raw['inner_steps'] * batch.num_graphs
        elapsed = time.monotonic()-started
        if update == 1 or update % cfg['log_every'] == 0:
            log(out, {'update': update, **summarize_stats(raw), **norms, 'lr': opt.param_groups[0]['lr'],
                'graph_presentations': sampler.presentations, 'inner_optimizer_steps': inner_steps,
                'graph_inner_step_upper_bound': graph_inner_steps, 'elapsed_seconds': elapsed,
                'gpu_peak_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0})
        interrupted = STOP or elapsed >= args.max_seconds or (args.stop_after is not None and update >= args.stop_after)
        if update % cfg['evaluate_every'] == 0 or update == cfg['updates']:
            report = val()
            train, _ = evaluate_feedforward(model, probe_data, probe_records, device, cfg['batch_graphs'])
            if score(report) > best:
                best = score(report)
                checkpoint(out/'best.pt', {'model': model.state_dict(), 'update': update, 'fingerprint': fingerprint})
            log(out, {'update': update, 'val': report, 'train_probe': train})
            json_write(out/'latest_metrics.json', {'update': update, 'val': report, 'train_probe': train})
            save()
        if interrupted:
            save()
            json_write(out/'status.json', {'stage': 'interrupted_checkpoint_saved', 'update': update, 'flow_started': False})
            return 75
    save()
    selected = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'])
    verify_decoder()
    json_write(out/'status.json', {'stage': 'final_evaluation', 'flow_started': False})
    final = {str(seed): val(seed) for seed in cfg['evaluation_seeds']}
    deltas = {str(seed): {'exact_gain': final[str(seed)]['overall']['whole_graph_accuracy'] - baseline[str(seed)]['overall']['whole_graph_accuracy'],
                         'f1_gain': final[str(seed)]['overall']['all']['f1'] - baseline[str(seed)]['overall']['all']['f1']}
              for seed in cfg['evaluation_seeds']}
    mean_exact = sum(d['exact_gain'] for d in deltas.values())/len(deltas)
    mean_f1 = sum(d['f1_gain'] for d in deltas.values())/len(deltas)
    results = {'checkpoint_update': selected['update'], 'outer_updates': update, 'inner_optimizer_steps': inner_steps,
               'graph_presentations': sampler.presentations, 'graph_counts': old['graph_counts'],
               'baseline': baseline, 'validation': final, 'deltas': deltas,
               'improvement_passed': mean_exact >= cfg['required_exact_gain'] and mean_f1 >= -cfg['allowed_f1_drop'] and all(d['exact_gain'] > 0 for d in deltas.values()),
               'zero_latent_val': val(zero=True), 'test_accessed': False, 'flow_started': False,
               'evaluation_seeds_are_training_repeats': False, 'equal_budget_control_run': False,
               'interpretation': 'Improvement is not isolated from extra training budget; topology only, N x 24 plus registry/q.'}
    results['train_probe'], _ = evaluate_feedforward(model, probe_data, probe_records, device, cfg['batch_graphs'])
    results['train_probe_graphs'] = len(indices)
    json_write(out/'status.json', {'stage': 'exporting_feedforward_latents', 'flow_started': False})
    results['exported_latent_evaluation'] = {}
    for split in ('train', 'val'):
        report, archive = evaluate_feedforward(model, data[split], records[split], device, cfg['batch_graphs'],
                                               registry=registries[split])
        checkpoint(out/f'latents_{split}.pt', {'fingerprint': fingerprint, 'split': split,
                   'source': 'single_encoder_forward', 'refined': False, 'items': archive})
        results['exported_latent_evaluation'][split] = report
        del archive
    results['elapsed_seconds'] = time.monotonic()-started
    results['gpu_peak_bytes'] = torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0
    verify_decoder()
    results.update(decoder_frozen=not train_decoder, trainable_modules=protocol['trainable_modules'],
                   decoder_initial_sha256=decoder_initial_digest,
                   decoder_final_sha256=module_digest(model.decoder))
    if not train_decoder:
        results['decoder_unchanged'] = True
    json_write(out/'results.json', results)
    json_write(out/'status.json', {'stage': 'completed', 'flow_started': False,
                                  'improvement_passed': results['improvement_passed']})
    log(out, {'stage': 'completed', 'results': str(out/'results.json'), 'flow_started': False})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
