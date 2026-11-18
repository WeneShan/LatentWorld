#!/usr/bin/env python
"""Capacity-matched Bayesian evidence reconstruction; never starts Flow.

Reuse the existing evidence data, losses, evaluation and selection criteria.
No official BA/TGN code is copied: this implements their mechanisms adapted to
per-relation snapshot evidence. Saved node latents contain mean AND precision.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae')]
import torch
from latentworld.bayesian_evidence import BayesianEvidenceCodec
from latentworld.common import write_json
import train_lg_evidence_flow as common


@torch.no_grad()
def evidence_interventions(codec, traces, device):
    """Erase/swap only evidence coordinates; keep topology and q unchanged."""
    results = {}
    donor = traces[-1][-1]['z'][:, codec.struct_dim:]
    subset = traces[:-1] if len(traces) > 1 else traces
    for mode in ('normal', 'zero_evidence', 'foreign_evidence'):
        metric = common.Metrics()
        for trace in subset:
            for row in trace[1:]:
                z = row['z'].clone().to(device)
                if mode == 'zero_evidence':
                    z[:, codec.struct_dim:] = 0
                elif mode == 'foreign_evidence':
                    other = donor[torch.arange(len(z)) % len(donor)]
                    z[:, codec.struct_dim:] = other.to(device)
                metric.add(codec, z, row['q'].to(device), common.make_batch([row], device))
        results[mode] = metric.result()
    results['scope'] = 'topology and q fixed; donor excluded; cyclic resize is a corruption diagnostic'
    return results


def comparison_contract(previous_protocol, protocol, old_audit, new_audit, mode='matched', smoke=False):
    """Permit explicit data scaling while enforcing the same evaluation inputs."""
    same_files = old_audit['files'] == new_audit['files']
    same_checkpoint = protocol['source_checkpoint_sha256'] == previous_protocol['source_checkpoint_sha256']
    budget_fields = ('seed', 'train_scenes', 'val_scenes', 'steps', 'batch_graphs', 'ae_updates', 'ae_lr', 'evaluate_every')
    same_budget = all(protocol['config'][k] == previous_protocol['config'][k] for k in budget_fields)
    def split_hashes(audit, split):
        return {Path(p).name: digest for p, digest in audit['files'].items() if Path(p).parent.name == split}
    old_val, new_val = (split_hashes(a, 'val') for a in (old_audit, new_audit))
    old_train, new_train = (split_hashes(a, 'train') for a in (old_audit, new_audit))
    same_val = bool(old_val) and old_val == new_val
    train_superset = bool(old_train) and old_train.items() <= new_train.items()
    if not smoke and mode == 'matched' and not (same_files and same_checkpoint and same_budget):
        raise ValueError('Historical comparison conditions differ: dataset, topology checkpoint or training budget')
    if not smoke and mode == 'scaling':
        fixed = ('seed', 'val_scenes', 'steps', 'batch_graphs', 'ae_lr', 'evaluate_every', 'evidence_width')
        same_recipe = all(protocol['config'][k] == previous_protocol['config'][k] for k in fixed)
        models = ('src/latentworld/bayesian_evidence.py', 'src/latentworld/lg_evidence.py',
                  'src/latentworld/relation_evidence.py')
        same_models = all(protocol['code_sha256'][k] == previous_protocol['code_sha256'][k] for k in models)
        same_contract = all(protocol[k] == previous_protocol[k] for k in
                            ('representation', 'optimizer', 'loss', 'selection', 'tolerance'))
        larger = (protocol['config']['train_scenes'] > previous_protocol['config']['train_scenes'] and
                  protocol['config']['ae_updates'] > previous_protocol['config']['ae_updates'])
        if not (same_checkpoint and same_val and train_superset and same_recipe and same_models and same_contract and larger):
            raise ValueError('Scaling requires identical model/recipe/validation, inherited train data, and a larger budget')
    if mode == 'budget_extension':
        old_cfg, new_cfg = previous_protocol['config'], protocol['config']
        same_recipe = ({k: v for k, v in old_cfg.items() if k != 'ae_updates'} ==
                       {k: v for k, v in new_cfg.items() if k != 'ae_updates'})
        files = ('src/latentworld/bayesian_evidence.py', 'src/latentworld/lg_evidence.py',
                 'src/latentworld/relation_evidence.py', 'scripts/train_lg_evidence_flow.py')
        same_models = all(protocol['code_sha256'][k] == previous_protocol['code_sha256'][k] for k in files)
        same_contract = all(protocol[k] == previous_protocol[k] for k in
                            ('representation', 'optimizer', 'loss', 'selection', 'tolerance'))
        if not (same_files and same_checkpoint and same_recipe and same_models and same_contract and
                new_cfg['ae_updates'] > old_cfg['ae_updates']):
            raise ValueError('Budget extension requires identical data/model/recipe and only a larger ae_updates')
    return {'comparison_mode': mode, 'same_dataset_file_hashes': same_files,
            'same_validation_file_hashes': same_val, 'old_train_preserved': train_superset,
            'same_frozen_topology_checkpoint': same_checkpoint, 'same_budget': same_budget,
            'baseline_train_scenes': previous_protocol['config']['train_scenes'],
            'current_train_scenes': protocol['config']['train_scenes'],
            'baseline_updates': previous_protocol['config']['ae_updates'],
            'current_updates': protocol['config']['ae_updates']}


def validate_comparison(args, protocol):
    return comparison_contract(
        json.loads((args.baseline/'protocol.json').read_text()), protocol,
        json.loads((args.baseline/'data_audit.json').read_text()),
        json.loads((args.output/'data_audit.json').read_text()), args.comparison_mode, args.smoke)


def compare_baseline(args, reconstruction, protocol):
    old = json.loads((args.baseline/'reconstruction.json').read_text())
    checks = validate_comparison(args, protocol)
    fields = ('whole_memory_accuracy', 'attribute_tolerance_accuracy', 'last_supported_accuracy',
              'evidence_raw_mae', 'evidence_log_mae', 'joint_edge_attribute_recall')
    comparison = {k: {'baseline': old['val'][k], 'bayesian': reconstruction['val'][k]} for k in fields}
    comparison['whole_graph_accuracy'] = {
        'baseline': old['val']['structure']['whole_graph_accuracy'],
        'bayesian': reconstruction['val']['structure']['whole_graph_accuracy']}
    return {'baseline': str(args.baseline), **checks,
            'capacity': 'both N x 48 + q + registry', 'smoke_not_comparable': args.smoke,
            'val': comparison, 'scope': 'single seed; validation-selected checkpoints, no test/generalization claim'}


def optimize_evidence_batch(codec, data, optimizer):
    """No evidence means no objective for the trainable branch; do not step."""
    if not bool(data.history_valid.any()):
        return None
    codec.train()
    loss, details = codec.loss(data)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite reconstruction loss')
    if not loss.requires_grad:
        raise RuntimeError('Evidence-bearing loss is detached from trainable parameters')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.)
    optimizer.step()
    return float(loss.detach()), details, float(grad)


def restore_sampler(rng, checkpoint, pool_size, batch_graphs):
    """Legacy checkpoints predate RNG storage; replay their exact sample calls."""
    attempts = checkpoint.get('attempted_batches', checkpoint['update'])
    if 'sampler_rng' in checkpoint:
        rng.setstate(checkpoint['sampler_rng'])
    else:
        for _ in range(attempts):
            rng.sample(range(pool_size), min(batch_graphs, pool_size))
    return attempts, checkpoint.get('empty_batches_skipped', 0)


def resume_contract(checkpoint, protocol, old_audit, new_audit, allow_budget_extension=False):
    old = checkpoint['protocol']
    old_cfg, new_cfg = old['config'], protocol['config']
    if old_cfg != new_cfg:
        budget_only = ({k: v for k, v in old_cfg.items() if k != 'ae_updates'} ==
                       {k: v for k, v in new_cfg.items() if k != 'ae_updates'} and
                       new_cfg['ae_updates'] > old_cfg['ae_updates'])
        if not (allow_budget_extension and budget_only):
            raise ValueError('Resume changed training contract: config')
    for key in ('source_checkpoint_sha256', 'base_config', 'relations', 'representation',
                'optimizer', 'loss', 'selection', 'tolerance'):
        if old[key] != protocol[key]:
            raise ValueError('Resume changed training contract: '+key)
    for key in ('src/latentworld/bayesian_evidence.py', 'src/latentworld/lg_evidence.py',
                'src/latentworld/relation_evidence.py'):
        if old['code_sha256'][key] != protocol['code_sha256'][key]:
            raise ValueError('Resume changed model/evidence code: '+key)
    if old_audit['files'] != new_audit['files']:
        raise ValueError('Resume data changed')
    if not 0 <= checkpoint['update'] <= protocol['config']['ae_updates']:
        raise ValueError('Invalid resume update')


def metric_score(metrics):
    return sum(metrics['evidence_log_mae'])/3 + .25*(1-metrics['last_supported_accuracy'])


def run(args):
    extending = args.comparison_mode == 'budget_extension'
    if extending and not args.resume_checkpoint:
        raise ValueError('Budget extension requires a last checkpoint, not fresh initialization')
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(train_scenes=2, val_scenes=2, steps=8, ae_updates=4, evaluate_every=2)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Refusing to overwrite an experiment')
    args.output.mkdir(parents=True, exist_ok=True)
    args.owns_output = True
    torch.set_num_threads(1)
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU training requires a Slurm allocation')
    source = json.loads((args.source/'protocol.json').read_text())
    base_cfg, relations = source['config'], source['relations']
    base_state = torch.load(args.source/'best.pt', map_location='cpu', weights_only=False)['model']
    codec = BayesianEvidenceCodec(base_cfg, relations, base_state, cfg['evidence_width']).to(device)
    protocol = {
        'schema': cfg['schema'], 'config': cfg, 'source': str(args.source), 'dataset': str(args.dataset),
        'source_checkpoint_sha256': common.sha(args.source/'best.pt'),
        'base_config': base_cfg, 'relations': relations, 'official_lg_revision': common.official_revision(),
        'code_sha256': {name: common.sha(ROOT/name) for name in (
            'src/latentworld/bayesian_evidence.py', 'src/latentworld/lg_evidence.py',
            'src/latentworld/relation_evidence.py', 'scripts/train_bayesian_evidence.py',
            'scripts/train_lg_evidence_flow.py')},
        'references': {'BA': 'https://openreview.net/forum?id=ufZN2-aehFa',
                       'TGN': 'https://arxiv.org/abs/2006.10637'},
        'adaptation': 'BA precision-weighted factors; TGN-inspired directed endpoint/relation/time binding',
        'not_implemented': ['full TGN', 'RKN dynamics', 'Flow', 'online recursive posterior update'],
        'representation': {'topology_dim': codec.struct_dim, 'evidence_mean_dim': codec.struct_dim//2,
                           'evidence_log_precision_dim': codec.struct_dim//2,
                           'total_dim_per_node': codec.latent_dim},
        'parameter_counts': {'total': sum(p.numel() for p in codec.parameters()),
                             'trainable': sum(p.numel() for p in codec.parameters() if p.requires_grad)},
        'aggregation': 'recompute snapshot from unique relation summaries; counts weight support/contradiction factors',
        'decoder_boundary': 'reloaded latent + query pair/relation + batch + q; no raw history or graph',
        'precision_semantics': 'learned pseudo-observation precision, not calibrated world probability',
        'optimizer': {'name': 'AdamW', 'lr': cfg['ae_lr'], 'weight_decay': .01, 'clip_grad_norm': 1.},
        'loss': 'same balanced SmoothL1 log attributes + .25 BCE last status + 1e-6 Gaussian KL',
        'selection': 'same val mean log-MAE + .25*(1-last-status-accuracy)',
        'tolerance': {'support': .5, 'contradict': .5, 'age': 1., 'last_status': 'exact'},
        'test_accessed': False, 'flow_started': False, 'smoke_only': args.smoke,
        'comparison_mode': args.comparison_mode,
        'initialization': ('resume model and optimizer' if args.resume_checkpoint else
                           'same seed, fresh evidence encoder/head; frozen topology source'),
        'empty_batch_policy': 'no evidence: skip backward/optimizer; do not consume effective update budget',
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'slurm_step_id': os.environ.get('SLURM_STEP_ID')}
    write_json(args.output/'protocol.json', protocol)
    write_json(args.output/'status.json', {'stage': 'preparing', 'flow_started': False})
    common.log(args.output, {'stage': 'started', 'representation': protocol['representation'],
                            'slurm_step_id': protocol['slurm_step_id']})
    traces = common.prepare(args, cfg, base_cfg, relations, codec, device)
    write_json(args.output/'comparison_preflight.json', validate_comparison(args, protocol))
    pool = [row for trace in traces['train'] for row in trace[1:]]
    if not any(bool(row['data'].history_valid.any()) for row in pool):
        raise ValueError('Training set contains no relation evidence')
    optimizer = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=cfg['ae_lr'], weight_decay=.01)
    best = float('inf')
    step = attempts = skipped = 0
    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location='cpu', weights_only=False)
        prior_audit = json.loads((args.resume_checkpoint.parent/'data_audit.json').read_text())
        new_audit = json.loads((args.output/'data_audit.json').read_text())
        resume_contract(checkpoint, protocol, prior_audit, new_audit, allow_budget_extension=extending)
        if extending and checkpoint['protocol']['config']['ae_updates'] != cfg['ae_updates']:
            # Start an extension at the completed budget, never rewind to its best checkpoint.
            if checkpoint['update'] != checkpoint['protocol']['config']['ae_updates']:
                raise ValueError('Budget extension must start from the completed last update')
        best_path = args.resume_checkpoint.parent/'codec_best.pt'
        previous_best = torch.load(best_path, map_location='cpu', weights_only=False)
        resume_contract(previous_best, protocol, prior_audit, new_audit, allow_budget_extension=extending)
        if previous_best['update'] > checkpoint['update']:
            raise ValueError('Best checkpoint is from after the resume point')
        codec.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        step = checkpoint['update']
        attempts, skipped = restore_sampler(rng, checkpoint, len(pool), cfg['batch_graphs'])
        if 'torch_rng' in checkpoint:
            torch.set_rng_state(checkpoint['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        best = metric_score(previous_best['metrics'])
        common.save(args.output/'codec_best.pt', previous_best)
        protocol['resume'] = {'checkpoint': str(args.resume_checkpoint),
            'checkpoint_sha256': common.sha(args.resume_checkpoint), 'update': step,
            'best_checkpoint': str(best_path), 'best_sha256': common.sha(best_path),
            'sampler': 'restored RNG' if 'sampler_rng' in checkpoint else 'legacy draw sequence replayed',
            'scope': 'same model/optimizer/data; bounded work after last checkpoint may be repeated'}
        write_json(args.output/'protocol.json', protocol)
        common.log(args.output, {'stage': 'resumed', 'update': step, 'carried_best_update': previous_best['update']})
        if extending:
            protocol['budget_extension'] = {
                'comparison_baseline': str(args.baseline),
                'previous_budget': json.loads((args.baseline/'protocol.json').read_text())['config']['ae_updates'],
                'new_budget': cfg['ae_updates'], 'resume_update': step,
                'remaining_updates_at_launch': cfg['ae_updates']-step,
                'optimizer_policy': 'restore Adam moments and constant learning rate; no scheduler reset',
                'selection_policy': 'carry previous best; replace only on better identical validation score'}
            write_json(args.output/'protocol.json', protocol)
        del checkpoint, previous_best

    def payload(metrics=None):
        value = {'model': codec.state_dict(), 'update': step, 'optimizer': optimizer.state_dict(),
                 'protocol': protocol, 'attempted_batches': attempts, 'empty_batches_skipped': skipped,
                 'sampler_rng': rng.getstate(), 'torch_rng': torch.get_rng_state()}
        if device.type == 'cuda':
            value['cuda_rng'] = torch.cuda.get_rng_state_all()
        if metrics is not None:
            value['metrics'] = metrics
        return value

    write_json(args.output/'status.json', {'stage': 'codec_training', 'flow_started': False})
    while step < cfg['ae_updates']:
        if common.STOP or time.monotonic()-common.START > args.max_seconds:
            common.save(args.output/'codec_interrupted.pt', payload())
            raise TimeoutError('Reconstruction interrupted or budget reached')
        data = common.make_batch(rng.sample(pool, min(cfg['batch_graphs'], len(pool))), device)
        attempts += 1
        result = optimize_evidence_batch(codec, data, optimizer)
        if result is None:
            skipped += 1
            common.log(args.output, {'stage': 'skip_empty_batch', 'update': step,
                                    'attempted_batches': attempts, 'empty_batches_skipped': skipped})
            continue
        step += 1
        loss, details, grad = result
        if step == 1 or step % 100 == 0:
            common.log(args.output, {'stage': 'codec_train', 'update': step, 'loss': loss,
                                    'gradient_norm': grad, 'attempted_batches': attempts,
                                    'empty_batches_skipped': skipped, **details})
        if step % cfg['evaluate_every'] == 0 or step == cfg['ae_updates']:
            metrics = common.codec_evaluate(codec, traces['val'], device)
            score = metric_score(metrics)
            common.log(args.output, {'stage': 'codec_val', 'update': step, 'metrics': metrics})
            checkpoint_payload = payload(metrics)
            common.save(args.output/'codec_last.pt', checkpoint_payload)
            if score < best:
                best = score
                common.save(args.output/'codec_best.pt', checkpoint_payload)
    selected = torch.load(args.output/'codec_best.pt', map_location=device, weights_only=False)
    codec.load_state_dict(selected['model'])
    codec.eval().requires_grad_(False)
    for split in ('train', 'val'):
        common.encode_traces(codec, traces[split], None, device)
    archive = {split: [[{k: row[k] for k in ('scene', 'step', 'keys', 'z', 'q')} for row in trace]
                        for trace in traces[split]] for split in ('train', 'val')}
    common.save(args.output/'latents_only.pt', archive)
    reloaded = torch.load(args.output/'latents_only.pt', map_location='cpu', weights_only=False)
    for split in ('train', 'val'):
        for trace, exported in zip(traces[split], reloaded[split]):
            for row, item in zip(trace, exported):
                if not torch.equal(row['z'], item['z']) or row['keys'] != item['keys']:
                    raise ValueError('Latent roundtrip failed')
                row['z'], row['q'] = item['z'], item['q']
    reconstruction = {split: common.saved_latent_evaluate(codec, traces[split], device) for split in ('train', 'val')}
    preserved = all(torch.equal(value.detach().cpu(), base_state[key]) for key, value in codec.base.state_dict().items())
    if not preserved:
        raise ValueError('Frozen topology parameters/buffers changed')
    reconstruction.update(base_parameters_and_buffers_unchanged=preserved,
        decoded_from_reloaded_latents_only=True, codec_update=selected['update'],
        interventions=common.codec_interventions(codec, traces['val'], device),
        evidence_only_interventions=evidence_interventions(codec, traces['val'], device),
        same_topology_probe=common.same_topology_probe(codec, traces['val'], device))
    probe = reconstruction['same_topology_probe']['records']
    probe_rate = sum(r['within_one'] for r in probe)/max(len(probe), 1)
    negative = reconstruction['val']['last_state_subsets']['contradicted']
    reconstruction['codec_gate_passed'] = (reconstruction['val']['attribute_tolerance_accuracy'] >= .9 and
        probe_rate >= .9 and negative['count'] > 0 and negative['accuracy'] >= .9)
    reconstruction['gate_scope'] = 'same historical attribute gate; not a claim of lossless graph reconstruction'
    train_max = json.loads((args.output/'data_audit.json').read_text())['splits']['train']['max_support']
    reconstruction['probe_scope'] = {'support_targets': [1, 10], 'train_max_support': train_max,
        'support_10_outside_train_range': 10 > train_max,
        'note': 'controlled attribute intervention; coverage by count range alone does not prove in-distribution context'}
    write_json(args.output/'reconstruction.json', reconstruction)
    write_json(args.output/'comparison.json', compare_baseline(args, reconstruction, protocol))
    write_json(args.output/'decoded_examples.json', [
        {'scene': trace[-1]['scene'], 'step': trace[-1]['step'],
         'graph': common.export_decoded(codec, trace[-1]['z'].to(device), trace[-1]['q'].to(device), trace[-1]['keys'])}
        for trace in traces['val']])
    write_json(args.output/'status.json', {'stage': 'completed', 'flow_started': False,
        'codec_gate_passed': reconstruction['codec_gate_passed'], 'smoke_only': args.smoke, 'test_accessed': False})
    common.log(args.output, {'stage': 'completed', 'gate_passed': reconstruction['codec_gate_passed'],
                            'flow_started': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('dataset', 'source', 'config', 'output', 'baseline'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-seconds', type=int, default=3600)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--comparison-mode', choices=['matched', 'scaling', 'budget_extension'], default='matched')
    parser.add_argument('--resume-checkpoint', type=Path)
    args = parser.parse_args()
    common.START = time.monotonic()
    signal.signal(signal.SIGTERM, common.stop)
    signal.signal(signal.SIGINT, common.stop)
    try:
        run(args)
    except Exception as error:
        if getattr(args, 'owns_output', False):
            write_json(args.output/'failure.json', {'error': type(error).__name__, 'message': str(error)})
            write_json(args.output/'status.json', {'stage': 'failed', 'flow_started': False,
                       'error': type(error).__name__, 'message': str(error)})
        raise
