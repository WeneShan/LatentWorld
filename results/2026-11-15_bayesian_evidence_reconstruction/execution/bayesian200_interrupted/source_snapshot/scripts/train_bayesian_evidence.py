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


def run(args):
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
        'comparison_mode': args.comparison_mode, 'initialization': 'same seed, fresh evidence encoder/head; frozen topology source',
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'slurm_step_id': os.environ.get('SLURM_STEP_ID')}
    write_json(args.output/'protocol.json', protocol)
    write_json(args.output/'status.json', {'stage': 'preparing', 'flow_started': False})
    common.log(args.output, {'stage': 'started', 'representation': protocol['representation'],
                            'slurm_step_id': protocol['slurm_step_id']})
    traces = common.prepare(args, cfg, base_cfg, relations, codec, device)
    write_json(args.output/'comparison_preflight.json', validate_comparison(args, protocol))
    pool = [row for trace in traces['train'] for row in trace[1:]]
    optimizer = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=cfg['ae_lr'], weight_decay=.01)
    best = float('inf')
    write_json(args.output/'status.json', {'stage': 'codec_training', 'flow_started': False})
    for step in range(1, cfg['ae_updates']+1):
        if common.STOP or time.monotonic()-common.START > args.max_seconds:
            common.save(args.output/'codec_interrupted.pt', {'model': codec.state_dict(), 'update': step-1,
                'optimizer': optimizer.state_dict(), 'protocol': protocol})
            raise TimeoutError('Reconstruction interrupted or budget reached')
        codec.train()
        data = common.make_batch(rng.sample(pool, min(cfg['batch_graphs'], len(pool))), device)
        loss, details = codec.loss(data)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite reconstruction loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            common.log(args.output, {'stage': 'codec_train', 'update': step, 'loss': float(loss.detach()),
                                    'gradient_norm': float(grad), **details})
        if step % cfg['evaluate_every'] == 0 or step == cfg['ae_updates']:
            metrics = common.codec_evaluate(codec, traces['val'], device)
            score = sum(metrics['evidence_log_mae'])/3 + .25*(1-metrics['last_supported_accuracy'])
            common.log(args.output, {'stage': 'codec_val', 'update': step, 'metrics': metrics})
            payload = {'model': codec.state_dict(), 'update': step, 'metrics': metrics,
                       'optimizer': optimizer.state_dict(), 'protocol': protocol}
            common.save(args.output/'codec_last.pt', payload)
            if score < best:
                best = score
                common.save(args.output/'codec_best.pt', payload)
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
    parser.add_argument('--comparison-mode', choices=['matched', 'scaling'], default='matched')
    args = parser.parse_args()
    common.START = time.monotonic()
    signal.signal(signal.SIGTERM, common.stop)
    signal.signal(signal.SIGINT, common.stop)
    try:
        run(args)
    except Exception as error:
        if getattr(args, 'owns_output', False):
            write_json(args.output/'failure.json', {'error': type(error).__name__, 'message': str(error)})
        raise
