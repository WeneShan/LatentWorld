"""D1 reproduction decomposition after the observed-path factorial.

E0 is the successful old/old observed-only pointer control.  E1 and E3 add
the prefix-derived hard prior branch, E2 and E3 add the exact old D1 value
bridge, and E4 additionally restores the old 200-update sampler/validation
recipe.  No learned fallback, hidden truth, historical task, bottleneck or
Flow is used.
"""

import argparse
import random
import time
from pathlib import Path

import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .observed_factorial import (FactorTeacher, ObservedCorpus, STAGES as _FACTOR_STAGES,
                                 _balanced_observed, train_stage)
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = ('e0_control', 'e1_mixed', 'e2_bridge', 'e3_mixed_bridge', 'e4_exact_d1')


def _mixed_indices(corpus, size, seed):
    """The original D1 tiny sampler: uniform over every prefix, not observed-only."""
    return sorted(random.Random(seed).sample(range(len(corpus.examples)), size))


def _stage_spec(stage):
    if stage == 'e0_control':
        return 'old', 'old', False, False, 'factor', None
    if stage == 'e1_mixed':
        return 'old', 'old', False, True, 'factor', None
    if stage == 'e2_bridge':
        return 'old', 'old', True, False, 'factor', None
    if stage == 'e3_mixed_bridge':
        return 'old', 'old', True, True, 'factor', None
    if stage == 'e4_exact_d1':
        return 'old', 'old', True, True, 'd1_exact', 200
    raise ValueError('Unknown D1 reproduction stage: ' + stage)


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing D1 decomposition run: ' + str(run))
    run.mkdir(parents=True)
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    if len(train) != cfg['train_scenes'] or len(val) != cfg['validation_scenes']:
        raise ValueError('Unexpected train/validation scene count')
    prior = fit_prior(train)
    write_json(run / 'config.json', cfg)
    write_json(run / 'prior.json', prior)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
        dataset_id=digest(train.manifest), prior_id=digest(prior), stages=STAGES,
        test_accessed=False, bottleneck_used=False, flow_started=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    (run / 'logs').mkdir()
    return dict(status='initialized', run=str(run), train_scenes=len(train), val_scenes=len(val))


def write_report(run, results):
    lines = ['# D1 reproduction decomposition', '',
             '100 train / 20 validation scenes; rule imitation only; hard observed/prior routing; '
             'no test, simulator truth, FactReader, TemporalReader, Bottleneck or Flow.', '',
             '| Stage | Added condition | Val all | Val observed | Moved | Post-bridge | Gate |',
             '|---|---|---:|---:|---:|---:|---|']
    for result in results:
        stage = result['stage']
        mixed = stage in ('e1_mixed', 'e3_mixed_bridge', 'e4_exact_d1')
        bridge = result['probes']['val']['bridge_reference']
        post_bridge = '—' if bridge is None else f"{100 * bridge['post_bridge_accuracy']:.2f}%"
        condition = ('mixed + ' if mixed else '') + ('old value bridge' if bridge is not None else 'pointer head')
        lines.append(f"| {stage} | {condition} | "
                     f"{100 * result['val']['rule_agreement']:.2f}% | "
                     f"{100 * (result['val']['sources']['last_observed'] or 0):.2f}% | "
                     f"{100 * (result['val']['groups'].get('moved') or 0):.2f}% | "
                     f"{post_bridge} | "
                     f"{'PASS' if result['val']['rule_agreement'] >= 0.95 else 'FAIL'} |")
    lines += ['', 'E0 is the old/old observed-only control. E1/E3 use the exact prefix-derived hard route; prior logits are deterministic and are not a learned target.',
              'The post-bridge probe compares the original D1 memory value projection plus query FeatureProjector against candidate scores.',
              'All missing downstream stages are intentional; this experiment never authorizes Bottleneck or Flow.']
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder
    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), prior)
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), prior)
    observed_train = _balanced_observed(train, cfg['tiny_queries'], cfg['seed'] + 701)
    observed_val = _balanced_observed(val, cfg['tiny_queries'], cfg['seed'] + 1701)
    mixed_train = _mixed_indices(train, cfg['tiny_queries'], cfg['seed'] + 701)
    mixed_val = _mixed_indices(val, cfg['tiny_queries'], cfg['seed'] + 1701)
    write_json(run / 'indices.json', dict(observed_train=observed_train, observed_val=observed_val,
        mixed_train=mixed_train, mixed_val=mixed_val,
        train_mixed_sources={name: sum(train.examples[i]['rule']['source'] == name for i in mixed_train)
                             for name in ('last_observed', 'category_prior')},
        val_mixed_sources={name: sum(val.examples[i]['rule']['source'] == name for i in mixed_val)
                           for name in ('last_observed', 'category_prior')}))
    results = []
    for stage in STAGES:
        seed_all(cfg['seed'])
        representation, selector, bridge, mixed, recipe, updates = _stage_spec(stage)
        model = FactorTeacher(cfg, encoder, representation, selector, bridge=bridge).to(device)
        train_indices = mixed_train if mixed else observed_train
        val_indices = mixed_val if mixed else observed_val
        result = train_stage(model, train, val, train_indices, val_indices, cfg, stage,
                             run / stage, device, recipe=recipe, updates=updates)
        results.append(result)
        del model
        torch.cuda.empty_cache()
    write_json(run / 'summary.json', dict(status='completed', stages=results,
                                          allocation=allocation, test_accessed=False,
                                          bottleneck_used=False, flow_started=False))
    write_report(run, results)
    return dict(status='completed', stages=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/d1_reproduction.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset))
    else:
        result = run_pipeline(args.run)
        if result['status'] != 'completed':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
