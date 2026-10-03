"""Tiny overfit ladder for the complete hard-route P4 Direct path.

This is a path sanity check, not a benchmark.  It uses the exact
``HardRouteTeacher -> real_records -> TemporalReader`` forward path and the
same listwise rule loss as ``hardroute_training``.  Fresh models are trained
independently on one, eight, and all selected observed examples.  If one
example cannot be overfit, the failure is in the computation graph or target
mapping and additional data/updates are not informative.

Only prefix-derived observed examples are included in the ladder.  No
simulator truth, test split, Bottleneck, or Flow is accessed.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .hardroute_model import HardRouteTeacher
from .model import TextEncoder
from .reference_data import ReferenceCorpus
from .reference_metrics import direct_logits, evaluate, summary
from .reference_model import listwise_loss
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


def _fixed_subset(count, size, seed):
    return sorted(random.Random(seed).sample(range(count), min(count, size)))


def _is_observed(model, corpus, index, seed, augment):
    """Use the model's prefix-derived route, never the rule source label."""
    # The route is set by HardRouteTeacher.forward and consumed by the Reader.
    direct_logits(model, corpus, [index], rename=augment, permutation=augment,
                  seed=seed)
    return getattr(model.reader, 'last_route', None) == 'observed'


def _step(model, corpus, index, seed, augment):
    rows = direct_logits(model, corpus, [index], rename=augment, permutation=augment,
                         seed=seed)
    logits, meta = rows[0]
    positive = torch.tensor(
        [[candidate in meta['positives'] for candidate in meta['candidates']]],
        dtype=torch.bool, device=logits.device)
    valid = torch.ones_like(positive)
    loss = listwise_loss(logits.view(1, -1), positive, valid)
    return loss, meta


@torch.no_grad()
def _ladder_eval(model, corpus, indices, deadline=None, augment=False):
    rows = evaluate(model, corpus, indices, rename=augment, permutation=augment,
                    seed=1701, deadline=deadline)
    return summary(rows)


def run_ladder(run, cfg, dataset, updates=1000, augment=False):
    """Run the 1/8/64 observed overfit ladder on one GPU allocation."""
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    seed_all(int(cfg['seed']))
    train_data = LoadedTrajectories(dataset, 'train')
    val_data = LoadedTrajectories(dataset, 'val')
    if len(train_data) != 100 or len(val_data) != 20:
        raise ValueError('P4 overfit ladder requires 100 train / 20 val scenes')
    prior = fit_prior(train_data)
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    train = ReferenceCorpus(train_data, prior, cfg, 'p4_direct', encoder)
    val = ReferenceCorpus(val_data, prior, cfg, 'p4_direct', encoder)

    # Match the hard-route tiny selection exactly, then retain only examples
    # whose prefix actually contains the queried object.
    selected = _fixed_subset(len(train), cfg['tiny_queries'], cfg['seed'] + 701)
    probe = HardRouteTeacher(cfg['direct_config'], encoder, prior).to(device)
    observed = [i for i in selected if _is_observed(probe, train, i, 991 + i, augment)]
    del probe
    torch.cuda.empty_cache()
    if not observed:
        raise RuntimeError('The fixed tiny subset contains no observed queries')

    results = []
    deadline = time.time() + float(cfg.get('ladder_minutes', 45)) * 60.
    for size in (1, 8, 64):
        if time.time() >= deadline:
            raise TimeoutError('P4 overfit ladder allocation deadline')
        subset = observed[:min(size, len(observed))]
        stage = run / f'n{size}'
        stage.mkdir(parents=True, exist_ok=True)
        seed_all(int(cfg['seed']) + size)
        model = HardRouteTeacher(cfg['direct_config'], encoder, prior).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg['direct_lr'], weight_decay=1e-4)
        rng = random.Random(int(cfg['seed']) + 12000 + size)
        history = []
        model.train()
        for step in range(1, updates + 1):
            index = subset[rng.randrange(len(subset))]
            loss, meta = _step(model, train, index, rng.randrange(2 ** 31), augment)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at n={size}, step={step}')
            route = getattr(model.reader, 'last_route', None)
            if route != 'observed':
                raise RuntimeError(f'Overfit sample unexpectedly routed to {route!r}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'],
                                                  error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == updates:
                row = dict(step=step, index=index, loss=float(loss.detach()),
                           grad_norm=float(norm), route=route)
                history.append(row)
                print('P4 OVERFIT', size, row, flush=True)
        normal = _ladder_eval(model, train, subset, augment=False)
        changed = _ladder_eval(model, train, subset, augment=True)
        # Evaluate the full fixed observed tiny pool as a transfer check. This
        # does not affect optimization and makes n=1/8 failures explicit.
        pool = _ladder_eval(model, train, observed, augment=False)
        payload = dict(stage=f'n{size}', subset=subset, updates=updates,
                       train_rule=normal['rule_agreement'],
                       subset_eval=normal, augmented_eval=changed, observed_pool=pool,
                       history=history, test_accessed=False, bottleneck_used=False,
                       flow_started=False)
        torch.save(dict(stage=f'n{size}', config=cfg, model=model.state_dict(),
                        test_accessed=False, bottleneck_used=False, flow_started=False),
                   stage / 'checkpoint.pt')
        write_json(stage / 'evaluation.json', payload)
        results.append(payload)
        del model
        torch.cuda.empty_cache()

    report = dict(status='completed', selected=selected, observed=observed,
                  observed_count=len(observed), augment=augment, updates=updates,
                  stages=results, test_accessed=False, bottleneck_used=False,
                  flow_started=False, dataset_id=digest(train_data.manifest),
                  prior_id=digest(prior))
    write_json(run / 'summary.json', report)
    lines = ['# Complete P4 Direct Overfit Ladder', '',
             'Exact HardRouteTeacher/TemporalReader path; observed rule imitation only.',
             'No test, simulator truth, Bottleneck, or Flow.', '',
             '| Stage | Subset | Updates | Subset rule | Observed pool rule | Augmented subset |',
             '|---|---:|---:|---:|---:|---:|']
    for result in results:
        lines.append(f"| {result['stage']} | {len(result['subset'])} | {result['updates']} | "
                     f"{result['subset_eval']['rule_agreement']:.4f} | "
                     f"{result['observed_pool']['rule_agreement']:.4f} | "
                     f"{result['augmented_eval']['rule_agreement']:.4f} |")
    lines += ['', 'The subset is drawn from the fixed 64-query hard-route tiny pool and '
              'filtered using the prefix-derived observed route. A failure at n=1 '
              'indicates a path/target/gradient issue rather than insufficient data.']
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    return report


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / 'config.json', cfg)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
                                     test_accessed=False, bottleneck_used=False,
                                     flow_started=False))
    return dict(status='initialized', run=str(run))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/corrected_hardroute_direct.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--augment', action='store_true',
                        help='Use the P4 training rename/permutation augmentation')
    args = parser.parse_args()
    cfg = read_json(args.config)
    if args.mode == 'initialize':
        print(initialize(args.run, cfg, args.dataset))
        return
    spec = read_json(Path(args.run) / 'run.json') if (Path(args.run) / 'run.json').exists() else {}
    cfg = spec.get('config', cfg)
    run_ladder(args.run, cfg, spec.get('dataset', args.dataset), args.updates, args.augment)


if __name__ == '__main__':
    main()
