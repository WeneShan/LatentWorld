"""Preflight for the proposed observed/prior gradient-conflict experiment.

The current category-prior path in ``observed_factorial.factor_logits`` uses
deterministic simulator-derived prior scores.  It keeps a zero-valued link to
the memory tensor only to preserve the autograd contract, so its parameter
gradient is expected to be exactly zero.  This audit checks that fact on the
fixed mixed split before any G1--G4 branch intervention is attempted.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .d1_reproduction import _mixed_indices
from .observed_factorial import FactorTeacher, ObservedCorpus, factor_logits, listwise_loss
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


GROUP_PREFIXES = {
    'representation': ('reader.projector.',),
    'selector': ('reader.selector_pointer.object.',
                 'reader.selector_pointer.object_extra.',
                 'reader.selector_pointer.object_scale',
                 'reader.selector_pointer.recency_scale'),
    'value_bridge': ('reader.value_bridge.',),
    'candidate_projector': ('reader.query_projector.',),
    'pointer_scale': ('reader.pointer_scale',),
}


def _group_names(model):
    names = [n for n, _ in model.named_parameters()]
    return {group: [n for n in names if any(n.startswith(p) for p in prefixes)]
            for group, prefixes in GROUP_PREFIXES.items()}


def _loss(model, corpus, index, seed):
    logits, meta, _ = factor_logits(model, corpus, index, rename=True,
                                    permutation=True, seed=seed)
    positives = torch.tensor([[c in meta['positives'] for c in meta['candidates']]],
                             dtype=torch.bool, device=logits.device)
    return listwise_loss(logits[None], positives, torch.ones_like(positives)), meta


def _gradient_summary(model, corpus, indices, seed):
    names = dict(model.named_parameters())
    groups = _group_names(model)
    active = [(name, parameter) for name, parameter in model.named_parameters()
              if parameter.requires_grad]
    sums = {group: None for group in groups}
    losses = []
    sources = []
    for offset, index in enumerate(indices):
        loss, meta = _loss(model, corpus, index, seed + offset)
        grads = torch.autograd.grad(loss, tuple(parameter for _, parameter in active),
                                    allow_unused=True)
        by_name = {name: grad for (name, _), grad in zip(active, grads)}
        losses.append(float(loss.detach()))
        sources.append(meta['source'])
        for group, group_names in groups.items():
            # Keep a fixed coordinate layout even when a branch does not use a
            # parameter.  Unused parameters contribute an explicit zero row.
            pieces = []
            for name in group_names:
                parameter = names[name]
                grad = by_name.get(name)
                pieces.append((torch.zeros_like(parameter) if grad is None else grad)
                              .detach().flatten())
            if pieces:
                vector = torch.cat(pieces).float().cpu()
                sums[group] = vector if sums[group] is None else sums[group] + vector
    count = max(1, len(indices))
    return {group: (None if value is None else value / count)
            for group, value in sums.items()}, dict(count=len(indices),
            mean_loss=sum(losses) / count, sources={s: sources.count(s) for s in set(sources)})


def _compare(observed, prior):
    result = {}
    all_prior_zero = True
    for group in GROUP_PREFIXES:
        go, gp = observed.get(group), prior.get(group)
        no = None if go is None else float(go.norm())
        np = None if gp is None else float(gp.norm())
        cosine = None
        if gp is not None and go is not None and np > 1e-12 and no > 1e-12:
            cosine = float(torch.dot(go, gp) / (go.norm() * gp.norm()))
        if np is not None and np > 1e-12:
            all_prior_zero = False
        result[group] = dict(observed_norm=no, prior_norm=np, cosine=cosine,
                             prior_nonzero=bool(np is not None and np > 1e-12))
    result['all_prior_gradients_zero'] = all_prior_zero
    return result


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing prior-gradient audit run: ' + str(run))
    run.mkdir(parents=True)
    train = LoadedTrajectories(dataset, 'train')
    val = LoadedTrajectories(dataset, 'val')
    prior = fit_prior(train)
    write_json(run / 'config.json', cfg)
    write_json(run / 'prior.json', prior)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
        dataset_id=digest(train.manifest), stages=('preflight',), test_accessed=False,
        bottleneck_used=False, flow_started=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    (run / 'logs').mkdir()
    return dict(status='initialized', run=str(run), train_scenes=len(train),
                validation_scenes=len(val))


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder
    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if spec['test_accessed'] or spec['bottleneck_used'] or spec['flow_started']:
        raise ValueError('Prior-gradient audit scope was changed')
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), prior)
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), prior)
    indices_file = read_json(cfg['indices_checkpoint'])
    mixed_train = indices_file['mixed_train']
    mixed_val = indices_file['mixed_val']
    observed = [i for i in mixed_train if train.examples[i]['rule']['source'] == 'last_observed']
    prior_only = [i for i in mixed_train if train.examples[i]['rule']['source'] == 'category_prior']
    observed = observed[:cfg['probe_samples']]
    prior_only = prior_only[:cfg['probe_samples']]
    write_json(run / 'indices.json', dict(observed=observed, prior=prior_only,
                                           source=cfg['indices_checkpoint'], test_accessed=False))

    checkpoints = [('random_initialization', None), ('e3_mixed_bridge', cfg['e3_checkpoint'])]
    reports = []
    for name, checkpoint in checkpoints:
        seed_all(cfg['seed'] + (0 if checkpoint is None else 17))
        model = FactorTeacher(cfg, encoder, 'old', 'old', bridge=True).to(device)
        if checkpoint:
            payload = torch.load(checkpoint, map_location='cpu')
            model.load_state_dict(payload['model'], strict=True)
        og, om = _gradient_summary(model, train, observed, cfg['seed'] + 100)
        pg, pm = _gradient_summary(model, train, prior_only, cfg['seed'] + 200)
        reports.append(dict(checkpoint=name, observed=om, prior=pm,
                            groups=_compare(og, pg), test_accessed=False,
                            bottleneck_used=False, flow_started=False))
        del model
        torch.cuda.empty_cache()
    prior_zero = all(r['groups']['all_prior_gradients_zero'] for r in reports)
    historical = read_json(cfg['historical_e3_evaluation'])
    result = dict(status='precondition_failed' if prior_zero else 'ready_for_matrix',
                  prior_branch_differentiable=not prior_zero,
                  reports=reports,
                  historical_e3=dict(val_all=historical['val']['rule_agreement'],
                                     val_observed=historical['val']['sources']['last_observed'],
                                     post_bridge=historical['probes']['val']['bridge_reference']['post_bridge_accuracy']),
                  next_step=('Implement a differentiable learned prior head before G1-G4.'
                             if prior_zero else 'Proceed with G0-G4 gradient-conflict matrix.'),
                  allocation=allocation, test_accessed=False, bottleneck_used=False,
                  flow_started=False)
    write_json(run / 'summary.json', result)
    lines = ['# Prior Gradient Audit', '',
             'This is a precondition check for the proposed G0--G4 matrix. '
             'It uses mixed observed/prior prefixes but does not train, read test, '
             'use simulator truth, Bottleneck, or Flow.', '',
             '| Checkpoint | Group | Observed grad norm | Prior grad norm | Cosine | Prior nonzero |',
             '|---|---|---:|---:|---:|---|']
    for report in reports:
        for group, values in report['groups'].items():
            if group == 'all_prior_gradients_zero':
                continue
            fmt = lambda x: '—' if x is None else f'{x:.6g}'
            lines.append(f"| {report['checkpoint']} | {group} | {fmt(values['observed_norm'])} | "
                         f"{fmt(values['prior_norm'])} | {fmt(values['cosine'])} | {values['prior_nonzero']} |")
    lines += ['', f"Historical E3: val all={100*result['historical_e3']['val_all']:.2f}%, "
              f"observed={100*result['historical_e3']['val_observed']:.2f}%, "
              f"post-bridge={100*result['historical_e3']['post_bridge']:.2f}%.", '',
              f"Precondition result: **{result['status']}**.",
              '', result['next_step']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/prior_gradient_audit.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset))
    else:
        run_pipeline(args.run)


if __name__ == '__main__':
    main()
