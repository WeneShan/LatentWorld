#!/usr/bin/env python3
"""Small CPU mechanism checks of downloaded official modules, NOT SGM training.

No model weights or project training path are modified. Source copies and their
licenses live in the independent review run directory and are hash-recorded.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    root = args.run / 'source'
    ba_path = root / 'boschresearch/bayesian-context-aggregation/bayesian_aggregation/bayesian_aggregation/aggregator.py'
    # Execute the two unmodified, dependency-free official aggregator class ASTs.
    # The other class in that file needs the repo's MLP and is not part of this probe.
    parsed = ast.parse(ba_path.read_text())
    selected = [x for x in parsed.body if isinstance(x, ast.ClassDef)
                and x.name in ('BayesianAggregator', 'MeanAggregator')]
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ba_path), 'exec'), namespace)
    BA, MA = namespace['BayesianAggregator'], namespace['MeanAggregator']
    ba = BA(d_z=1, init_data=(1., 1.))
    ba.set_device(torch.device('cpu'))
    repeats = []
    for n in (1, 2, 5, 10):
        ba.reset(1)
        ba.update((torch.ones(1, n, 1), torch.ones(1, n, 1)))
        mu, var = ba.last_latent_state
        ma = MA(d_lo=1, init_data=(0., 0.))
        ma.set_device(torch.device('cpu'))
        ma.reset(1)
        ma.update((torch.ones(1, n, 1),))
        repeats.append({'n': n, 'ba_mean': mu.item(), 'ba_variance': var.item(),
                        'ba_precision': (1/var).item(), 'ma_latent_mean': ma.last_latent_state[0].item()})
        assert torch.allclose(mu, torch.ones_like(mu))
        assert abs(var.item()-1/(1+n)) < 1e-6

    # Batch/stream equivalence and an order-collision limitation with no time input.
    observations = torch.tensor([[[1.], [-1.], [2.]]])
    variances = torch.tensor([[[1.], [2.], [.5]]])
    ba.reset(1)
    ba.update((observations, variances))
    batch = ba.last_latent_state
    ba.reset(1)
    for i in range(3):
        ba.update_seq((observations[:, i], variances[:, i]))
    streaming = ba.last_latent_state
    stream_error = max((a-b).abs().max().item() for a, b in zip(batch, streaming))
    assert stream_error < 1e-6
    orders = []
    for sequence in ([1., -1.], [-1., 1.]):
        ba.reset(1)
        ba.update((torch.tensor(sequence).reshape(1, 2, 1), torch.ones(1, 2, 1)))
        orders.append({'events': sequence, 'mean': ba.last_latent_state[0].item(),
                       'variance': ba.last_latent_state[1].item()})
    assert abs(orders[0]['mean']-orders[1]['mean']) < 1e-6
    assert abs(orders[0]['variance']-orders[1]['variance']) < 1e-6

    tgn_path = root/'twitter-research/tgn/modules/message_aggregator.py'
    tgn = load_file('official_tgn_aggregator', tgn_path)
    tgn_results = {}
    for name in ('LastMessageAggregator', 'MeanMessageAggregator'):
        agg = getattr(tgn, name)(torch.device('cpu'))
        values = []
        for n in (1, 10):
            messages = {0: [(torch.tensor([1., 2.]), torch.tensor(float(i == n-1))) for i in range(n)]}
            _, message, timestamp = agg.aggregate(np.array([0]), messages)
            values.append({'n': n, 'message': message.tolist(), 'last_timestamp': timestamp.tolist()})
        assert values[0]['message'] == values[1]['message']
        assert values[0]['last_timestamp'] == values[1]['last_timestamp']
        tgn_results[name] = values

    rkn_root = root/'ALRhub/rkn_share'
    sys.path.insert(0, str(rkn_root))
    rkn = load_file('official_rkn_cell', rkn_root/'rkn_cell/RKNCell.py')
    cfg = rkn.RKNCell.get_default_config()
    cfg.bandwidth = 0
    cfg.num_basis = 1
    cfg.never_invalid = False
    cell = rkn.RKNCell(1, cfg)
    prior = torch.zeros(1, 2)
    cov = [torch.ones(1, 1), torch.ones(1, 1), torch.zeros(1, 1)]
    obs = torch.ones(1, 1)
    gains = []
    for variance in (.1, 10.):
        mean, posterior_cov = cell._update(prior, cov, obs, torch.full_like(obs, variance))
        gains.append({'observation_variance': variance, 'posterior_observed_mean': mean[0, 0].item(),
                      'posterior_observed_variance': posterior_cov[0].item()})
    absent_mean, absent_cov = cell._masked_update(prior, cov, obs, torch.ones_like(obs), torch.tensor([False]))
    assert torch.equal(absent_mean, prior)
    assert all(torch.equal(a, b) for a, b in zip(absent_cov, cov))
    assert gains[0]['posterior_observed_mean'] > gains[1]['posterior_observed_mean']

    # Persistence round-trip includes sufficient statistics, not only a sample z.
    state_path = args.run/'toy_ba_state.pt'
    torch.save({'mean': batch[0], 'variance': batch[1]}, state_path)
    loaded = torch.load(state_path, weights_only=True)
    assert torch.equal(loaded['mean'], batch[0]) and torch.equal(loaded['variance'], batch[1])
    results = {
        'scope': 'CPU algebra/module checks, synthetic encoded observations; no SGM training or accuracy claim',
        'bayesian_repeat_evidence': repeats,
        'bayesian_stream_batch_max_error': stream_error,
        'bayesian_opposite_order_collision_without_time_features': orders,
        'tgn_batch_aggregation_repeat_collision': tgn_results,
        'rkn_observation_reliability': gains,
        'rkn_missing_observation_preserves_prior_at_update': True,
        'saved_mean_variance_roundtrip_exact': True,
        'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in root.rglob('*.py')},
        'limitations': [
            'TGN probe tests its batch aggregator, not the entire recurrent TGN.',
            'BA precision is not an exact per-relation count for learned unequal observation variances.',
            'BA is order-invariant with fixed encoded inputs; last-state/age need explicit time/recency encoding.',
            'RKN masked update skips correction; its later prediction can still evolve mean/covariance.',
            'None of these checks demonstrates learned graph evidence reconstruction or calibrated probabilities.'
        ]
    }
    (args.run/'mechanism_probe.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
