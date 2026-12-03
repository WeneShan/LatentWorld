from itertools import product

import numpy as np
import pytest

from latentworld.active_search import (
    _cramers_v, _pair_counts, _posterior, _rollout_costs, permute_marginals_exact, run_search_episode,
)
from latentworld.extended_metrics import encode_digits, sequential_checks_to_find_all


def test_same_sample_shuffle_and_zero_bias_corrected_transfer():
    draws = np.repeat(list(product(range(3), repeat=2)), 5, axis=0)
    original = draws.copy()
    shuf = permute_marginals_exact(draws, np.random.default_rng(5))
    np.testing.assert_array_equal(original, draws)
    np.testing.assert_array_equal(np.sort(shuf, axis=0), np.sort(draws, axis=0))
    assert not np.shares_memory(draws, shuf) and not np.array_equal(shuf, draws)
    for policy in ('active', 'reg_greedy'):
        ep = run_search_episode(draws, [1, 2], 3, np.random.default_rng(1), policy=policy)
        assert ep['post_check1_other_l1_shift'] == 0.


@pytest.mark.parametrize('seed', [2, 19, 23])
def test_raw_matches_legacy_with_depletion_and_ties(seed):
    rng = np.random.default_rng(seed)
    for n in (1, 8, 43):
        q, k = 4, 3
        draws, truth = rng.integers(k, size=(n, q)), rng.integers(k, size=q)
        counts = np.bincount(encode_digits(draws, k), minlength=k**q)
        expected = sequential_checks_to_find_all(counts, truth, q, k, np.random.default_rng(seed))
        ep = run_search_episode(draws, truth, k, np.random.default_rng(seed), policy='raw_greedy')
        assert ep['checks'] == expected
        assert ep['first_hit'] == (truth[ep['first_obj']] == ep['first_alt'])
        for b in (6, 8, 10, 12):
            assert ep[f'found_at_{b}'] == (expected <= b)


def test_active_checks_informative_object_before_independent_likely_hit():
    draws = np.array([[a, a, b] for a in (0, 1) for b in [0]*80 + [1]*20])
    truth = [1, 1, 0]
    greedy = run_search_episode(draws, truth, 2, np.random.default_rng(8), policy='reg_greedy')
    active = run_search_episode(draws, truth, 2, np.random.default_rng(8))
    assert greedy['first_obj'] == 2
    assert active['first_obj'] in (0, 1)
    assert 0.2 < active['post_check1_other_l1_shift'] <= 0.25


def test_vectorized_costs_match_scalar_particle_branches():
    rng = np.random.default_rng(17)
    k, q = 3, 4
    draws = rng.integers(k, size=(32, q))
    draws[:, 2] = draws[:, 0]
    draws[:20, 3] = draws[:20, 2]
    onehot = np.eye(k, dtype='f')[draws]
    initial = onehot.sum(0, dtype=float)
    p0 = (initial + 1/k) / (len(draws) + 1)
    v = _cramers_v(_pair_counts(onehot), initial, len(draws))
    np.testing.assert_allclose(v[0, 2], np.sqrt((2 - 4/31)/2))
    # Object 0 has missed site 1, and object 1 has been found at site 2.
    alive = (draws[:, 0] != 1) & (draws[:, 1] == 2)
    allowed = np.ones((q, k), bool)
    allowed[0, 1] = allowed[1, 2] = False
    found = np.array([False, True, False, False])
    strength = v[:, :2].max(1)
    counts = onehot[alive].sum(0)
    candidates = np.argwhere(allowed & ~found[:, None])
    for kappa in (0., 16.):
        prob = _posterior(counts, allowed, p0, strength, kappa)
        costs = _rollout_costs(candidates, prob, counts, _pair_counts(onehot[alive]), allowed, found,
                               p0, v, strength, kappa)
        for (j, a), cost in zip(candidates, costs):
            expected = 1.
            for hit in (True, False):
                subset = draws[alive & ((draws[:, j] == a) == hit)]
                for i in range(q):
                    if found[i] or (i == j and hit):
                        continue
                    mask = allowed[i].copy()
                    if i == j:
                        mask[a] = False
                    prior = p0[i] * mask
                    if not prior.any():
                        continue
                    prior /= prior.sum()
                    coupling = max(v[i, c] for c in (0, 1, j))
                    posterior = prior
                    if len(subset) and coupling > 1e-6:
                        pseudo = kappa * (1 - coupling) / max(coupling, 1e-4)
                        freq = np.bincount(subset[:, i], minlength=k) * mask
                        posterior = (freq + pseudo * prior) / (freq.sum() + pseudo)
                    checks = np.sort(posterior)[::-1] @ np.arange(1, k + 1)
                    expected += checks * (prob[j, a] if hit else 1 - prob[j, a])
            assert cost == pytest.approx(expected)


def test_empty_branch_and_single_object():
    p0 = np.array([[.1, .7, .2]])
    allowed = np.array([[True, True, False]])
    for strength, counts in [(0., [[17, 0, 0]]), (.9, [[0, 0, 0]])]:
        post = _posterior(np.array(counts), allowed, p0, np.array([strength]), 0.)
        np.testing.assert_allclose(post, [[.125, .875, 0.]])
    for policy in ('raw_greedy', 'reg_greedy', 'active'):
        ep = run_search_episode(np.zeros((5, 1), dtype=int), [1], 2, np.random.default_rng(4), policy=policy)
        assert ep['checks'] == 2 and ep['post_check1_other_l1_shift'] == 0


def test_validation_locks_identical_draws_for_every_kappa(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run_bridge_a_active_search as runner

    ref = (tmp_path / '7' / 'controlled', 0)
    draws = np.array([[0, 0], [1, 1]], dtype=int)
    monkeypatch.setattr(runner, 'households', lambda dataset, split, cfg: [ref[0]] if split == 'val' else None)
    monkeypatch.setattr(runner, 'evaluations', lambda files, cfg: [ref])
    monkeypatch.setattr(runner, 'answer', lambda *args: [0, 0])
    trials = []

    def episode(x, truth, k, rng, *, policy, kappa_0):
        assert x is draws and policy == 'active'
        trials.append((kappa_0, rng.random()))
        return {'checks': 2. + abs(kappa_0 - 8)}

    monkeypatch.setattr(runner, 'v4_samples', lambda *args: [(ref, draws, None, None)])
    monkeypatch.setattr(runner, 'run_search_episode', episode)
    args = SimpleNamespace(run=tmp_path, dataset=tmp_path)
    cfg = dict(candidates_per_object=2, selection_samples=256)
    assert runner.lock_search(args, cfg, None)['kappa_0'] == 8
    assert runner.lock_search(args, cfg, None)['kappa_0'] == 8
    assert [p[0] for p in trials] == [0, 4, 8, 16, 32, 64]
    assert len(set(p[1] for p in trials)) == 1
