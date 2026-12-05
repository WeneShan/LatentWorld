"""Unit tests for Upgrade 3: variable-support HOMER+ models and closed-loop physical search."""
from pathlib import Path
import numpy as np
import pytest
import torch

from latentworld.active_search import _pair_counts, permute_marginals_exact
from latentworld.homer_closed_loop import (
    HomerSelectiveForecaster,
    HomerVanillaForecaster,
    LongitudinalChowLiuForest,
    LongitudinalHMMFilter,
    _cramers_v_variable,
    build_eval_episodes,
    exact_shortest_tour_meters,
    homer_srf_objective,
    homer_vanilla_objective,
    load_homer_household,
    run_furniture_search_episode,
    sample_homer_srf,
    sample_homer_vanilla,
)


def _dummy_variable_k_batch(batch_size=4, q=6, k=4):
    rng = np.random.default_rng(7)
    num_objects, num_recs = 12, 9
    obj_emb = torch.randn(num_objects, 32)
    rec_emb = torch.randn(num_recs, 40)
    k_pattern = np.array([2, 3, 4, 2, 3, 4], dtype=np.int64)
    valid_alt = torch.from_numpy(np.arange(k)[None, :] < k_pattern[:, None]).unsqueeze(0).expand(batch_size, q, k).clone()

    support = torch.zeros((batch_size, q, k), dtype=torch.long)
    targets = torch.zeros((batch_size, q), dtype=torch.long)
    for b in range(batch_size):
        for j in range(q):
            kj = int(k_pattern[j])
            chosen = rng.choice(num_recs, size=kj, replace=False)
            support[b, j, :kj] = torch.from_numpy(chosen)
            support[b, j, kj:] = int(chosen[0])
            targets[b, j] = int(rng.integers(kj))

    events = torch.zeros((batch_size, q, k, 16, 2), dtype=torch.float32)
    valid_steps = torch.ones((batch_size, 16), dtype=torch.bool)
    query = torch.arange(q, dtype=torch.long).unsqueeze(0).expand(batch_size, q).clone()
    tod = torch.tensor([[0.0, 1.0, 0.0, 1.0]] * batch_size, dtype=torch.float32)
    return dict(
        obj_emb=obj_emb,
        rec_emb=rec_emb,
        events=events,
        valid_steps=valid_steps,
        query=query,
        support=support,
        valid_alt=valid_alt,
        tod=tod,
        targets=targets,
    ), k_pattern


def test_variable_support_neural_masking_and_gradients():
    torch.manual_seed(11)
    batch, k_pattern = _dummy_variable_k_batch()

    for alg in ('flow', 'ar'):
        srf = HomerSelectiveForecaster(12, 9, 32, 40, width=32, k=4)
        cond = srf.condition_from_batch(batch)
        assert torch.all(cond[0][~batch['valid_alt']] <= -1e8)
        pair_valid = batch['valid_alt'][:, :, None, :, None] & batch['valid_alt'][:, None, :, None, :]
        assert torch.all(cond[3][~pair_valid] == 0.0)

        loss = homer_srf_objective(srf, cond, batch['targets'], alg, gate_l1=0.02)
        assert torch.isfinite(loss)
        loss.backward()
        for p in srf.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()

        gen = torch.Generator().manual_seed(19)
        draws = sample_homer_srf(srf, cond, 128, alg, generator=gen)
        assert draws.shape == (4, 128, 6)
        for j, kj in enumerate(k_pattern):
            assert ((draws[:, :, j] >= 0) & (draws[:, :, j] < kj)).all()

        van = HomerVanillaForecaster(12, 9, 32, 40, width=32, k=4)
        v_cond = van.condition_from_batch(batch)
        v_loss = homer_vanilla_objective(van, v_cond, batch['targets'], alg)
        assert torch.isfinite(v_loss)
        v_loss.backward()
        v_draws = sample_homer_vanilla(van, v_cond, 128, alg, generator=torch.Generator().manual_seed(23))
        for j, kj in enumerate(k_pattern):
            assert ((v_draws[:, :, j] >= 0) & (v_draws[:, :, j] < kj)).all()


def test_bergsma_cramers_v_small_sample_and_padding():
    # Balanced perfectly coupled binary pair with n=4 in padded k=4 slots must yield exact V == 1.0.
    draws = np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.int64)
    onehot = np.eye(4, dtype=np.float32)[draws]
    counts = onehot.sum(0, dtype=np.float64)
    pairs = _pair_counts(onehot)
    v = _cramers_v_variable(pairs, counts, len(draws))
    assert np.isclose(v[0, 1], 1.0)
    assert v[0, 0] == 0.0


def test_shared_receptacle_simultaneous_discovery_and_oos_fallback():
    support_q = np.array([[0, 1, 0, 0], [0, 1, 0, 0]], dtype=np.int64)
    valid_alt_q = np.array([[True, True, False, False], [True, True, False, False]])
    dist = np.array([
        [0.0, 10.5, 8.0, 5.25],
        [10.5, 0.0, 4.0, 5.25],
        [8.0, 4.0, 0.0, 6.0],
        [5.25, 5.25, 6.0, 0.0],
    ])
    draws = np.zeros((256, 2), dtype=np.int64)
    ep = run_furniture_search_episode(
        draws, np.array([0, 0]), support_q, valid_alt_q, dist, hub_idx=3,
        rng=np.random.default_rng(0), policy='rate_greedy', return_trace=True,
    )
    assert ep['visits'] == 1.0
    assert np.isclose(ep['travel_meters'], 5.25)
    assert len(ep['trace'][0]['found_objects']) == 2

    # Out-of-support truth_slot=-1 without truth_rec must raise; with truth_rec=2 it sweeps cleanly.
    with pytest.raises(ValueError):
        run_furniture_search_episode(draws, np.array([-1, 0]), support_q, valid_alt_q, dist, hub_idx=3,
                                     rng=np.random.default_rng(0))
    ep_oos = run_furniture_search_episode(
        draws, np.array([-1, 0]), support_q, valid_alt_q, dist, hub_idx=3,
        truth_rec=np.array([2, 0]), num_receptacles=3, rng=np.random.default_rng(0),
    )
    assert ep_oos['visits'] == 3.0


def test_cross_furniture_belief_shift_beats_shuffled_control():
    # Storage room: u=0 (4.0m from hub) and u=2 (1.5m from u=0, adjacent shelf!).
    # Active kitchen/dining across the house (10.5m from storage): u=1 and u=3 (1.5m apart).
    support_q = np.array([
        [0, 1, 0, 0],
        [2, 3, 2, 2],
    ], dtype=np.int64)
    valid_alt_q = np.array([
        [True, True, False, False],
        [True, True, False, False],
    ])
    dist = np.array([
        [0.0, 10.5, 1.5, 10.5, 4.0],
        [10.5, 0.0, 10.5, 1.5, 5.5],
        [1.5, 10.5, 0.0, 10.5, 4.5],
        [10.5, 1.5, 10.5, 0.0, 5.5],
        [4.0, 5.5, 4.5, 5.5, 0.0],
    ])
    draws = np.vstack([
        np.zeros((768, 2), dtype=np.int64),
        np.ones((256, 2), dtype=np.int64),
    ])
    shuf = permute_marginals_exact(draws, np.random.default_rng(42))
    truth = np.array([1, 1], dtype=np.int64)

    for pol in ('rate_greedy', 'lookahead'):
        ep_joint = run_furniture_search_episode(
            draws, truth, support_q, valid_alt_q, dist, hub_idx=4,
            rng=np.random.default_rng(7), policy=pol,
        )
        ep_shuf = run_furniture_search_episode(
            shuf, truth, support_q, valid_alt_q, dist, hub_idx=4,
            rng=np.random.default_rng(7), policy=pol,
        )
        assert ep_joint['post_visit1_untouched_l1_shift'] > 0.65
        assert ep_shuf['post_visit1_untouched_l1_shift'] < 0.05
        assert ep_joint['visits'] == 3.0
        assert ep_shuf['visits'] == 4.0
        assert ep_joint['travel_meters'] < ep_shuf['travel_meters'] - 1.0


def _resolve_homer_root():
    import os
    candidates = []
    if os.environ.get('LATENTWORLD_HOMER_ROOT'):
        candidates.append(Path(os.environ['LATENTWORLD_HOMER_ROOT']))
    candidates.extend([
        Path('/gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS'),
        Path('/gpfs/work/cpt/haoranzheng23/dataset/HOMER_PLUS'),
    ])
    for cand in candidates:
        try:
            if (cand / 'HouseholdA').is_dir():
                return cand
        except OSError:
            continue
    return None


_HOMER_ROOT = _resolve_homer_root()


@pytest.mark.skipif(_HOMER_ROOT is None, reason='HOMER+ dataset not locally mounted')
def test_homer_floorplan_zero_truth_leakage_and_classical_baselines():
    data = load_homer_household(_HOMER_ROOT, 'HouseholdA', train_days=20)
    dist = data['floorplan']['dist']
    n_s = data['num_receptacles']
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0.0)
    # Distinct physical receptacles must sit at strictly positive floorplan distance.
    assert (dist[:n_s, :n_s] + np.eye(n_s) > 0.0).all()
    assert (dist[:, :, None] <= dist[:, None, :] + dist[None, :, :] + 1e-9).all()

    # Modifying held-out test answers MUST NOT alter which evaluation episodes are constructed!
    eps_before = build_eval_episodes(data, 'test', per_day_per_family=2, seed=99)
    orig_slot = data['splits']['test']['slot'].copy()
    data['splits']['test']['slot'][:] = 0
    eps_after = build_eval_episodes(data, 'test', per_day_per_family=2, seed=99)
    data['splits']['test']['slot'][:] = orig_slot
    assert len(eps_before) == len(eps_after) == 60
    for a, b in zip(eps_before, eps_after):
        assert a['day'] == b['day'] and a['step'] == b['step'] and a['family'] == b['family']
        assert len(set(a['query'].tolist())) == 6
        np.testing.assert_array_equal(a['query'], b['query'])

    query = np.arange(6, dtype=np.int64)
    hmm = LongitudinalHMMFilter(data)
    cl = LongitudinalChowLiuForest(data, hmm)
    hist0 = data['splits']['val']['history'][0].copy()
    # Force an exact sighting at slot 0 for query[0] at step 30 -> Chow-Liu must NEVER sample slot >= 1!
    hist0[30, query[0], :, 0] = 0.0
    hist0[30, query[0], :, 1] = 0.0
    hist0[30, query[0], 0, :] = 1.0
    for model in (hmm, cl):
        draws = model.sample(hist0, query, 30, samples=128, rng=np.random.default_rng(3))
        assert (draws[:, 0] == 0).all()
        for jj, obj in enumerate(query):
            kj = int(data['k_counts'][obj])
            assert ((draws[:, jj] >= 0) & (draws[:, jj] < kj)).all()

    opt = exact_shortest_tour_meters(dist, data['floorplan']['hub_idx'], data['support'][query, 0])
    assert opt > 0.0
