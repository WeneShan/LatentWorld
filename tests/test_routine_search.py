import numpy as np
import pytest
import torch

from latentworld.household_routines import HouseholdRoutines, training_marginals
from latentworld.routine_flow import RoutineForecaster, objective, sample
from latentworld.routine_pair_flow import (PairRoutineForecaster, pack_pairs, pair_objects,
                                         pair_objective, sample_pairs, sample_sparse_pairs, sparse_contexts, unpack_pairs)
from latentworld.routine_metrics import optimal_success, score, shuffle_objects
from latentworld.routine_data import pair_inspection_counts, public_batch, teacher
from latentworld.routine_lag_pairs import LaggedPairForecaster, lag_features


def test_public_support_matches_and_the_private_joint_motion_differs():
    groups = np.arange(32).reshape(8, 4)
    random = [np.random.default_rng(51), np.random.default_rng(51)]
    linked, independent = [HouseholdRoutines(groups, 16, family, rng)
                           for family, rng in zip(('linked', 'independent'), random)]
    assert np.array_equal(linked.support, independent.support)
    assert np.array_equal(linked.locations(), independent.locations())
    assert all(np.unique(linked.support[g]).size == 8 for g in groups)
    partial_flip = False
    for _ in range(30):
        for i, dynamics in enumerate((linked, independent)):
            previous = dynamics.bits.copy()
            locations = dynamics.advance(random[i], 1.)
            assert np.bincount(locations).max() <= 4
            changes = (previous != dynamics.bits)[groups]
            if i == 0:
                assert (changes == changes[:, :1]).all()
            else:
                partial_flip |= not (changes == changes[:, :1]).all()
    assert partial_flip


def test_teacher_only_uses_observations_and_redraw_schedule(tmp_path):
    h = np.zeros((4, 1, 2, 2), dtype=np.uint8)
    h[0, 0, 0] = [1, 1]
    h[2, 0, 0] = [1, 0]
    p = training_marginals(h, [False, False, False, True], .2)
    np.testing.assert_allclose(p[:, 0, 0], [.9, .82, .1, .5], atol=1e-6)
    with pytest.raises(ValueError, match='training households'):
        teacher(tmp_path/'test'/'1'/'controlled', .2)


def test_matched_marginals_and_exact_search_decision():
    x = np.repeat([[0, 0, 1, 1], [1, 1, 0, 0]], 512, axis=0)
    z = shuffle_objects(x, np.random.default_rng(24))
    np.testing.assert_array_equal(x.sum(0), z.sum(0))
    assert score(x, x[0])['found4'] == .5
    independent = np.tile(np.asarray(list(np.ndindex(2, 2, 2, 2))), (64, 1))
    budgets = [4, 5, 6, 7]
    observed = score(independent, x[0])
    assert [observed['found'+str(b)] for b in budgets] == [1/16, 1/8, 1/4, 1/2]
    p = np.zeros(16)
    p[[0,15]] = .5
    assert list(optimal_success(p).values()) == [.5] * 4


def test_model_has_no_teacher_input_and_is_invariant_to_public_alternative_names():
    torch.manual_seed(17)
    m = RoutineForecaster(16, 4, node_dim=6)
    objects, sites = torch.randn(2, 4, 6), torch.randn(2, 8, 6)
    h = torch.rand(2, 4, 2, 8)
    support = torch.arange(8).reshape(1, 4, 2).expand(2, -1, -1)
    query = torch.arange(4).repeat(2, 1)
    resets = torch.tensor([0., 1.])
    cond = m.condition(m.encode(objects, sites, h, support), query, resets)
    renamed = m.condition(m.encode(objects, sites, h.flip([2]), support.flip([2])), query, resets)
    x = torch.tensor([[0, 2, 1, 2], [2, 2, 2, 2]])
    t = torch.tensor([.6, .0])
    torch.testing.assert_close(m(cond, x, t), m(renamed, torch.where(x == 2, 2, 1-x), t).flip([-1]))
    y = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    soft = torch.tensor([.75, .25]).expand(2, 4, 2)
    objective(m, cond, y, soft, 'flow', .5).backward()
    assert torch.isfinite(m.events[0].weight.grad).all() and m.events[0].weight.grad.norm() > 0
    draws = sample(m, cond, 32, 'flow')
    assert draws.shape == (2, 32, 4) and np.isin(draws, (0, 1)).all()


def test_pair_endpoints_respect_object_and_alternative_names_and_can_express_dependence():
    torch.manual_seed(27)
    model = PairRoutineForecaster(16, 4, node_dim=6)
    objects, sites = torch.randn(3, 4, 6), torch.randn(3, 8, 6)
    history = torch.randint(2, (3, 4, 2, 8)).float()
    history[..., 1::2] *= history[..., ::2]
    support = torch.arange(8).reshape(1, 4, 2).expand(3, -1, -1)
    query = torch.arange(4).expand(3, -1)
    reset, t = torch.ones(3), torch.tensor([.1, .3, .8])
    public = model.encode(objects, sites, history, support)
    cond = model.condition(public, query, reset)
    order = torch.tensor([[2, 0, 3, 1], [1, 0, 2, 3], [3, 2, 1, 0]])
    for actual, expected in zip(model.condition(public, order, reset), pair_objects(cond, order)):
        torch.testing.assert_close(actual, expected)
    x = torch.tensor([[4, 4], [1, 4], [4, 2]])
    logits = model(cond, x, t).unflatten(-1, (2, 2))
    # Flip only the first item of each pair. The corresponding joint score axis must flip.
    renamed_history, renamed_support = history.clone(), support.clone()
    renamed_history[:, ::2] = history[:, ::2].flip([2])
    renamed_support[:, ::2] = support[:, ::2].flip([2])
    renamed = model.condition(model.encode(objects, sites, renamed_history, renamed_support), query, reset)
    renamed_x = torch.where(x == 4, 4, x ^ 2)
    torch.testing.assert_close(logits, model(renamed, renamed_x, t).unflatten(-1, (2, 2)).flip([-2]))
    first = logits[0, 0]
    assert (first[0, 0] + first[1, 1] - first[1, 0] - first[0, 1]).abs() > 1e-6
    assert torch.equal(pack_pairs(unpack_pairs(x.clamp_max(3))), x.clamp_max(3))
    assert torch.equal(unpack_pairs(x)[0], torch.full((4,), 2))
    y = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    soft = torch.full((3, 4, 2), .5)
    for method in ('flow', 'ar'):
        cond = model.condition(model.encode(objects, sites, history, support), query, reset)
        model.zero_grad()
        pair_objective(model, cond, y, soft, method, .5).backward()
        grad = model.pair_score[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
        samples = sample_pairs(model, cond, 131, method)
        assert samples.shape == (3, 131, 4) and np.isin(samples, (0, 1)).all()


def test_pair_sampling_restores_query_order_before_search():
    # With deterministic marginals, every random grouping must return the same plan.
    truth = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 0]])
    unary = 100 * torch.nn.functional.one_hot(truth, 2).float()
    cond = (unary, torch.zeros(2, 4, 2, 8), torch.ones(2), torch.zeros(2, 4, 4, 2, 2))
    model = PairRoutineForecaster(8, 1)
    for method in ('flow', 'ar'):
        draws = sample_pairs(model, cond, 137, method)
        assert (draws == truth.numpy()[:, None]).all()
        row = score(draws[0], truth[0].numpy(), include_counts=True)
        assert row['found4'] == 1 and row['configuration_counts'][row['true_configuration']] == 137


def test_sparse_gate_counts_shared_inspections_from_the_queried_prefix():
    evidence = torch.zeros(2, 5, 2, 3, 2)
    query = torch.tensor([[4, 1, 3, 0]]).expand(2, -1)
    evidence[:, 2, :, :, 0] = 1  # inspections of a non-query object
    evidence[0, [4, 1, 3, 0], 0, :2, 0] = 1
    evidence[0, 4, 1, 0, 0] = 1  # both sites of the same object still give one window
    evidence[1, [4, 1], 0, 0, 0] = 1
    evidence[1, [3, 0], 1, 1, 0] = 1
    counts = pair_inspection_counts(evidence.flatten(-2), query)
    assert counts.tolist() == [[2]*6, [1, 0, 0, 0, 0, 1]]
    assert sparse_contexts(counts).tolist() == [False, True]
    evidence[..., 1] = evidence[..., 0]  # varying sightings cannot change coverage
    torch.testing.assert_close(pair_inspection_counts(evidence.flip([2]).flatten(-2), query), counts)


@pytest.mark.parametrize('method', ['flow', 'ar'])
def test_sparse_revision_only_resamples_the_first_pair_and_preserves_baseline_draws(method):
    calls = []
    def model(condition, x, t):
        calls.append((x.clone(), t.clone()))
        state = torch.where((x != 4).any(1), 3, 0)
        return 100 * torch.nn.functional.one_hot(state, 4).float()[:, None, :].expand(-1, 2, -1)

    cond = (torch.zeros(2, 4, 2), torch.zeros(2, 4, 2, 8), torch.ones(2), torch.zeros(2, 4, 4, 2, 2))
    counts = torch.tensor([[2]*6, [3, 2, 2, 1, 4, 2]])
    base, revised = sample_sparse_pairs(model, cond, 129, method, counts,
                                        generator=torch.Generator().manual_seed(9),
                                        revision_generator=torch.Generator().manual_seed(11))
    assert len(calls) == 6
    for i, size in ((0, 128), (3, 1)):
        second_input, second_time = calls[i+1]
        revision_input, revision_time = calls[i+2]
        # The pair kept visible in the revision is exactly the pair sampled second.
        assert torch.equal(revision_input == 4, second_input[size:] != 4)
        assert (revision_input[revision_input != 4] == 3).all()
        torch.testing.assert_close(revision_time, second_time[size:])
    assert (base.sum(-1) == 2).all() and (revised[1] == 1).all()
    np.testing.assert_array_equal(revised[0], base[0])
    np.testing.assert_array_equal(base, sample_pairs(model, cond, 129, method, generator=torch.Generator().manual_seed(9)))
    calls.clear()
    dense = torch.full((2, 6), 2)
    before, after = sample_sparse_pairs(model, cond, 8, method, dense, revision_generator=torch.Generator())
    assert len(calls) == 2
    np.testing.assert_array_equal(before, after)


def test_lagged_inspections_obey_public_redraw_timing(monkeypatch):
    resets = np.asarray([False, True, False, False, True])
    tape = dict(history=np.zeros((5, 4, 2, 2)), support=np.arange(8).reshape(4,2),
                queries=np.tile(np.arange(4), (5,1)), reset=resets)
    monkeypatch.setattr('latentworld.routine_data.public_house', lambda prefix: tape)
    periods = public_batch([('house',3)], 5, with_periods=True)['periods']
    assert periods.tolist() == [[1, 1, 0, 0, -1]]
    checked = torch.zeros(1, 2, 5)
    checked[0, 0, 0] = 1
    checked[0, 1, 1] = 1
    checked[0, 1, 2] = 1  # separated from the first object by a public redraw
    frame = checked[:, :, None, :, None]
    features, counts = lag_features(frame, checked, periods)
    assert counts[0, 0, 1] == counts[0, 1, 0] == 1
    assert features[0, 0, 1, 0, 0, 0] == 1
    assert (features[0, 0, 1, 0, 0, 2:] == 0).all()


def test_lagged_pair_adjustment_starts_at_zero_and_only_affects_sparse_pairs():
    torch.manual_seed(73)
    model = LaggedPairForecaster(16, 4, 6)
    base = PairRoutineForecaster(16, 4, 6)
    model.load_state_dict(base.state_dict(), strict=False)
    obj, sites = torch.randn(2, 4, 6), torch.randn(2, 8, 6)
    history = torch.zeros(2, 4, 2, 4, 2)
    for i in range(4):
        history[0, i, 0, i] = 1
    history[1, :, 0, :2] = 1
    history = history.flatten(-2)
    support = torch.arange(8).reshape(1,4,2).expand(2,-1,-1)
    q = torch.arange(4).expand(2,-1)
    flag, periods = torch.ones(2), torch.zeros(2,4)
    latent = model.encode(obj, sites, history, support)
    before = base.condition(latent, q, flag)[-1]
    torch.testing.assert_close(model.condition(latent, q, flag, periods=periods)[-1], before, rtol=0, atol=0)
    torch.nn.init.normal_(model.lag_score[-1].weight)
    after = model.condition(latent, q, flag, periods=periods)[-1]
    assert not torch.equal(before[0, 0, 1], after[0, 0, 1])
    torch.testing.assert_close(before[1], after[1], rtol=0, atol=0)
