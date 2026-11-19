import numpy as np
import pytest
import torch

from latentworld.household_routines import HouseholdRoutines, training_marginals
from latentworld.routine_flow import RoutineForecaster, objective, sample
from latentworld.routine_metrics import optimal_success, score, shuffle_objects
from latentworld.routine_data import teacher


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
