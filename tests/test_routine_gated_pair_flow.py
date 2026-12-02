import numpy as np
import torch

from latentworld.routine_gated_pair_flow import GatedPairRoutineForecaster
from latentworld.routine_pair_flow import pair_objects, pair_objective, sample_pairs


def test_gated_pair_equivariance_invariance_and_gradients():
    torch.manual_seed(31)
    model = GatedPairRoutineForecaster(16, 4, node_dim=6)
    objects, sites = torch.randn(3, 4, 6), torch.randn(3, 8, 6)
    history = torch.randint(2, (3, 4, 2, 8)).float()
    history[..., 1::2] *= history[..., ::2]
    support = torch.arange(8).reshape(1, 4, 2).expand(3, -1, -1)
    query = torch.arange(4).expand(3, -1)
    reset, t = torch.tensor([1.0, 0.0, 1.0]), torch.tensor([0.1, 0.4, 0.8])

    public = model.encode(objects, sites, history, support)
    cond = model.condition(public, query, reset)
    gates = model.coupling_gate_values(public, query, reset)

    # 1. Object-order permutation equivariance for condition and invariance for coupling gate.
    order = torch.tensor([[2, 0, 3, 1], [1, 0, 2, 3], [3, 2, 1, 0]])
    for actual, expected in zip(model.condition(public, order, reset), pair_objects(cond, order)):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.coupling_gate_values(public, order, reset), gates, atol=1e-5, rtol=1e-5)

    # 2. Alternative-renaming equivariance for logits and invariance for coupling gate.
    x = torch.tensor([[4, 4], [1, 4], [4, 2]])
    logits = model(cond, x, t).unflatten(-1, (2, 2))
    renamed_history, renamed_support = history.clone(), support.clone()
    renamed_history[:, ::2] = history[:, ::2].flip([2])
    renamed_support[:, ::2] = support[:, ::2].flip([2])
    renamed_public = model.encode(objects, sites, renamed_history, renamed_support)
    renamed_cond = model.condition(renamed_public, query, reset)
    renamed_x = torch.where(x == 4, 4, x ^ 2)
    torch.testing.assert_close(
        logits,
        model(renamed_cond, renamed_x, t).unflatten(-1, (2, 2)).flip([-2]),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(model.coupling_gate_values(renamed_public, query, reset), gates, atol=1e-5, rtol=1e-5)

    # 3. Finite non-zero gradients into all new sub-modules for both Flow and AR.
    y = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
    soft = torch.full((3, 4, 2), 0.5)
    for method in ('flow', 'ar'):
        cond = model.condition(model.encode(objects, sites, history, support), query, reset)
        model.zero_grad()
        pair_objective(model, cond, y, soft, method, 0.5).backward()
        for param in (model.pair_score[0].weight, model.hop2_gate[0].weight, model.coupling_gate[0].weight, model.hop2_temp):
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.norm() > 0
        draws = sample_pairs(model, cond, 64, method)
        assert draws.shape == (3, 64, 4) and np.isin(draws, (0, 1)).all()


def test_coupling_gate_zero_collapses_cross_object_interaction():
    torch.manual_seed(37)
    model = GatedPairRoutineForecaster(16, 4, node_dim=6)
    with torch.no_grad():
        model.coupling_gate[-1].weight.zero_()
        model.coupling_gate[-1].bias.fill_(-40.0)
    objects, sites = torch.randn(2, 4, 6), torch.randn(2, 8, 6)
    history = torch.randint(2, (2, 4, 2, 8)).float()
    history[..., 1::2] *= history[..., ::2]
    support = torch.arange(8).reshape(1, 4, 2).expand(2, -1, -1)
    query = torch.arange(4).expand(2, -1)
    reset, t = torch.ones(2), torch.tensor([0.5, 0.5])

    public = model.encode(objects, sites, history, support)
    cond = model.condition(public, query, reset)
    # Pairwise logits at all-MASK must factorize cleanly as unary[0] + unary[1] (zero interaction).
    logits = model(cond, torch.full((2, 2), 4), t).unflatten(-1, (2, 2))
    interaction = logits[:, :, 0, 0] + logits[:, :, 1, 1] - logits[:, :, 0, 1] - logits[:, :, 1, 0]
    torch.testing.assert_close(interaction, torch.zeros_like(interaction), atol=1e-5, rtol=1e-5)
    # Revealing pair 0 must not alter pair 1's logits when gate ~ 0.
    revealed = model(cond, torch.tensor([[0, 4], [3, 4]]), t)[:, 1]
    masked = model(cond, torch.tensor([[4, 4], [4, 4]]), t)[:, 1]
    torch.testing.assert_close(revealed, masked, atol=1e-4, rtol=1e-4)


def test_two_hop_bridge_propagates_to_uncoobserved_pair():
    torch.manual_seed(43)
    model = GatedPairRoutineForecaster(16, 4, node_dim=6)
    # Amplify pair_score output scale to simulate a trained pairwise potential (~O(1)).
    with torch.no_grad():
        model.pair_score[-1].weight.mul_(20.0)
    objects, sites = torch.zeros(1, 4, 6), torch.zeros(1, 8, 6)
    support = torch.arange(8).reshape(1, 4, 2)
    query = torch.arange(4).unsqueeze(0)
    reset = torch.ones(1)

    # Objects 0 and 2 are NEVER co-inspected directly, but (0, 1) co-occur at t=0 and (1, 2) at t=1.
    def make_history(obj1_at_t1_alt):
        ev = torch.zeros(1, 4, 2, 4, 2)
        # t=0: obj 0 seen at alt 0, obj 1 seen at alt 0
        ev[0, 0, 0, 0] = torch.tensor([1.0, 1.0])
        ev[0, 1, 0, 0] = torch.tensor([1.0, 1.0])
        # t=1: obj 1 seen at obj1_at_t1_alt, obj 2 seen at alt 0
        ev[0, 1, obj1_at_t1_alt, 1] = torch.tensor([1.0, 1.0])
        ev[0, 2, 0, 1] = torch.tensor([1.0, 1.0])
        return ev.flatten(-2)

    h_same = make_history(0)
    h_opp = make_history(1)
    rel_same = model.condition(model.encode(objects, sites, h_same, support), query, reset)[3][0, 0, 2]
    rel_opp = model.condition(model.encode(objects, sites, h_opp, support), query, reset)[3][0, 0, 2]
    assert (rel_same - rel_opp).abs().max() > 1e-4
