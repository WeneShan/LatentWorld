import numpy as np
import torch

from latentworld.complex_flow import (
    ComplexEdgeGatedPairForecaster,
    ComplexPairForecaster,
    ComplexRoutineForecaster,
    objective_k,
    pack_pairs_k,
    pair_objects_k,
    pair_objective_k,
    sample_k,
    sample_pairs_k,
    unpack_pairs_k,
)
from latentworld.complex_metrics import encode_config, score_complex
from latentworld.complex_routines import (
    ComplexHouseholdRoutines,
    complex_training_marginals,
    exact_complex_oracle_posteriors,
)


def test_complex_routines_linked_mixed_independent_contracts():
    groups = np.arange(48).reshape(8, 6)
    for family in ('linked', 'mixed', 'independent'):
        rng = np.random.default_rng(123)
        dyn = ComplexHouseholdRoutines(groups, 24, family, rng, k=4, mixed_coupled=4)
        assert dyn.support.shape == (48, 4)
        for g in groups:
            assert len(np.unique(dyn.support[g])) == 24
        if family == 'linked':
            assert dyn.coupled.all()
        elif family == 'mixed':
            assert all(dyn.coupled[g].sum() == 4 for g in groups)
        else:
            assert not dyn.coupled.any()

        # Verify coupled objects move in lockstep through their mode_maps across 20 redraws.
        for _ in range(20):
            locs = dyn.advance(rng, 1.0)
            assert len(locs) == 48
            for gi, g in enumerate(groups):
                m = dyn.group_modes[gi]
                for obj in g:
                    if dyn.coupled[obj]:
                        assert dyn.alts[obj] == dyn.mode_maps[obj, m]


def test_k4_bayesian_teacher_and_exact_oracle():
    # Single object with K=4 alternatives:
    # t=0: inspect alt 0 -> absent (uniform over {1,2,3} -> after redraw 0.2: 0.05, 0.3167, 0.3167, 0.3167)
    # t=1: inspect alt 2 -> seen (exact at 2 -> after redraw 0.2: 0.05, 0.05, 0.85, 0.05)
    # t=2: redraw step -> uniform 0.25
    h = np.zeros((3, 1, 4, 2), dtype=np.uint8)
    h[0, 0, 0] = [1, 0]
    h[1, 0, 2] = [1, 1]
    resets = np.array([False, False, True])
    p = complex_training_marginals(h, resets, 0.2)
    np.testing.assert_allclose(p[0, 0], [0.05, 0.8 / 3 + 0.05, 0.8 / 3 + 0.05, 0.8 / 3 + 0.05], atol=1e-5)
    np.testing.assert_allclose(p[1, 0], [0.05, 0.05, 0.85, 0.05], atol=1e-5)
    np.testing.assert_allclose(p[2, 0], [0.25, 0.25, 0.25, 0.25], atol=1e-5)

    # Exact Oracle on a linked 6-object group: seeing object 0 at alt=mode_maps[0, 2] identifies mode 2 exactly.
    h6 = np.zeros((2, 6, 4, 2), dtype=np.uint8)
    mode_maps = np.tile(np.arange(4), (6, 1))
    h6[0, 0, 2] = [1, 1]
    meta = dict(family='linked', coupled=[1] * 6, mode_maps=mode_maps.tolist())
    _, group_post = exact_complex_oracle_posteriors(h6, np.array([False, True]), 0.2, [[0, 1, 2, 3, 4, 5]] * 2, meta)
    mp = group_post[(0, 1, 2, 3, 4, 5)]
    np.testing.assert_allclose(mp[0], [0.05, 0.05, 0.85, 0.05], atol=1e-6)
    np.testing.assert_allclose(mp[1], [0.25, 0.25, 0.25, 0.25], atol=1e-6)


def test_complex_edge_gated_sk_and_sq_equivariance_and_gradients():
    torch.manual_seed(55)
    model = ComplexEdgeGatedPairForecaster(16, 4, k=4, node_dim=6)
    n, q, k = 2, 6, 4
    objects = torch.randn(n, q, 6)
    sites = torch.randn(n, q * k, 6)
    history = torch.randint(2, (n, q, k, 8)).float()
    history[..., 1::2] *= history[..., ::2]
    support = torch.arange(q * k).reshape(1, q, k).expand(n, -1, -1)
    query = torch.arange(q).expand(n, -1)
    reset = torch.tensor([1.0, 0.0])
    t = torch.tensor([0.25, 0.75])

    public = model.encode(objects, sites, history, support)
    cond = model.condition(public, query, reset)
    gates = model.edge_gate_matrix(public, query, reset)

    # 1. S_Q object-permutation equivariance for condition and edge gate.
    order = torch.tensor([[4, 1, 5, 0, 3, 2], [2, 5, 0, 4, 1, 3]])
    for actual, expected in zip(model.condition(public, order, reset), pair_objects_k(cond, order)):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # 2. Arbitrary S_K (4-way!) candidate permutation equivariance for pair logits & invariance for edge gate.
    perm_k = torch.tensor([2, 0, 3, 1])  # non-trivial 4-cycle permutation on even objects!
    inv_perm = torch.argsort(perm_k)
    ren_hist = history.clone()
    ren_sup = support.clone()
    ren_hist[:, ::2] = history[:, ::2][:, :, perm_k]
    ren_sup[:, ::2] = support[:, ::2][:, :, perm_k]
    ren_pub = model.encode(objects, sites, ren_hist, ren_sup)
    ren_cond = model.condition(ren_pub, query, reset)
    torch.testing.assert_close(model.edge_gate_matrix(ren_pub, query, reset), gates, atol=1e-5, rtol=1e-5)

    x = torch.tensor([[16, 5, 16], [16, 16, 11]])
    alts = unpack_pairs_k(x, k)
    ren_alts = alts.clone()
    mask_even = alts[:, ::2] < k
    ren_alts[:, ::2] = torch.where(mask_even, inv_perm[alts[:, ::2].clamp_max(k - 1)], k)
    ren_x = torch.where(x == 16, 16, pack_pairs_k(ren_alts.clamp_max(k - 1), k))
    logits = model(cond, x, t).unflatten(-1, (k, k))
    ren_logits = model(ren_cond, ren_x, t).unflatten(-1, (k, k))
    # Permuting even objects' axis back must match original logits identically.
    torch.testing.assert_close(ren_logits[:, :, inv_perm], logits, atol=1e-5, rtol=1e-5)

    # 3. Gradient flow & sampling for all 6 method variants.
    y = torch.randint(k, (n, q))
    soft = torch.full((n, q, k), 1.0 / k)
    for cls, obj_fn, smp_fn in (
        (ComplexRoutineForecaster, objective_k, sample_k),
        (ComplexPairForecaster, pair_objective_k, sample_pairs_k),
        (ComplexEdgeGatedPairForecaster, pair_objective_k, sample_pairs_k),
    ):
        m = cls(16, 4, k=4, node_dim=6)
        for alg in ('flow', 'ar'):
            c = m.condition(m.encode(objects, sites, history, support), query, reset)
            m.zero_grad()
            loss = obj_fn(m, c, y, soft, alg, 0.5)
            loss.backward()
            assert torch.isfinite(loss)
            if isinstance(m, ComplexEdgeGatedPairForecaster):
                for p in (m.pair_score[0].weight, m.hop2_gate[0].weight, m.edge_gate_net[0].weight, m.hop2_temp):
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
            draws = smp_fn(m, c, 32, alg)
            assert draws.shape == (n, 32, q) and (draws >= 0).all() and (draws < k).all()


def test_edge_gate_zero_suppresses_only_gated_edges():
    torch.manual_seed(61)
    model = ComplexEdgeGatedPairForecaster(16, 4, k=4, node_dim=6)
    with torch.no_grad():
        model.edge_gate_net[-1].weight.zero_()
        model.edge_gate_net[-1].bias.fill_(-40.0)
    n, q, k = 2, 6, 4
    objects, sites = torch.randn(n, q, 6), torch.randn(n, q * k, 6)
    history = torch.randint(2, (n, q, k, 8)).float()
    history[..., 1::2] *= history[..., ::2]
    support = torch.arange(q * k).reshape(1, q, k).expand(n, -1, -1)
    query = torch.arange(q).expand(n, -1)
    cond = model.condition(model.encode(objects, sites, history, support), query, torch.ones(n))
    t = torch.tensor([0.5, 0.5])
    # Revealing pair 0 must not alter pair 1 or pair 2 logits when edge gates ~ 0.
    rev = model(cond, torch.tensor([[3, 16, 16], [12, 16, 16]]), t)[:, 1:]
    msk = model(cond, torch.full((n, 3), 16), t)[:, 1:]
    torch.testing.assert_close(rev, msk, atol=1e-4, rtol=1e-4)


def test_score_complex_4096_states():
    rng = np.random.default_rng(7)
    modes = np.array([[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 1, 2], [2, 3, 0, 1, 2, 3], [3, 0, 1, 2, 3, 0]])
    samples = modes[rng.integers(4, size=512)]
    res = score_complex(samples, modes[0], k=4, linked_modes=encode_config(modes, k=4))
    assert res['mode_mass'] == 1.0 and res['valid_plan'] == 1.0
    assert 0.0 <= res['joint_brier'] <= 2.0
