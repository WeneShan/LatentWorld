import torch

from latentworld.complex_flow import pair_objects_k
from latentworld.complex_v4_flow import (
    V4BeliefPropLocalGateForecaster,
    V4NoBPForecaster,
    V4NoGateForecaster,
    V4PostGateForecaster,
    _effective_lag0_overlap,
    pair_objective_v4,
)
from test_complex_v3_flow import _make_v3_batch


def test_v4_effective_overlap_math():
    # Single batch, Q=2 objects, 5 steps.
    insp = torch.zeros((1, 2, 5))
    rst = torch.zeros((1, 5))
    # Co-inspected at t=0, t=1 (adjacent, no reset -> +0.2), t=3 (delta=2, reset at t=2 -> +1.0)
    insp[0, :, 0] = 1.0
    insp[0, :, 1] = 1.0
    insp[0, :, 3] = 1.0
    rst[0, 2] = 1.0
    n_eff = _effective_lag0_overlap(insp, rst, redraw=0.2)
    expected = 1.0 + (1.0 - 0.8) + 1.0  # 2.2
    torch.testing.assert_close(n_eff[0, 0, 1], torch.tensor(expected), atol=1e-6, rtol=1e-6)

    # Without reset at t=2: t=3 is delta=2 after t=1 -> 1 - 0.8^2 = 0.36
    rst_zero = torch.zeros((1, 5))
    n_eff_nr = _effective_lag0_overlap(insp, rst_zero, redraw=0.2)
    expected_nr = 1.0 + 0.2 + (1.0 - 0.8**2)
    torch.testing.assert_close(n_eff_nr[0, 0, 1], torch.tensor(expected_nr), atol=1e-6, rtol=1e-6)


def test_v4_causality_equivariance_uniform_noop_and_gradients():
    torch.manual_seed(101)
    model = V4BeliefPropLocalGateForecaster(16, 12, k=4, node_dim=6, relation_window=12, redraw=0.2)
    objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()
    lat = model.encode_v3(objects, sites, ev, rst, valid, sup)
    cond = model.condition(lat, query, cur_rst)

    # 1. Strict causality (bit-exact): mutating steps > t must not affect any condition tensor.
    ev_fut = ev.clone()
    rst_fut = rst.clone()
    ev_fut[0, :, :, 7:, :] = 1.0 - ev_fut[0, :, :, 7:, :]
    rst_fut[0, 7:] = 1.0
    ev_fut[1, :, :, 10:, :] = 1.0 - ev_fut[1, :, :, 10:, :]
    rst_fut[1, 10:] = 1.0
    cond_fut = model.condition(model.encode_v3(objects, sites, ev_fut, rst_fut, valid, sup), query, cur_rst)
    for a, b in zip(cond, cond_fut):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    # 2. S_Q and S_K equivariance + gate invariance.
    order = torch.tensor([[3, 5, 1, 0, 4, 2], [4, 0, 2, 5, 1, 3]])
    for a, b in zip(model.condition(lat, order, cur_rst), pair_objects_k(cond, order)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    perm_k = torch.tensor([1, 3, 2, 0])
    ev_ren, sup_ren = ev.clone(), sup.clone()
    ev_ren[:, ::2] = ev[:, ::2][:, :, perm_k]
    sup_ren[:, ::2] = sup[:, ::2][:, :, perm_k]
    cond_ren = model.condition(model.encode_v3(objects, sites, ev_ren, rst, valid, sup_ren), query, cur_rst)
    torch.testing.assert_close(cond_ren[4], cond[4], atol=1e-5, rtol=1e-5)

    # 3. Uniform redraw no-op for soft BP: changing bp_damp when unary is uniform must not change logits.
    unary_u = torch.zeros_like(cond[0])
    cond_u = (unary_u, *cond[1:])
    x_mask = torch.full((2, 3), 16, dtype=torch.long)
    t_zero = torch.zeros(2)
    with torch.no_grad():
        out1 = model(cond_u, x_mask, t_zero)
        model.bp_damp.fill_(3.0)
        out2 = model(cond_u, x_mask, t_zero)
        model.bp_damp.fill_(0.0)
    torch.testing.assert_close(out1, out2, atol=1e-6, rtol=1e-6)

    # 4. Gradients flow into pre_gate_net, edge_gate_net, bp_damp, pair_score, episodic for both Flow and AR.
    y = torch.randint(4, (2, 6))
    soft = torch.full((2, 6, 4), 0.25)
    for alg in ('flow', 'ar'):
        c = model.condition(model.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)
        model.zero_grad()
        loss = pair_objective_v4(model, c, y, soft, alg, 0.5)
        loss.backward()
        assert torch.isfinite(loss)
        for p in (
            model.pre_gate_net[0].weight,
            model.edge_gate_net[0].weight,
            model.bp_damp,
            model.pair_score[-1].weight,
            model.episodic.obs_gru.weight_ih,
        ):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_v4_ablation_subclasses_causality_and_gradients():
    objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()
    y = torch.randint(4, (2, 6))
    soft = torch.full((2, 6, 4), 0.25)
    for cls in (V4NoBPForecaster, V4PostGateForecaster, V4NoGateForecaster):
        torch.manual_seed(111)
        m = cls(16, 12, k=4, node_dim=6, relation_window=12, redraw=0.2)
        c = m.condition(m.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)
        if cls is V4NoGateForecaster:
            off = ~torch.eye(6, dtype=torch.bool)[None]
            torch.testing.assert_close(c[4], off.float().expand_as(c[4]))
        loss = pair_objective_v4(m, c, y, soft, 'flow', 0.5)
        loss.backward()
        assert torch.isfinite(loss)

