import numpy as np
import torch

from latentworld.complex_flow import (
    pack_pairs_k,
    pair_objects_k,
    pair_objective_k,
    sample_pairs_k,
    unpack_pairs_k,
)
from latentworld.complex_v3_flow import (
    DualTimescaleGatedPairForecaster,
    DualTimescaleLagGatedForecaster,
    LocalGateDualTimescaleForecaster,
)


def _make_v3_batch(n=2, q=6, k=4, steps=12, node_dim=6):
    objects = torch.randn(n, q, node_dim)
    sites = torch.randn(n, q * k, node_dim)
    seq_events = torch.randint(2, (n, q, k, steps, 2)).float()
    seq_events[..., 1] *= seq_events[..., 0]
    seq_resets = torch.zeros(n, steps)
    seq_resets[0, 3] = 1.0
    seq_resets[1, 5] = 1.0
    seq_valid = torch.zeros(n, steps)
    seq_valid[0, :7] = 1.0
    seq_valid[1, :10] = 1.0
    support = torch.arange(q * k).reshape(1, q, k).expand(n, -1, -1)
    query = torch.arange(q).expand(n, -1)
    reset = torch.tensor([0.0, 1.0])
    return objects, sites, seq_events, seq_resets, seq_valid, support, query, reset


def test_v3_strict_causality_and_reset_sensitivity():
    torch.manual_seed(71)
    model = DualTimescaleGatedPairForecaster(16, 12, k=4, node_dim=6, relation_window=12)
    objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()

    cond1 = model.condition(model.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)

    # Mutating future steps (> t where valid == 0) must produce bit-identical predictions.
    ev_fut = ev.clone()
    rst_fut = rst.clone()
    ev_fut[0, :, :, 7:, :] = 1.0 - ev_fut[0, :, :, 7:, :]
    rst_fut[0, 7:] = 1.0
    ev_fut[1, :, :, 10:, :] = 1.0 - ev_fut[1, :, :, 10:, :]
    rst_fut[1, 10:] = 1.0
    cond_fut = model.condition(model.encode_v3(objects, sites, ev_fut, rst_fut, valid, sup), query, cur_rst)
    for a, b in zip(cond1, cond_fut):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    # Flipping a past public reset flag inside the active prefix MUST affect episodic state (unary).
    rst_past = rst.clone()
    rst_past[0, 3] = 0.0
    cond_past = model.condition(model.encode_v3(objects, sites, ev, rst_past, valid, sup), query, cur_rst)
    assert (cond1[0][0] - cond_past[0][0]).abs().max() > 1e-4


def test_v3_sq_sk_equivariance_and_gradients():
    torch.manual_seed(73)
    for rel_win in (6, 12):
        model = DualTimescaleGatedPairForecaster(16, 12, k=4, node_dim=6, relation_window=rel_win)
        objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()
        t = torch.tensor([0.3, 0.7])
        lat = model.encode_v3(objects, sites, ev, rst, valid, sup)
        cond = model.condition(lat, query, cur_rst)
        gates = cond[4]

        # 1. S_Q object-order permutation equivariance.
        order = torch.tensor([[5, 2, 0, 4, 1, 3], [1, 4, 3, 0, 5, 2]])
        for actual, expected in zip(model.condition(lat, order, cur_rst), pair_objects_k(cond, order)):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

        # 2. Arbitrary S_K (4-way) candidate permutation equivariance.
        perm_k = torch.tensor([3, 1, 0, 2])
        inv_perm = torch.argsort(perm_k)
        ev_ren = ev.clone()
        sup_ren = sup.clone()
        ev_ren[:, ::2] = ev[:, ::2][:, :, perm_k]
        sup_ren[:, ::2] = sup[:, ::2][:, :, perm_k]
        cond_ren = model.condition(model.encode_v3(objects, sites, ev_ren, rst, valid, sup_ren), query, cur_rst)
        torch.testing.assert_close(cond_ren[4], gates, atol=1e-5, rtol=1e-5)

        x = torch.tensor([[16, 7, 16], [16, 16, 14]])
        alts = unpack_pairs_k(x, 4)
        alts_ren = alts.clone()
        m_even = alts[:, ::2] < 4
        alts_ren[:, ::2] = torch.where(m_even, inv_perm[alts[:, ::2].clamp_max(3)], 4)
        x_ren = torch.where(x == 16, 16, pack_pairs_k(alts_ren.clamp_max(3), 4))
        logits = model(cond, x, t).unflatten(-1, (4, 4))
        logits_ren = model(cond_ren, x_ren, t).unflatten(-1, (4, 4))
        torch.testing.assert_close(logits_ren[:, :, inv_perm], logits, atol=1e-5, rtol=1e-5)

        # 3. Finite non-zero gradients into episodic GRU, reset gate, relation scorer, 2-hop, and edge gate.
        y = torch.randint(4, (2, 6))
        soft = torch.full((2, 6, 4), 0.25)
        for alg in ('flow', 'ar'):
            c = model.condition(model.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)
            model.zero_grad()
            loss = pair_objective_k(model, c, y, soft, alg, 0.5)
            loss.backward()
            assert torch.isfinite(loss)
            for p in (
                model.episodic.obs_gru.weight_ih,
                model.episodic.reset_gate[0].weight,
                model.pair_score[0].weight,
                model.hop2_gate[0].weight,
                model.edge_gate_net[0].weight,
            ):
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
            draws = sample_pairs_k(model, c, 32, alg)
            assert draws.shape == (2, 32, 6) and (draws >= 0).all() and (draws < 4).all()


def test_v3c_lag_causality_equivariance_and_gradients():
    torch.manual_seed(79)
    model = DualTimescaleLagGatedForecaster(16, 12, k=4, node_dim=6, relation_window=12)
    objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()
    lat = model.encode_v3(objects, sites, ev, rst, valid, sup)
    cond = model.condition(lat, query, cur_rst)

    # 1. Strict causality: mutating steps > t must not change any output.
    ev_fut = ev.clone()
    rst_fut = rst.clone()
    ev_fut[0, :, :, 7:, :] = 1.0 - ev_fut[0, :, :, 7:, :]
    rst_fut[0, 7:] = 1.0
    ev_fut[1, :, :, 10:, :] = 1.0 - ev_fut[1, :, :, 10:, :]
    rst_fut[1, 10:] = 1.0
    cond_fut = model.condition(model.encode_v3(objects, sites, ev_fut, rst_fut, valid, sup), query, cur_rst)
    for a, b in zip(cond, cond_fut):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    # 2. S_Q and S_K equivariance + edge-gate invariance.
    order = torch.tensor([[3, 5, 1, 0, 4, 2], [4, 0, 2, 5, 1, 3]])
    for a, b in zip(model.condition(lat, order, cur_rst), pair_objects_k(cond, order)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    perm_k = torch.tensor([1, 3, 2, 0])
    ev_ren, sup_ren = ev.clone(), sup.clone()
    ev_ren[:, ::2] = ev[:, ::2][:, :, perm_k]
    sup_ren[:, ::2] = sup[:, ::2][:, :, perm_k]
    cond_ren = model.condition(model.encode_v3(objects, sites, ev_ren, rst, valid, sup_ren), query, cur_rst)
    torch.testing.assert_close(cond_ren[4], cond[4], atol=1e-5, rtol=1e-5)

    # 3. Gradients flow into lag_pair_score and edge_gate_net for both Flow and AR.
    y = torch.randint(4, (2, 6))
    soft = torch.full((2, 6, 4), 0.25)
    for alg in ('flow', 'ar'):
        c = model.condition(model.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)
        model.zero_grad()
        loss = pair_objective_k(model, c, y, soft, alg, 0.5)
        loss.backward()
        assert torch.isfinite(loss)
        for p in (model.lag_pair_score[-1].weight, model.edge_gate_net[0].weight, model.episodic.obs_gru.weight_ih):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_v3d_local_gate_causality_equivariance_and_gradients():
    torch.manual_seed(83)
    model = LocalGateDualTimescaleForecaster(16, 12, k=4, node_dim=6, relation_window=12)
    objects, sites, ev, rst, valid, sup, query, cur_rst = _make_v3_batch()
    lat = model.encode_v3(objects, sites, ev, rst, valid, sup)
    cond = model.condition(lat, query, cur_rst)

    assert model.edge_gate_net[0].in_features == 9

    # Strict causality.
    ev_fut = ev.clone()
    rst_fut = rst.clone()
    ev_fut[0, :, :, 7:, :] = 1.0 - ev_fut[0, :, :, 7:, :]
    rst_fut[0, 7:] = 1.0
    ev_fut[1, :, :, 10:, :] = 1.0 - ev_fut[1, :, :, 10:, :]
    rst_fut[1, 10:] = 1.0
    cond_fut = model.condition(model.encode_v3(objects, sites, ev_fut, rst_fut, valid, sup), query, cur_rst)
    for a, b in zip(cond, cond_fut):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    # S_Q and S_K equivariance + gate invariance.
    order = torch.tensor([[3, 5, 1, 0, 4, 2], [4, 0, 2, 5, 1, 3]])
    for a, b in zip(model.condition(lat, order, cur_rst), pair_objects_k(cond, order)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    perm_k = torch.tensor([1, 3, 2, 0])
    ev_ren, sup_ren = ev.clone(), sup.clone()
    ev_ren[:, ::2] = ev[:, ::2][:, :, perm_k]
    sup_ren[:, ::2] = sup[:, ::2][:, :, perm_k]
    cond_ren = model.condition(model.encode_v3(objects, sites, ev_ren, rst, valid, sup_ren), query, cur_rst)
    torch.testing.assert_close(cond_ren[4], cond[4], atol=1e-5, rtol=1e-5)

    # Gradients flow into local edge_gate_net for both Flow and AR.
    y = torch.randint(4, (2, 6))
    soft = torch.full((2, 6, 4), 0.25)
    for alg in ('flow', 'ar'):
        c = model.condition(model.encode_v3(objects, sites, ev, rst, valid, sup), query, cur_rst)
        model.zero_grad()
        loss = pair_objective_k(model, c, y, soft, alg, 0.5)
        loss.backward()
        assert torch.isfinite(loss)
        for p in (model.edge_gate_net[0].weight, model.pair_score[-1].weight, model.episodic.obs_gru.weight_ih):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
