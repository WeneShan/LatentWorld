"""V4 Unified Dual-Timescale Forecaster for Benchmark 2:
1. Effective independent lag=0 co-observation count n_eff (discounts adjacent same-state repeats via 1 - (1-redraw)^delta, resets across public resets).
2. Two-stage pre-propagation local edge gate g0 (strictly 0 when overlap==0) gating edge_belief before 2-hop & triangle trace, plus fixed /(Q-2) 2-hop normalization.
3. Masked-neighbor damped soft belief propagation inside forward() (exact 0 at uniform redraw, zero double-counting with unmasked hard potentials).
4. Direct 50/50 unary calibration objective alongside table marginal loss (same total marginal loss weight, identical for Flow and AR).
"""
import torch
from torch import nn
import torch.nn.functional as F

from .complex_flow import (
    ComplexPairForecaster,
    _center_relations_k,
    joint_loss_k,
    pack_pairs_k,
    pair_objects_k,
    sample_order_k,
    unpack_pairs_k,
)
from .complex_v3_flow import DualTimescaleGatedPairForecaster


def _effective_lag0_overlap(inspected, seq_resets, redraw):
    """Strictly causal effective independent lag=0 co-inspection count [B, Q, Q].

    First co-inspection counts as 1.0; each subsequent co-inspection counts as
    1.0 if a public reset intervened, else 1 - (1 - redraw)^delta.
    """
    b, q, steps = inspected.shape
    dtype = inspected.dtype
    stay = 1.0 - float(redraw)
    n_eff = inspected.new_zeros((b, q, q))
    has_seen = torch.zeros((b, q, q), dtype=torch.bool, device=inspected.device)
    stay_prod = inspected.new_zeros((b, q, q))

    for s in range(steps):
        ins_s = inspected[:, :, s]  # [B, Q]
        both = (ins_s[:, :, None] * ins_s[:, None, :]) > 0.5  # [B, Q, Q]
        contrib = torch.where(has_seen, 1.0 - stay_prod, torch.ones_like(stay_prod))
        n_eff = n_eff + both.to(dtype) * contrib
        has_seen = has_seen | both
        stay_prod = torch.where(both, torch.ones_like(stay_prod), stay_prod)
        # Step s's public reset happens AFTER observation at step s.
        rst_s = seq_resets[:, s].view(b, 1, 1)
        stay_prod = stay_prod * ((1.0 - rst_s) * stay)
    return n_eff


def _direct_edge_features(pair_score, keys, frame, inspected, overlap, n_eff):
    """Local co-inspection evidence shared by reset-aware and blind gates."""
    denom = overlap.clamp_min(1)[..., None, None, None]
    has_ov = (overlap > 0).to(frame.dtype)
    multi = (overlap > 1).to(frame.dtype)

    sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
    sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
    sync_var = (sync_sq - sync.square()).clamp_min(0.0)
    sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

    common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
    count = n_eff.log1p()[..., None, None, None].expand_as(common[..., :1])
    raw_scores = _center_relations_k(
        pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)
    )

    # Scale-invariant lag=0 temporal consistency & contradiction.
    unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
    c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
    denom_pair = overlap.clamp_min(1)[..., None, None]
    c_mean = c_t.sum(-1) / denom_pair
    c_sq = c_t.square().sum(-1) / denom_pair
    c_abs = c_mean.abs().mean(dim=(-2, -1)) * has_ov
    c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3).mean(dim=(-2, -1)) * multi

    raw_mag = raw_scores.abs().mean(dim=(-2, -1))

    return raw_scores, raw_mag, c_abs, c_disp, has_ov, multi


class V4BeliefPropLocalGateForecaster(DualTimescaleGatedPairForecaster):
    """V4: Pre-propagation local gating + n_eff + fixed 2-hop + masked-neighbor damped soft BP."""

    def __init__(self, width, history, k=4, node_dim=48, *, relation_window=60, redraw=0.2):
        super().__init__(width, history, k=k, node_dim=node_dim, relation_window=relation_window)
        self.redraw = float(redraw)
        # Stage-1 direct lag=0 local gate before 2-hop / triangle propagation.
        self.pre_gate_net = nn.Sequential(
            nn.Linear(5, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.pre_gate_net[-1].bias)
        # Stage-2 strictly edge-local final gate (10 local features, zero global ctx_* spillover).
        self.edge_gate_net = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.edge_gate_net[-1].bias)
        # Damping coefficient for masked-neighbor soft BP in (0, 1), initialized to sigmoid(0) = 0.5.
        self.bp_damp = nn.Parameter(torch.tensor(0.0))

    def _slice_relation_resets(self, seq_resets, seq_valid):
        b, steps = seq_resets.shape
        w = min(self.relation_window, steps)
        if w == steps:
            return seq_resets * seq_valid
        lengths = seq_valid.sum(dim=1).long()
        out = seq_resets.new_zeros((b, w))
        for i in range(b):
            end = int(lengths[i].item())
            start = max(0, end - w)
            span = end - start
            if span > 0:
                out[i, :span] = seq_resets[i, start:end]
        return out

    def _relations_and_edge_gate_v4(self, keys, frame, inspected, rel_resets, reset):
        n, q = keys.shape[:2]
        k = self.k
        device = keys.device
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]

        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        n_eff = _effective_lag0_overlap(inspected, rel_resets, self.redraw)
        raw_scores, raw_mag, c_abs, c_disp, has_ov, multi = _direct_edge_features(
            self.pair_score, keys, frame, inspected, overlap, n_eff
        )

        # Stage-1 direct lag=0 local gate g0 (strictly 0 at overlap==0 and on diagonal).
        g0_feats = torch.stack((raw_mag, c_abs, c_disp, n_eff.log1p(), multi), dim=-1)
        g0_raw = torch.sigmoid(self.pre_gate_net(g0_feats).squeeze(-1))
        g0 = 0.5 * (g0_raw + g0_raw.transpose(1, 2)) * has_ov * off_diag

        # Pre-propagation gated edge belief: uncoupled/unseen edges cannot pollute 2-hop or triangles.
        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = g0[..., None, None] * torch.tanh(raw_scores / scale)
        if q > 2:
            # Fixed /(q - 2) normalization (bijection dot product over K is already O(1)).
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (q - 2)
            hop2 = _center_relations_k(hop2)
            tri_3 = torch.einsum('nimab,nmjbc,njica->nijm', edge_belief, edge_belief, edge_belief) / k
            tri_mean = tri_3.sum(-1) / (q - 2)
            eye_q = torch.eye(q, dtype=torch.bool, device=device)
            invalid_m = eye_q[:, None, :] | eye_q[None, :, :]
            tri_min = tri_3.masked_fill(invalid_m[None], 1e6).amin(-1)
            tri_min = tri_min.masked_fill(eye_q[None], 0.0)
        else:
            hop2 = torch.zeros_like(raw_scores)
            tri_mean = raw_scores.new_zeros(n, q, q)
            tri_min = tri_mean

        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((n_eff.log1p(), raw_mag * g0, hop2_mag, c_disp), dim=-1)
        hop2_w = self.hop2_gate(hop2_feats).squeeze(-1)
        # Gate raw_scores by g0 so overlap==0 edges rely purely on clean 2-hop transitive support.
        propagated = _center_relations_k(g0[..., None, None] * raw_scores + hop2_w[..., None, None] * hop2)

        # Stage-2 strictly edge-local final gate (+ public reset flag).
        ctx_reset = reset[:, None, None].expand(n, q, q)
        edge_feats = torch.stack(
            (
                raw_mag,
                hop2_mag,
                c_abs,
                c_disp,
                n_eff.log1p(),
                multi,
                g0,
                tri_mean,
                tri_min,
                ctx_reset,
            ),
            dim=-1,
        )
        raw_gate = torch.sigmoid(self.edge_gate_net(edge_feats).squeeze(-1))
        edge_gate = 0.5 * (raw_gate + raw_gate.transpose(1, 2)) * off_diag
        return propagated, edge_gate

    def condition(self, latent, query, reset):
        graph_emb, seq_events, seq_resets, seq_valid = latent
        rows = torch.arange(len(query), device=query.device)[:, None]
        q_graph = graph_emb[rows, query]
        q_events = seq_events[rows, query]

        q_episodic = self.episodic(q_events, seq_resets, seq_valid)
        h = self.fusion(q_graph + q_episodic)
        flag = reset[:, None, None, None].expand(*h.shape[:3], 1)
        unary = self.unary(torch.cat((h, flag), dim=-1)).squeeze(-1)
        keys = self.match(h - h.mean(2, keepdim=True))

        frame, inspected = self._extract_frames_v3(q_events, seq_valid)
        rel_resets = self._slice_relation_resets(seq_resets, seq_valid)
        propagated, edge_gate = self._relations_and_edge_gate_v4(keys, frame, inspected, rel_resets, reset)
        gated_relations = propagated * edge_gate[..., None, None]
        return unary, keys, reset, gated_relations, edge_gate

    def forward(self, condition, x, t):
        unary, keys, reset, relations = condition[:4]
        edge_gate = condition[4]
        k = self.k
        mask_pair = k * k
        alts = unpack_pairs_k(x, k)
        n, q = alts.shape

        # Base unary + gated key attention from visible tokens.
        single = super(ComplexPairForecaster, self).forward((unary, keys, reset), alts, t, edge_gate=edge_gate)

        # 1. Exact hard pairwise potentials from already-unmasked external objects.
        index = alts.clamp_max(k - 1)[:, None, :, None, None].expand(n, q, q, k, 1)
        external = relations.gather(-1, index).squeeze(-1)
        members = torch.arange(q, device=x.device) // 2
        ext_mask = members[:, None] != members[None, :]
        visible = (alts != k)[:, None, :] & ext_mask[None]
        single = single + (external * visible[..., None]).sum(2)

        # 2. Damped soft mean-field messages from still-masked external objects (zero double-counting, exact 0 at uniform redraw).
        masked_ext = (alts == k)[:, None, :] & ext_mask[None]
        p_centered = unary.softmax(-1) - (1.0 / k)  # [N, Q, K]
        soft_msg = torch.einsum('nijac,njc->nija', relations, p_centered)  # [N, Q, Q, K]
        gate_norm = (edge_gate * masked_ext.to(edge_gate.dtype)).sum(2, keepdim=True).clamp_min(1.0)
        damp = torch.sigmoid(self.bp_damp)
        single = single + damp * (soft_msg * masked_ext[..., None]).sum(2) / gate_norm

        first = torch.arange(0, q, 2, device=x.device)
        scores = single[:, ::2, :, None] + single[:, 1::2, None, :] + relations[:, first, first + 1]
        states = torch.arange(mask_pair, device=x.device)
        known = torch.zeros_like(scores.flatten(2)).masked_fill(x[..., None] != states, -1e9)
        return torch.where((x == mask_pair)[..., None], scores.flatten(2), known)


def pair_objective_v4(model, condition, y, soft, method, weight):
    """Pair Flow/AR objective with 50/50 direct unary + table marginal calibration (fixed total marginal weight)."""
    k = model.k
    mask_pair = k * k
    order = sample_order_k(condition)
    paired = pair_objects_k(condition, order)
    alts = y.gather(1, order)
    target = pack_pairs_k(alts, k)

    logits = model(paired, torch.full_like(target, mask_pair), torch.zeros(len(y), device=y.device))
    table = logits.unflatten(-1, (k, k))
    table_unary = torch.stack((table.logsumexp(-1), table.logsumexp(-2)), dim=2).flatten(1, 2)
    soft_ord = soft.gather(1, order[..., None].expand_as(soft))

    joint = joint_loss_k(model, paired, target, method, mask_pair)

    table_marg = (
        F.cross_entropy(table_unary.flatten(0, 1), alts.flatten())
        + weight * F.kl_div(table_unary.log_softmax(-1), soft_ord, reduction='none').sum(-1).mean()
    )
    raw_u = condition[0]
    direct_marg = (
        F.cross_entropy(raw_u.flatten(0, 1), y.flatten())
        + weight * F.kl_div(raw_u.log_softmax(-1), soft, reduction='none').sum(-1).mean()
    )
    return joint + 0.5 * direct_marg + 0.5 * table_marg


class V4NoBPForecaster(V4BeliefPropLocalGateForecaster):
    """V4 ablation: identical to V4 except masked-neighbor damped soft BP is disabled."""

    def forward(self, condition, x, t):
        unary, keys, reset, relations = condition[:4]
        edge_gate = condition[4]
        k = self.k
        mask_pair = k * k
        alts = unpack_pairs_k(x, k)
        n, q = alts.shape
        single = super(ComplexPairForecaster, self).forward((unary, keys, reset), alts, t, edge_gate=edge_gate)
        index = alts.clamp_max(k - 1)[:, None, :, None, None].expand(n, q, q, k, 1)
        external = relations.gather(-1, index).squeeze(-1)
        members = torch.arange(q, device=x.device) // 2
        visible = (alts != k)[:, None, :] & (members[:, None] != members[None, :])
        single = single + (external * visible[..., None]).sum(2)
        first = torch.arange(0, q, 2, device=x.device)
        scores = single[:, ::2, :, None] + single[:, 1::2, None, :] + relations[:, first, first + 1]
        states = torch.arange(mask_pair, device=x.device)
        known = torch.zeros_like(scores.flatten(2)).masked_fill(x[..., None] != states, -1e9)
        return torch.where((x == mask_pair)[..., None], scores.flatten(2), known)


class V4PostGateForecaster(V4BeliefPropLocalGateForecaster):
    """V4 ablation: gating applied ONLY AFTER 2-hop/triangle propagation (g0 bypassed before hop2)."""

    def _relations_and_edge_gate_v4(self, keys, frame, inspected, rel_resets, reset):
        n, q = keys.shape[:2]
        k = self.k
        device = keys.device
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]

        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        n_eff = _effective_lag0_overlap(inspected, rel_resets, self.redraw)
        denom = overlap.clamp_min(1)[..., None, None, None]
        has_ov = (overlap > 0).to(frame.dtype)
        multi = (overlap > 1).to(frame.dtype)

        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
        sync_var = (sync_sq - sync.square()).clamp_min(0.0)
        sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = n_eff.log1p()[..., None, None, None].expand_as(common[..., :1])
        raw_scores = _center_relations_k(
            self.pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)
        )

        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
        c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
        denom_pair = overlap.clamp_min(1)[..., None, None]
        c_mean = c_t.sum(-1) / denom_pair
        c_sq = c_t.square().sum(-1) / denom_pair
        c_abs = c_mean.abs().mean(dim=(-2, -1)) * has_ov
        c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3).mean(dim=(-2, -1)) * multi
        raw_mag = raw_scores.abs().mean(dim=(-2, -1))

        # NO pre-propagation gate: edge_belief uses ungated raw_scores directly.
        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = torch.tanh(raw_scores / scale)
        if q > 2:
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (q - 2)
            hop2 = _center_relations_k(hop2)
            tri_3 = torch.einsum('nimab,nmjbc,njica->nijm', edge_belief, edge_belief, edge_belief) / k
            tri_mean = tri_3.sum(-1) / (q - 2)
            eye_q = torch.eye(q, dtype=torch.bool, device=device)
            invalid_m = eye_q[:, None, :] | eye_q[None, :, :]
            tri_min = tri_3.masked_fill(invalid_m[None], 1e6).amin(-1)
            tri_min = tri_min.masked_fill(eye_q[None], 0.0)
        else:
            hop2 = torch.zeros_like(raw_scores)
            tri_mean = raw_scores.new_zeros(n, q, q)
            tri_min = tri_mean

        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((n_eff.log1p(), raw_mag, hop2_mag, c_disp), dim=-1)
        hop2_w = self.hop2_gate(hop2_feats).squeeze(-1)
        propagated = _center_relations_k(raw_scores + hop2_w[..., None, None] * hop2)

        # Post-propagation local gate only (dummy constant 0.5 in g0 slot to preserve MLP width).
        g0_const = torch.full_like(raw_mag, 0.5)
        ctx_reset = reset[:, None, None].expand(n, q, q)
        edge_feats = torch.stack(
            (raw_mag, hop2_mag, c_abs, c_disp, n_eff.log1p(), multi, g0_const, tri_mean, tri_min, ctx_reset),
            dim=-1,
        )
        raw_gate = torch.sigmoid(self.edge_gate_net(edge_feats).squeeze(-1))
        edge_gate = 0.5 * (raw_gate + raw_gate.transpose(1, 2)) * off_diag
        return propagated, edge_gate


class V4NoGateForecaster(V4PostGateForecaster):
    """V4 ablation: all edge gating disabled (edge_gate = 1.0 on all off-diagonal pairs)."""

    def _relations_and_edge_gate_v4(self, keys, frame, inspected, rel_resets, reset):
        propagated, edge_gate = super()._relations_and_edge_gate_v4(keys, frame, inspected, rel_resets, reset)
        off_diag = ~torch.eye(keys.shape[1], dtype=torch.bool, device=keys.device)[None]
        return propagated, off_diag.to(edge_gate.dtype).expand_as(edge_gate)

