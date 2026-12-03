"""V3 Dual-Timescale Latent Memory for Benchmark 2:
- V3a: Reset-Aware Causal Episodic State Memory (full prefix 0..t with public reset flags) + 24-step relation memory.
- V3b: V3a + Full-Prefix (60-step) lag=0 Persistent Relation Memory.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .complex_data import public_house
from .complex_flow import ComplexEdgeGatedPairForecaster, _center_relations_k


def public_batch_v3(refs, max_steps=60):
    """Build strictly causal chronological public tensors [0..t] (right-padded to max_steps)."""
    seq_events, seq_resets, seq_valid = [], [], []
    supports, queries, cur_resets = [], [], []
    for prefix, t in refs:
        house = public_house(prefix)
        length = t + 1
        if length > max_steps:
            raise ValueError(f'Step {t} exceeds max_steps={max_steps}')
        # Chronological [length, N, K, 2] -> [N, K, max_steps, 2]
        hist = house['history'][:length]
        _, nobj, k, ch = hist.shape
        ev = np.zeros((nobj, k, max_steps, ch), dtype=np.float32)
        ev[:, :, :length, :] = hist.transpose(1, 2, 0, 3)

        rst = np.zeros(max_steps, dtype=np.float32)
        rst[:length] = house['reset'][:length].astype(np.float32)
        val = np.zeros(max_steps, dtype=np.float32)
        val[:length] = 1.0

        seq_events.append(ev)
        seq_resets.append(rst)
        seq_valid.append(val)
        supports.append(house['support'])
        queries.append(house['queries'][t])
        cur_resets.append(float(house['reset'][t]))

    return dict(
        seq_events=torch.from_numpy(np.stack(seq_events)),
        seq_resets=torch.from_numpy(np.stack(seq_resets)),
        seq_valid=torch.from_numpy(np.stack(seq_valid)),
        support=torch.from_numpy(np.stack(supports)),
        query=torch.from_numpy(np.stack(queries)),
        reset=torch.tensor(cur_resets, dtype=torch.float32),
    )


class ResetAwareEpisodicEncoder(nn.Module):
    """Causal S_K-equivariant per-object recurrent memory modulated by public reset boundaries."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        # Per-(obj, alt, step) inputs: own_insp, own_seen, own_absent, other_insp, other_seen
        self.obs_proj = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.obs_gru = nn.GRUCell(width, width)
        self.alt_mix = nn.Linear(width, width)
        self.reset_gate = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, width))
        nn.init.constant_(self.reset_gate[-1].bias, 1.5)
        self.reset_drop = nn.Parameter(torch.full((width,), 2.0))
        self.reset_prior = nn.Parameter(torch.zeros(width))

    def forward(self, events, resets, valid):
        """
        events: [B, Q, K, T, 2] chronological (inspected, seen)
        resets: [B, T] public redraw flags after each step's observation
        valid:  [B, T] 1.0 for s <= t else 0.0
        returns: [B, Q, K, width] causal predictive state for y[t]
        """
        b, q, k, steps, _ = events.shape
        own_insp = events[..., 0]
        own_seen = events[..., 1]
        own_absent = own_insp * (1.0 - own_seen)
        other_insp = own_insp.sum(dim=2, keepdim=True) - own_insp
        other_seen = own_seen.sum(dim=2, keepdim=True) - own_seen
        obs_in = torch.stack((own_insp, own_seen, own_absent, other_insp, other_seen), dim=-1)  # [B, Q, K, T, 5]
        obs_emb = self.obs_proj(obs_in)  # [B, Q, K, T, W]

        # Trim loop to max active step in this batch for speed while remaining 100% exact.
        active_steps = int(valid.sum(dim=1).max().item())
        h = self.reset_prior.view(1, 1, 1, self.width).expand(b, q, k, self.width).contiguous()
        for s in range(active_steps):
            v = valid[:, s].view(b, 1, 1, 1)
            r = resets[:, s].view(b, 1, 1, 1).expand(b, q, k, 1)
            # 1. Absorb observation at step s
            h_obs = self.obs_gru(obs_emb[:, :, :, s].reshape(-1, self.width), h.reshape(-1, self.width))
            h_obs = h_obs.view(b, q, k, self.width)
            # Cross-alternative competition (renormalization analog across K alternatives)
            h_obs = h_obs + 0.5 * self.alt_mix(h_obs - h_obs.mean(dim=2, keepdim=True))
            # 2. Reset-aware transition to step s+1 using public reset[s]
            gate_logit = self.reset_gate(torch.cat((h_obs, r), dim=-1)) - r * F.softplus(self.reset_drop)
            keep = torch.sigmoid(gate_logit)
            h_next = keep * h_obs + (1.0 - keep) * self.reset_prior.view(1, 1, 1, self.width)
            h = torch.where(v > 0.5, h_next, h)
        return h


class DualTimescaleGatedPairForecaster(ComplexEdgeGatedPairForecaster):
    """V3a (relation_window=24) & V3b (relation_window=60): Reset-Aware episodic state + persistent edge-gated relation memory."""

    def __init__(self, width, history, k=4, node_dim=48, *, relation_window=24):
        super().__init__(width, history, k=k, node_dim=node_dim)
        self.relation_window = int(relation_window)
        self.episodic = ResetAwareEpisodicEncoder(width)
        # Unused legacy flattened-window encoder from parent; remove to keep parameter accounting clean.
        del self.events

    def encode_v3(self, objects, furniture, seq_events, seq_resets, seq_valid, support):
        """Return public inventory graph embeddings plus causal observation tensors."""
        batch = torch.arange(len(objects), device=objects.device)[:, None, None]
        locations = furniture[batch, support]
        item = objects.unsqueeze(2).expand_as(locations)
        graph_emb = self.graph(torch.cat((item, locations), dim=-1))
        return graph_emb, seq_events, seq_resets, seq_valid

    def _slice_relation_events(self, q_events, seq_valid):
        """Extract strictly causal [B, Q, K, W, 2] observation window for persistent relation memory."""
        b, q, k, steps, ch = q_events.shape
        w = min(self.relation_window, steps)
        if w == steps:
            return q_events * seq_valid[:, None, None, :, None]
        # Take the last w valid steps ending at each item's current step t.
        lengths = seq_valid.sum(dim=1).long()  # [B]
        out = q_events.new_zeros((b, q, k, w, ch))
        for i in range(b):
            end = int(lengths[i].item())
            start = max(0, end - w)
            span = end - start
            if span > 0:
                out[i, :, :, :span, :] = q_events[i, :, :, start:end, :]
        return out

    def _extract_frames_v3(self, q_events, seq_valid):
        rel_events = self._slice_relation_events(q_events, seq_valid)
        inspected = rel_events[..., 0].amax(2)  # [B, Q, W]
        other_events = rel_events.sum(dim=2, keepdim=True) - rel_events
        frame = self.frame(torch.cat((rel_events, other_events), dim=-1))
        frame = frame - frame.mean(2, keepdim=True)
        return frame, inspected

    def condition(self, latent, query, reset):
        graph_emb, seq_events, seq_resets, seq_valid = latent
        rows = torch.arange(len(query), device=query.device)[:, None]
        q_graph = graph_emb[rows, query]  # [B, Q, K, width]
        q_events = seq_events[rows, query]  # [B, Q, K, T, 2]

        # 1. Reset-aware episodic state memory (full causal prefix 0..t with reset flags)
        q_episodic = self.episodic(q_events, seq_resets, seq_valid)
        h = self.fusion(q_graph + q_episodic)
        flag = reset[:, None, None, None].expand(*h.shape[:3], 1)
        unary = self.unary(torch.cat((h, flag), dim=-1)).squeeze(-1)
        keys = self.match(h - h.mean(2, keepdim=True))

        # 2. Persistent relation memory (24-step for V3a, full 60-step for V3b) + 2-hop + per-edge gate
        frame, inspected = self._extract_frames_v3(q_events, seq_valid)
        propagated, edge_gate = self._relations_and_edge_gate(keys, frame, inspected, reset)
        gated_relations = propagated * edge_gate[..., None, None]
        return unary, keys, reset, gated_relations, edge_gate

    @torch.no_grad()
    def edge_gate_matrix(self, latent, query, reset):
        return self.condition(latent, query, reset)[4]


class DualTimescaleLagGatedForecaster(DualTimescaleGatedPairForecaster):
    """V3c: V3b + per-period-saturated within-period lag=1,2 relation channels + distinct lag=0 period count for edge gating."""

    LAGS = (1, 2)

    def __init__(self, width, history, k=4, node_dim=48, *, relation_window=60):
        super().__init__(width, history, k=k, node_dim=node_dim, relation_window=relation_window)
        frame_width = max(4, width // 4)
        # Separate residual scorer for per-period-saturated lag=1,2 co-occurrence (never contaminates lag=0 c_disp).
        lag_in = len(self.LAGS) * (frame_width + 1)
        self.lag_pair_score = nn.Sequential(
            nn.Linear(lag_in, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        nn.init.zeros_(self.lag_pair_score[-1].weight)
        nn.init.zeros_(self.lag_pair_score[-1].bias)
        # Upgrade edge_gate_net to also see distinct lag=0 co-observed period count (+1 input -> 14).
        self.edge_gate_net = nn.Sequential(
            nn.Linear(14, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.edge_gate_net[-1].bias)

    @staticmethod
    def _period_ids(seq_resets):
        # reset[s] occurs AFTER step s's observation, so period_id[s] depends only on resets[0..s-1].
        return (torch.cumsum(seq_resets, dim=1) - seq_resets).long()

    def _per_period_lag_features(self, frame, inspected, seq_resets, seq_valid):
        """Aggregate lag=1,2 co-occurrences with per-period normalization so one long period cannot dominate."""
        b, q, k, steps, d_f = frame.shape
        device = frame.device
        periods = self._period_ids(seq_resets)
        valid_b = seq_valid > 0.5
        max_p = int((periods * valid_b.long()).max().item()) + 1

        # Distinct public periods with at least one lag=0 co-inspection per pair (i, j).
        lag0_periods = frame.new_zeros((b, q, q))
        for p_id in range(max_p):
            pmask = (periods == p_id) & valid_b
            if not pmask.any():
                continue
            insp_p = inspected * pmask[:, None, :].to(frame.dtype)
            ov_p = torch.einsum('nit,njt->nij', insp_p, insp_p)
            lag0_periods = lag0_periods + (ov_p > 0).to(frame.dtype)

        feats = []
        for lag in self.LAGS:
            if steps <= lag:
                feats.append(frame.new_zeros((b, q, q, k, k, d_f)))
                feats.append(frame.new_zeros((b, q, q, k, k, 1)))
                continue
            same_p = (periods[:, :-lag] == periods[:, lag:]) & valid_b[:, :-lag] & valid_b[:, lag:]
            p_sum = frame.new_zeros((b, q, q, k, k, d_f))
            p_cnt = frame.new_zeros((b, q, q))
            for p_id in range(max_p):
                pm = same_p & (periods[:, :-lag] == p_id)
                if not pm.any():
                    continue
                pm_f = pm.to(frame.dtype)
                f_early = frame[:, :, :, :-lag, :] * pm_f[:, None, None, :, None]
                f_late = frame[:, :, :, lag:, :]
                cross = torch.einsum('niatd,njctd->nijacd', f_early, f_late)
                cross = cross + cross.permute(0, 2, 1, 4, 3, 5)
                i_early = inspected[:, :, :-lag] * pm_f[:, None, :]
                i_late = inspected[:, :, lag:]
                n_p = torch.einsum('nit,njt->nij', i_early, i_late)
                n_p = n_p + n_p.transpose(1, 2)
                active = (n_p > 0).to(frame.dtype)
                # Normalize within each period so every period contributes at most unit weight.
                p_sum = p_sum + (cross / n_p.clamp_min(1.0)[..., None, None, None]) * active[..., None, None, None]
                p_cnt = p_cnt + active
            lag_mean = p_sum / p_cnt.clamp_min(1.0)[..., None, None, None]
            lag_cov = p_cnt.log1p()[..., None, None, None].expand(b, q, q, k, k, 1)
            feats.extend((lag_mean, lag_cov))
        return torch.cat(feats, dim=-1), lag0_periods

    def _relations_and_edge_gate_v3c(self, keys, frame, inspected, seq_resets, seq_valid, reset):
        n, q = keys.shape[:2]
        k = self.k
        device = keys.device
        # 1. Exact V3b lag=0 features & lag=0 temporal dispersion (completely uncontaminated by lag>0).
        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        denom = overlap.clamp_min(1)[..., None, None, None]
        multi = (overlap > 1).to(frame.dtype)

        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
        sync_var = (sync_sq - sync.square()).clamp_min(0.0)
        sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        lag0_scores = self.pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)

        # 2. Separate per-period-saturated lag=1,2 residual + distinct lag=0 period coverage.
        lag_feats, lag0_periods = self._per_period_lag_features(frame, inspected, seq_resets, seq_valid)
        lag_residual = self.lag_pair_score(lag_feats).squeeze(-1)
        raw_scores = _center_relations_k(lag0_scores + lag_residual)

        # 3. Scale-invariant lag=0 temporal consistency & contradiction (kept strictly lag=0!).
        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
        c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
        denom_pair = overlap.clamp_min(1)[..., None, None]
        c_mean = c_t.sum(-1) / denom_pair
        c_sq = c_t.square().sum(-1) / denom_pair
        c_abs = c_mean.abs().mean(dim=(-2, -1)) * (overlap > 0).to(c_mean.dtype)
        c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3).mean(dim=(-2, -1)) * multi

        # 4. Equivariant 2-hop transitive propagation + S_K-invariant 3-cycle trace.
        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = torch.tanh(raw_scores / scale)
        if q > 2:
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (k * (q - 2))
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

        raw_mag = raw_scores.abs().mean(dim=(-2, -1))
        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((overlap.log1p(), raw_mag, hop2_mag, c_disp), dim=-1)
        hop2_w = self.hop2_gate(hop2_feats).squeeze(-1)
        propagated = _center_relations_k(raw_scores + hop2_w[..., None, None] * hop2)

        # 5. Per-edge coupling gate informed by lag=0 contradiction AND distinct lag=0 period coverage.
        left, right = torch.triu_indices(q, q, offset=1, device=device)
        ctx_mag = raw_mag[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_disp_mean = c_disp[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_disp_max = c_disp[:, left, right].amax(-1)[:, None, None].expand(n, q, q)
        ctx_tri = tri_mean[:, left, right].mean(-1)[:, None, None].expand(n, q, q)
        ctx_reset = reset[:, None, None].expand(n, q, q)

        edge_feats = torch.stack(
            (
                raw_mag,
                hop2_mag,
                c_abs,
                c_disp,
                overlap.log1p(),
                lag0_periods.log1p(),
                multi,
                tri_mean,
                tri_min,
                ctx_mag,
                ctx_disp_mean,
                ctx_disp_max,
                ctx_tri,
                ctx_reset,
            ),
            dim=-1,
        )
        raw_gate = torch.sigmoid(self.edge_gate_net(edge_feats).squeeze(-1))
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]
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
        propagated, edge_gate = self._relations_and_edge_gate_v3c(
            keys, frame, inspected, seq_resets, seq_valid, reset
        )
        gated_relations = propagated * edge_gate[..., None, None]
        return unary, keys, reset, gated_relations, edge_gate


class LocalGateDualTimescaleForecaster(DualTimescaleGatedPairForecaster):
    """V3d (Step 3.5): V3b with the 4 global house-level ctx_* features removed from edge_gate_net (9 local features)."""

    def __init__(self, width, history, k=4, node_dim=48, *, relation_window=60):
        super().__init__(width, history, k=k, node_dim=node_dim, relation_window=relation_window)
        self.edge_gate_net = nn.Sequential(
            nn.Linear(9, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.edge_gate_net[-1].bias)

    def _relations_and_edge_gate(self, keys, frame, inspected, reset):
        n, q = keys.shape[:2]
        k = self.k
        device = keys.device
        overlap = torch.einsum('nit,njt->nij', inspected, inspected)
        denom = overlap.clamp_min(1)[..., None, None, None]
        multi = (overlap > 1).to(frame.dtype)

        sync = torch.einsum('niatd,njctd->nijacd', frame, frame) / denom
        sync_sq = torch.einsum('niatd,njctd->nijacd', frame.square(), frame.square()) / denom
        sync_var = (sync_sq - sync.square()).clamp_min(0.0)
        sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        raw_scores = _center_relations_k(
            self.pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)
        )

        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
        c_t = torch.einsum('niatd,njctd->nijact', unit, unit)
        denom_pair = overlap.clamp_min(1)[..., None, None]
        c_mean = c_t.sum(-1) / denom_pair
        c_sq = c_t.square().sum(-1) / denom_pair
        c_abs = c_mean.abs().mean(dim=(-2, -1)) * (overlap > 0).to(c_mean.dtype)
        c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3).mean(dim=(-2, -1)) * multi

        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = torch.tanh(raw_scores / scale)
        if q > 2:
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (k * (q - 2))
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

        raw_mag = raw_scores.abs().mean(dim=(-2, -1))
        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((overlap.log1p(), raw_mag, hop2_mag, c_disp), dim=-1)
        hop2_w = self.hop2_gate(hop2_feats).squeeze(-1)
        propagated = _center_relations_k(raw_scores + hop2_w[..., None, None] * hop2)

        # Strictly edge-local features (+ public reset flag); no global house-level ctx_* spillover.
        ctx_reset = reset[:, None, None].expand(n, q, q)
        edge_feats = torch.stack(
            (
                raw_mag,
                hop2_mag,
                c_abs,
                c_disp,
                overlap.log1p(),
                multi,
                tri_mean,
                tri_min,
                ctx_reset,
            ),
            dim=-1,
        )
        raw_gate = torch.sigmoid(self.edge_gate_net(edge_feats).squeeze(-1))
        off_diag = ~torch.eye(q, dtype=torch.bool, device=device)[None]
        edge_gate = 0.5 * (raw_gate + raw_gate.transpose(1, 2)) * off_diag
        return propagated, edge_gate
