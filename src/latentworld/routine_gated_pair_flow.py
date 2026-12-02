"""Coupling-aware gated relation memory with temporal consistency and 2-hop propagation."""
import torch
from torch import nn
import torch.nn.functional as F

from .routine_pair_flow import PairRoutineForecaster


def _center_relations(scores):
    """Zero self-edges and double-center each 2x2 pairwise potential table."""
    q = scores.shape[1]
    off_diag = ~torch.eye(q, dtype=torch.bool, device=scores.device)[None, :, :, None, None]
    scores = scores * off_diag
    scores = scores - scores.mean(-1, keepdim=True)
    scores = scores - scores.mean(-2, keepdim=True)
    return scores


class GatedPairRoutineForecaster(PairRoutineForecaster):
    """Pairwise relation memory with temporal contradiction features, 2-hop propagation, and coupling gating."""

    def __init__(self, width, history, node_dim=48):
        super().__init__(width, history, node_dim)
        frame_width = max(4, width // 4)
        self.pair_score = nn.Sequential(
            nn.Linear(width + 2 * frame_width + 1, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.hop2_temp = nn.Parameter(torch.tensor(0.5))
        self.hop2_gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
            nn.Softplus(),
        )
        self.coupling_gate = nn.Sequential(
            nn.Linear(13, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.coupling_gate[-1].bias)

    def _relation_and_gate(self, keys, frame, inspected, reset):
        overlap = torch.einsum('bit,bjt->bij', inspected, inspected)
        denom = overlap.clamp_min(1)[..., None, None, None]
        multi = (overlap > 1).to(frame.dtype)

        # Pairwise directional co-occurrence (1st moment) and temporal dispersion (2nd moment).
        sync = torch.einsum('biatd,bjctd->bijacd', frame, frame) / denom
        sync_sq = torch.einsum('biatd,bjctd->bijacd', frame.square(), frame.square()) / denom
        sync_var = (sync_sq - sync.square()).clamp_min(0.0)
        sync_std = (torch.sqrt(sync_var + 1e-6) - 1e-3) * multi[..., None, None, None]

        common = keys[:, :, None, :, None, :] * keys[:, None, :, None, :, :]
        count = overlap.log1p()[..., None, None, None].expand_as(common[..., :1])
        raw_scores = self.pair_score(torch.cat((common, sync, sync_std, count), dim=-1)).squeeze(-1)
        raw_scores = _center_relations(raw_scores)

        # Scale-invariant temporal agreement and contradiction statistics from unit-normalized frames.
        unit = F.normalize(frame, dim=-1, eps=1e-6) * inspected[:, :, None, :, None]
        u0 = unit[:, :, 0]
        c_t = torch.einsum('bitd,bjtd->bijt', u0, u0)
        denom_pair = overlap.clamp_min(1)
        c_mean = c_t.sum(-1) / denom_pair
        c_sq = c_t.square().sum(-1) / denom_pair
        c_abs = c_mean.abs() * (overlap > 0).to(c_mean.dtype)
        c_disp = (torch.sqrt((c_sq - c_mean.square()).clamp_min(0.0) + 1e-6) - 1e-3) * multi

        # Equivariant 2-hop transitive propagation across intermediate objects in the quartet.
        q = raw_scores.shape[1]
        scale = F.softplus(self.hop2_temp) + 0.25
        edge_belief = torch.tanh(raw_scores / scale)
        if q > 2:
            hop2 = torch.einsum('nikam,nkjmc->nijac', edge_belief, edge_belief) / (2.0 * (q - 2))
            hop2 = _center_relations(hop2)
        else:
            hop2 = torch.zeros_like(raw_scores)

        raw_mag = raw_scores.abs().mean(dim=(-2, -1))
        hop2_mag = hop2.abs().mean(dim=(-2, -1))
        hop2_feats = torch.stack((overlap.log1p(), raw_mag, hop2_mag, c_disp), dim=-1)
        hop2_weight = self.hop2_gate(hop2_feats).squeeze(-1)
        propagated = _center_relations(raw_scores + hop2_weight[..., None, None] * hop2)

        # Permutation- and alternative-flip-invariant quartet coupling evidence.
        left, right = torch.triu_indices(q, q, offset=1, device=raw_scores.device)
        p_mag = raw_mag[:, left, right]
        p_c_abs = c_abs[:, left, right]
        p_c_disp = c_disp[:, left, right]
        p_cov = overlap[:, left, right].log1p()
        p_multi = multi[:, left, right].mean(dim=-1, keepdim=True)
        if q >= 3:
            tri_idx = torch.combinations(torch.arange(q, device=raw_scores.device), r=3)
            s_ij = edge_belief[:, :, :, 0, 0]
            tri = (
                s_ij[:, tri_idx[:, 0], tri_idx[:, 1]]
                * s_ij[:, tri_idx[:, 1], tri_idx[:, 2]]
                * s_ij[:, tri_idx[:, 0], tri_idx[:, 2]]
            )
            tri_mean = tri.mean(dim=-1, keepdim=True)
            tri_min = tri.amin(dim=-1, keepdim=True)
        else:
            tri_mean = raw_scores.new_zeros(len(raw_scores), 1)
            tri_min = tri_mean

        evidence = torch.cat(
            (
                p_mag.mean(-1, keepdim=True),
                p_mag.amax(-1, keepdim=True),
                p_mag.amin(-1, keepdim=True),
                p_c_abs.mean(-1, keepdim=True),
                p_c_abs.amax(-1, keepdim=True),
                p_c_disp.mean(-1, keepdim=True),
                p_c_disp.amax(-1, keepdim=True),
                p_cov.mean(-1, keepdim=True),
                p_cov.amin(-1, keepdim=True),
                p_multi,
                tri_mean,
                tri_min,
                reset[:, None],
            ),
            dim=-1,
        )
        gate = torch.sigmoid(self.coupling_gate(evidence))
        return propagated, gate

    def _extract_frames(self, history, query):
        rows = torch.arange(len(query), device=query.device)[:, None]
        events = history[rows, query].unflatten(-1, (-1, 2))
        inspected = events[..., 0].amax(2)
        frame = self.frame(torch.cat((events, events.flip([2])), dim=-1))
        frame = frame - frame.mean(2, keepdim=True)
        return frame, inspected

    def condition(self, latent, query, reset, *, periods=None):
        inventory, history = latent
        unary, keys, reset = super(PairRoutineForecaster, self).condition(inventory, query, reset)
        frame, inspected = self._extract_frames(history, query)
        propagated, gate = self._relation_and_gate(keys, frame, inspected, reset)
        # Scaling keys by sqrt(gate) scales the bilinear RoutineForecaster interaction by gate too.
        gated_keys = keys * (gate.view(-1, 1, 1, 1) + 1e-6).sqrt()
        gated_relations = propagated * gate.view(-1, 1, 1, 1, 1)
        return unary, gated_keys, reset, gated_relations

    @torch.no_grad()
    def coupling_gate_values(self, latent, query, reset):
        """Return per-query learned coupling confidence gate in (0, 1) for diagnostics."""
        inventory, history = latent
        _, keys, reset = super(PairRoutineForecaster, self).condition(inventory, query, reset)
        frame, inspected = self._extract_frames(history, query)
        _, gate = self._relation_and_gate(keys, frame, inspected, reset)
        return gate.squeeze(-1)
