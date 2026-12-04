"""Blind public-prefix forecasting for the complex household benchmark."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .complex_data import public_house as _public_house
from .complex_flow import (
    ComplexEdgeGatedPairForecaster, ComplexRoutineForecaster, _center_relations_k,
    joint_loss_k, pack_pairs_k, pair_objects_k, sample_order_k,
)
from .complex_graphical import OnlineChowLiuForest
from .complex_metrics import sample_independent_marginals
from .complex_routines import _inspection_posterior
from .complex_v4_flow import _direct_edge_features


def public_house(prefix):
    return _public_house(prefix, include_reset=False)


def public_batch_blind(refs, max_steps=60):
    events, valid, supports, queries = [], [], [], []
    for prefix, t in refs:
        house = public_house(prefix)
        if not 0 <= t < max_steps:
            raise ValueError(f'Step {t} outside the batch window of {max_steps}')
        past = house['history'][:t + 1].transpose(1, 2, 0, 3)
        padded = np.zeros((*past.shape[:2], max_steps, 2), dtype=np.float32)
        padded[:, :, :t + 1] = past
        events.append(padded)
        valid.append(np.arange(max_steps) <= t)
        supports.append(house['support'])
        queries.append(house['queries'][t])
    return {key: torch.from_numpy(np.stack(items)) for key, items in
            (('seq_events', events), ('seq_valid', valid), ('support', supports), ('query', queries))}


def blind_bayesian_marginals(history, redraw_eff):
    _, objects, k, _ = history.shape
    prior = np.full((objects, k), 1 / k, dtype=np.float32)
    result = []
    for window in history:
        prior = (1 - redraw_eff) * _inspection_posterior(prior, window) + redraw_eff / k
        result.append(prior)
    return np.stack(result)


class BlindBayesianFilter:
    def __init__(self, redraw_eff=0.28):
        self.redraw_eff = redraw_eff

    def probabilities(self, history, query, t):
        return blind_bayesian_marginals(history[:t + 1, query], self.redraw_eff)[-1]

    def sample(self, history, query, t, *, samples=1024, rng=None):
        return sample_independent_marginals(self.probabilities(history, query, t), samples,
                                            np.random.default_rng() if rng is None else rng)


def sample_blind_bayesian(history, query, t, redraw_eff, samples, rng):
    return BlindBayesianFilter(redraw_eff).sample(history, query, t, samples=samples, rng=rng)


class BlindChowLiuForest:
    def __init__(self, redraw_eff=0.28, alpha=0.15, mi_thresh=0.05, beta=1.5, use_partial=False):
        self.forest = OnlineChowLiuForest(redraw=redraw_eff, alpha=alpha, mi_thresh=mi_thresh,
                                          beta=beta, use_partial=use_partial)

    def fit_query(self, history, query, t):
        return self.forest.fit_query(history, np.zeros(t + 1, dtype=bool), query, t)

    def sample(self, history, query, t, *, samples=1024, rng=None):
        return self.forest.sample(history, np.zeros(t + 1, dtype=bool), query, t, samples=samples, rng=rng)


class BlindEpisodicEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.obs_proj = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.obs_gru = nn.GRU(width, width, batch_first=True)
        self.alt_mix = nn.Linear(width, width)

    def forward(self, events, valid):
        b, q, k, steps, _ = events.shape
        insp, seen = events.unbind(-1)
        channels = torch.stack((insp, seen, insp * (1 - seen), insp.sum(2, keepdim=True) - insp,
                                seen.sum(2, keepdim=True) - seen), dim=-1)
        projected = self.obs_proj(channels).flatten(0, 2)
        states, _ = self.obs_gru(projected)
        last = (valid.sum(1).long() - 1).clamp_min(0).repeat_interleave(q * k)
        h = states[torch.arange(b * q * k, device=events.device), last].reshape(b, q, k, -1)
        return h + 0.5 * self.alt_mix(h - h.mean(2, keepdim=True))


def _blind_effective_overlap(inspected, hazard):
    """First co-inspection counts once, later ones count 1 - (1-hazard)**gap."""
    b, q, _ = inspected.shape
    stay_prod = inspected.new_zeros(b, q, q)
    n_eff = torch.zeros_like(stay_prod)
    for ins in inspected.unbind(-1):
        both = (ins[:, :, None] * ins[:, None, :]) > 0.5
        n_eff = n_eff + both * (1 - stay_prod)
        stay_prod = torch.where(both, 1.0, stay_prod) * (1 - hazard)
    return n_eff


class CleanSelectiveForecaster(ComplexEdgeGatedPairForecaster):
    def __init__(self, width, history, k=4, node_dim=48):
        super().__init__(width, history, k, node_dim)
        del self.events
        self.episodic = BlindEpisodicEncoder(width)
        self.unary = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.logit_hazard = nn.Parameter(torch.logit(torch.tensor(0.25)))
        self.pre_gate_net = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 1))
        self.edge_gate_net = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))

    def encode(self, objects, furniture, seq_events, seq_valid, support):
        rows = torch.arange(len(objects), device=objects.device)[:, None, None]
        locations = furniture[rows, support]
        inventory = self.graph(torch.cat((objects.unsqueeze(2).expand_as(locations), locations), -1))
        return inventory, seq_events, seq_valid

    def _relations_and_edge_gate(self, keys, frame, inspected):
        q = keys.shape[1]
        off_diag = ~torch.eye(q, dtype=torch.bool, device=keys.device)
        overlap = inspected @ inspected.transpose(1, 2)
        hazard = self.logit_hazard.sigmoid().clamp(0.01, 0.95)
        n_eff = _blind_effective_overlap(inspected, hazard)
        raw, raw_mag, c_abs, c_disp, observed, multi = _direct_edge_features(
            self.pair_score, keys, frame, inspected, overlap, n_eff)
        log_count = n_eff.log1p()
        features = torch.stack((raw_mag, c_abs, c_disp, log_count, multi), -1)
        g0 = self.pre_gate_net(features).squeeze(-1).sigmoid()
        g0 = 0.5 * (g0 + g0.transpose(1, 2)) * observed * off_diag
        belief = g0[..., None, None] * (raw / (F.softplus(self.hop2_temp) + 0.25)).tanh()
        hop2 = torch.zeros_like(raw)
        if q > 2:
            hop2 = _center_relations_k(torch.einsum('nikam,nkjmc->nijac', belief, belief) / (q - 2))
        hop2_mag = hop2.abs().mean((-1, -2))
        weight = self.hop2_gate(torch.stack((log_count, raw_mag * g0, hop2_mag, c_disp), -1))
        propagated = _center_relations_k(g0[..., None, None] * raw + weight.unsqueeze(-1) * hop2)
        features = torch.stack((raw_mag, hop2_mag, c_abs, c_disp, log_count, g0), -1)
        gate = self.edge_gate_net(features).squeeze(-1).sigmoid()
        return propagated, 0.5 * (gate + gate.transpose(1, 2)) * off_diag

    def condition(self, latent, query):
        inventory, events, valid = latent
        rows = torch.arange(len(query), device=query.device)[:, None]
        events = events[rows, query] * valid[:, None, None, :, None]
        h = self.fusion(inventory[rows, query] + self.episodic(events, valid))
        unary = self.unary(h).squeeze(-1)
        keys = self.match(h - h.mean(2, keepdim=True))
        frame = self.frame(torch.cat((events, events.sum(2, keepdim=True) - events), -1))
        relations, gate = self._relations_and_edge_gate(keys, frame - frame.mean(2, keepdim=True),
                                                       events[..., 0].amax(2))
        # The inherited hard-potential forward expects a scalar per batch item.
        return unary, keys, unary.new_zeros(len(unary)), relations * gate[..., None, None], gate

    def forward(self, condition, x, t):
        unary, keys, _, relations, gate = condition
        zeros = unary.new_zeros(len(unary))
        return super().forward((unary, keys, zeros, relations, gate), x, t)

    @torch.no_grad()
    def edge_gate_matrix(self, latent, query):
        return self.condition(latent, query)[4]


def clean_pair_objective(model, condition, y, method, *, gate_l1=0.02):
    gate = condition[4]
    off = ~torch.eye(gate.shape[1], dtype=torch.bool, device=gate.device)
    k = model.k
    order = sample_order_k(condition)
    paired = pair_objects_k(condition, order)
    alts = y.gather(1, order)
    target = pack_pairs_k(alts, k)
    logits = model(paired, torch.full_like(target, k*k), condition[0].new_zeros(len(y)))
    table = logits.unflatten(-1, (k, k))
    table_unary = torch.stack((table.logsumexp(-1), table.logsumexp(-2)), dim=2).flatten(1, 2)
    return (joint_loss_k(model, paired, target, method, k*k)
            + 0.5 * F.cross_entropy(condition[0].flatten(0, 1), y.flatten())
            + 0.5 * F.cross_entropy(table_unary.flatten(0, 1), alts.flatten())
            + gate_l1 * gate[:, off].mean())


class BlindVanillaForecaster(ComplexRoutineForecaster):
    """True ungated Vanilla Flow / Vanilla AR baseline with matched 60-step blind encoder."""

    def __init__(self, width, history, k=4, node_dim=48):
        super().__init__(width, history, k=k, node_dim=node_dim)
        del self.events
        self.episodic = BlindEpisodicEncoder(width)
        self.unary = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, objects, furniture, seq_events, seq_valid, support):
        rows = torch.arange(len(objects), device=objects.device)[:, None, None]
        locations = furniture[rows, support]
        inventory = self.graph(torch.cat((objects.unsqueeze(2).expand_as(locations), locations), -1))
        return inventory, seq_events, seq_valid

    def condition(self, latent, query):
        inventory, events, valid = latent
        rows = torch.arange(len(query), device=query.device)[:, None]
        events = events[rows, query] * valid[:, None, None, :, None]
        h = self.fusion(inventory[rows, query] + self.episodic(events, valid))
        unary = self.unary(h).squeeze(-1)
        keys = self.match(h - h.mean(2, keepdim=True))
        return unary, keys, unary.new_zeros(len(unary))

    def forward(self, condition, x, t):
        unary, keys, _ = condition
        zeros = unary.new_zeros(len(unary))
        return super().forward((unary, keys, zeros), x, t)


def blind_vanilla_objective(model, condition, y, method):
    mask = model.k
    unary_logits = model(condition, torch.full_like(y, mask), condition[0].new_zeros(len(y)))
    return joint_loss_k(model, condition, y, method, mask) + F.cross_entropy(unary_logits.flatten(0, 1), y.flatten())
