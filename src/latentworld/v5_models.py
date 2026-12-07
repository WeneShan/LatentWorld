"""Blind general-Q selective forecasting, matched gate interventions and deployment."""
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import voi_query_planner as legacy
from . import v5_factorized_search as search
from .blind_routine_flow import CleanSelectiveForecaster, _blind_effective_overlap
from .complex_flow import (MASK_TIME_MAX, ComplexRoutineForecaster, _center_relations_k,
                           draw_tokens_k, pack_pairs_k, pair_objects_k, unpack_pairs_k)
from .complex_v4_flow import _direct_edge_features


def _hop2(messages):
    q = messages.shape[1]
    if q <= 2:
        return torch.zeros_like(messages)
    return _center_relations_k(torch.einsum('nikam,nkjmc->nijac', messages, messages) / (q-2))


def _pack(alts, k):
    pairs = alts.shape[1] // 2
    packed = pack_pairs_k(alts[:, :2*pairs], k)
    return torch.cat([packed, alts[:, -1:]], 1) if alts.shape[1] % 2 else packed


def _unpack(tokens, q, k):
    alts = unpack_pairs_k(tokens[:, :q//2], k)
    if q % 2:
        last = tokens[:, -1:]
        alts = torch.cat([alts, torch.where(last == k*k, k, last)], 1)
    return alts


def _permute(condition, order):
    out = pair_objects_k(condition, order)
    if len(condition) == 6:
        out += (condition[5].gather(1, order[..., None].expand_as(condition[5])),)
    return out


def _joint_loss(model, cond, target, method):
    n, h = target.shape
    mask = model.k ** 2
    if method == "ar":
        order = torch.rand(n, h, device=target.device).argsort(-1)
        count = torch.randint(h, (n,), device=target.device)
        x = torch.where(order.argsort(-1) < count[:, None], target, mask)
        rows = torch.arange(n, device=target.device)
        nxt = order[rows, count]
        return F.cross_entropy(model(cond, x, count.float()/h)[rows, nxt], target[rows, nxt])
    if method != "flow":
        raise ValueError("method must be flow or ar")
    # Linear discrete mixture path, source = absorbing mask. At a revealed
    # token the readout is exactly the known target, so its generalized KL
    # term vanishes. At a masked token the term is CE/(1-t).
    t = torch.rand(n, device=target.device) * MASK_TIME_MAX
    masked = torch.rand(target.shape, device=target.device) < (1-t[:, None])
    x = torch.where(masked, mask, target)
    logits = F.pad(model(cond, x, t), (0, 1), value=-1e9)
    log_p = logits.log_softmax(-1)
    log_target = log_p.gather(-1, target[..., None]).squeeze(-1)
    p_current = log_p.exp().gather(-1, x[..., None]).squeeze(-1)
    delta = (x == target).to(log_p.dtype)
    jump = 1. / (1. - t[:, None])
    return (-jump * (p_current - delta + (1. - delta) * log_target)).mean()


class V5SelectiveForecaster(CleanSelectiveForecaster):
    """Selective Flow / AR with matched direct and two-hop message switches.

    Real objects are randomly paired, with one categorical token for the last
    object when Q is odd. The final gate and auxiliary features always use
    the reference gated graph, including during a frozen-weight intervention.
    """
    def __init__(self, width, history, k=4, node_dim=48, *, direct_gate=True, hop2_gate=True,
                 enable_hop2=True):
        super().__init__(width, history, k=k, node_dim=node_dim)
        self.direct_gate = bool(direct_gate)
        self.use_hop2_gate = bool(hop2_gate)  # hop2_gate itself is the inherited learned weight net.
        self.enable_hop2 = bool(enable_hop2)

    def _relations_and_edge_gate(self, keys, frame, inspected):
        q = keys.shape[1]
        off = ~torch.eye(q, dtype=torch.bool, device=keys.device)
        overlap = inspected @ inspected.transpose(1, 2)
        n_eff = _blind_effective_overlap(inspected, self.logit_hazard.sigmoid().clamp(.01, .95))
        raw, magnitude, match, dispersion, observed, multi = _direct_edge_features(
            self.pair_score, keys, frame, inspected, overlap, n_eff)
        count = n_eff.log1p()
        features = torch.stack((magnitude, match, dispersion, count, multi), -1)
        z = self.pre_gate_net(features).squeeze(-1).sigmoid()
        z = .5 * (z + z.transpose(1, 2)) * observed * off
        edges = (raw / (F.softplus(self.hop2_temp) + .25)).tanh()
        reference = _hop2(z[..., None, None] * edges)
        hop_mag = reference.abs().mean((-1, -2))
        weight = self.hop2_gate(torch.stack((count, magnitude*z, hop_mag, dispersion), -1))
        h = reference if self.use_hop2_gate else _hop2(off[..., None, None] * edges)
        direct = z if self.direct_gate else off
        scores = direct[..., None, None] * raw
        if self.enable_hop2:
            scores = scores + weight.unsqueeze(-1) * h
        gate_features = torch.stack((magnitude, hop_mag, match, dispersion, count, z), -1)
        gate = self.edge_gate_net(gate_features).squeeze(-1).sigmoid()
        return _center_relations_k(scores), .5 * (gate + gate.transpose(1, 2)) * off

    def condition_public(self, batch):
        support = batch["support"]
        valid = batch.get("valid_alt")
        events = batch["seq_events"]
        if valid is not None:
            if valid.shape != support.shape or valid.dtype != torch.bool or not valid.any(-1).all():
                raise ValueError("valid_alt must be Boolean and contain a valid slot per object")
            support = support.masked_fill(~valid, 0)
            events = events * valid[..., None, None]
        latent = self.encode(batch["objects"], batch["furniture"], events, batch["seq_valid"], support)
        if valid is not None:
            latent = (latent[0] * valid[..., None], *latent[1:])
        query = batch["query"]
        condition = self.condition(latent, query)
        if valid is not None and not valid.all():
            rows = torch.arange(len(query), device=query.device)[:, None]
            query_valid = valid[rows, query]
            condition = (condition[0].masked_fill(~query_valid, -1e9), *condition[1:], query_valid)
        return condition

    def forward(self, condition, x, t):
        unary, keys, zero, relations, gate = condition[:5]
        n, q, k = unary.shape
        if q % 2 == 0:
            logits = super().forward(condition[:5], x, t)
        else:
            alts = _unpack(x, q, k)
            single = ComplexRoutineForecaster.forward(self, (unary, keys, zero), alts, t, edge_gate=gate)
            members = torch.arange(q, device=x.device) // 2
            visible = (alts != k)[:, None, :] & (members[:, None] != members[None, :])
            index = alts.clamp_max(k-1)[:, None, :, None, None].expand(n, q, q, k, 1)
            single = single + (relations.gather(-1, index).squeeze(-1) * visible[..., None]).sum(2)
            first = torch.arange(0, q-1, 2, device=x.device)
            scores = (single[:, first, :, None] + single[:, first+1, None, :]
                      + relations[:, first, first+1]).flatten(2)
            last = F.pad(single[:, -1:], (0, k*k-k), value=-1e9)
            scores = torch.cat([scores, last], 1)
            known = torch.zeros_like(scores).masked_fill(x[..., None] != torch.arange(k*k, device=x.device), -1e9)
            logits = torch.where((x == k*k)[..., None], scores, known)
        if len(condition) == 6:
            valid = condition[5]
            pairs = q//2
            allowed = (valid[:, :2*pairs:2, :, None] & valid[:, 1:2*pairs:2, None, :]).flatten(2)
            if q % 2:
                allowed = torch.cat([allowed, F.pad(valid[:, -1:], (0, k*k-k), value=False)], 1)
            logits = logits.masked_fill(~allowed, -1e9)
        return logits

    def loss(self, condition, y, method="flow", *, gate_l1=.02):
        n, q, k = condition[0].shape
        if (y.shape != (n, q) or y.dtype != torch.long or ((y < 0) | (y >= k)).any()
                or (len(condition) == 6 and not condition[5].gather(-1, y[..., None]).all())):
            raise ValueError("Expected one valid target slot per object")
        order = torch.rand(n, q, device=y.device).argsort(-1)
        cond = _permute(condition, order)
        alts = y.gather(1, order)
        target = _pack(alts, k)
        logits = self(cond, torch.full_like(target, k*k), condition[0].new_zeros(n))
        joint = _joint_loss(self, cond, target, method)
        table = logits[:, :q//2].unflatten(-1, (k, k))
        marginal = torch.stack([table.logsumexp(-1), table.logsumexp(-2)], dim=2).flatten(1, 2)
        if q % 2:
            marginal = torch.cat([marginal, logits[:, -1:, :k]], 1)
        off = ~torch.eye(q, device=y.device, dtype=torch.bool)
        penalty = condition[4][:, off].mean() if q > 1 else joint.new_zeros(())
        return (joint + .5 * F.cross_entropy(condition[0].flatten(0, 1), y.flatten())
                + .5 * F.cross_entropy(marginal.flatten(0, 1), alts.flatten()) + gate_l1 * penalty)

    @torch.no_grad()
    def sample(self, condition, n, method="flow", *, generator=None):
        if not isinstance(n, (int, np.integer)) or n < 1 or method not in ("flow", "ar"):
            raise ValueError("Expected positive sample count and flow/ar method")
        batch, q, k = condition[0].shape
        result = []
        for start in range(0, n, 128):
            size = min(n-start, 128)
            expanded = tuple(x.repeat_interleave(size, dim=0) for x in condition)
            order = torch.rand(batch*size, q, device=expanded[0].device, generator=generator).argsort(-1)
            cond = _permute(expanded, order)
            tokens = draw_tokens_k(self, cond, method, (q+1)//2, k*k, generator=generator)
            alts = _unpack(tokens, q, k)
            result.append(torch.empty_like(alts).scatter_(1, order, alts).reshape(batch, size, q).cpu())
        return torch.cat(result, dim=1).numpy()


def _clock_mixture(base, partition, reference):
    """Two public predictive regimes, allocated by the fraction of displaced objects.

    In the empirical component the high-turnover responsibility is the fraction
    of seen objects differing from their last public sites. Without seen objects
    the score is mean marginal rarity. The unstructured product tail receives
    its mean score analytically and keeps its original conditional shape.
    """
    q, r = base.product.shape
    marg = base.marginals()
    if reference is None:
        reference = np.full(q, -1, dtype=int)
    reference = np.asarray(reference)
    if (reference.shape != (q,) or not np.issubdtype(reference.dtype, np.integer)
            or np.any((reference < -1) | (reference >= r))):
        raise ValueError("clock_reference needs a public physical site or -1 per object")
    seen = reference >= 0
    if seen.any():
        empirical = (base.states[:, seen] != reference[seen]).mean(1)
        tail = (1-base.product[np.flatnonzero(seen), reference[seen]]).mean()
    else:
        empirical = (1-marg[np.arange(q), base.states]).mean(1)
        tail = (1 - (marg * base.product).sum(1)).mean()
    components, weights = [], []
    for responsibility, tail_share in ((1-empirical, 1-tail), (empirical, tail)):
        world_mass = base.weights * (base.empirical_weight * responsibility)
        empirical_mass = world_mass.sum()
        fallback = tail_share * base.fallback_weight
        total = empirical_mass + fallback
        if total <= 0:
            continue
        keep = world_mass > 0
        normalized = world_mass[keep] / empirical_mass if empirical_mass else np.empty(0)
        conditional = legacy.Belief(base.states[keep], normalized, empirical_mass/total, base.product,
                                    base.trained_sites, fallback/total, base.legal_sites)
        components.append(search.project_belief(conditional, partition))
        weights.append(total)
    return search.FactorizedBelief.mixture(weights, components)


def structure_scores(condition, kind="gate"):
    """Return a symmetric public affinity [B,Q,Q] for a locked score family.

    Coupling magnitude uses mean absolute deployed W over slot pairs and a
    monotone map x/(1+x) into the selector's unit interval. Fit thresholds
    and selector weights separately for each choice of score.
    """
    if kind == "gate":
        return condition[4]
    if kind != "|W|":
        raise ValueError("Expected gate or |W|")
    magnitude = condition[3].abs().mean((-1,-2))
    magnitude = .5*(magnitude+magnitude.transpose(1,2))
    return magnitude/(1.+magnitude)


def belief_from_draws(draws, support, num_receptacles, *, valid_alt=None, full_map=False,
                      epsilon=.02, beta=1.):
    """Construct the shared smoothed physical bank once before comparing projections."""
    support = np.asarray(support)
    valid = np.ones_like(support,bool) if valid_alt is None else np.asarray(valid_alt,bool)
    # Validate the map before using it to index the legal mask.
    _,_,trained = legacy._slot_map(support,valid,num_receptacles)
    return legacy.init_belief(draws,support,valid,num_receptacles,epsilon=epsilon,beta=beta,
                              legal_sites=None if full_map else trained)


def build_deployment(mode, base, *, partition=None, scores=None, n_eff=None, pair_counts=None,
                     decision_example=None, selector_weights=None, threshold=.5, n_clusters=2,
                     min_n_eff=2., seed=0, clock_reference=None):
    """Project a shared smoothed physical forecast. A supplied partition is already locked."""
    q = len(base.product)
    if mode == "monolithic":
        groups = (tuple(range(q)),)
    elif mode == "analytic_product":
        groups = tuple((j,) for j in range(q))
    elif mode == "chow_liu_tree":
        return search.chow_liu_tree(base)
    elif mode == "gate_cc":
        groups = search.gate_threshold_cc(scores, n_eff, threshold, min_n_eff)
    elif mode == "mi_spectral":
        groups = search.exposure_mi_spectral(pair_counts, n_eff, k=n_clusters)
    elif mode in ("learned_factorized", "random_size_matched", "learned_clock_m2", "oracle_partition"):
        groups = partition
        if groups is None:
            if mode == "oracle_partition" or decision_example is None or selector_weights is None:
                raise ValueError(f"{mode} requires an explicit partition or public learned selection inputs")
            groups = search.decision_aligned_selector(decision_example, weights=selector_weights,
                                                      min_n_eff=min_n_eff)
        if mode == "random_size_matched":
            groups = search.random_size_matched(groups, seed=seed)
        if mode == "learned_clock_m2":
            return _clock_mixture(base, groups, clock_reference)
    else:
        raise ValueError(f"Unknown matched-draw deployment mode {mode}")
    return search.project_belief(base, groups)


@torch.no_grad()
def reencode_belief(model, batch, partition, num_receptacles, *, samples=1024, generator=None,
                    full_map=False):
    """Recompute the public condition separately on each block of a single query.

    Up to five objects use an exactly normalized symmetric unary-plus-pair MRF
    over valid slots. Larger blocks use fresh conditional Flow samples. This
    ablation changes the forecast and generally changes singleton marginals.
    """
    query = batch["query"]
    if query.ndim != 2 or len(query) != 1:
        raise ValueError("Block re-encoding expects a single public query")
    groups = search._checked_partition(partition, query.shape[1])
    r = int(num_receptacles)
    if r <= 0 or r != num_receptacles:
        raise ValueError("Invalid physical site count")
    blocks = []
    for group in groups:
        ix = list(group)
        subquery = query[:, ix]
        cond = model.condition_public(dict(batch, query=subquery))
        support = batch["support"][0, subquery[0]].cpu().numpy()
        valid = (np.ones(support.shape, bool) if "valid_alt" not in batch
                 else batch["valid_alt"][0, subquery[0]].cpu().numpy())
        trained = np.zeros((len(ix), r), bool)
        i, k = np.nonzero(valid)
        if np.any((support[i, k] < 0) | (support[i, k] >= r)):
            raise ValueError("Public candidate outside the physical map")
        trained[i, support[i, k]] = True
        legal = None if full_map else trained
        if len(ix) <= 5:
            states = np.array(list(product(*(np.flatnonzero(row) for row in valid))), dtype=int)
            slots = torch.as_tensor(states, device=query.device)
            unary, rel = cond[0][0], cond[3][0]
            logit = unary[torch.arange(len(ix), device=query.device), slots].double().sum(1)
            # The two directed predictions define a symmetric pair energy.
            for a in range(len(ix)):
                for b in range(a+1, len(ix)):
                    logit += .5*(rel[a,b,slots[:,a],slots[:,b]].double()
                                 + rel[b,a,slots[:,b],slots[:,a]].double())
            weights = logit.softmax(0).cpu().numpy()
            physical = support[np.arange(len(ix)), states]
            unique, ids = np.unique(physical, axis=0, return_inverse=True)
            mass = np.bincount(ids, weights, minlength=len(unique))
            marg = np.array([np.bincount(col, mass, minlength=r) for col in unique.T])
            local = legacy.Belief(unique, mass, 1., marg, trained, 0., legal)
        else:
            draws = model.sample(cond, samples, generator=generator)[0]
            local = legacy.init_belief(draws, support, valid, r, legal_sites=legal)
        blocks.append(search.FactorBlock(group, local))
    return search.FactorizedBelief(blocks)
