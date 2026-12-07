"""V5 compact-library batched replay for independent inspections and M=1.

The same ten proposal slots serve every arm. A common product of initial
marginals is updated by direct public evidence for proposal construction.
Actual arm posteriors evaluate each prefix and condition on all observations.
The library ranks a sweep by expected first-visit detections per cost from
the current position. It forces each of three starting sites, tries a sweep,
consecutive doubles, and a return after the best alternative. The last sweep
conditions the public product on the most uncertain unresolved object's MAP
answer. Unit inspection cost. Ties within 1e-10 select the first proposal.
"""
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from . import voi_query_planner as legacy
from .v5_factorized_search import _detection_grid, _inspection_coin, _physical_map

LIBRARY_VERSION = 'compact-ten-public-product-v1'
COST_TIE_ATOL = 1e-10
# Matched arms revisit many of the same seed/site/ordinal/channel keys.
_cached_coin = lru_cache(maxsize=65_536)(_inspection_coin)


def _tensor_library(marg, dist, pos, active, counts, horizon, cap, detect, full):
    b, q, r = marg.shape
    device = marg.device
    rows = torch.arange(b, device=device)
    sites = torch.arange(r, device=device)
    gain = (marg * detect * active[:, :, None]).sum(1)
    available = (counts < cap) & (full[:, None] | (gain > 0))
    rate = gain / (1 + dist[rows, pos, :r])
    order = rate.masked_fill(~available, -torch.inf).argsort(descending=True, stable=True)
    rank = order.argsort()
    # One token per available site-local visit ordinal.
    token = torch.arange(r*cap, device=device)
    site, ordinal = token // cap, token % cap
    valid = available[:, site] & (ordinal < (cap-counts)[:, site])
    sweep = ordinal*r + rank[:, site]
    double = rank[:, site]*cap + ordinal
    all_keys = []
    for i in range(min(3, r)):
        first = torch.where(available[rows, order[:, i]], order[:, i], order[:, 0])
        token0 = (first[:, None] == site) & (ordinal == 0)
        token1 = (first[:, None] == site) & (ordinal == 1)
        all_keys.append(sweep.masked_fill(token0, -3))
        all_keys.append(double.masked_fill(token0, -3).masked_fill(token1, -2))
        alt_rank = gain / (1 + dist[rows, first, :r])
        alt_rank = alt_rank.masked_fill(~available | (sites == first[:, None]), -torch.inf)
        alt = alt_rank.argmax(1)
        has_alt = available.sum(1) > 1
        alt_token = (site == alt[:, None]) & (ordinal == 0) & has_alt[:, None]
        all_keys.append(sweep.masked_fill(token0, -3).masked_fill(alt_token, -2).masked_fill(token1, -1))
    entropy = -(marg * marg.clamp_min(1e-300).log()).sum(2)
    obj = entropy.masked_fill(~active, -torch.inf).argmax(1)
    answer = marg[rows, obj].argmax(1)
    conditional_gain = gain - marg[rows, obj] * detect[rows, obj]
    conditional_gain[rows, answer] += detect[rows, obj, answer]
    conditional_rate = conditional_gain / (1 + dist[rows, pos, :r])
    cr = conditional_rate.masked_fill(~available, -torch.inf).argsort(descending=True, stable=True).argsort()
    all_keys.append(ordinal*r + cr[:, site])
    keys = torch.stack(all_keys, dim=1).masked_fill(~valid[:, None], r*cap + 1)
    picks = keys.argsort(dim=-1, stable=True)[:, :, :min(horizon, r*cap)]
    site_seq = site[picks].masked_fill(~valid[:, None, :].expand_as(keys).gather(2, picks), r)
    # Keep duplicates padded internally and exclude later duplicates from policy.
    dups = (site_seq[:, :, None] == site_seq[:, None, :]).all(3).tril(-1).any(2)
    return site_seq, ~dups


def compact_routes(marginal, dist, pos, unfound, counts, H_max, max_revisits, det_prob, *, full_map=False):
    """Scalar public library in decision tie order, with duplicate routes removed."""
    p = np.asarray(marginal, dtype=float)
    q, r = p.shape
    dist = _physical_map(dist, pos, r)
    unknown = np.asarray(unfound)
    counts = np.asarray(counts)
    if (unknown.shape != (q,) or unknown.dtype != bool or counts.shape != (r,)
            or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0)
            or not isinstance(H_max, (int, np.integer)) or H_max < 0
            or not isinstance(max_revisits, (int, np.integer)) or max_revisits < 1):
        raise ValueError('Invalid public planning state or budget')
    if not unknown.any() or H_max == 0:
        return np.empty((1, 0), int)
    tensor = lambda x: torch.as_tensor(np.array(x, copy=True))[None]
    routes, keep = _tensor_library(tensor(p), tensor(dist), tensor(pos), tensor(unknown),
                                   tensor(counts), H_max, max_revisits,
                                   tensor(_detection_grid(det_prob, p.shape)), tensor(full_map))
    routes = routes[0, keep[0]].numpy()
    return routes[:, routes[0] < r]


class _BlockBatch:
    """Equally sized object scopes, padded only along the particle axis."""
    def __init__(self, records, device):
        episodes, indices, local = zip(*records)
        self.ep = torch.as_tensor(episodes, device=device)
        self.ix = torch.as_tensor(indices, device=device)
        self.width = len(indices[0])
        n = max((len(x.states) if x.empirical_weight else 0 for x in local), default=0)
        states = np.zeros((len(local), self.width, n), np.int64)
        weights = np.zeros((len(local), n))
        for i, d in enumerate(local):
            if d.empirical_weight:
                m = len(d.states)
                states[i, :, :m] = d.states.T
                weights[i, :m] = d.empirical_weight * d.weights
        self.states = torch.as_tensor(states, device=device)
        self.weights = torch.as_tensor(weights, device=device)
        self.tail = torch.as_tensor([d.fallback_weight for d in local], dtype=torch.float64, device=device)
        self.product = torch.as_tensor(np.stack([d.product for d in local]), dtype=torch.float64, device=device)

    def integrate(self, evidence):
        # evidence [B,L,Q,R]. Chunk by L to bound empirical workspace.
        groups, n = self.weights.shape
        stride = max(1, min(evidence.shape[1], 2_000_000 // max(1, groups*n)))
        results = []
        for start in range(0, evidence.shape[1], stride):
            ev = evidence[:, start:start+stride]
            tail = self.tail[:, None]
            particles = None
            for j in range(self.width):
                likelihood = ev[self.ep, :, self.ix[:, j], :]
                tail = tail * torch.einsum('glr,gr->gl', likelihood, self.product[:, j])
                if n:
                    indices = self.states[:, j, None, :].expand(-1, likelihood.shape[1], -1)
                    selected = likelihood.gather(2, indices)
                    particles = selected if particles is None else particles * selected
            if n:
                tail = tail + torch.einsum('gln,gn->gl', particles, self.weights)
            results.append(tail)
        return torch.cat(results, 1)

    def _empirical_events(self, first, second, active, detect):
        """Yield chunked particle-weighted completion increments and their times."""
        groups, particles = self.weights.shape
        proposals = first.shape[1]
        chunk = max(1, 600_000 // (groups * proposals * self.width))
        for start in range(0, particles, chunk):
            states = self.states[:, :, start:start + chunk]
            mass = self.weights[:, start:start + chunk]
            last_first = None
            second_times, bonuses = [], []
            for j in range(self.width):
                sites = states[:, j]
                unresolved = active[self.ep, self.ix[:, j], None]
                indices = sites[:, None].expand(-1, proposals, -1)
                when = first[self.ep].gather(2, indices)
                when = torch.where(unresolved[:, None], when, 0)
                last_first = when if last_first is None else torch.maximum(last_first, when)
                rate = detect[self.ep[:, None], self.ix[:, j, None], sites]
                mass = mass * torch.where(unresolved, rate, 1.)
                second_times.append(second[self.ep].gather(2, indices))
                bonuses.append(torch.where(unresolved, 1.-rate, 0.))
            value = mass[:, None].expand(-1, proposals, -1)
            times, permutation = torch.stack(second_times, dim=3).sort(dim=3)
            bonus = torch.stack(bonuses, dim=2)[:, None].expand_as(times).gather(3, permutation)
            events = [(last_first, value)]
            for j in range(self.width):
                gain = value * bonus[..., j]
                events.append((torch.maximum(times[..., j], last_first), gain))
                value = value + gain
            yield states, events

    def two_visit_prefix(self, evidence, first, second, active, detect, horizon):
        """Accumulate first/second visit completion increments over the route."""
        groups = len(self.ep)
        proposals = first.shape[1]
        tail = self.tail[:, None]
        for j in range(self.width):
            likelihood = evidence[self.ep, :, self.ix[:, j]]
            tail = tail * torch.einsum('glr,gr->gl', likelihood, self.product[:, j])
        # H+1 absorbs never-visited sites and visits beyond the available horizon.
        histogram = evidence.new_zeros(groups, proposals, horizon + 2)
        for _, events in self._empirical_events(first, second, active, detect):
            for time, gain in events:
                histogram.scatter_add_(2, time, gain)
        return tail + histogram.cumsum(2)[:, :, 1:horizon + 1].reshape(groups, -1)

    def answer_savings(self, evidence, outside_charges, active, detect, first, second):
        """Answer masses and joint expected savings for every route and object.

        outside_charges[g,m,h] multiplies a local prefix completion probability
        by the other blocks' completion probabilities and the subsequent charge.
        """
        groups, routes, horizon = outside_charges.shape
        sites = evidence.shape[-1]
        local = evidence[self.ep[:, None], :, self.ix]
        # [G,W,M*H,R] -> [G,M,H,W]. A slot's contribution to the
        # independent tail includes the completion of every other local row.
        tail_completion = (local * self.product[:, :, None]).sum(3).transpose(1, 2)
        tail_others = _leave_one_out(tail_completion).reshape(groups, routes, horizon, self.width)
        local_charges = (outside_charges[:, :, :, None] * tail_others
                         * self.tail[:, None, None, None])
        result = torch.einsum('gmhw,gwmhr,gwr->gmwr', local_charges,
                              local.reshape(groups, self.width, routes, horizon, sites), self.product)
        marginal = self.tail[:, None, None] * self.product
        for j in range(self.width):
            marginal[:, j].scatter_add_(1, self.states[:, j], self.weights)
        if first is not None:
            # A particle's completion increments at t save each still-unpaid
            # charge at h>=t. The suffix sum contracts all prefixes at once.
            suffix = outside_charges.flip((2,)).cumsum(2).flip((2,))
            suffix = torch.cat((suffix[:, :, :1], suffix, torch.zeros_like(suffix[:, :, :1])), 2)
            for states, events in self._empirical_events(first, second, active, detect):
                savings = sum(gain * suffix.gather(2, when) for when, gain in events)
                for j in range(self.width):
                    dest = states[:, j, None].expand(-1, routes, -1)
                    result[:, :, j].scatter_add_(2, dest, savings)
        else:
            # Arbitrary visit caps: directly integrate prefixes for each world,
            # with bounded particle chunks and no query-by-answer replicates.
            chunk = max(1, 700_000 // (groups * routes * horizon))
            for start in range(0, self.weights.shape[1], chunk):
                states = self.states[:, :, start:start + chunk]
                weight = self.weights[:, None, start:start + chunk]
                for j in range(self.width):
                    gather = states[:, j, None].expand(-1, routes * horizon, -1)
                    weight = weight * local[:, j].gather(2, gather)
                savings = (weight.reshape(groups, routes, horizon, -1) * outside_charges[:, :, :, None]).sum(2)
                for j in range(self.width):
                    result[:, :, j].scatter_add_(2, states[:, j, None].expand(-1, routes, -1), savings)
        return marginal, result

    def condition(self, evidence):
        local = evidence[self.ep[:, None], self.ix]
        updated = self.product * local
        normal = updated.sum(2)
        tail = self.tail * normal.prod(1)
        w = self.weights * local.gather(2, self.states).prod(1)
        z = tail + w.sum(1)
        safe = torch.where(z > 0, z, 1.)
        self.product = torch.where(normal[:, :, None] > 0, updated / normal.clamp_min(1e-300)[:, :, None], self.product)
        self.tail = tail / safe
        self.weights = w / safe[:, None]
        return z


def _leave_one_out(values):
    """Product of all last-axis coordinates except the current coordinate."""
    one = torch.ones_like(values[..., :1])
    before = torch.cat((one, values[..., :-1].cumprod(-1)), dim=-1)
    after = torch.cat((values[..., 1:].flip((-1,)).cumprod(-1).flip((-1,)), one), dim=-1)
    return before * after


class _PackedBeliefs:
    """M=1 product of particle/product-mixture factors, arbitrary partitions."""
    def __init__(self, beliefs, device):
        b = len(beliefs)
        self.q, self.r = beliefs[0].shape
        self.device = device
        grouped = defaultdict(list)
        singleton = np.zeros((b, self.q, self.r))
        for i, belief in enumerate(beliefs):
            if len(belief.components) != 1 or belief.shape != (self.q, self.r):
                raise ValueError('Batch requires M=1 beliefs with a common Q,R')
            for block in belief.components[0]:
                d = block.distribution
                if not isinstance(d, legacy.Belief):
                    raise ValueError('Batch supports particle and independent factor distributions')
                if len(block.indices) == 1 or d.empirical_weight == 0:
                    singleton[i, list(block.indices)] = d.marginals()
                else:
                    grouped[len(block.indices)].append((i, block.indices, d))
        self.groups = [_BlockBatch(g, device) for g in grouped.values()]
        self.single = torch.as_tensor(singleton, device=device)
        self.has_single = self.single.sum(2) > 0

    def costs(self, routes, pos, active, dist, detect, penalty, *, two_visits=False):
        b, m, h = routes.shape
        r = self.r
        good = routes < r
        visits = torch.nn.functional.one_hot(routes, num_classes=r+1)[..., :r].cumsum(2)
        likelihood = 1. - (1.-detect[:, None, None]) ** visits[:, :, :, None, :]
        likelihood = torch.where(active[:, None, None, :, None], likelihood, 1.)
        evidence = likelihood.reshape(b, m*h, self.q, r)
        p = torch.einsum('blqr,bqr->blq', evidence, self.single)
        complete = torch.where(self.has_single[:, None], p, 1.).prod(2)
        if two_visits and self.groups:
            first = (visits < 1).sum(2) + 1
            second = (visits < 2).sum(2) + 1
        for group in self.groups:
            if two_visits and h > 2 * group.width:
                value = group.two_visit_prefix(evidence, first, second, active, detect, h)
            else:
                value = group.integrate(evidence)
            complete.scatter_reduce_(0, group.ep[:, None].expand_as(value), value, reduce='prod')
        complete = complete.clamp(0, 1).reshape(b, m, h)
        previous = torch.cat((pos[:, None, None].expand(-1, m, 1), routes[:, :, :-1]), dim=2)
        rr = torch.arange(b, device=routes.device)[:, None, None]
        expense = (dist[rr, previous, routes]+1) * good
        survival = 1 - torch.cat((~active.any(1)[:,None,None].expand(-1,m,1), complete[:,:,:-1]), dim=2)
        return (survival * expense).sum(2) + penalty*(1.-complete[:,:,-1])

    def answer_route_costs(self, routes, pos, active, dist, detect, penalty, *, two_visits):
        """Exact p(X_i=s) J(route | X_i=s) for all [batch,route,object,site].

        Queries disclose location only. Thus an answered object still enters
        the completion probability and must be physically detected.
        """
        batch, proposals, horizon = routes.shape
        r = self.r
        visits = torch.nn.functional.one_hot(routes, num_classes=r + 1)[..., :r].cumsum(2)
        likelihood = 1. - (1. - detect[:, None, None]) ** visits[:, :, :, None, :]
        likelihood = torch.where(active[:, None, None, :, None], likelihood, 1.)
        evidence = likelihood.reshape(batch, proposals * horizon, self.q, r)
        first = (visits < 1).sum(2) + 1 if two_visits and self.groups else None
        second = (visits < 2).sum(2) + 1 if first is not None else None
        # Treat every block as one factor living at its first object index.
        # Its other object coordinates have multiplicative identity here.
        factor = torch.einsum('blqr,bqr->blq', evidence, self.single)
        factor = torch.where(self.has_single[:, None], factor, 1.)
        for group in self.groups:
            if group.width == self.q:
                continue  # There are no outside factors in this episode.
            if first is not None and horizon > 2 * group.width:
                mass = group.two_visit_prefix(evidence, first, second, active, detect, horizon)
            else:
                mass = group.integrate(evidence)
            factor[group.ep, :, group.ix[:, 0]] = mass
        outside = _leave_one_out(factor).reshape(batch, proposals, horizon, self.q)
        previous = torch.cat((pos[:, None, None].expand(-1, proposals, 1), routes[:, :, :-1]), 2)
        row = torch.arange(batch, device=routes.device)[:, None, None]
        charges = (1. + dist[row, previous, routes]) * (routes < r)
        # Prefix h (one-based) saves visit h+1; the final prefix saves the penalty.
        following = torch.cat((charges[:, :, 1:], torch.full_like(charges[:, :, :1], penalty)), dim=2)
        outside_charges = outside * following[:, :, :, None]
        savings = torch.einsum('bmhq,bmhqr,bqr->bmqr', outside_charges, likelihood, self.single)
        marginal = self.single.clone()
        for group in self.groups:
            local_outside = outside_charges[group.ep, :, :, group.ix[:, 0]]
            local_mass, local_save = group.answer_savings(evidence, local_outside, active, detect, first, second)
            marginal[group.ep[:, None], group.ix] = local_mass
            savings[group.ep[:, None], :, group.ix] = local_save.transpose(1, 2)
        # The first travel charge is only incurred by initially unresolved episodes.
        budget = charges.sum(2) - charges[:, :, 0] * (~active.any(1))[:, None] + penalty
        weighted_costs = budget[:, :, None, None] * marginal[:, None] - savings
        return weighted_costs.clamp_min(0.), marginal

    def condition(self, likelihood):
        updated = self.single * likelihood
        normal = updated.sum(2)
        self.single = torch.where(normal[:,:,None] > 0, updated/normal.clamp_min(1e-300)[:,:,None], self.single)
        z = torch.where(self.has_single, normal, 1.).prod(1)
        for g in self.groups:
            z.scatter_reduce_(0, g.ep, g.condition(likelihood), reduce='prod')
        return z


def _sensor_batch(value, n, shape, device):
    a = np.asarray(value, dtype=float)
    rows = ([_detection_grid(v, shape) for v in a] if a.ndim == 3 and len(a) == n
            else [_detection_grid(a, shape)] * n)
    return torch.as_tensor(np.stack(rows), dtype=torch.float64, device=device)


@torch.no_grad()
def replay_batch(beliefs, truths, distances, seeds, *, device, det_prob=.85, d_env=None,
                 H_max=None, max_revisits=2, fail_penalty=100., return_trace=True, p_open_env=1.,
                 ask_cost=None):
    """Replay matched or unrelated episodes with a common Q and public-map width.

    Supports CPU or CUDA, arbitrary M=1 particle/product partitions, unit
    inspection cost, independent per-visit emissions and at most one paid question.
    ask_cost=None disables questions; a scalar or [B] vector gives each fee.
    The location-answer branches share the complete pre-answer route library.
    Distances include the hub as the last index. Supply per-episode sensor grids
    as [B,Q,R], or use scalar/shared [Q,R] grids. The keyed Bernoulli draws
    match run_revisitable_episode for each site, local ordinal and object.
    p_open_env controls one shared environmental opening draw per site visit.
    The filter and planner still use independent det_prob. For a site supporting
    at most one unresolved object, its exact effective rate is p_open_env*d_env.
    """
    beliefs = tuple(beliefs)
    if not beliefs:
        return []
    device = torch.device(device)
    b = len(beliefs)
    q,r = beliefs[0].shape
    cap = max_revisits
    h = r*cap if H_max is None else H_max
    seeds = np.asarray(seeds)
    y = np.asarray(truths)
    if (not isinstance(cap, (int,np.integer)) or cap < 1 or not isinstance(h, (int,np.integer)) or h < 0
            or y.shape != (b,q) or not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>=r))
            or seeds.shape != (b,) or not np.issubdtype(seeds.dtype,np.integer) or np.any(seeds<0)
            or not np.isfinite(fail_penalty) or fail_penalty < 0):
        raise ValueError('Invalid map states, budgets, seeds, or failure penalty')
    d = np.broadcast_to(np.asarray(distances,float),(b,r+1,r+1))
    for m in d:
        _physical_map(m,r,r)
    dist = torch.as_tensor(d.copy(),device=device)
    packed = _PackedBeliefs(beliefs,device)
    detect = _sensor_batch(det_prob,b,(q,r),device)
    env = detect if d_env is None else _sensor_batch(d_env,b,(q,r),device)
    # At a missed empty site the opening coin is immaterial. Construct only
    # truth-site outcomes, caching the same opening coin for colocated peers.
    opening = np.broadcast_to(np.asarray(p_open_env, dtype=float), (b, r))
    if np.any((opening < 0) | (opening > 1)) or not np.isfinite(opening).all():
        raise ValueError('p_open_env must supply probabilities per site or [batch,site]')
    observed = np.empty((b, cap, q), dtype=bool)
    env_np = env.cpu().numpy()
    for i, seed in enumerate(seeds):
        for j, true_site in enumerate(y[i]):
            p_open = opening[i, true_site]
            p_hit = env_np[i, j, true_site]
            for v in range(cap):
                key = (int(seed), int(true_site), v + 1)
                visible = p_open == 1. or (p_open > 0. and _cached_coin(*key, 0) < p_open)
                observed[i, v, j] = visible and (p_hit == 1. or _cached_coin(*key, j + 1) < p_hit)
    observations = torch.as_tensor(observed, device=device)
    truth = torch.as_tensor(y,device=device)
    rr = torch.arange(b,device=device)
    sites = torch.arange(r,device=device)
    pos = torch.full((b,),r,device=device)
    counts = torch.zeros((b,r),dtype=torch.long,device=device)
    active = torch.ones((b,q),dtype=torch.bool,device=device)
    live = torch.ones(b,dtype=torch.bool,device=device)
    impossible = torch.zeros_like(live)
    reference = torch.as_tensor(np.stack([x.marginals() for x in beliefs]),device=device)
    full = torch.as_tensor([x.full_map for x in beliefs],device=device)
    fee = None
    ask_step = torch.full((b,), -1, dtype=torch.long, device=device)
    asked_obj = torch.full_like(ask_step, -1)
    asked_site = torch.full_like(ask_step, -1)
    ask_value = torch.zeros(b, dtype=torch.float64, device=device)
    if ask_cost is not None:
        price = np.broadcast_to(np.asarray(ask_cost, dtype=float), (b,))
        if not np.isfinite(price).all() or np.any(price < 0):
            raise ValueError('Paid query fees must be finite and nonnegative')
        fee = torch.as_tensor(price.copy(), device=device)
    ask_events = {}
    traces = []
    travel = torch.zeros(b,dtype=torch.float64,device=device)
    for t in range(min(h,cap*r)):
        routes, keep = _tensor_library(reference,dist,pos,active,counts,h-t,cap,detect,full)
        available = routes[:,0,0] < r
        moving = live & available
        if not moving.any():
            break
        if fee is not None and (moving & (ask_step < 0)).any():
            joint, marg = packed.answer_route_costs(routes, pos, active, dist, detect, fail_penalty,
                                                   two_visits=cap <= 2)
            costs = joint[:, :, 0].sum(-1)
            best = costs.argmin(1)
            # Bayes envelope. All hypothetical routes are scored before looking
            # at an actual answer; zero-probability answers contribute zero.
            voi = (joint[rr, best] - joint.min(dim=1).values).clamp_min(0.).sum(-1)
            max_value = voi.masked_fill(~active, -torch.inf).max(1).values
            obj = (active & (voi >= max_value[:, None] - COST_TIE_ATOL)).to(torch.int8).argmax(1)
            value = voi[rr, obj]
            ask = moving & (ask_step < 0) & (value > fee)
            if ask.any():
                selected = rr[ask]
                selected_obj = obj[ask]
                answer = truth[selected, selected_obj]
                ev = torch.ones_like(reference)
                ev[selected, selected_obj] = (sites == answer[:, None]).to(reference.dtype)
                mass = packed.condition(ev)
                ask_step[ask] = t
                asked_obj[ask] = selected_obj
                asked_site[ask] = answer
                ask_value[ask] = value[ask]
                if return_trace:
                    ask_events[t] = (selected, pos[selected], travel[selected], ~active[selected], mass[selected])
                reference[selected, selected_obj] = ev[selected, selected_obj]
                impossible |= ask & (mass <= 0)
                moving = moving & ~impossible
                denom = marg[selected, selected_obj, answer]
                costs[selected] = (joint[selected, :, selected_obj, answer]
                                   / torch.where(denom > 0, denom, 1.)[:, None])
        else:
            costs = packed.costs(routes,pos,active,dist,detect,fail_penalty,two_visits=cap <= 2)
        near = keep & (costs <= costs.masked_fill(~keep,torch.inf).min(1).values[:,None] + COST_TIE_ATOL)
        pick = near.to(torch.int8).argmax(1)
        site = torch.where(moving,routes[rr,pick,0],0)
        count = counts[rr,site]
        detected = active & moving[:,None] & (truth == site[:,None]) & observations[rr,count.clamp_max(cap-1)]
        at_site = (sites == site[:,None])[:,None,:]
        likelihood = torch.where(detected[:,:,None], detect*at_site, 1.-detect*at_site)
        likelihood = torch.where((active & moving[:,None])[:,:,None], likelihood, 1.)
        mass = packed.condition(likelihood)
        updated = reference * likelihood
        norm = updated.sum(2,keepdim=True)
        reference = torch.where(norm>0,updated/norm.clamp_min(1e-300),reference)
        travel += dist[rr,pos,site] * moving
        counts[rr,site] += moving.long()
        pos = torch.where(moving,site,pos)
        active = active & ~detected
        impossible |= moving & (mass<=0)
        live = moving & active.any(1) & ~impossible
        if return_trace:
            traces.append((moving,site,counts[rr,site],detected,~active,travel.clone(),keep.sum(1),mass))
    if traces:
        moving, picks, ords, hits, founds, meters, libs, masses = [
            torch.stack(series).cpu().numpy() for series in zip(*traces)]
    counts, remain, impossible, travel = [v.cpu().numpy() for v in (counts,active,impossible,travel)]
    ask_step, asked_obj, asked_site, ask_value = [
        x.cpu().numpy() for x in (ask_step, asked_obj, asked_site, ask_value)]
    event_by_episode = {}
    for t, event in ask_events.items():
        which, pos_at, cost_at, found_at, prob = [x.cpu().numpy() for x in event]
        for j, ep in enumerate(which):
            event_by_episode[ep] = dict(action='ask', obj=int(asked_obj[ep]), answer=int(asked_site[ep]),
                                        pos=int(pos_at[j]), visits=t, found=found_at[j].tolist(),
                                        travel_meters=float(cost_at[j]), observation_probability=float(prob[j]))
    outputs = []
    for i in range(b):
        visits = int(counts[i].sum())
        complete = not remain[i].any()
        termination = ('complete' if complete else 'zero_model_evidence' if impossible[i] else
                       'horizon_exhausted' if visits>=h else 'no_admissible_site')
        tr = [dict(action='visit',pos=int(picks[t,i]),site=int(picks[t,i]),visits=t+1,
                   visit_number=int(ords[t,i]),detected=hits[t,i].tolist(),found=founds[t,i].tolist(),
                   travel_meters=float(meters[t,i]),library_size=int(libs[t,i]),
                   observation_probability=float(masses[t,i])) for t in range(len(traces)) if moving[t,i]]
        asked = ask_step[i] >= 0
        if i in event_by_episode:
            tr.insert(int(ask_step[i]), event_by_episode[i])
        total = float(travel[i] + visits + (price[i] if asked else 0.))
        outputs.append(dict(travel_meters=float(travel[i]),visits=visits,inspections=visits,
                            revisits=visits-int(np.count_nonzero(counts[i])),asks=int(asked),
                            ask_visit=int(ask_step[i]) if asked else None,
                            ask_object=int(asked_obj[i]) if asked else None,
                            ask_answer=int(asked_site[i]) if asked else None,
                            ask_voi=float(ask_value[i]),found_all=complete,total_cost=total,
                            penalized_cost=total + fail_penalty*(not complete),impossible_observation=bool(impossible[i]),
                            termination=termination))
        if return_trace:
            outputs[-1]["trace"] = tr
    return outputs
