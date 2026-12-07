"""Unified GPU/CPU packed planner backend for B*, Chow-Liu trees, and Clock mixtures.

Extends V5's compact-library batched replay to support:
  1. Arbitrary M=1 particle/product block partitions (`legacy.Belief` factors),
  2. Chow-Liu tree projections (`TreeDistribution` factors via batched upward sum-product),
  3. Finite mixtures M >= 1 (`learned_clock_m2` and general mixture-of-factorized beliefs).

Matches `v5_synthetic.scalar_replay` to float64 precision on route expected costs,
tie-broken actions, sequential posterior updates, and terminal episode metrics.
"""
from collections import defaultdict
from bstar_io import assert_frozen

assert_frozen()
from contextlib import nullcontext
import numpy as np
import torch

from latentworld import voi_query_planner as legacy
from latentworld import v5_factorized_search as fs
from latentworld.v5_batch_replay import (
    COST_TIE_ATOL,
    LIBRARY_VERSION,
    _BlockBatch,
    _cached_coin,
    _physical_map,
    _sensor_batch,
    _tensor_library,
    compact_routes,
)


class _TreeBatch:
    """Batched upward sum-product for heterogeneous directed categorical trees."""

    def __init__(self, records, device):
        # records: list of (comp_idx, indices_tuple, TreeDistribution)
        comp_ids, indices, trees = zip(*records)
        self.comp = torch.as_tensor(comp_ids, dtype=torch.long, device=device)
        self.ix = torch.as_tensor(indices, dtype=torch.long, device=device)
        self.width = len(indices[0])
        r = trees[0].shape[1]
        n_t = len(trees)
        roots = np.stack([t.root for t in trees], axis=0)
        # Store upward message schedule: steps s = 0 .. width-2 corresponding to reversed(t.order[1:])
        children = np.empty((n_t, self.width - 1), dtype=np.int64)
        parents = np.empty((n_t, self.width - 1), dtype=np.int64)
        cpts = np.empty((n_t, self.width - 1, r, r), dtype=np.float64)
        root_local = np.empty(n_t, dtype=np.int64)
        for b_i, t in enumerate(trees):
            root_local[b_i] = int(t.order[0])
            for s_i, child in enumerate(reversed(t.order[1:])):
                children[b_i, s_i] = int(child)
                parents[b_i, s_i] = int(t.parents[child])
                cpts[b_i, s_i] = t.tables[child]
        self.roots = torch.as_tensor(roots, dtype=torch.float64, device=device)
        self.root_local = torch.as_tensor(root_local, dtype=torch.long, device=device)
        self.children = torch.as_tensor(children, dtype=torch.long, device=device)
        self.parents = torch.as_tensor(parents, dtype=torch.long, device=device)
        self.cpts = torch.as_tensor(cpts, dtype=torch.float64, device=device)

    def integrate(self, comp_evidence):
        # comp_evidence: [C_tot, L, Q, R] -> returns [len(self.comp), L]
        n_t = len(self.comp)
        L = comp_evidence.shape[1]
        ar = torch.arange(n_t, device=comp_evidence.device)
        # Gather local object rows [n_t, L, width, R]
        msg = comp_evidence[self.comp[:, None], :, self.ix].permute(0, 2, 1, 3).clone()
        for s_i in range(self.width - 1):
            ch = self.children[:, s_i]
            pa = self.parents[:, s_i]
            c_msg = msg[ar, :, ch]  # [n_t, L, R_child]
            up = torch.einsum('tlc,tpc->tlp', c_msg, self.cpts[:, s_i])
            msg[ar, :, pa] = msg[ar, :, pa] * up
        root_msg = msg[ar, :, self.root_local]  # [n_t, L, R]
        return torch.einsum('tlr,tr->tl', root_msg, self.roots)

    def condition(self, comp_likelihood):
        # comp_likelihood: [C_tot, Q, R] -> returns mass [len(self.comp)]
        n_t = len(self.comp)
        ar = torch.arange(n_t, device=comp_likelihood.device)
        sub = comp_likelihood[self.comp[:, None], self.ix].clone()  # [n_t, width, R]
        for s_i in range(self.width - 1):
            ch = self.children[:, s_i]
            pa = self.parents[:, s_i]
            cpt = self.cpts[:, s_i]  # [n_t, R_p, R_c]
            weighted = cpt * sub[ar, ch][:, None, :]
            m_vec = weighted.sum(2)  # [n_t, R_p]
            sub[ar, pa] = sub[ar, pa] * m_vec
            self.cpts[:, s_i] = torch.where(
                m_vec[:, :, None] > 0,
                weighted / m_vec.clamp_min(1e-300)[:, :, None],
                cpt,
            )
        r_weighted = self.roots * sub[ar, self.root_local]
        mass = r_weighted.sum(1)
        self.roots = torch.where(
            mass[:, None] > 0,
            r_weighted / mass.clamp_min(1e-300)[:, None],
            self.roots,
        )
        return mass


class PackedGeneralBeliefs:
    """Unified GPU/CPU batch evaluator for arbitrary partitions, trees, and M>=1 mixtures."""

    def __init__(self, beliefs, device):
        if not beliefs:
            raise ValueError("Supply at least one belief")
        b = len(beliefs)
        self.b = b
        self.q, self.r = beliefs[0].shape
        self.device = torch.device(device)

        comp_to_ep = []
        comp_weights = []
        for ep_i, bel in enumerate(beliefs):
            if bel.shape != (self.q, self.r):
                raise ValueError('All beliefs in batch must share (Q, R)')
            for w_val in bel.weights:
                comp_to_ep.append(ep_i)
                comp_weights.append(float(w_val))

        c_tot = len(comp_to_ep)
        self.c_tot = c_tot
        self.comp_ep = torch.as_tensor(comp_to_ep, dtype=torch.long, device=self.device)
        self.comp_w = torch.as_tensor(comp_weights, dtype=torch.float64, device=self.device)

        grouped_particles = defaultdict(list)
        grouped_trees = defaultdict(list)
        singleton = np.zeros((c_tot, self.q, self.r), dtype=np.float64)
        has_single = np.zeros((c_tot, self.q), dtype=bool)

        c_cursor = 0
        for bel in beliefs:
            for comp in bel.components:
                for block in comp:
                    d = block.distribution
                    if isinstance(d, legacy.Belief):
                        if len(block.indices) == 1 or d.empirical_weight == 0:
                            singleton[c_cursor, list(block.indices)] = d.marginals()
                            has_single[c_cursor, list(block.indices)] = True
                        else:
                            grouped_particles[len(block.indices)].append((c_cursor, block.indices, d))
                    elif isinstance(d, fs.TreeDistribution):
                        if len(block.indices) == 1:
                            singleton[c_cursor, list(block.indices)] = d.marginals()
                            has_single[c_cursor, list(block.indices)] = True
                        else:
                            grouped_trees[len(block.indices)].append((c_cursor, block.indices, d))
                    else:
                        raise TypeError(f'Unsupported block distribution {type(d).__name__}')
                c_cursor += 1

        self.particle_groups = [_BlockBatch(g, self.device) for g in grouped_particles.values()]
        self.tree_groups = [_TreeBatch(g, self.device) for g in grouped_trees.values()]
        self.single = torch.as_tensor(singleton, dtype=torch.float64, device=self.device)
        self.has_single = torch.as_tensor(has_single, dtype=torch.bool, device=self.device)

    def costs(self, routes, pos, active, dist, detect, penalty, *, two_visits=False):
        b, m, h = routes.shape
        r = self.r
        good = routes < r
        visits = torch.nn.functional.one_hot(routes, num_classes=r + 1)[..., :r].cumsum(2)
        likelihood = 1.0 - (1.0 - detect[:, None, None]) ** visits[:, :, :, None, :]
        likelihood = torch.where(active[:, None, None, :, None], likelihood, 1.0)
        ep_evidence = likelihood.reshape(b, m * h, self.q, r)
        comp_evidence = ep_evidence[self.comp_ep]  # [C_tot, L, Q, R]

        p_single = torch.einsum('clqr,cqr->clq', comp_evidence, self.single)
        comp_complete = torch.where(self.has_single[:, None], p_single, 1.0).prod(2)

        if two_visits and self.particle_groups:
            comp_visits = visits[self.comp_ep]
            first = (comp_visits < 1).sum(2) + 1
            second = (comp_visits < 2).sum(2) + 1
            comp_active = active[self.comp_ep]
            comp_detect = detect[self.comp_ep]

        for group in self.particle_groups:
            if two_visits and h > 2 * group.width:
                val = group.two_visit_prefix(comp_evidence, first, second, comp_active, comp_detect, h)
            else:
                val = group.integrate(comp_evidence)
            comp_complete.scatter_reduce_(0, group.ep[:, None].expand_as(val), val, reduce='prod')

        for tgroup in self.tree_groups:
            val = tgroup.integrate(comp_evidence)
            comp_complete.scatter_reduce_(0, tgroup.comp[:, None].expand_as(val), val, reduce='prod')

        weighted = self.comp_w[:, None] * comp_complete
        ep_complete = torch.zeros((b, m * h), dtype=torch.float64, device=self.device)
        ep_complete.scatter_add_(0, self.comp_ep[:, None].expand_as(weighted), weighted)
        complete = ep_complete.clamp(0.0, 1.0).reshape(b, m, h)

        previous = torch.cat((pos[:, None, None].expand(-1, m, 1), routes[:, :, :-1]), dim=2)
        rr = torch.arange(b, device=routes.device)[:, None, None]
        expense = (dist[rr, previous, routes] + 1.0) * good
        survival = 1.0 - torch.cat((~active.any(1)[:, None, None].expand(-1, m, 1), complete[:, :, :-1]), dim=2)
        return (survival * expense).sum(2) + penalty * (1.0 - complete[:, :, -1])

    def condition(self, ep_likelihood):
        # ep_likelihood: [B, Q, R] -> returns episode observation mass [B]
        comp_lik = ep_likelihood[self.comp_ep]  # [C_tot, Q, R]
        updated_single = self.single * comp_lik
        norm_single = updated_single.sum(2)  # [C_tot, Q]
        comp_mass = torch.where(self.has_single, norm_single, 1.0).prod(1)
        self.single = torch.where(
            (self.has_single & (norm_single > 0))[:, :, None],
            updated_single / norm_single.clamp_min(1e-300)[:, :, None],
            self.single,
        )

        for group in self.particle_groups:
            z = group.condition(comp_lik)
            comp_mass.scatter_reduce_(0, group.ep, z, reduce='prod')

        for tgroup in self.tree_groups:
            z = tgroup.condition(comp_lik)
            comp_mass.scatter_reduce_(0, tgroup.comp, z, reduce='prod')

        w_unnorm = self.comp_w * comp_mass
        ep_mass = torch.zeros(self.b, dtype=torch.float64, device=self.device)
        ep_mass.scatter_add_(0, self.comp_ep, w_unnorm)
        denom = ep_mass[self.comp_ep]
        self.comp_w = torch.where(denom > 0, w_unnorm / denom.clamp_min(1e-300), self.comp_w)
        return ep_mass


def replay_general_batch(
    beliefs,
    truths,
    distances,
    seeds,
    *,
    device,
    det_prob=0.85,
    d_env=None,
    H_max=None,
    max_revisits=2,
    fail_penalty=100.0,
    return_trace=True,
    p_open_env=1.0,
    stage_timer=None,
):
    """Replay independent model emissions. An optional timer profiles the first two actual decisions."""
    beliefs = tuple(beliefs)
    if not beliefs:
        return []
    device = torch.device(device)
    b = len(beliefs)
    q, r = beliefs[0].shape
    cap = max_revisits
    h = r * cap if H_max is None else H_max
    if not isinstance(cap, (int, np.integer)) or cap < 1 or not isinstance(h, (int, np.integer)) or h < 0:
        raise ValueError("Invalid integer horizon or revisit cap")
    seeds = np.asarray(seeds)
    y = np.asarray(truths)
    if seeds.shape != (b,) or not np.issubdtype(seeds.dtype, np.integer):
        raise ValueError("Supply one integer inspection seed per belief")
    if y.shape != (b,q) or not np.issubdtype(y.dtype,np.integer) or ((y < 0) | (y >= r)).any():
        raise ValueError("Invalid truth shape or physical receptacle")
    d = np.broadcast_to(np.asarray(distances, float), (b, r + 1, r + 1))
    for m in d:
        _physical_map(m, r, r)
    dist = torch.as_tensor(d.copy(), device=device)
    packed = PackedGeneralBeliefs(beliefs, device)
    detect = _sensor_batch(det_prob, b, (q, r), device)
    env = detect if d_env is None else _sensor_batch(d_env, b, (q, r), device)
    opening = np.broadcast_to(np.asarray(p_open_env, dtype=float), (b, r))
    if not np.isfinite(opening).all() or ((opening < 0) | (opening > 1)).any():
        raise ValueError("Opening probabilities must be in [0, 1]")

    observed = np.empty((b, cap, q), dtype=bool)
    env_np = env.cpu().numpy()
    for i, seed in enumerate(seeds):
        for j, true_site in enumerate(y[i]):
            p_open = opening[i, true_site]
            p_hit = env_np[i, j, true_site]
            for v in range(cap):
                key = (int(seed), int(true_site), v + 1)
                visible = p_open == 1.0 or (p_open > 0.0 and _cached_coin(*key, 0) < p_open)
                observed[i, v, j] = visible and (p_hit == 1.0 or _cached_coin(*key, j + 1) < p_hit)

    observations = torch.as_tensor(observed, device=device)
    truth = torch.as_tensor(y if y.flags.writeable else y.copy(), device=device)
    rr = torch.arange(b, device=device)
    sites = torch.arange(r, device=device)
    pos = torch.full((b,), r, device=device)
    counts = torch.zeros((b, r), dtype=torch.long, device=device)
    active = torch.ones((b, q), dtype=torch.bool, device=device)
    live = torch.ones(b, dtype=torch.bool, device=device)
    impossible = torch.zeros_like(live)
    reference = torch.as_tensor(np.stack([x.marginals() for x in beliefs]), dtype=torch.float64, device=device)
    full = torch.as_tensor([x.full_map for x in beliefs], device=device)

    traces = []
    travel = torch.zeros(b, dtype=torch.float64, device=device)
    for t in range(min(h, cap * r)):
        name = "first_decision" if t == 0 else "replanning"
        with stage_timer.timed(name) if stage_timer is not None and t < 2 else nullcontext():
            routes, keep = _tensor_library(reference, dist, pos, active, counts, h - t, cap, detect, full)
            available = routes[:, 0, 0] < r
            moving = live & available
            if not moving.any():
                break
            costs = packed.costs(routes, pos, active, dist, detect, fail_penalty, two_visits=cap <= 2)
            near = keep & (costs <= costs.masked_fill(~keep, torch.inf).min(1).values[:, None] + COST_TIE_ATOL)
            pick = near.to(torch.int8).argmax(1)
            site = torch.where(moving, routes[rr, pick, 0], 0)
        count = counts[rr, site]
        detected = active & moving[:, None] & (truth == site[:, None]) & observations[rr, count.clamp_max(cap - 1)]
        with stage_timer.timed("evidence_update") if stage_timer is not None and t == 0 else nullcontext():
            at_site = (sites == site[:, None])[:, None, :]
            likelihood = torch.where(detected[:, :, None], detect * at_site, 1.0 - detect * at_site)
            likelihood = torch.where((active & moving[:, None])[:, :, None], likelihood, 1.0)
            mass = packed.condition(likelihood)
            updated = reference * likelihood
            norm = updated.sum(2, keepdim=True)
            reference = torch.where(norm > 0, updated / norm.clamp_min(1e-300), reference)
        travel += dist[rr, pos, site] * moving
        counts[rr, site] += moving.long()
        pos = torch.where(moving, site, pos)
        active = active & ~detected
        impossible |= moving & (mass <= 0)
        live = moving & active.any(1) & ~impossible
        if return_trace:
            traces.append((moving, site, counts[rr, site], detected, ~active, travel.clone(), keep.sum(1), mass))

    if traces:
        moving, picks, ords, hits, founds, meters, libs, masses = [
            torch.stack(series).cpu().numpy() for series in zip(*traces)
        ]
    counts_np, remain, impossible_np, travel_np = [
        v.cpu().numpy() for v in (counts, active, impossible, travel)
    ]
    outputs = []
    for i in range(b):
        visits_i = int(counts_np[i].sum())
        complete = not remain[i].any()
        termination = (
            'complete' if complete else
            'zero_model_evidence' if impossible_np[i] else
            'horizon_exhausted' if visits_i >= h else 'no_admissible_site'
        )
        total = float(travel_np[i] + visits_i)
        out = dict(
            travel_meters=float(travel_np[i]),
            visits=visits_i,
            inspections=visits_i,
            revisits=visits_i - int(np.count_nonzero(counts_np[i])),
            asks=0,
            found_all=complete,
            total_cost=total,
            penalized_cost=total + fail_penalty * (not complete),
            impossible_observation=bool(impossible_np[i]),
            termination=termination,
            library=LIBRARY_VERSION,
        )
        if return_trace:
            out['trace'] = [
                dict(
                    action='visit',
                    pos=int(picks[t_i, i]),
                    site=int(picks[t_i, i]),
                    visits=t_i + 1,
                    visit_number=int(ords[t_i, i]),
                    detected=hits[t_i, i].tolist(),
                    found=founds[t_i, i].tolist(),
                    travel_meters=float(meters[t_i, i]),
                    library_size=int(libs[t_i, i]),
                    observation_probability=float(masses[t_i, i]),
                )
                for t_i in range(len(traces)) if moving[t_i, i]
            ]
        outputs.append(out)
    return outputs


def scalar_first_site(belief, truth, dist, model_d, visibility, price, cap, horizon, *, matched=False):
    """First physical action of the frozen scalar library, including a possible paid query."""
    from v5_synthetic import _TreeBlock, _sensor_at_sites

    q, r = belief.shape
    if any(isinstance(b.distribution, fs.TreeDistribution) for c in belief.components for b in c):
        components = [
            [_TreeBlock(b.indices, b.distribution) if isinstance(b.distribution, fs.TreeDistribution) else b
             for b in component]
            for component in belief.components
        ]
        belief = fs.FactorizedBelief.mixture(belief.weights, components)
    active = np.ones(q, dtype=bool)
    gate = _sensor_at_sites(belief, visibility, matched)
    detector = np.broadcast_to(np.asarray(model_d, dtype=float), (q, r)).copy()
    if matched:
        detector *= gate
        gate = np.ones(r)
    routes = compact_routes(belief.marginals(), dist, r, active, np.zeros(r, dtype=int),
                            horizon, cap, detector * gate, full_map=belief.full_map)
    if routes.shape[1] == 0:
        return None
    if price is not None:
        voi = fs.shared_library_voi(belief, routes, r, active, dist, detector, fail_penalty=100.,
                                    p_open_vis=gate)
        obj = int(np.flatnonzero(voi >= voi.max() - COST_TIE_ATOL)[0])
        if voi[obj] > price:
            evidence = np.ones((q,r))
            evidence[obj] = 0
            evidence[obj, truth[obj]] = 1
            _, belief = belief.condition(evidence)
    costs = fs.route_expected_costs(belief, routes, r, active, dist, detector, fail_penalty=100.,
                                    p_open_vis=gate)
    pick = np.flatnonzero(costs <= costs.min() + COST_TIE_ATOL)[0]
    return int(routes[pick, 0])
