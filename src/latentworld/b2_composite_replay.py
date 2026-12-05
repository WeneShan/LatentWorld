"""Paired no-question retrieval and physical-evidence audits on a shared B2 map."""

import numpy as np

from .voi_query_planner import _unique_routes, condition, forecast_scores, run_episode


class BlockProduct:
    """Independent joint factors on distinct object IDs sharing physical sites.

    indices[k][j] is the column of factor k's j-th object in the composite query.
    No joint draw pairing, cross-factor resampling or Cartesian particle table.
    """

    def __init__(self, a, b, indices=None):
        self.factors = (a, b)
        qa, r = a.product.shape
        qb, rb = b.product.shape
        if r != rb:
            raise ValueError("Block factors must use the same physical map")
        if indices is None:
            indices = (np.arange(qa), np.arange(qa, qa+qb))
        self.indices = tuple(np.asarray(ix) for ix in indices)
        if (len(self.indices) != 2 or any(ix.shape != (len(f.product),) for ix, f in
                                            zip(self.indices, self.factors)) or
                not all(np.issubdtype(ix.dtype, np.integer) for ix in self.indices) or
                not np.array_equal(np.sort(np.concatenate(self.indices)), np.arange(qa+qb))):
            raise ValueError("Block indices must partition all query columns")
        self.legal_sites = np.empty((qa+qb, r), dtype=bool)
        for ix, factor in zip(self.indices, self.factors):
            if factor.legal_sites is None:
                raise ValueError("Block factors require exact public site support")
            self.legal_sites[ix] = factor.legal_sites

    def marginals(self):
        marg = np.empty(self.legal_sites.shape)
        for ix, factor in zip(self.indices, self.factors):
            marg[ix] = factor.marginals()
        return marg

    def condition(self, evidence):
        likelihood = np.asarray(evidence)
        if likelihood.shape != self.legal_sites.shape:
            raise ValueError("A factored likelihood must have shape [query, site]")
        probability = 1.
        factors = []
        for ix, factor in zip(self.indices, self.factors):
            local = likelihood[ix]
            if np.all(local == 1):
                factors.append(factor)
            else:
                mass, after = condition(factor, local)
                if after is None:
                    return 0., None
                probability *= mass
                factors.append(after)
        return probability, BlockProduct(*factors, indices=self.indices)

    def forecast_scores(self, truth):
        log_prob, square_norm, hit_sum = 0., 1., 0.
        for ix, factor in zip(self.indices, self.factors):
            scores = forecast_scores(factor, truth[ix])
            log_prob -= scores["joint_nll"]
            # ||p_A p_B||_2^2 = ||p_A||_2^2 ||p_B||_2^2.
            square_norm *= scores["joint_brier"] - 1. + 2.*np.exp(-scores["joint_nll"])
            hit_sum += len(ix)*scores["single_top1"]
        return dict(joint_nll=-log_prob, joint_brier=1.+square_norm-2.*np.exp(log_prob),
                    single_top1=hit_sum/len(truth))

    def routes(self, pos, unfound, visited, dist):
        """Same base, forced-first and top-two answer proposals as Stage 2 make_routes.

        The frozen planner's conditioning helper assumes a single empirical/product
        mixture. Here an answer conditions its own factor and leaves the other
        factor untouched. Rate ties, complete routes and lexicographic deduplication
        follow the frozen planner. Every physical inspection costs one unit.
        """
        marg = self.marginals()
        sites = np.flatnonzero(~visited & (marg[unfound] > 0).any(axis=0))
        if not len(sites):
            raise ValueError("No feasible site for an unresolved object")
        if len(sites) == 1:
            return sites[None, :]
        gain = marg[unfound].sum(axis=0)
        proposals = [gain] * (len(sites) + 1)
        for ix, factor in zip(self.indices, self.factors):
            for i, j in enumerate(ix):
                if not unfound[j]:
                    continue
                top = sites[np.argsort(-marg[j, sites], kind="stable")[:2]]
                for site in top:
                    if not 1e-10 < marg[j, site] < 1.-1e-10:
                        continue
                    like = np.ones_like(factor.product, dtype=bool)
                    like[i] = False
                    like[i, site] = True
                    _, branch = condition(factor, like)
                    conditional = marg.copy()
                    conditional[ix] = branch.marginals()
                    proposals.append(conditional[unfound].sum(axis=0))
        gains = np.asarray(proposals)[:, sites]
        n, length = gains.shape
        costs = dist[:, sites] + 1.
        remaining = np.ones_like(gains, dtype=bool)
        routes = np.empty((n, length), dtype=np.int64)
        current = np.full(n, pos)
        rows = np.arange(n)
        for step in range(length):
            rate = gains / costs[current]
            rate[~remaining] = -np.inf
            next_site = rate.argmax(axis=1)
            if step == 0:
                next_site[1:length+1] = np.arange(length)
            current = sites[next_site]
            routes[:, step] = current
            remaining[rows, next_site] = False
        return _unique_routes(routes)

    def route_costs(self, routes, pos, unfound, dist):
        """Compute E[cost to physically collect all unresolved targets] per route."""
        routes = np.asarray(routes)
        n, length = routes.shape
        ranks = np.full((n, self.legal_sites.shape[1]), -1, dtype=int)
        ranks[np.arange(n)[:, None], routes] = np.arange(length)
        if (ranks >= 0).sum(axis=1).min() != length:
            raise ValueError("Candidate routes must have distinct sites")
        complete = np.ones((n, length))
        for ix, factor in zip(self.indices, self.factors):
            complete *= _complete_before(factor, unfound[ix], routes, ranks)
        previous = np.empty_like(routes)
        previous[:, 0] = pos
        previous[:, 1:] = routes[:, :-1]
        return ((dist[previous, routes]+1.) * (1.-complete)).sum(axis=1)


def _complete_before(factor, unfound, routes, ranks):
    """Block probability that every unresolved item is in the STRICT route prefix."""
    n, length = routes.shape
    obj = np.flatnonzero(unfound)
    if not len(obj):
        return np.ones((n, length))
    if np.any((ranks < 0) & (factor.marginals()[obj] > 0).any(axis=0)):
        raise ValueError("Route omits a possible unresolved item")
    result = np.zeros((n, length))
    if factor.empirical_weight:
        last = ranks[:, factor.states[:, obj[0]]]
        for j in obj[1:]:
            np.maximum(last, ranks[:, factor.states[:, j]], out=last)
        code = np.arange(n)[:, None]*length + last
        hist = np.bincount(code.ravel(), np.tile(factor.weights, n), minlength=n*length).reshape(n, length)
        result[:, 1:] = factor.empirical_weight * hist[:, :-1].cumsum(axis=1)
    if factor.fallback_weight and length > 1:
        cumulative = factor.product[obj][:, routes[:, :-1]].cumsum(axis=2)
        result[:, 1:] += factor.fallback_weight * np.minimum(1., cumulative).prod(axis=0)
    return np.clip(result, 0., 1.)


def _site_update(belief, truth, site, owners):
    """Only read selected owners' hit/miss bits at the chosen physical site."""
    evidence = np.ones(belief.legal_sites.shape, dtype=bool)
    for j in owners:
        if truth[j] == site:
            evidence[j] = False
            evidence[j, site] = True
        else:
            evidence[j, site] = False
    _, after = (belief.condition(evidence) if isinstance(belief, BlockProduct)
                else condition(belief, evidence))
    if after is None:
        raise ValueError("Physical evidence has zero probability under a deployed belief")
    return after


def no_ask_replay(belief, truth, dist):
    """Start at the hub and charge every move and visit until physical retrieval."""
    r = len(dist)-1
    if not isinstance(belief, BlockProduct):
        row = run_episode(belief, truth, dist, r, ask_budget=0, inspect_cost=1., return_trace=True)
        return dict(first_site=row["trace"][0]["pos"], **{k: row[k] for k in
                    ("total_cost", "visits", "travel_meters", "found_all")})
    found = np.zeros(len(truth), dtype=bool)
    visited = np.zeros(r, dtype=bool)
    travel = 0.
    first, pos = None, r
    while not found.all():
        routes = belief.routes(pos, ~found, visited, dist)
        costs = belief.route_costs(routes, pos, ~found, dist)
        site = int(routes[costs.argmin(), 0])
        if visited[site]:
            raise AssertionError("A permanent physical confirmation was repeated")
        first = site if first is None else first
        travel += float(dist[pos, site])
        pos = site
        visited[site] = True
        owners = np.flatnonzero(belief.legal_sites[:, site])
        belief = _site_update(belief, truth, site, owners)
        found[owners] |= truth[owners] == site
    visits = int(visited.sum())
    return dict(first_site=first, visits=visits, travel_meters=travel, total_cost=travel+visits, found_all=True)


def _delta(before, after, peers, truth):
    row = np.arange(len(peers))
    initial, updated = before[row, truth[peers]], after[row, truth[peers]]
    if np.any(initial <= 0) or np.any(updated <= 0):
        raise ValueError("A peer truth has zero probability under a deployed smoother")
    return (.5*np.abs(after-before).sum(axis=1)).tolist(), (np.log(updated)-np.log(initial)).tolist()


def common_site_audit(beliefs, truth, query, group, site):
    """One factual shared visit and two one-block evidence interventions at that site.

    For a B peer, cross shift compares the full posterior to B's own owner's
    evidence alone; an A peer uses A-only as reference. The other block's message
    is thus isolated even when both groups have a target physically at the site.
    """
    legal = beliefs["clean_flow"].legal_sites
    owners = np.flatnonzero(legal[:, site])
    blocks = np.unique(group)
    if not np.array_equal(np.sort(group[owners]), blocks):
        raise ValueError("A shared physical site must have exactly one owner per group")
    peers = np.flatnonzero(~legal[:, site])
    result = dict(site=int(site), owner_indices=owners.tolist(), owner_ids=query[owners].tolist(),
                  hits=(truth[owners] == site).tolist(), peer_indices=peers.tolist(),
                  peer_ids=query[peers].tolist(), methods={})
    for name, belief in beliefs.items():
        initial = belief.marginals()[peers]
        updated = _site_update(belief, truth, site, owners).marginals()[peers]
        tv, log_gain = _delta(initial, updated, peers, truth)
        info = dict(tv=tv, log_gain=log_gain)
        if len(blocks) > 1:
            side_only = np.empty_like(updated)
            for owner in owners:
                ix = np.flatnonzero(group[peers] == group[owner])
                reference = _site_update(belief, truth, site, [owner]).marginals()
                side_only[ix] = reference[peers[ix]]
            shift, gain = _delta(side_only, updated, peers, truth)
            if isinstance(belief, BlockProduct) and np.max(np.abs(shift)) >= 1e-12:
                raise ArithmeticError("One-sided evidence crossed independent block factors")
            info.update(cross_tv=shift, cross_log_gain=gain)
        result["methods"][name] = info
    return result


def _edge_panel(support, coupled, group, strengths):
    q = len(group)
    left, right = np.triu_indices(q, 1)
    cross = group[left] != group[right]
    overlap = (support[left, :, None] == support[right, None, :]).any(axis=(1, 2))
    result = {}
    for name, raw in strengths.items():
        score = np.asarray(raw)
        if score.shape != (q, q) or not np.isfinite(score).all():
            raise ValueError(f"Invalid edge strength matrix for {name}")
        result[name] = score[left, right].tolist()
    return dict(i=left.tolist(), j=right.tolist(), cross=cross.tolist(), overlap=overlap.tolist(),
                label=(coupled[left] & coupled[right] & ~cross).tolist(), strengths=result)


def _block_indices(panels):
    composite = panels["q12"]
    query = np.asarray(composite["query"])
    order = {int(obj): i for i, obj in enumerate(query)}
    if query.shape != (12,) or len(order) != 12:
        raise ValueError("The composite query must include twelve distinct objects")
    indices = []
    for key in ("a", "b"):
        panel = panels[key]
        small_query = np.asarray(panel["query"])
        if small_query.shape != (6,) or not all(int(obj) in order for obj in small_query):
            raise ValueError("Each block must contain six members of the composite query")
        ix = np.array([order[int(obj)] for obj in small_query])
        for field in ("truth", "coupled", "support"):
            full = np.asarray(composite[field])[ix]
            small = np.asarray(panel[field])
            if not np.array_equal(full, small):
                raise ValueError(f"Fixed object {field} differs between queries")
        indices.append(ix)
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(12)):
        raise ValueError("Q6 blocks must be disjoint and exhaust the Q12 query")
    return tuple(indices)


def replay_episode(panels, maps, family):
    """Replay a paired ordinary Q6 task, a second public Q6 task, and their union.

    Frozen rows and MRF deployment draws all enter as ordinary Belief instances.
    Exact MRF predictive scores supplied by enumeration are stored separately.
    Private coupling labels enter edge metrics; they are never route inputs.
    """
    if set(panels) != {"a", "b", "q12"}:
        raise ValueError("Expected matched a, b and q12 panels")
    indices = _block_indices(panels)
    factors = [panels[k]["beliefs"]["clean_flow"] for k in ("a", "b")]
    block = BlockProduct(*factors, indices=indices)
    block_strength = np.zeros((12, 12))
    for key, ix in zip(("a", "b"), indices):
        block_strength[np.ix_(ix, ix)] = panels[key]["edge_scores"]["clean_flow"]

    out = {"panels": {}}
    for key, panel in panels.items():
        query = np.asarray(panel["query"])
        truth = np.asarray(panel["truth"])
        coupled = np.asarray(panel["coupled"], dtype=bool)
        support = np.asarray(panel["support"])
        q = len(query)
        if (support.shape != (q, 4) or not np.issubdtype(support.dtype, np.integer) or
                np.any((support < 0) | (support >= 24)) or truth.shape != (q,) or
                not np.issubdtype(truth.dtype, np.integer) or not (support == truth[:, None]).any(1).all()):
            raise ValueError("Expected four legal physical sites per target and an in-support truth")
        legal = np.zeros((q, 24), dtype=bool)
        legal[np.arange(q)[:, None], support] = True
        if not (legal.sum(axis=1) == 4).all() or not (legal.sum(axis=0) == q//6).all():
            raise ValueError("Invalid B2 physical ownership")
        group = np.zeros(q, dtype=int)
        beliefs = dict(panel["beliefs"])
        strengths = dict(panel["edge_scores"])
        if key == "q12":
            group[indices[1]] = 1
            beliefs["block_product"] = block
            strengths["block_product"] = block_strength
        result = dict(query=query.tolist(), coupled=coupled.tolist(), support=support.tolist(),
                      methods={}, edges=_edge_panel(support, coupled, group, strengths))
        modes = ("room_travel",) if key == "q12" else ("unit_check", "room_travel")
        for name, belief in beliefs.items():
            if not np.array_equal(belief.legal_sites, legal):
                raise ValueError(f"Deployed support differs from the public query for {key}/{name}")
            forecast = (belief.forecast_scores(truth) if isinstance(belief, BlockProduct)
                        else forecast_scores(belief, truth))
            if not np.isfinite(list(forecast.values())).all():
                raise ValueError("Invalid deployment forecast scores")
            row = dict(forecast=forecast, modes={mode: no_ask_replay(belief, truth, maps[mode])
                                                 for mode in modes})
            if name in panel.get("exact", {}):
                scores = panel["exact"][name]
                row["exact"] = {m: float(scores[m]) for m in ("joint_nll", "joint_brier")}
                if not np.isfinite(list(row["exact"].values())).all():
                    raise ValueError("Invalid exact MRF forecast scores")
            result["methods"][name] = row
        site = result["methods"]["clean_flow"]["modes"]["room_travel"]["first_site"]
        result["audit"] = common_site_audit(beliefs, truth, query, group, site)
        out["panels"][key] = result
    return out
