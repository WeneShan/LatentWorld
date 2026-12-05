"""Paid single-location queries and physical retrieval on a shared-receptacle map.

Object states use physical receptacle indices, including the product component's
mass outside a forecaster's training slots. The agent observes a location only
in response to a question or an actual visit. Travel costs are measured on the
supplied map, and all positions are fixed during a retrieval episode.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Belief:
    """A convex mixture of a weighted configuration table and a product measure."""

    states: np.ndarray              # [S,Q], equal configurations coalesced
    weights: np.ndarray             # [S], normalized within the empirical component
    empirical_weight: float
    product: np.ndarray             # [Q,R], normalized per object
    trained_sites: np.ndarray       # [Q,R], for diagnostics only

    product_weight: float | None = None
    legal_sites: np.ndarray | None = None  # [Q,R], None keeps full-map HOMER semantics

    @property
    def fallback_weight(self):
        # Track the small component explicitly when posterior empirical mass rounds to one.
        return 1.0 - self.empirical_weight if self.product_weight is None else self.product_weight

    def marginals(self):
        result = self.fallback_weight * self.product
        if self.empirical_weight:
            for j, sites in enumerate(self.states.T):
                result[j] += self.empirical_weight * np.bincount(
                    sites, self.weights, minlength=result.shape[1])
        return result


def _slot_map(support, valid_alt, num_receptacles):
    support = np.asarray(support)
    valid = np.asarray(valid_alt, dtype=bool)
    r = int(num_receptacles)
    if (r != num_receptacles or r < 1 or support.ndim != 2 or not support.size
            or not np.issubdtype(support.dtype, np.integer) or valid.shape != support.shape
            or not valid.any(axis=1).all()
            or np.any((support[valid] < 0) | (support[valid] >= r))):
        raise ValueError("Invalid per-object physical support")
    trained = np.zeros((len(support), r), dtype=bool)
    obj, slot = np.nonzero(valid)
    trained[obj, support[obj, slot]] = True
    return support, valid, trained


def _legal_prior(legal_sites, shape):
    if legal_sites is None:
        return None, None
    legal = np.asarray(legal_sites)
    if legal.shape != shape or legal.dtype != np.bool_ or not legal.any(axis=1).all():
        raise ValueError("legal_sites must be a [Q,R] Boolean mask with a legal site per object")
    return legal.copy(), legal / legal.sum(axis=1, keepdims=True)


def init_belief(draws_slot, support, valid_alt, num_receptacles, *, epsilon=None, beta=1.0,
                legal_sites=None):
    """Map drawn slots to physical sites and smooth once, before any conditioning."""
    support, valid, trained = _slot_map(support, valid_alt, num_receptacles)
    draws = np.asarray(draws_slot)
    if (draws.ndim != 2 or not draws.size or draws.shape[1] != len(support)
            or not np.issubdtype(draws.dtype, np.integer)
            or np.any((draws < 0) | (draws >= support.shape[1]))):
        raise ValueError("Invalid [N,Q] slot draws")
    obj = np.arange(len(support))
    if not np.all(valid[obj, draws]):
        raise ValueError("Draw contains a padded slot")
    n = len(draws)
    epsilon = 1.0 / (n + 1.0) if epsilon is None else float(epsilon)
    if not 0 < epsilon <= 1 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("Smoothing requires 0 < epsilon <= 1 and beta > 0")
    states, counts = np.unique(support[obj, draws], axis=0, return_counts=True)
    q, r = trained.shape
    legal, uniform = _legal_prior(legal_sites, (q, r))
    if legal is not None and not legal[obj, states].all():
        raise ValueError("A sampled object location is outside its legal sites")
    product = np.empty((q, r), dtype=np.float64)
    for j in range(q):
        site_counts = np.bincount(states[:, j], counts, minlength=r)
        pseudo = beta / r if legal is None else beta * uniform[j]
        product[j] = (site_counts + pseudo) / (n + beta)
    return Belief(states, counts.astype(np.float64) / n, 1.0 - epsilon, product, trained, epsilon, legal)


def independent_belief(marginals_slot, support, valid_alt, num_receptacles, *, floor=1e-6,
                       legal_sites=None):
    """Use an analytic independent distribution, optionally with a uniform floor."""
    support, valid, trained = _slot_map(support, valid_alt, num_receptacles)
    p = np.asarray(marginals_slot, dtype=np.float64)
    if (p.shape != support.shape or not np.all(np.isfinite(p)) or np.any(p < 0)
            or np.any(p[~valid] != 0) or not 0 <= floor <= 1):
        raise ValueError("Invalid independent marginals or floor")
    q, r = trained.shape
    product = np.zeros((q, r), dtype=np.float64)
    obj, slot = np.nonzero(valid)
    np.add.at(product, (obj, support[obj, slot]), p[obj, slot])
    mass = product.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("Each object needs positive total probability")
    legal, uniform = _legal_prior(legal_sites, (q, r))
    if legal is not None and np.any(product[~legal] > 0):
        raise ValueError("The independent prior assigns mass outside legal sites")
    smooth = floor / r if legal is None else floor * uniform
    product = (1.0 - floor) * (product / mass) + smooth
    return Belief(np.empty((0, q), dtype=np.int64), np.empty(0), 0.0, product, trained, 1.0, legal)


def condition(belief, evidence):
    """Return probability and posterior for a factored evidence likelihood [Q,R].

    An exact location answer restricts one row. An inspection restricts every
    hit to this receptacle and excludes it from every miss. Zero model mass
    yields (0, None), distinguishing inconsistent evidence from an empty draw bin.
    """
    likelihood = np.asarray(evidence, dtype=np.float64)
    if (likelihood.shape != belief.product.shape or not np.isfinite(likelihood).all()
            or np.any((likelihood < 0) | (likelihood > 1))):
        raise ValueError("Expected a [Q,R] likelihood in [0,1]")
    q = len(likelihood)
    gamma = belief.empirical_weight
    weights = belief.weights
    if gamma:
        weights = weights * likelihood[np.arange(q), belief.states].prod(axis=1)
    empirical_mass = gamma * weights.sum()
    prod = belief.product * likelihood
    row_mass = prod.sum(axis=1, keepdims=True)
    fallback_mass = belief.fallback_weight * row_mass.prod()
    total = empirical_mass + fallback_mass
    if total == 0:
        return 0.0, None
    # Components with zero posterior weight can never reappear later.
    keep = weights > 0 if empirical_mass else np.zeros(len(weights), dtype=bool)
    if keep.any():
        weights = weights[keep] / weights[keep].sum()
    else:
        weights = np.empty(0)
    product = prod / row_mass if fallback_mass else belief.product
    return float(total), Belief(belief.states[keep], weights, float(empirical_mass / total),
                                product, belief.trained_sites, float(fallback_mass / total),
                                belief.legal_sites)


def _truth_array(belief, truth_rec):
    truth = np.asarray(truth_rec)
    q, r = belief.product.shape
    if (truth.shape != (q,) or not np.issubdtype(truth.dtype, np.integer)
            or np.any((truth < 0) | (truth >= r))):
        raise ValueError("Truth must contain one public physical site per object")
    if belief.legal_sites is not None and not belief.legal_sites[np.arange(q), truth].all():
        raise ValueError("An object is outside its declared legal sites")
    return truth


def forecast_scores(belief, truth_rec):
    """Exact joint log score, multiclass Brier and tie-averaged marginal accuracy."""
    truth = _truth_array(belief, truth_rec)
    q = len(truth)
    gamma = belief.empirical_weight
    w, states, prod = belief.weights, belief.states, belief.product
    empirical_prob = w[np.all(states == truth, axis=1)].sum()
    product_prob = prod[np.arange(q), truth].prod()
    probability = gamma * empirical_prob + belief.fallback_weight * product_prob
    cross = w @ prod[np.arange(q), states].prod(axis=1)
    square_norm = (gamma**2 * (w @ w)
                   + belief.fallback_weight**2 * np.square(prod).sum(axis=1).prod()
                   + 2 * gamma * belief.fallback_weight * cross)
    p = belief.marginals()
    best = p == p.max(axis=1, keepdims=True)
    return dict(joint_nll=-float(np.log(probability)) if probability else float("inf"),
                joint_brier=float(1 + square_norm - 2 * probability),
                single_top1=float(np.mean(best[np.arange(q), truth] / best.sum(axis=1))))


def _cost_vector(inspect_cost, r):
    cost = np.broadcast_to(np.asarray(inspect_cost, dtype=np.float64), (r,))
    if np.any(cost < 0) or not np.isfinite(cost).all():
        raise ValueError("Inspection costs must be finite and nonnegative")
    return cost


def _location_evidence(belief, obj, rec):
    likelihood = np.ones_like(belief.product, dtype=bool)
    likelihood[obj] = False
    likelihood[obj, rec] = True
    return likelihood


def _legal_answer_gains(belief, unknown, answers):
    """Exact posterior hit totals for route proposals, without materializing branch beliefs."""
    obj = np.flatnonzero(unknown)
    r = belief.product.shape[1]
    row_mass = belief.product.sum(axis=1)
    product = np.divide(belief.product[obj], row_mass[obj, None],
                        out=np.zeros((len(obj), r)), where=row_mass[obj, None] > 0)
    # Encode one (object, site) bin per particle coordinate. Bincount preserves
    # the state ordering used by the separate per-object empirical histograms.
    codes = belief.states[:, obj] + r * np.arange(len(obj))
    result = []
    for local_j, j, a in answers:
        matched = belief.states[:, j] == a
        empirical = belief.empirical_weight * (belief.weights * matched).sum()
        masses = row_mass.copy()
        masses[j] = belief.product[j, a]
        fallback = belief.fallback_weight * masses.prod()
        total = empirical + fallback
        conditional = (fallback / total) * product
        conditional[local_j] = 0.
        conditional[local_j, a] = fallback / total
        if empirical:
            weights = belief.weights[matched]
            weights = weights / weights.sum()
            histogram = np.bincount(codes[matched].ravel(), np.repeat(weights, len(obj)),
                                    minlength=len(obj)*r).reshape(len(obj), r)
            conditional += (empirical / total) * histogram
        result.append(conditional.sum(axis=0))
    return result


def _unique_routes(routes):
    # np.unique(axis=0) builds a structured dtype for every greedy proposal.
    # Sorting by columns and retaining distinct neighbours gives the same tie order.
    ordered = routes[np.lexsort(routes[:, ::-1].T)]
    keep = np.empty(len(ordered), dtype=bool)
    keep[0] = True
    keep[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
    return ordered[keep]


def make_routes(belief, pos, unfound, visited, dist, inspect_cost=1.0):
    """Generate one complete common pool before looking at the actual answer.

    Include the no-answer greedy route, its alternative first-site routes and
    the greedy routes under the two most likely answers per unresolved object.
    Candidates share the same physical site set. Tiny fallback mass therefore
    never permits a candidate to skip cost on an unrepresented query outcome.
    """
    unknown = np.asarray(unfound, dtype=bool)
    visited = np.asarray(visited, dtype=bool)
    q, r = belief.product.shape
    if unknown.shape != (q,) or visited.shape != (r,) or not unknown.any():
        raise ValueError("Route planning requires unresolved objects and a physical visit mask")
    dist = np.asarray(dist, dtype=np.float64)
    if (dist.ndim != 2 or dist.shape[0] != dist.shape[1] or not 0 <= pos < len(dist)
            or len(dist) < r or np.any(dist < 0) or not np.isfinite(dist).all()):
        raise ValueError("Invalid physical distance matrix or position")
    cost = _cost_vector(inspect_cost, r)
    marg = belief.marginals()
    feasible = ~visited
    if belief.legal_sites is not None:
        feasible &= (marg[unknown] > 0).any(axis=0)
    sites = np.flatnonzero(feasible)
    if not len(sites):
        raise ValueError("No unvisited physical site for unresolved objects")
    if len(sites) == 1:
        return sites[None, :]

    gain = marg[unknown].sum(axis=0)
    gains = [gain] * (len(sites) + 1)
    answers = []
    for local_j, j in enumerate(np.flatnonzero(unknown)):
        top = sites[np.argsort(-marg[j, sites], kind="stable")[:2]]
        for a in top:
            if not 1e-10 < marg[j, a] < 1 - 1e-10:
                continue
            answers.append((local_j, j, a))
    if belief.legal_sites is None:
        for _, j, a in answers:
            _, branch = condition(belief, _location_evidence(belief, j, a))
            gains.append(branch.marginals()[unknown].sum(axis=0))
    else:
        gains.extend(_legal_answer_gains(belief, unknown, answers))
    gains = np.asarray(gains)[:, sites]
    n_routes, n_sites = gains.shape
    expenses = dist[:, sites] + cost[sites]
    if belief.legal_sites is not None and expenses[0, 0] > 0 and np.all(expenses == expenses[0, 0]):
        # In a unit-check map the greedy order does not depend on the current
        # location. Each forced-first proposal preserves the order of all others.
        order = np.argsort(-(gains / expenses[0, 0]), axis=1, kind="stable")
        forced = order[1:n_sites + 1]
        first = np.arange(n_sites)
        tail = forced[forced != first[:, None]].reshape(n_sites, n_sites - 1)
        forced[:, 0] = first
        forced[:, 1:] = tail
        return _unique_routes(sites[order])
    positive_expense = np.all(expenses > 0)
    row = np.arange(n_routes)
    remaining = np.ones_like(gains, dtype=bool)
    routes = np.empty((n_routes, n_sites), dtype=np.int64)
    cur = np.full(n_routes, pos, dtype=np.int64)
    for step in range(n_sites):
        expense = expenses[cur]
        if positive_expense:
            rates = gains / expense
        else:
            rates = np.divide(gains, expense, out=np.where(gains > 0, np.inf, 0.0), where=expense > 0)
        rates[~remaining] = -np.inf
        pick = rates.argmax(axis=1)
        if step == 0:
            pick[1:n_sites + 1] = np.arange(n_sites)
        cur = sites[pick]
        routes[:, step] = cur
        remaining[row, pick] = False
    return _unique_routes(routes)


def _prefix_survival(belief, pos, unfound, routes, dist, inspect_cost, *, branches):
    """Expected cost per route, optionally joint first moments E[1(X_j=a)L]."""
    unknown = np.asarray(unfound, dtype=bool)
    q, r = belief.product.shape
    obj = np.flatnonzero(unknown)
    routes = np.asarray(routes)
    if (unknown.shape != (q,) or routes.ndim != 2 or not routes.size or not len(obj)
            or not np.issubdtype(routes.dtype, np.integer) or np.any((routes < 0) | (routes >= r))):
        raise ValueError("Expected physical routes and an unresolved-object mask")
    n_routes, length = routes.shape
    ranks = np.full((n_routes, r), -1, dtype=np.int64)
    row = np.arange(n_routes)
    ranks[row[:, None], routes] = np.arange(length)
    if np.any((ranks >= 0).sum(axis=1) != length):
        raise ValueError("Each candidate route must visit each listed site exactly once")
    marginal = belief.marginals()
    if np.any((ranks < 0) & (marginal[obj].sum(axis=0) > 0)[None]):
        raise ValueError("A candidate route omits a possible uncollected target")
    previous = np.empty_like(routes)
    previous[:, 0] = pos
    previous[:, 1:] = routes[:, :-1]
    steps = np.asarray(dist)[previous, routes] + _cost_vector(inspect_cost, r)[routes]
    prefix_cost = steps.cumsum(axis=1)

    gamma = belief.empirical_weight
    total = np.zeros(n_routes, dtype=np.float64)
    joint = np.zeros((q, r, n_routes), dtype=np.float64) if branches else None
    if gamma:
        last = ranks[:, belief.states[:, obj[0]]]
        for j in obj[1:]:
            np.maximum(last, ranks[:, belief.states[:, j]], out=last)
        # Weighted cost in each empirical world, terminating only on a physical visit.
        values = (prefix_cost[row[:, None], last] * (gamma * belief.weights)).T
        total += values.sum(axis=0)
        if branches:
            for j in obj:
                indices = r * row[:, None] + belief.states[:, j]
                joint[j] = np.bincount(indices.ravel(), values.T.ravel(),
                                       minlength=n_routes*r).reshape(n_routes, r).T

    if belief.fallback_weight:
        # Prior probability of each object having been collected BEFORE the current stop.
        f = np.zeros((len(obj), n_routes, length), dtype=np.float64)
        f[:, :, 1:] = np.minimum(1.0, belief.product[obj][:, routes[:, :-1]].cumsum(axis=2))
        total += belief.fallback_weight * (steps * (1.0 - f.prod(axis=0))).sum(axis=1)
        if branches:
            for i, j in enumerate(obj):
                other_found = f[:i].prod(axis=0) * f[i + 1:].prod(axis=0)
                # Conditional on X_j at the l-th stop: full cost through l, plus the
                # expected suffix for other objects. This avoids tiny-probability division.
                tail = steps * (1.0 - other_found)
                after = np.zeros_like(tail)
                after[:, :-1] = tail[:, :0:-1].cumsum(axis=1)[:, ::-1]
                conditional = (prefix_cost + after) * (belief.fallback_weight * belief.product[j, routes])
                joint[j, routes, row[:, None]] += conditional
    return total, joint


def _entropy(p):
    positive = p[p > 0]
    return -np.sum(positive * np.log(positive))


def _marginal_information(belief, unknown):
    obj = np.flatnonzero(unknown)
    p = belief.marginals()
    q, r = p.shape
    entropy = np.zeros(q)
    entropy[obj] = [_entropy(p[j]) for j in obj]
    information = entropy.copy()  # I(X_j;X_j)
    gamma = belief.empirical_weight
    for k, i in enumerate(obj):
        for j in obj[k + 1:]:
            pair = belief.fallback_weight * (belief.product[i, :, None] * belief.product[j])
            if gamma:
                code = r * belief.states[:, i] + belief.states[:, j]
                pair += gamma * np.bincount(code, belief.weights, minlength=r*r).reshape(r, r)
            mutual_info = entropy[i] + entropy[j] - _entropy(pair)
            if mutual_info < -1e-10:
                raise ArithmeticError("Negative mutual information in the joint belief")
            information[i] += max(0.0, mutual_info)
            information[j] += max(0.0, mutual_info)
    return information / len(obj)


@dataclass(frozen=True)
class QueryScores:
    voi: np.ndarray                 # [Q], free route-cost reduction
    entropy_gain: np.ndarray        # [Q], mean marginal entropy reduction, nats
    best_route: int                 # ignore-answer / no-question policy
    answer_routes: np.ndarray       # [Q,R], best member of the same route pool
    baseline_cost: float


def score_queries(belief, routes, pos, unfound, dist, inspect_cost=1.0, *, p_unknown=0.0):
    """Score accurate location questions with optional position-independent nonresponse."""
    if not 0 <= p_unknown <= 1:
        raise ValueError("p_unknown must be in [0,1]")
    unknown = np.asarray(unfound, dtype=bool)
    total, joint = _prefix_survival(belief, pos, unknown, routes, dist, inspect_cost,
                                    branches=True)
    best_route = int(total.argmin())
    best = float(total[best_route])
    # The same belief was partitioned for every answer. A broken identity here can
    # produce fake value even if a consumer later clamps negative scores to zero.
    if not np.allclose(joint[unknown].sum(axis=1), total[None], rtol=1e-11, atol=1e-11):
        raise ArithmeticError("Answer branches do not partition the no-question route costs")
    voi = np.zeros(len(unknown))
    voi[unknown] = best - joint[unknown].min(axis=2).sum(axis=1)
    if np.any(voi < -1e-11 * max(1.0, best)):
        raise ArithmeticError("Negative free information value on a shared route library")
    factor = 1 - p_unknown
    return QueryScores(factor * np.maximum(0.0, voi), factor * _marginal_information(belief, unknown),
                       best_route, joint.argmin(axis=2), best)


@dataclass(frozen=True)
class _SearchState:
    belief: Belief
    pos: int
    visited: np.ndarray
    unfound: np.ndarray
    travel: float
    inspection: float
    exhausted: bool
    trace: tuple | None


def _visit(state, site, truth, dist, inspection):
    if state.visited[site]:
        raise RuntimeError("Policy revisited a permanently confirmed site")
    hit = truth == site
    evidence = np.ones_like(state.belief.product, dtype=bool)
    evidence[:, site] = False
    evidence[hit] = False
    evidence[hit, site] = True
    _, after = condition(state.belief, evidence)
    if after is None:
        raise ValueError("Physical visit contradicts the complete public-map belief")
    visited = state.visited.copy()
    visited[site] = True
    unfound = state.unfound & ~hit
    travel = state.travel + float(dist[state.pos, site])
    trace = state.trace
    if trace is not None:
        trace += (dict(action="visit", pos=int(site), found=(~unfound).tolist(),
                       visits=int(visited.sum()), travel_meters=travel),)
    return _SearchState(after, int(site), visited, unfound, travel,
                        state.inspection + float(inspection[site]),
                        state.exhausted or (state.belief.empirical_weight > 0 and after.empirical_weight == 0),
                        trace)


def _routes_for(state, dist, inspect_cost):
    return make_routes(state.belief, state.pos, state.unfound, state.visited, dist, inspect_cost)


def _finish(state, truth, dist, inspect_cost):
    while state.unfound.any():
        routes = _routes_for(state, dist, inspect_cost)
        total, _ = _prefix_survival(state.belief, state.pos, state.unfound, routes, dist,
                                    inspect_cost, branches=False)
        state = _visit(state, routes[total.argmin(), 0], truth, dist, inspect_cost)
    return state


def _ask(state, obj, answer):
    belief = state.belief
    if answer >= 0:
        _, belief = condition(belief, _location_evidence(belief, obj, answer))
        if belief is None:
            raise ValueError("Received a location answer with zero public-map probability")
    trace = state.trace
    if trace is not None:
        trace += (dict(action="ask", obj=int(obj), answer=int(answer), pos=state.pos,
                       visits=int(state.visited.sum()), found=(~state.unfound).tolist(),
                       travel_meters=state.travel),)
    return _SearchState(belief, state.pos, state.visited, state.unfound, state.travel,
                        state.inspection, state.exhausted or (
                            state.belief.empirical_weight > 0 and belief.empirical_weight == 0), trace)


def _result(state, *, ask_cost, obj=-1, answer=-1, ask_visit=-1, voi=0.0,
            entropy=0.0, oos=False):
    asks = int(obj >= 0)
    out = dict(travel_meters=float(state.travel), visits=int(state.visited.sum()), asks=asks,
               total_cost=float(state.travel + state.inspection + asks * ask_cost),
               found_all=bool(not state.unfound.any()), ask_object=int(obj), ask_answer=int(answer),
               ask_visit=int(ask_visit), ask_voi=float(voi), ask_entropy=float(entropy),
               empirical_exhausted=bool(state.exhausted), oos_answer=bool(oos))
    out.update({f"found_at_{budget}m": float(out["found_all"] and state.travel <= budget + 1e-9)
                for budget in (15, 20, 25, 30, 35)})
    if state.trace is not None:
        out["trace"] = list(state.trace)
    return out


def run_policy_sweep(belief, truth_rec, dist, hub_idx, *, policies, inspect_cost=1.0,
                     p_unknown=0.0, rng=None, return_trace=False, p_env=None, unknown_u=None):
    """Evaluate {label: (rule, price, trigger threshold)} with paired randomness.

    Before their single question all arms follow exactly the no-question route.
    Arms asking at the same place about the same object share that continuation.
    This is equivalent to separate policy runs with a common answer coin.
    p_unknown discounts expected information at planning time. The simulator
    uses p_env (defaulting to p_unknown) only after a paid question triggers;
    unknown_u optionally supplies the same episode-level U[0,1) across sweeps.
    """
    if not 0 <= p_unknown <= 1:
        raise ValueError("p_unknown must be in [0,1]")
    legacy_coin = p_env is None and unknown_u is None
    p_env = p_unknown if p_env is None else p_env
    if not 0 <= p_env <= 1 or (unknown_u is not None and not 0 <= unknown_u < 1):
        raise ValueError("p_env must be in [0,1] and unknown_u in [0,1)")
    pending = dict(policies)
    for rule, price, threshold in pending.values():
        if rule not in ("none", "voi", "entropy") or not np.isfinite(price) or price < 0:
            raise ValueError("Invalid question rule or cost")
        if np.isnan(threshold):
            raise ValueError("Invalid question threshold")
    truth = _truth_array(belief, truth_rec)
    dist = np.asarray(dist, dtype=np.float64)
    q, r = belief.product.shape
    inspect_cost = _cost_vector(inspect_cost, r)
    if legacy_coin and 0 < p_env < 1:
        # Keep the original caller-owned RNG stream aligned even when no arm asks.
        unknown_u = np.random.default_rng(rng).random()
    unknown_answer = None
    state = _SearchState(belief, int(hub_idx), np.zeros(r, dtype=bool),
                         np.ones(q, dtype=bool), 0.0, 0.0, False, () if return_trace else None)
    result = {}
    while pending and state.unfound.any():
        if all(rule == "none" for rule, _, _ in pending.values()):
            state = _finish(state, truth, dist, inspect_cost)
            break
        routes = _routes_for(state, dist, inspect_cost)
        scores = score_queries(state.belief, routes, state.pos, state.unfound, dist, inspect_cost,
                               p_unknown=p_unknown)
        objects = np.flatnonzero(state.unfound)
        preferred = {"voi": int(objects[np.argmax(scores.voi[objects])]),
                     "entropy": int(objects[np.argmax(scores.entropy_gain[objects])])}
        finished = {}
        for label, (rule, price, threshold) in list(pending.items()):
            if rule == "none":
                continue
            obj = preferred[rule]
            gain = scores.voi[obj] if rule == "voi" else scores.entropy_gain[obj]
            if gain <= threshold:
                continue
            if unknown_answer is None:
                coin = unknown_u
                if 0 < p_env < 1 and coin is None:
                    coin = np.random.default_rng(rng).random()
                unknown_answer = p_env == 1 or (p_env > 0 and coin < p_env)
            answer = -1 if unknown_answer else int(truth[obj])
            if obj not in finished:
                route = scores.best_route if unknown_answer else scores.answer_routes[obj, answer]
                branch = _ask(state, obj, answer)
                branch = _visit(branch, routes[route, 0], truth, dist, inspect_cost)
                finished[obj] = _finish(branch, truth, dist, inspect_cost)
            result[label] = _result(finished[obj], ask_cost=price, obj=obj, answer=answer,
                                    ask_visit=state.visited.sum(), voi=scores.voi[obj],
                                    entropy=scores.entropy_gain[obj],
                                    oos=answer >= 0 and not belief.trained_sites[obj, answer])
            del pending[label]
        if pending:
            state = _visit(state, routes[scores.best_route, 0], truth, dist, inspect_cost)
    for label, (_, price, _) in pending.items():
        result[label] = _result(state, ask_cost=price)
    return result


def run_episode(belief, truth_rec, dist, hub_idx, *, query_rule="voi", ask_cost=6.0,
                ask_budget=1, threshold=None, inspect_cost=1.0, p_unknown=0.0, rng=None,
                return_trace=False, p_env=None, unknown_u=None):
    if ask_budget not in (0, 1):
        raise ValueError("At most one question is allowed per episode")
    if query_rule == "entropy" and threshold is None and ask_budget:
        raise ValueError("Entropy queries require a validation-selected threshold in nats")
    threshold = ask_cost if threshold is None else threshold
    params = (query_rule if ask_budget else "none", ask_cost, threshold)
    rows = run_policy_sweep(belief, truth_rec, dist, hub_idx, policies={"episode": params},
                            inspect_cost=inspect_cost, p_unknown=p_unknown, rng=rng,
                            return_trace=return_trace, p_env=p_env, unknown_u=unknown_u)
    return rows["episode"]


def probe_substitute(paid_row, belief, truth_rec, dist, hub_idx, *, ask_cost,
                     inspect_cost=1.0, cost_model="map"):
    """Shadow a one-question policy, exactly averaging uniform legal-site permutations.

    Until the trigger the policies are identical. Probes use only the queried
    object's remaining public legal sites, inspect until the first physical hit,
    and collect every colocated item. After the hit, emulate the paid policy's
    information state: it has the same answer and can retrieve the observation
    from a probe whenever its next chosen site was already inspected. Additional
    probe observations can remain unused. Replaying the paid visit trace on the
    same truth implements this emulation without solving a second planning tree.
    The relocated robot pays the distance from its actual position on every move.

    In the unit-check model the paid continuation necessarily visits the hit
    site. At most rank(hit)-1 visits are extra. For m remaining legal sites
    chosen in uniformly random order, E[rank(hit)-1]=(m-1)/2 on EACH truth.
    """
    if cost_model not in ("map", "unit_check", "room_travel"):
        raise ValueError("Unknown cost model for the matched probe control")
    if belief.legal_sites is None:
        raise ValueError("The probe control requires public per-object legal sites")
    if not np.isfinite(ask_cost) or ask_cost < 0:
        raise ValueError("ask_cost must be finite and nonnegative")
    truth = _truth_array(belief, truth_rec)
    r = belief.product.shape[1]
    inspection = _cost_vector(inspect_cost, r)
    dist = np.asarray(dist, dtype=float)
    no_ask = dict(paid_row)
    no_ask.pop("trace", None)
    if paid_row["asks"] == 0:
        return dict(no_ask, triggered=False, probe_object=-1, probe_checks=0.0,
                    permutations=1, cost_minus_paid=0.0)
    trace = paid_row.get("trace")
    if paid_row["asks"] != 1 or trace is None:
        raise ValueError("The paid policy must provide its single-question action trace")
    triggers = [i for i, event in enumerate(trace) if event["action"] == "ask"]
    if len(triggers) != 1:
        raise ValueError("Expected exactly one trigger in the paid trace")
    at = triggers[0]
    obj = trace[at]["obj"]
    prefix = [event["pos"] for event in trace[:at]]
    suffix = [event["pos"] for event in trace[at+1:]]
    if (obj != paid_row["ask_object"] or truth[obj] in prefix or truth[obj] not in suffix
            or len(set(prefix + suffix)) != len(prefix + suffix)):
        raise ValueError("Paid trajectory must physically retrieve the queried item exactly once")
    remaining = belief.legal_sites[obj].copy()
    remaining[prefix] = False
    legal = np.flatnonzero(remaining)
    if not 1 <= len(legal) <= 4:
        raise ValueError("The uniform probe control supports one to four remaining legal sites")

    # Each paid suffix action is a causal function of the paid policy's answer
    # and earlier observations. Probe selection reads no future suffix or truth.
    needed = set(truth.tolist())
    unit_check = cost_model == "unit_check"
    unit_steps = np.isclose(dist[:, :r] + inspection, 1.0) if unit_check else None
    runs = []
    for order in permutations(legal):
        checked = set(prefix)
        pos = prefix[-1] if prefix else hub_idx
        travel = float(trace[at]["travel_meters"])
        probe_checks = 0
        for stage, sequence in enumerate((order, suffix)):
            for site in sequence:
                if needed <= checked:
                    break
                if site in checked:
                    continue
                if unit_check and not unit_steps[pos, site]:
                    raise ValueError("unit_check requires unit total cost per physical visit")
                travel += dist[pos, site]
                pos = site
                checked.add(site)
                if stage == 0:
                    probe_checks += 1
                    if site == truth[obj]:
                        break
        if not needed <= checked:
            raise AssertionError("The matched probe policy did not physically retrieve all targets")
        runs.append((travel, len(checked), travel + inspection[list(checked)].sum(), probe_checks))
    runs = np.asarray(runs)
    travel, visits, cost, probes = map(float, runs.mean(axis=0))
    delta = cost - paid_row["total_cost"]
    if unit_check:
        if not np.isclose(paid_row["total_cost"], paid_row["visits"] + ask_cost):
            raise ValueError("The paid cost does not match unit checks and the specified ask cost")
        if delta > (len(legal) - 1) / 2 - ask_cost + 1e-9:
            raise AssertionError("Uniform probe substitution violates the unit-check cost bound")
    result = dict(travel_meters=travel, visits=visits, total_cost=cost, asks=0, found_all=True,
                  triggered=True, probe_object=int(obj), ask_object=-1, ask_answer=-1, ask_visit=-1,
                  ask_voi=0.0, ask_entropy=0.0, permutations=len(runs), probe_checks=probes,
                  cost_minus_paid=float(delta))
    result.update({f"found_at_{limit}m": float(np.mean(runs[:, 0] <= limit + 1e-9))
                   for limit in (15, 20, 25, 30, 35)})
    return result
