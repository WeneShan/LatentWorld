"""Exact finite-factor beliefs and budgeted inspection of stationary objects.

Sites are physical map indices. A component partitions *object indices*: its
blocks may share any sites. Mixture weights describe one latent state shared
by all blocks. Independent observations condition the blocks exactly once.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, islice, product
from math import comb, log1p, prod

import numpy as np

from . import voi_query_planner as legacy


def _indices(values):
    a = np.asarray(values)
    if (a.ndim != 1 or not a.size or not np.issubdtype(a.dtype, np.integer)
            or np.any(a < 0) or len(np.unique(a)) != len(a)):
        raise ValueError("Expected distinct nonnegative object indices")
    return tuple(map(int, a))


def _probability_array(value, name):
    a = np.asarray(value, dtype=np.float64)
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError(f"{name} must contain probabilities in [0,1]")
    return a


def _normalized(weights, axis=None):
    return np.allclose(np.sum(weights, axis=axis), 1., rtol=0., atol=1e-12)


def _detection_grid(value, shape):
    """Scalar, per-object vector, per-site row, or object-by-site probabilities."""
    a = _probability_array(value, "detection")
    if a.ndim == 1 and len(a) == shape[0]:
        a = a[:, None]
    a = np.broadcast_to(a, shape)
    if np.any(a == 0):
        raise ValueError("Object detection probabilities must be positive")
    return a


def _state_rows(states, shape):
    a = np.asarray(states)
    if (a.ndim != 2 or a.shape[1] != shape[0] or not np.issubdtype(a.dtype, np.integer)
            or np.any((a < 0) | (a >= shape[1]))):
        raise ValueError("Expected physical configurations [N,Q] with integer site IDs")
    return a


def _validate_belief(b):
    # Marginalization can sum many positive float64 particle weights at a
    # deterministic site and produce 1 + a few ulps. Check probability mass
    # via normalization; never clip a projected marginal or an observation.
    p = np.asarray(b.product, dtype=float)
    if (p.ndim != 2 or min(p.shape) == 0 or np.any(p < 0)
            or not _normalized(p, axis=1)):
        raise ValueError("Invalid product marginal shape or mass")
    states = _state_rows(b.states, p.shape)
    w = np.asarray(b.weights, dtype=float)
    mass = _probability_array([b.empirical_weight, b.fallback_weight], "mixture")
    if (not _normalized(mass) or w.shape != (len(states),) or np.any(w < 0)
            or not np.isfinite(w).all() or (mass[0] and not _normalized(w))):
        raise ValueError("Invalid empirical measure or mixture weights")
    if np.asarray(b.trained_sites).shape != p.shape:
        raise ValueError("Invalid trained-site mask")
    if b.legal_sites is not None:
        legal = np.asarray(b.legal_sites)
        if legal.shape != p.shape or legal.dtype != bool:
            raise ValueError("Invalid legal-site mask")
        if ((mass[0] and not legal[np.arange(len(p)), states[w > 0]].all())
                or (mass[1] and np.any(p[~legal] > 0))):
            raise ValueError("Positive mass outside the legal sites")
    return p.shape


@dataclass(frozen=True, eq=False)
class FactorBlock:
    """A normalized local distribution with ordered global object indices.

    Accepts the original Belief representation or an exact TreeDistribution.
    Site indices use the same physical map in every block and component.
    """
    indices: tuple
    distribution: object

    def __post_init__(self):
        ids = _indices(self.indices)
        b = self.distribution
        shape = _validate_belief(b) if isinstance(b, legacy.Belief) else b.shape
        if len(shape) != 2 or len(ids) != shape[0] or shape[1] < 1:
            raise ValueError("Local distribution and object indices disagree")
        object.__setattr__(self, "indices", ids)

    @classmethod
    def categorical(cls, index, probs):
        p = _probability_array(probs, "categorical probabilities")
        if p.ndim != 1 or not _normalized(p):
            raise ValueError("Expected one normalized categorical row")
        sites = np.arange(len(p))[None, :]
        b = legacy.independent_belief(p[None, :], sites, np.ones_like(sites, bool),
                                      len(p), floor=0., legal_sites=(p > 0)[None, :])
        return cls((index,), b)

    @classmethod
    def tabular(cls, indices, states, weights, num_sites):
        ids = _indices(indices)
        if not isinstance(num_sites, (int, np.integer)) or num_sites < 1:
            raise ValueError("Invalid number of physical sites")
        states = _state_rows(states, (len(ids), num_sites))
        w = _probability_array(weights, "table weights")
        if w.shape != (len(states),) or not _normalized(w):
            raise ValueError("Table weights must sum to one")
        states, inverse = np.unique(states, axis=0, return_inverse=True)
        w = np.bincount(inverse, w, minlength=len(states))
        p = np.array([np.bincount(s, w, minlength=num_sites) for s in states.T])
        return cls(ids, legacy.Belief(states, w, 1., p, p > 0, 0., p > 0))

    @property
    def shape(self):
        b = self.distribution
        return b.product.shape if isinstance(b, legacy.Belief) else b.shape

    @cached_property
    def _histogram(self):
        b = self.distribution
        counts = {}
        for state, weight in zip(b.states, b.weights):
            key = tuple(state)
            counts[key] = counts.get(key, 0.) + weight
        return counts

    def probabilities(self, states):
        b = self.distribution
        if not isinstance(b, legacy.Belief):
            return b.probabilities(states)
        tail = b.product[np.arange(self.shape[0]), states].prod(axis=1)
        result = b.fallback_weight * tail
        if b.empirical_weight:
            emp = np.fromiter((self._histogram.get(tuple(s), 0.) for s in states),
                              dtype=float, count=len(states))
            result += b.empirical_weight * emp
        return result

    def log_probability(self, truth):
        b = self.distribution
        if isinstance(b, TreeDistribution):
            factors = [b.root[truth[0]]]
            for j in b.order[1:]:
                factors.append(b.tables[j][truth[b.parents[j]], truth[j]])
            return float(np.log(factors).sum()) if all(factors) else -np.inf
        empirical = self._histogram.get(tuple(truth), 0.) if b.empirical_weight else 0.
        log_empirical = np.log(b.empirical_weight) + np.log(empirical) if empirical else -np.inf
        tail = b.product[np.arange(len(truth)), truth]
        log_tail = np.log(b.fallback_weight) + np.log(tail).sum() if b.fallback_weight and tail.all() else -np.inf
        return np.logaddexp(log_empirical, log_tail)

    def expectation_batch(self, likelihood):
        """Evaluate a batch of separable likelihoods on this block."""
        b = self.distribution
        if not isinstance(b, legacy.Belief):
            return np.array([b.expectation(row) for row in likelihood])
        n = len(likelihood)
        result = np.zeros(n)
        if b.fallback_weight:
            result += b.fallback_weight * np.einsum("bqr,qr->bq", likelihood, b.product).prod(axis=1)
        if b.empirical_weight:
            # Bound temporary storage even for large exact configuration tables.
            batch = max(1, 262144 // len(b.states))
            for start in range(0, n, batch):
                rows = likelihood[start:start + batch]
                prob = np.ones((len(rows), len(b.states)))
                for j, sites in enumerate(b.states.T):
                    prob *= rows[:, j, sites]
                result[start:start + len(rows)] += b.empirical_weight * (prob @ b.weights)
        return result

    def conditioned(self, likelihood):
        if np.all(likelihood == 1):
            return 1., self
        b = self.distribution
        mass, post = (legacy.condition(b, likelihood) if isinstance(b, legacy.Belief)
                      else b.condition(likelihood))
        return mass, None if post is None else FactorBlock(self.indices, post)

    def squared_norm(self):
        b = self.distribution
        if not isinstance(b, legacy.Belief):
            return b.squared_norm()
        # E_table[b(X)] and E_b[prod_i tail_i(X_i)] include both cross terms.
        total = b.empirical_weight * (b.weights @ self.probabilities(b.states))
        return total + b.fallback_weight * self.expectation_batch(b.product[None])[0]


def _overlap_groups(left, right):
    """Connected components of the join of two object partitions."""
    remaining = list(left) + list(right)
    while remaining:
        group = [remaining.pop()]
        scope = set(group[0].indices)
        for block in group:
            touching = [b for b in remaining if scope.intersection(b.indices)]
            for b in touching:
                remaining.remove(b)
                scope.update(b.indices)
            group.extend(touching)
        yield ([b for b in left if b.indices[0] in scope],
               [b for b in right if b.indices[0] in scope])


def _collision(left, right, num_sites):
    """Inner product on a connected region of two potentially different partitions."""
    if len(left) == len(right) == 1:
        a, b = left[0], right[0]
        if a is b:
            return a.squared_norm()
        if (a.indices == b.indices and isinstance(a.distribution, TreeDistribution)
                and isinstance(b.distribution, TreeDistribution)
                and a.distribution.parents == b.distribution.parents):
            return a.distribution.inner_product(b.distribution)

    def expansion_cost(blocks):
        if any(not isinstance(b.distribution, legacy.Belief) for b in blocks):
            return np.inf
        return sum(log1p(len(b.distribution.states)) for b in blocks)

    if expansion_cost(right) < expansion_cost(left):
        left, right = right, left
    ids = sorted(i for b in left for i in b.indices)
    axis = {i: k for k, i in enumerate(ids)}
    right_axes = [(b, [axis[i] for i in b.indices]) for b in right]
    if len(left) == 1 and isinstance(left[0].distribution, legacy.Belief):
        block = left[0]
        b = block.distribution
        axes = [(f, [block.indices.index(i) for i in f.indices]) for f in right]
        table = np.ones(len(b.states))
        tail = b.fallback_weight
        for f, ix in axes:
            if b.empirical_weight:
                table *= f.probabilities(b.states[:, ix])
            if tail:
                tail *= f.expectation_batch(b.product[None, ix, :])[0]
        return tail + b.empirical_weight * (table @ b.weights)
    if np.isfinite(expansion_cost(left)):
        # Expand only nonzero table rows or the single separable tail. Integrate
        # each resulting separable function against the entire right component.
        likelihood = np.ones((len(ids), num_sites))

        def integrate(k):
            if k == len(left):
                return np.prod([f.expectation_batch(likelihood[None, ix, :])[0]
                                for f, ix in right_axes])
            block = left[k]
            b = block.distribution
            ix = [axis[i] for i in block.indices]
            value = 0.
            if b.fallback_weight:
                likelihood[ix] = b.product
                value += b.fallback_weight * integrate(k + 1)
            if b.empirical_weight:
                likelihood[ix] = 0.
                for state, w in zip(b.states, b.weights):
                    likelihood[ix, state] = 1.
                    value += b.empirical_weight * w * integrate(k + 1)
                    likelihood[ix, state] = 0.
            return value
        return integrate(0)

    # Different overlapping trees have no common tree factorization in general.
    # Stream only this connected region, restricting to jointly supported sites.
    supports = np.ones((len(ids), num_sites), bool)
    left_axes = [(b, [axis[i] for i in b.indices]) for b in left]
    for b, ix in left_axes + right_axes:
        supports[ix] &= b.distribution.marginals() > 0
    configurations = product(*(np.flatnonzero(row) for row in supports))
    total = 0.
    while batch := list(islice(configurations, 4096)):
        states = np.asarray(batch)
        mass = np.ones(len(states))
        for b, ix in left_axes + right_axes:
            mass *= b.probabilities(states[:, ix])
        total += mass.sum()
    return total


class FactorizedBelief:
    """Mixture of products of normalized, nonoverlapping object blocks.

    Construct a single product with FactorizedBelief(blocks), or use
    FactorizedBelief.mixture(weights, components) for latent-clock alternatives.
    As in the legacy Belief API, treat input distribution arrays as immutable.
    """

    def __init__(self, blocks=None, *, components=None, weights=None):
        if (blocks is None) == (components is None):
            raise ValueError("Specify blocks or mixture components")
        parts = [blocks] if components is None else components
        parts = tuple(tuple(part) for part in parts)
        if not parts or any(not part for part in parts):
            raise ValueError("Each mixture component needs at least one block")
        q = sum(len(b.indices) for b in parts[0])
        r = parts[0][0].shape[1]
        for part in parts:
            if sorted(i for b in part for i in b.indices) != list(range(q)):
                raise ValueError("Every component must partition all object indices")
            if any(b.shape[1] != r for b in part):
                raise ValueError("Blocks must share the physical site map")
        w = np.ones(len(parts)) / len(parts) if weights is None else _probability_array(weights, "clock weights")
        if w.shape != (len(parts),) or not _normalized(w):
            raise ValueError("Clock weights must sum to one")
        self.components = tuple(part for part, weight in zip(parts, w) if weight > 0)
        self.weights = w[w > 0].copy()
        self.shape = (q, r)
        self.full_map = any((b.distribution.legal_sites is None if isinstance(b.distribution, legacy.Belief)
                             else b.distribution.full_map) for part in self.components for b in part)

    @classmethod
    def mixture(cls, weights, components):
        parts = []
        for component in components:
            if isinstance(component, cls):
                if len(component.components) != 1:
                    raise ValueError("Expected a single product per mixture component")
                component = component.components[0]
            parts.append(component)
        return cls(components=parts, weights=weights)

    def legacy_belief(self):
        """Return the original monolithic representation when directly available."""
        if len(self.components) != 1 or len(self.components[0]) != 1:
            return None
        block = self.components[0][0]
        if isinstance(block.distribution, legacy.Belief) and block.indices == tuple(range(self.shape[0])):
            return block.distribution
        return None

    def marginals(self):
        out = np.zeros(self.shape)
        for w, part in zip(self.weights, self.components):
            for b in part:
                out[list(b.indices)] += w * b.distribution.marginals()
        return out

    def probabilities(self, states):
        rows = _state_rows(states, self.shape)
        out = np.zeros(len(rows))
        for w, part in zip(self.weights, self.components):
            mass = np.full(len(rows), w)
            for b in part:
                mass *= b.probabilities(rows[:, b.indices])
            out += mass
        return out

    def expectation_batch(self, likelihood):
        rows = _probability_array(likelihood, "likelihood")
        if rows.ndim != 3 or rows.shape[1:] != self.shape:
            raise ValueError("Expected a batch [N,Q,R] of separable likelihoods")
        value = np.zeros(len(rows))
        for w, part in zip(self.weights, self.components):
            mass = np.full(len(rows), w)
            for b in part:
                mass *= b.expectation_batch(rows[:, b.indices, :])
            value += mass
        return value

    def expectation(self, likelihood):
        return float(self.expectation_batch(np.asarray(likelihood)[None])[0])

    def condition(self, evidence_likelihood):
        """Return evidence mass and posterior, or (0, None) for impossible evidence."""
        likelihood = _probability_array(evidence_likelihood, "evidence")
        if likelihood.shape != self.shape:
            raise ValueError("Expected [Q,R] likelihood")
        masses, parts = [], []
        for prior, part in zip(self.weights, self.components):
            weight = prior
            updated = []
            for b in part:
                mass, after = b.conditioned(likelihood[list(b.indices)])
                weight *= mass
                if weight == 0:
                    break
                updated.append(after)
            if weight:
                masses.append(weight)
                parts.append(updated)
        z = float(sum(masses))
        if z == 0:
            return 0., None
        return z, FactorizedBelief.mixture(np.asarray(masses) / z, parts)

    def condition_visit_shared_occlusion(self, site, detected_mask, p_open_vis, p_obj_det, *, unfound=None):
        """Marginalize one Bernoulli visibility draw shared by this visit's objects.

        A closed gate emits all misses. Conditioned on an open gate, detections
        are independent given locations. Already collected objects emit no data.
        """
        q, r = self.shape
        if not isinstance(site, (int, np.integer)) or not 0 <= site < r:
            raise ValueError("Invalid inspection site")
        visible = _probability_array(p_open_vis, "visibility")
        if visible.ndim:
            raise ValueError("Expected a scalar visibility probability for this visit")
        hit = np.asarray(detected_mask)
        active = np.ones(q, bool) if unfound is None else np.asarray(unfound)
        if (hit.shape != (q,) or active.shape != (q,) or hit.dtype != bool or active.dtype != bool
                or np.any(hit & ~active)):
            raise ValueError("Expected detections among the unresolved objects only")
        det = _detection_grid(p_obj_det, self.shape)[:, site]
        evidence = np.ones(self.shape)
        evidence[active, site] = 1. - det[active]
        evidence[hit] = 0.
        evidence[hit, site] = det[hit]
        closed_mass = 0. if hit.any() else 1. - float(visible)
        if not active.any() or (not hit.any() and not self.marginals()[active, site].any()):
            return 1., self
        if visible == 0.:
            return closed_mass, self if closed_mass else None
        open_mass, opened = self.condition(evidence)
        open_mass *= float(visible)
        total = open_mass + closed_mass
        if not closed_mass:
            return total, opened
        if not open_mass:
            return total, self
        weights = np.r_[closed_mass * self.weights, open_mass * opened.weights] / total
        return total, FactorizedBelief.mixture(weights, self.components + opened.components)

    @cached_property
    def _square_norm(self):
        total = 0.
        for m, (wm, part) in enumerate(zip(self.weights, self.components)):
            total += wm**2 * np.prod([b.squared_norm() for b in part])
            for n in range(m):
                groups = _overlap_groups(part, self.components[n])
                cross = np.prod([_collision(l, r, self.shape[1]) for l, r in groups])
                total += 2. * wm * self.weights[n] * cross
        return total

    def forecast_scores(self, truth):
        truth = _state_rows(np.asarray(truth)[None], self.shape)[0]
        log_prob = np.logaddexp.reduce([
            np.log(w) + sum(b.log_probability(truth[list(b.indices)]) for b in part)
            for w, part in zip(self.weights, self.components)
        ])
        p = self.marginals()
        best = p == p.max(axis=1, keepdims=True)
        top1 = (best[np.arange(len(truth)), truth] / best.sum(axis=1)).mean()
        return dict(joint_nll=-float(log_prob),
                    joint_brier=float(1. - 2. * np.exp(log_prob) + self._square_norm),
                    single_top1=float(top1))


def project_belief(base_belief, partition):
    """Product of exact block marginals of the *deployed* empirical/tail mixture."""
    q, r = _validate_belief(base_belief)
    groups = tuple(_indices(group) for group in partition)
    if sorted(i for group in groups for i in group) != list(range(q)):
        raise ValueError("A partition must cover each object exactly once")
    b = base_belief
    one = b.marginals()
    blocks = []
    for ids in groups:
        ix = list(ids)
        legal = None if b.legal_sites is None else b.legal_sites[ix]
        if ids == tuple(range(q)):
            local = b
        elif len(ids) == 1:
            local = legacy.Belief(np.empty((0, 1), int), np.empty(0), 0., one[ix],
                                  b.trained_sites[ix], 1., legal)
        else:
            states, inverse = np.unique(b.states[:, ix], axis=0, return_inverse=True)
            weights = np.bincount(inverse, b.weights, minlength=len(states))
            local = legacy.Belief(states, weights, b.empirical_weight, b.product[ix],
                                  b.trained_sites[ix], b.fallback_weight, legal)
        blocks.append(FactorBlock(ids, local))
    return FactorizedBelief(blocks)

def _gate_vector(value, r):
    gate = np.broadcast_to(np.asarray(value, dtype=float), (r,))
    if not np.isfinite(gate).all() or np.any((gate < 0) | (gate > 1)):
        raise ValueError("Per-site visibility probabilities must lie in [0,1]")
    return gate


def _unfound_mask(value, q):
    mask = np.asarray(value, dtype=bool)
    if mask.shape != (q,):
        raise ValueError("unfound must have one entry per object")
    return mask


def _physical_map(dist, pos, r):
    dist = np.asarray(dist, dtype=float)
    if (dist.ndim != 2 or dist.shape[0] != dist.shape[1] or len(dist) < r
            or not isinstance(pos, (int, np.integer)) or not 0 <= pos < len(dist)
            or not np.isfinite(dist).all() or np.any(dist < 0)):
        raise ValueError("Invalid physical map or position")
    return dist


def _integer_limit(value, label):
    if not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return int(value)


def _route_matrix(routes, r):
    routes = np.asarray(routes)
    if routes.ndim != 2 or (routes.size and (
            not np.issubdtype(routes.dtype, np.integer) or np.any((routes < 0) | (routes >= r)))):
        raise ValueError("Expected a matrix of physical site indices")
    return routes.astype(np.intp, copy=False)


def _centered_gate_terms(belief, hit, counts, detect, gate, active, coupled, open_count_cost):
    """Try a smaller exact expansion over groups of targets sharing a site's random gate."""
    # D_j(s) = mean_j(s) + delta_j(s), with centered random deviations depending
    # only on that site's open-count. Terms with a lone delta at a site vanish.
    # Count surviving terms before materializing evidence. A target can contribute
    # a delta at only one site, so all selected groups have disjoint object masks.
    prior_counts = {0: 1}
    options = []
    for s in coupled:
        objects = np.flatnonzero(active[:, s]).tolist()
        if 2**len(objects) - len(objects) > open_count_cost:
            return None
        groups = []
        for size in range(2, len(objects)+1):
            for members in combinations(objects, size):
                mask = sum(1 << j for j in members)
                groups.append((mask, list(members)))
        next_counts = prior_counts.copy()
        for mask, _ in groups:
            for used, ways in prior_counts.items():
                if not used & mask:
                    key = used | mask
                    next_counts[key] = next_counts.get(key, 0) + ways
        if sum(next_counts.values()) >= open_count_cost:
            return None
        prior_counts = next_counts
        n = int(counts[s])
        opened = np.arange(n + 1)
        weights = np.array([comb(n, k)*gate[s]**k*(1-gate[s])**(n-k) for k in range(n+1)])
        deviations = 1 - (1-detect[:, s]) ** opened[:, None] - hit[:, s]
        options.append([(mask, members, s, weights @ deviations[:, members].prod(axis=1))
                        for mask, members in groups])

    evidence = hit.copy()
    def assignments(start, used, coefficient):
        yield evidence.copy(), coefficient
        for i in range(start, len(options)):
            for mask, members, s, moment in options[i]:
                if moment and not used & mask:
                    evidence[members] = 0
                    evidence[members, s] = 1
                    yield from assignments(i+1, used | mask, coefficient*moment)
                    evidence[members] = hit[members]

    terms = assignments(0, 0, 1.)
    total = 0.
    while batch := list(islice(terms, 128)):
        tables, weights = zip(*batch)
        total += np.asarray(weights) @ belief.expectation_batch(np.asarray(tables))
    return total


def _shared_completion(belief, counts, unknown, detect, gate, marginal):
    """Integrate independent site open-counts, preserving the gate shared by colocated items."""
    effective = detect * gate
    hit = 1 - (1 - effective) ** counts
    hit[~unknown] = 1
    active = unknown[:, None] & (marginal > 0) & (detect > 0)
    coupled = np.flatnonzero((active.sum(axis=0) > 1) & (counts > 0)
                             & (gate > 0) & (gate < 1))
    if not coupled.size:
        return belief.expectation(hit)

    if unknown.sum() == 2:
        # Only worlds with colocated targets need a covariance correction.
        a, b = np.flatnonzero(unknown)
        evidence = np.ones((len(coupled), *belief.shape))
        evidence[:, [a, b], :] = 0
        row = np.arange(len(coupled))
        evidence[row, a, coupled] = evidence[row, b, coupled] = 1
        mass = belief.expectation_batch(evidence)
        d_a, d_b = detect[a, coupled], detect[b, coupled]
        p, n = gate[coupled], counts[coupled]
        both_miss = (1 - p * (d_a + d_b - d_a * d_b)) ** n
        independent_miss = ((1 - p*d_a) * (1 - p*d_b)) ** n
        return belief.expectation(hit) + mass @ (both_miss - independent_miss)

    # K_s ~ Binomial(n_s, p_s). Conditional on K_s, each object's independent
    # emission trials at s all miss with probability (1-d_js)**K_s. Marginalize
    # locally when a site has only one possible unresolved target.
    open_count_cost = prod(int(counts[s])+1 for s in coupled)
    if open_count_cost > 128:
        value = _centered_gate_terms(belief, hit, counts, detect, gate, active, coupled, open_count_cost)
        if value is not None:
            return value
    weights = []
    for s in coupled:
        n = int(counts[s])
        weights.append([comb(n, k) * gate[s]**k * (1-gate[s])**(n-k) for k in range(n+1)])
    choices = product(*(range(len(w)) for w in weights))
    value = 0.
    while batch := list(islice(choices, 128)):
        opens = np.asarray(batch)
        tables = np.broadcast_to(hit, (len(batch), *hit.shape)).copy()
        branch_p = np.ones(len(batch))
        for i, s in enumerate(coupled):
            tables[:, unknown, s] = 1 - (1-detect[unknown, s]) ** opens[:, i, None]
            branch_p *= np.asarray(weights[i])[opens[:, i]]
        value += branch_p @ belief.expectation_batch(tables)
    return value


def _completion_values(belief, routes, unknown, detect, gate):
    """[N,H+1] CDF. Prefixes with identical physical counts share one contraction."""
    n, h = routes.shape
    q, r = belief.shape
    complete = np.zeros((n, h+1))
    if not unknown.any():
        complete.fill(1.)
        return complete
    if not n or not h:
        return complete
    counts = np.zeros((n, h, r), dtype=np.intp)
    counts[np.arange(n)[:, None], np.arange(h), routes] = 1
    counts = np.cumsum(counts, axis=1)
    patterns, inverse = np.unique(counts.reshape(-1, r), axis=0, return_inverse=True)
    values = np.empty(len(patterns))
    if np.any((gate > 0) & (gate < 1)) and unknown.sum() > 1:
        marginal = belief.marginals()
        for i, pattern in enumerate(patterns):
            values[i] = _shared_completion(belief, pattern, unknown, detect, gate, marginal)
    else:
        for start in range(0, len(patterns), 128):
            group = patterns[start:start+128]
            evidence = 1 - (1-detect*gate)[None, :, :] ** group[:, None, :]
            evidence[:, ~unknown] = 1
            values[start:start+len(group)] = belief.expectation_batch(evidence)
    complete[:, 1:] = values[inverse].reshape(n, h)
    return complete


def prefix_completion_probs(belief, route, unfound, det_prob, *, p_open_vis=1.):
    """Return F[0:H+1], the probability of physically collecting every unresolved object."""
    q, r = belief.shape
    routes = _route_matrix(np.asarray(route)[None, :], r)
    return _completion_values(belief, routes, _unfound_mask(unfound, q),
                              _detection_grid(det_prob, (q, r)), _gate_vector(p_open_vis, r))[0]


def route_expected_costs(belief, routes, pos, unfound, dist, det_prob, inspect_cost=1.,
                         fail_penalty=100., *, p_open_vis=1.):
    """Survival-weighted travel and inspections plus the terminal failure penalty."""
    q, r = belief.shape
    routes = _route_matrix(routes, r)
    dist = _physical_map(dist, pos, r)
    inspection = legacy._cost_vector(inspect_cost, r)
    if not np.isfinite(fail_penalty) or fail_penalty < 0:
        raise ValueError("fail_penalty must be finite and nonnegative")
    cdf = _completion_values(belief, routes, _unfound_mask(unfound, q),
                             _detection_grid(det_prob, (q, r)), _gate_vector(p_open_vis, r))
    previous = np.empty_like(routes)
    if routes.shape[1]:
        previous[:, 0] = pos
        previous[:, 1:] = routes[:, :-1]
    steps = dist[previous, routes] + inspection[routes]
    return ((1 - cdf[:, :-1]) * steps).sum(axis=1) + fail_penalty * (1 - cdf[:, -1])


def _answer_evidence(shape, obj, site):
    evidence = np.ones(shape)
    evidence[obj] = 0
    evidence[obj, site] = 1
    return evidence


def _perfect_sensor_legacy(belief):
    """Recover the exact legacy representation of a monolith or one independent product."""
    canonical = belief.legacy_belief()
    if canonical is not None or len(belief.components) != 1:
        return canonical
    part = belief.components[0]
    # Singletons can themselves be empirical/tail mixtures. A multi-object
    # block also factors into marginals when its empirical mass is exactly zero.
    if any(not isinstance(b.distribution, legacy.Belief) or
           (len(b.indices) > 1 and b.distribution.empirical_weight) for b in part):
        return None
    restricted = [b.distribution.legal_sites is not None for b in part]
    if any(restricted) and not all(restricted):
        # The legacy type has one map mode for every row.
        return None
    q, r = belief.shape
    trained = np.empty((q, r), dtype=bool)
    legal = np.empty_like(trained) if all(restricted) else None
    for b in part:
        trained[list(b.indices)] = b.distribution.trained_sites
        if legal is not None:
            legal[list(b.indices)] = b.distribution.legal_sites
    return legacy.Belief(np.empty((0, q), dtype=int), np.empty(0), 0.,
                         belief.marginals(), trained, 1., legal)


def make_revisitable_routes(belief, pos, unfound, visit_counts, dist, det_prob, inspect_cost=1.,
                            *, H_max, max_revisits, p_open_vis=1.):
    """Build shared candidate sweeps. H_max is the remaining inspection budget.

    max_revisits counts the first visit in the episode-wide per-site cap.
    A proposal ranks the next expected detections per unit physical cost.
    """
    q, r = belief.shape
    unknown = _unfound_mask(unfound, q)
    counts = np.asarray(visit_counts)
    if (counts.shape != (r,) or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0)):
        raise ValueError("visit_counts must contain a nonnegative integer per site")
    horizon = _integer_limit(H_max, "H_max")
    cap = _integer_limit(max_revisits, "max_revisits")
    dist = _physical_map(dist, pos, r)
    inspection = legacy._cost_vector(inspect_cost, r)
    detect = _detection_grid(det_prob, (q, r)) * _gate_vector(p_open_vis, r)
    marg = belief.marginals()
    available = counts < cap
    if not belief.full_map:
        available &= (marg[unknown] > 0).any(axis=0)
    sites = np.flatnonzero(available)
    if not len(sites) or not horizon or not unknown.any():
        return np.empty((1, 0), dtype=np.int64)

    perfect = cap == 1 and np.all(detect[unknown] == 1)
    if perfect:
        original = _perfect_sensor_legacy(belief)
        if original is not None:
            routes = legacy.make_routes(original, pos, unknown, counts > 0, dist, inspect_cost)
            return legacy._unique_routes(routes[:, :horizon])

    length = min(horizon, int((cap-counts[sites]).sum()))
    rates = detect[unknown]
    base = marg[unknown] * rates
    expenses = dist[:, :r] + inspection

    def sweep(gain, prefix=()):
        remaining = np.where(available, cap-counts, 0).copy()
        gain = gain.copy()
        route = []
        current = pos
        for t in range(length):
            if t < len(prefix):
                pick = prefix[t]
            else:
                total = gain.sum(axis=0)
                cost = expenses[current]
                rank = np.divide(total, cost, out=np.where(total > 0, np.inf, 0.), where=cost > 0)
                rank[remaining == 0] = -np.inf
                pick = int(rank.argmax())
            route.append(pick)
            remaining[pick] -= 1
            gain[:, pick] *= 1 - rates[:, pick]
            current = pick
        return tuple(route)

    proposals = {sweep(base)}
    for s in sites:
        forced = sweep(base, (s,))
        proposals.add(forced)
        if length >= 2 and counts[s] + 2 <= cap:
            proposals.add(sweep(base, (s, s)))
            if length >= 3 and len(sites) > 1:
                alternative_gain = base.sum(axis=0)
                expense = expenses[s]
                rank = np.divide(alternative_gain, expense, out=np.where(
                    alternative_gain > 0, np.inf, 0.), where=expense > 0)
                rank[~available] = rank[s] = -np.inf
                proposals.add(sweep(base, (s, int(rank.argmax()), s)))

    # Legacy perfect-sensor proposals skip effectively deterministic answers.
    # Exact branch scoring below still integrates every positive-mass answer.
    answer_floor = 1e-10 if perfect else 0.
    for j in np.flatnonzero(unknown):
        top = sites[np.argsort(-marg[j, sites], kind="stable")[:2]]
        for s in top:
            if answer_floor < marg[j, s] < 1 - answer_floor:
                mass, branch = belief.condition(_answer_evidence((q, r), j, s))
                if mass:
                    proposals.add(sweep(branch.marginals()[unknown] * rates))
    return legacy._unique_routes(np.asarray(list(proposals), dtype=np.int64))


def shared_library_voi(belief, routes, pos, unfound, dist, det_prob, inspect_cost=1.,
                       fail_penalty=100., *, p_open_vis=1.):
    """Exact free location-answer VoI on a common fixed library for every branch."""
    q, r = belief.shape
    unknown = _unfound_mask(unfound, q)

    def costs(b):
        return route_expected_costs(b, routes, pos, unknown, dist, det_prob,
                                    inspect_cost, fail_penalty, p_open_vis=p_open_vis)

    original = costs(belief)
    if not len(original):
        raise ValueError("VoI requires at least one candidate route")
    prior_best = int(original.argmin())
    scores = np.zeros(q)
    marg = belief.marginals()
    for obj in np.flatnonzero(unknown):
        partition = np.zeros_like(original)
        for site in np.flatnonzero(marg[obj] > 0):
            mass, branch = belief.condition(_answer_evidence((q, r), obj, site))
            if mass > 0:
                conditional = costs(branch)
                partition += mass * conditional
                # Bayes envelope identity: average the branchwise regret of
                # committing to the prior-optimal route. This avoids subtracting
                # almost equal large costs and is nonnegative in float64 too.
                scores[obj] += mass * (conditional[prior_best] - conditional.min())
        if not np.allclose(partition, original, atol=1e-10, rtol=1e-10):
            raise ArithmeticError("Answer branches do not partition common-library route costs")
    return scores


def _inspection_coin(seed, site, visit, channel):
    # Stable across policies that traverse other sites in different orders.
    return np.random.default_rng(np.random.SeedSequence([seed, site, visit, channel])).random()


def run_revisitable_episode(belief, truth, dist, hub_idx, *, det_prob=1., d_env=None, H_max=None,
                            max_revisits=1, inspect_cost=1., fail_penalty=100., episode_seed=0,
                            p_open_vis=1., p_open_env=None, query_rule="voi", ask_cost=6.,
                            ask_budget=1, threshold=None, return_trace=True):
    """Replan after each imperfect inspection, until collection or the physical budget.

    det_prob and p_open_vis describe the planning/filtering model. The simulator
    uses d_env and p_open_env (defaulting to their model values). Each visit
    has a fresh common opening coin and distinct emission coins per object.
    Query defaults match legacy run_episode. Pass query_rule="none" for the
    preregistered no-ask comparison.
    """
    q, r = belief.shape
    truth = np.asarray(truth)
    if (truth.shape != (q,) or not np.issubdtype(truth.dtype, np.integer)
            or np.any((truth < 0) | (truth >= r))):
        raise ValueError("truth must contain one physical site per object")
    seed = _integer_limit(episode_seed, "episode_seed")
    cap = _integer_limit(max_revisits, "max_revisits")
    horizon = r*cap if H_max is None else _integer_limit(H_max, "H_max")
    dist = _physical_map(dist, hub_idx, r)
    inspection = legacy._cost_vector(inspect_cost, r)
    detect = _detection_grid(det_prob, (q, r))
    env_detect = detect if d_env is None else _detection_grid(d_env, (q, r))
    gate = _gate_vector(p_open_vis, r)
    env_gate = gate if p_open_env is None else _gate_vector(p_open_env, r)
    if not np.isfinite(fail_penalty) or fail_penalty < 0:
        raise ValueError("fail_penalty must be finite and nonnegative")
    if ask_budget not in (0, 1) or query_rule not in ("none", "voi"):
        raise ValueError("Use query_rule='none' or 'voi' and at most one paid answer")
    if not np.isfinite(ask_cost) or ask_cost < 0:
        raise ValueError("ask_cost must be finite and nonnegative")
    threshold = ask_cost if threshold is None else float(threshold)
    if np.isnan(threshold):
        raise ValueError("Invalid ask threshold")
    original = belief.legacy_belief()
    if original is not None:
        legacy._truth_array(original, truth)
    complete_horizon = r if belief.full_map else np.count_nonzero(belief.marginals().sum(axis=0))
    if (cap == 1 and horizon >= complete_horizon and np.all(detect == 1)
            and np.all(env_detect == 1) and np.all(gate == 1) and np.all(env_gate == 1)):
        original = _perfect_sensor_legacy(belief)
    else:
        original = None
    if original is not None:
        # Preserve canonical arithmetic, proposal order and tie-breaking.
        # A zero-support realized observation takes the explicit failure path below.
        try:
            out = legacy.run_episode(original, truth, dist, hub_idx, query_rule=query_rule,
                                     ask_budget=ask_budget, ask_cost=ask_cost, threshold=threshold,
                                     inspect_cost=inspection, return_trace=return_trace)
        except ValueError as exc:
            if str(exc) not in ("Physical visit contradicts the complete public-map belief",
                                "Received a location answer with zero public-map probability",
                                "No unvisited physical site for unresolved objects"):
                raise
        else:
            out.update(inspections=out["visits"], penalized_cost=out["total_cost"], revisits=0,
                       impossible_observation=False, termination="complete")
            return out

    counts = np.zeros(r, dtype=np.int64)
    unfound = np.ones(q, dtype=bool)
    pos = int(hub_idx)
    travel = inspection_paid = 0.
    trace = []
    visits = asks = 0
    ask_object = ask_answer = ask_visit = -1
    ask_gain = 0.
    impossible = False
    while visits < horizon and unfound.any():
        routes = make_revisitable_routes(belief, pos, unfound, counts, dist, detect, inspection,
                                         H_max=horizon-visits, max_revisits=cap, p_open_vis=gate)
        if routes.shape[1] == 0:
            break
        if query_rule == "voi" and asks < ask_budget:
            voi = shared_library_voi(belief, routes, pos, unfound, dist, detect, inspection,
                                     fail_penalty, p_open_vis=gate)
            candidates = np.flatnonzero(unfound)
            obj = int(candidates[voi[candidates].argmax()])
            if voi[obj] > threshold:
                asks, ask_object, ask_answer, ask_visit = 1, obj, int(truth[obj]), visits
                ask_gain = float(voi[obj])
                mass, posterior = belief.condition(_answer_evidence((q, r), obj, ask_answer))
                if return_trace:
                    trace.append(dict(action="ask", obj=obj, answer=ask_answer, pos=pos,
                                      visits=visits, found=(~unfound).tolist(), travel_meters=travel,
                                      observation_probability=float(mass)))
                if posterior is None:
                    impossible = True
                    break
                belief = posterior
        costs = route_expected_costs(belief, routes, pos, unfound, dist, detect, inspection,
                                     fail_penalty, p_open_vis=gate)
        site = int(routes[costs.argmin(), 0])
        counts[site] += 1
        visits += 1
        visit_number = int(counts[site])
        travel += float(dist[pos, site])
        inspection_paid += float(inspection[site])
        pos = site
        visible = _inspection_coin(seed, site, visit_number, 0) < env_gate[site]
        hit = np.zeros(q, dtype=bool)
        if visible:
            for j in np.flatnonzero(unfound & (truth == site)):
                hit[j] = _inspection_coin(seed, site, visit_number, int(j)+1) < env_detect[j, site]
        mass, posterior = belief.condition_visit_shared_occlusion(site, hit, gate[site], detect,
                                                                  unfound=unfound)
        unfound = unfound & ~hit
        if return_trace:
            trace.append(dict(action="visit", pos=site, site=site, visits=visits,
                              visit_number=visit_number, detected=hit.tolist(),
                              found=(~unfound).tolist(), travel_meters=travel,
                              library_size=len(routes),
                              observation_probability=float(mass)))
        if posterior is None:
            impossible = True
            break
        belief = posterior

    found_all = not unfound.any()
    if found_all:
        termination = "complete"
    elif impossible:
        termination = "zero_model_evidence"
    elif visits >= horizon:
        termination = "horizon_exhausted"
    else:
        termination = "no_admissible_site"
    total = travel + inspection_paid + asks*ask_cost
    out = dict(travel_meters=travel, visits=visits, inspections=visits,
               revisits=int(visits-np.count_nonzero(counts)), asks=asks, ask_visit=ask_visit,
               ask_object=ask_object, ask_answer=ask_answer, ask_voi=ask_gain, found_all=found_all,
               total_cost=float(total), penalized_cost=float(total + fail_penalty*(not found_all)),
               impossible_observation=impossible, termination=termination)
    if return_trace:
        out["trace"] = trace
    return out


def _pair_matrix(value, name, q=None, nonnegative=False):
    a = np.asarray(value, dtype=float)
    if (a.ndim != 2 or not len(a) or a.shape != (len(a), len(a))
            or (q is not None and len(a) != q) or not np.isfinite(a).all()
            or not np.allclose(a, a.T, atol=1e-10, rtol=1e-10)
            or (nonnegative and np.any(a < 0))):
        raise ValueError(f"Invalid symmetric pair matrix {name}")
    return (a + a.T) * 0.5


def _checked_partition(groups, q):
    groups = tuple(tuple(group) for group in groups)
    flat = [i for group in groups for i in group]
    if (not groups or not all(groups) or any(not isinstance(i, (int, np.integer))
                                            or isinstance(i, (bool, np.bool_)) for i in flat)
            or sorted(flat) != list(range(q))):
        raise ValueError("A partition must cover every object exactly once")
    return tuple(sorted(tuple(sorted(group)) for group in groups))


def gate_threshold_cc(scores, n_eff, threshold=0.5, min_n_eff=1.0):
    """Connected components of public edges meeting both locked thresholds."""
    scores = _pair_matrix(scores, 'scores')
    counts = _pair_matrix(n_eff, 'n_eff', len(scores), True)
    if not np.isfinite([threshold, min_n_eff]).all() or min_n_eff < 0:
        raise ValueError("Invalid gate or effective exposure threshold")
    active = (scores >= threshold) & (counts >= min_n_eff)
    remaining = set(range(len(scores)))
    groups = []
    while remaining:
        queue = [min(remaining)]
        remaining.remove(queue[0])
        for i in queue:
            neighbors = sorted(remaining.intersection(np.flatnonzero(active[i])))
            queue.extend(neighbors)
            remaining.difference_update(neighbors)
        groups.append(queue)
    return _checked_partition(groups, len(scores))


def public_coexposure_counts(observations, n_categories, *, pair_propensity=None,
                             observation_weight=None):
    """Aggregate public observed categories [time,object], with -1 for missing.

    Supply the known joint observation propensity [time,object,object] for
    Horvitz-Thompson weighting. Without it this estimates the co-observed
    distribution. Optional observation weights may discount repeated evidence.
    n_eff uses Kish's effective sample size over the supplied combined weights.
    """
    obs = np.asarray(observations)
    if (obs.ndim != 2 or not obs.shape[1] or not np.issubdtype(obs.dtype, np.integer)
            or not isinstance(n_categories, (int, np.integer)) or n_categories < 1
            or np.any((obs < -1) | (obs >= n_categories))):
        raise ValueError("Invalid public categorical observations")
    t, q = obs.shape
    shape = (t, q, q)
    def by_pair(value):
        a = np.asarray(1. if value is None else value, dtype=float)
        if a.shape == (t,):
            a = a[:, None, None]
        return np.broadcast_to(a, shape)

    weights = by_pair(observation_weight)
    prop = by_pair(pair_propensity)
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isfinite(prop).all() or np.any((prop < 0) | (prop > 1))
            or not np.allclose(weights, weights.swapaxes(1, 2))
            or not np.allclose(prop, prop.swapaxes(1, 2))):
        raise ValueError("Invalid pair observation weights or propensities")
    counts = np.zeros((q, q, n_categories, n_categories))
    eff = np.zeros((q, q))
    for i in range(q):
        for j in range(i + 1, q):
            seen = (obs[:, i] >= 0) & (obs[:, j] >= 0) & (weights[:, i, j] > 0)
            if np.any(prop[seen, i, j] == 0):
                raise ValueError("Co-observed pair has zero observation propensity")
            w = weights[seen, i, j] / prop[seen, i, j]
            np.add.at(counts[i, j], (obs[seen, i], obs[seen, j]), w)
            counts[j, i] = counts[i, j].T
            if w.size:
                eff[i, j] = eff[j, i] = w.sum() ** 2 / (w @ w)
    return counts, eff


def _table_mi(p):
    ii, jj = np.nonzero(p > 0)
    values = p[ii, jj]
    return max(0., float(values @ (np.log(values) - np.log(p.sum(1)[ii])
                                   - np.log(p.sum(0)[jj]))))


def exposure_mi_scores(pair_counts, n_eff=None, *, shrinkage=2.):
    """Weighted empirical categorical MI, shrunk by n_eff/(n_eff+shrinkage)."""
    counts = np.asarray(pair_counts, dtype=float)
    if (counts.ndim != 4 or not counts.size or counts.shape[0] != counts.shape[1]
            or counts.shape[2] != counts.shape[3] or not np.isfinite(counts).all()
            or np.any(counts < 0) or not np.allclose(counts, counts.transpose(1, 0, 3, 2))
            or not np.isfinite(shrinkage) or shrinkage < 0):
        raise ValueError("Expected symmetric transposed joint count tables and nonnegative shrinkage")
    q = len(counts)
    n = counts.sum(axis=(2, 3)) if n_eff is None else _pair_matrix(n_eff, 'n_eff', q, True)
    mi = np.zeros((q, q))
    for i in range(q):
        for j in range(i + 1, q):
            total = counts[i, j].sum()
            if total and n[i, j]:
                mi[i, j] = mi[j, i] = _table_mi(counts[i, j] / total) * n[i, j] / (n[i, j] + shrinkage)
    return mi


def _spectral_partitions(affinity):
    """Normalized Laplacian embedding with deterministic farthest-first Lloyd iterations."""
    q = len(affinity)
    degree = affinity.sum(1)
    inv = np.divide(1., np.sqrt(degree), out=np.zeros(q), where=degree > 0)
    laplacian = np.diag(degree > 0) - inv[:, None] * affinity * inv[None, :]
    vals, vectors = np.linalg.eigh(laplacian)
    # A repeated eigenvalue has an arbitrary eigenbasis. Projecting coordinate
    # axes into its eigenspace fixes the slice even when k splits a tied space.
    start = 0
    while start < q:
        end = start + 1
        while end < q and abs(vals[end] - vals[start]) < 1e-10:
            end += 1
        if end - start > 1:
            basis = []
            projector = vectors[:, start:end] @ vectors[:, start:end].T
            for col in projector.T:
                v = col.copy()
                for b in basis:
                    v -= b * (v @ b)
                norm = np.linalg.norm(v)
                if norm > 1e-9:
                    basis.append(v / norm)
                if len(basis) == end - start:
                    break
            vectors[:, start:end] = np.column_stack(basis)
        start = end
    partitions = []
    for k in range(1, q + 1):
        embed = vectors[:, :k]
        norm = np.linalg.norm(embed, axis=1, keepdims=True)
        x = np.divide(embed, norm, out=np.zeros_like(embed), where=norm > 1e-10)
        chosen = [0]
        residual = np.full(q, np.inf)
        while len(chosen) < k:
            residual = np.minimum(residual, np.square(x - x[chosen[-1]]).sum(1))
            residual[chosen] = -1.
            chosen.append(int(np.argmax(np.round(residual, 12))))
        centers = x[chosen].copy()
        last = None
        for _ in range(100):
            distances = np.square(x[:, None] - centers).sum(2).round(12)
            labels = distances.argmin(1)
            sizes = np.bincount(labels, minlength=k)
            for empty in np.flatnonzero(sizes == 0):
                loss = np.where(sizes[labels] > 1, distances[np.arange(q), labels], -1.)
                moved = int(loss.argmax())
                sizes[labels[moved]] -= 1
                labels[moved] = empty
                sizes[empty] += 1
            if last is not None and np.array_equal(labels, last):
                break
            last = labels
            centers = np.stack([x[labels == c].mean(0) for c in range(k)])
        partitions.append(_checked_partition((np.flatnonzero(labels == c) for c in range(k)), q))
    return tuple(partitions)


def exposure_mi_spectral(pair_counts, n_eff=None, *, k=None, shrinkage=2.):
    """Return the spectral partition at k, or all Q partitions in increasing k."""
    affinity = exposure_mi_scores(pair_counts, n_eff, shrinkage=shrinkage)
    if k is not None and (not isinstance(k, (int, np.integer)) or not 1 <= k <= len(affinity)):
        raise ValueError("k must be in 1..Q")
    groups = _spectral_partitions(affinity)
    return groups if k is None else groups[k - 1]


def random_size_matched(partition, *, seed=0):
    """Uniform public permutation of memberships conditional on the size profile."""
    groups = tuple(tuple(g) for g in partition)
    q = sum(map(len, groups))
    groups = _checked_partition(groups, q)
    permutation = np.random.default_rng(seed).permutation(q)
    boundaries = np.cumsum([len(g) for g in groups])[:-1]
    return _checked_partition(np.split(permutation, boundaries), q)


def candidate_partitions(scores, n_eff, *, pair_counts=None, thresholds=(.25, .5, .75),
                         quantiles=(.25, .5, .75), min_n_eff=1., shrinkage=2.):
    """Pool grid and empirical-quantile cuts, all spectral sizes, and both extremes.

    Quantiles use unique object pairs meeting the public exposure floor. The
    spectral embedding uses their nonnegative affinities. When supplied, public
    observation tables additionally contribute a separate MI-based embedding.
    """
    scores = _pair_matrix(scores, 'scores')
    q = len(scores)
    n_eff = _pair_matrix(n_eff, 'n_eff', q, True)
    if not np.isfinite(min_n_eff) or min_n_eff < 0:
        raise ValueError("Invalid exposure floor")
    levels = _probability_array(tuple(quantiles), "quantiles")
    eligible = n_eff >= min_n_eff
    np.fill_diagonal(eligible, False)
    upper = scores[np.triu(eligible, k=1)]
    cuts = list(thresholds)
    if len(upper) and len(levels):
        cuts.extend(np.quantile(upper, levels))
    groups = set(_spectral_partitions(np.where(eligible, np.maximum(0., scores), 0.)))
    groups.update(gate_threshold_cc(scores, n_eff, tau, min_n_eff) for tau in set(cuts))
    if pair_counts is not None:
        groups.update(exposure_mi_spectral(pair_counts, n_eff, shrinkage=shrinkage))
    return tuple(sorted(groups, key=lambda p: (len(p), p)))


@dataclass(frozen=True)
class TreeDistribution:
    """Root marginal and parent-indexed conditional tables of a categorical tree."""

    root: np.ndarray
    parents: tuple
    order: tuple
    tables: tuple
    full_map: bool = False

    @property
    def shape(self):
        return len(self.order), len(self.root)

    def marginals(self):
        out = np.empty(self.shape)
        out[0] = self.root
        for j in self.order[1:]:
            out[j] = out[self.parents[j]] @ self.tables[j]
        return out

    def _upward(self, likelihood, *, posterior=False, square=False):
        subtree = np.array(likelihood, dtype=float, copy=True)
        if (subtree.shape != self.shape or not np.isfinite(subtree).all()
                or np.any((subtree < 0) | (subtree > 1))):
            raise ValueError("Expected a [Q,R] likelihood in [0,1]")
        tables = list(self.tables) if posterior else None
        for j in reversed(self.order[1:]):
            cpt = self.tables[j]
            weighted = (cpt ** 2 if square else cpt) * subtree[j]
            msg = weighted.sum(1)
            subtree[self.parents[j]] *= msg
            if posterior:
                # A zero-mass parent state is unreachable under the posterior.
                tables[j] = np.divide(weighted, msg[:, None], out=cpt.copy(), where=msg[:, None] > 0)
        root = (self.root ** 2 if square else self.root) * subtree[0]
        mass = float(root.sum())
        if not posterior:
            return mass
        return (mass, TreeDistribution(root / mass, self.parents, self.order, tuple(tables), self.full_map)
                if mass > 0 else None)

    def expectation(self, likelihood):
        return self._upward(likelihood)

    def condition(self, likelihood):
        return self._upward(likelihood, posterior=True)

    def probabilities(self, states):
        rows = np.asarray(states)
        q, r = self.shape
        if (rows.ndim != 2 or rows.shape[1] != q or not np.issubdtype(rows.dtype, np.integer)
                or np.any((rows < 0) | (rows >= r))):
            raise ValueError("Expected physical configurations [N,Q]")
        p = self.root[rows[:, 0]].copy()
        for j in self.order[1:]:
            p *= self.tables[j][rows[:, self.parents[j]], rows[:, j]]
        return p

    def squared_norm(self):
        return self._upward(np.ones(self.shape), square=True)

    def inner_product(self, other):
        """Overlap between two posteriors with the same directed tree topology."""
        if not isinstance(other, TreeDistribution) or other.shape != self.shape or other.parents != self.parents:
            raise ValueError("Tree overlap requires a shared directed topology")
        messages = np.ones(self.shape)
        for j in reversed(self.order[1:]):
            messages[self.parents[j]] *= (self.tables[j] * other.tables[j]) @ messages[j]
        return float((self.root * other.root) @ messages[0])


def _base_pair_table(belief, i, j):
    r = belief.product.shape[1]
    p = belief.fallback_weight * np.outer(belief.product[i], belief.product[j])
    if belief.empirical_weight:
        codes = belief.states[:, i].astype(np.int64) * r + belief.states[:, j]
        p += belief.empirical_weight * np.bincount(codes, belief.weights, minlength=r * r).reshape(r, r)
    return p


def chow_liu_tree(base_belief, *, edge_scores=None):
    """Exact Chow–Liu projection of the public forecast into a categorical tree.

    Default weights are pair MI of the complete smoothed forecast. An optional
    public score matrix fixes the topology for a controlled tree baseline.
    Prim's algorithm includes zero-weight links. Each retained edge carries its
    forecast pair marginal, including its legal-site support.
    """
    q, _ = _validate_belief(base_belief)
    if edge_scores is None:
        scores = np.zeros((q, q))
        for i in range(q):
            for j in range(i + 1, q):
                scores[i, j] = scores[j, i] = _table_mi(_base_pair_table(base_belief, i, j))
    else:
        scores = _pair_matrix(edge_scores, 'edge_scores', q)
    order = [0]
    parents = [-1] * q
    tables = [None] * q
    marginal = base_belief.marginals()
    remaining = set(range(1, q))
    while remaining:
        _, i, j = min((-scores[i, j], i, j) for i in order for j in remaining)
        p = _base_pair_table(base_belief, i, j)
        row_mass = p.sum(1, keepdims=True)
        tables[j] = np.divide(p, row_mass, out=np.broadcast_to(marginal[j], p.shape).copy(), where=row_mass > 0)
        parents[j] = i
        order.append(j)
        remaining.remove(j)
    tree = TreeDistribution(marginal[0], tuple(parents), tuple(order), tuple(tables),
                            full_map=base_belief.legal_sites is None)
    return FactorizedBelief([FactorBlock(tuple(range(q)), tree)])


@dataclass(frozen=True)
class DecisionExample:
    """Public forecasts, gate evidence and a fixed simulation panel for one prefix.

    Routes can revisit sites. step_costs includes travel and inspection charges.
    reference is a public forecast available at selection time. A separate
    held-out public forecast/observational replay target is passed only to fit.
    """

    household_id: object
    forecast: object
    reference: object
    scores: np.ndarray
    n_eff: np.ndarray
    routes: np.ndarray
    step_costs: np.ndarray
    det_prob: object = 1.
    fail_penalty: float = 0.
    unfound: object = None
    probe_objects: object = None
    pair_counts: object = None


def _decision_panel(example, belief):
    q, r = example.forecast.product.shape
    routes = np.asarray(example.routes)
    steps = np.asarray(example.step_costs, dtype=float)
    active = np.ones(q, dtype=bool) if example.unfound is None else np.asarray(example.unfound)
    if (routes.ndim != 2 or not routes.size or not np.issubdtype(routes.dtype, np.integer)
            or np.any((routes < 0) | (routes >= r)) or steps.shape != routes.shape
            or not np.isfinite(steps).all() or np.any(steps < 0)
            or active.dtype != np.bool_ or active.shape != (q,) or not active.any()
            or not np.isfinite(example.fail_penalty) or example.fail_penalty < 0):
        raise ValueError("Invalid public route simulation panel")
    if isinstance(belief, legacy.Belief):
        belief = project_belief(belief, (tuple(range(q)),))
    if belief.shape != (q, r):
        raise ValueError("Reference belief and public support disagree")
    prefix = np.stack([prefix_completion_probs(belief, route, active, example.det_prob)
                       for route in routes])
    # Cost if each public route were truncated after each successive visit,
    # including its terminal failure charge at the corresponding horizon.
    prefix_costs = ((1. - prefix[:, :-1]) * steps).cumsum(1) + (1. - prefix[:, 1:]) * example.fail_penalty
    costs = prefix_costs[:, -1]
    scale = max(1e-12, float(np.max(steps.sum(1)) + example.fail_penalty))
    objects = np.flatnonzero(active) if example.probe_objects is None else np.asarray(example.probe_objects)
    if (objects.ndim != 1 or not len(objects) or not np.issubdtype(objects.dtype, np.integer)
            or np.any((objects < 0) | (objects >= q)) or not active[objects].all()
            or len(np.unique(objects)) != len(objects)):
        raise ValueError("Probes must identify distinct unresolved objects")
    marg = belief.marginals()
    probes = []
    for i in objects:
        others = active.copy()
        others[i] = False
        if not others.any():
            continue
        # Compare answer-weighted shifts in OTHER objects' marginals. TV on
        # these joint signed measures remains defined for impossible answers.
        shift = np.zeros((r, others.sum(), r))
        for site in np.flatnonzero(marg[i] > 0):
            evidence = np.ones((q, r))
            evidence[i] = 0
            evidence[i, site] = 1.
            mass, posterior = belief.condition(evidence)
            if mass:
                shift[site] = mass * (posterior.marginals()[others] - marg[others])
        probes.append(shift)
    return costs / scale, tuple(probes), prefix_costs / scale


def _panel_losses(prediction, reference):
    _, shifts, prefix_costs = prediction
    _, target_shifts, target_costs = reference
    probe = np.mean([.5 * np.abs(a - b).sum(axis=(0, 2)).mean()
                     for a, b in zip(shifts, target_shifts)]) if shifts else 0.
    return float(probe), float(np.abs(prefix_costs - target_costs).mean())


def _decision_candidates(example, partitions, min_n_eff):
    scores = _pair_matrix(example.scores, 'scores', len(example.forecast.product))
    n_eff = _pair_matrix(example.n_eff, 'n_eff', len(scores), True)
    if np.any((scores < 0) | (scores > 1)) or not np.isfinite(min_n_eff) or min_n_eff <= 0:
        raise ValueError("Expected calibrated pair scores in [0,1] and positive exposure scale")
    q = len(scores)
    if partitions is None:
        partitions = candidate_partitions(scores, n_eff, pair_counts=example.pair_counts,
                                           min_n_eff=min_n_eff)
    partitions = tuple(sorted({_checked_partition(p, q) for p in partitions}))
    if not partitions:
        raise ValueError("At least one candidate partition is required")
    reference = _decision_panel(example, example.reference)
    features, predictions = [], []
    upper = np.triu_indices(q, 1)
    for groups in partitions:
        within = np.zeros((q, q), dtype=bool)
        for group in groups:
            within[np.ix_(group, group)] = True
        # Agreement rewards both retaining high-score and cutting low-score pairs.
        coherence = np.where(within, scores, 1. - scores)[upper].mean() if q > 1 else 1.
        # Each nonsingleton needs at least one adequately exposed partner.
        np.fill_diagonal(within, False)
        strongest = np.where(within, n_eff, 0).max(1)
        unprotected = within.any(1) * np.maximum(0., 1. - strongest / min_n_eff)
        prediction = _decision_panel(example, project_belief(example.forecast, groups))
        shift, cost = _panel_losses(prediction, reference)
        features.append((1. - coherence, unprotected.mean(), shift, cost))
        predictions.append(prediction)
    return partitions, np.asarray(features), predictions


def _selector_weights(values):
    w = np.asarray(values, dtype=float)
    if w.shape != (4,) or np.any(w < 0) or not np.isfinite(w).all() or w.max() <= 0:
        raise ValueError("Expected four finite nonnegative weights with positive total")
    w = w / w.max()
    return w / w.sum()


def decision_aligned_selector(example, partitions=None, *, weights, min_n_eff=2.,
                              return_scores=False):
    """Use locked coefficients for coherence, low exposure, probe and prefix loss."""
    groups, features, _ = _decision_candidates(example, partitions, min_n_eff)
    loss = features @ _selector_weights(weights)
    best = int(loss.argmin())   # canonical partition order breaks ties
    if return_scores:
        return groups[best], {p: {'features': row.tolist(), 'score': float(s)}
                              for p, row, s in zip(groups, features, loss)}
    return groups[best]


def fit_selector_weights(examples, validation_references, weight_grid, *, min_n_eff=2.):
    """Household-cross-fit the weight grid against held-out public decision targets.

    Each example's selection-time reference must precede its corresponding
    validation reference. The caller supplies a separate public predictive
    reference or an empirical distribution derived from held-out public probes.
    No latent group labels or realized hidden configurations enter this API.
    The target loss sums normalized route calibration, chosen-route regret,
    and simulated probe-response error. Each household has equal weight.
    """
    examples, validation_references = tuple(examples), tuple(validation_references)
    if not examples or len(validation_references) != len(examples):
        raise ValueError("Each selection example requires one separate validation reference")
    grid = tuple(sorted({tuple(_selector_weights(w)) for w in weight_grid}))
    if not grid:
        raise ValueError("Need a nonempty selector weight grid")
    by_house = {}
    for ex, target in zip(examples, validation_references):
        if target is ex.reference:
            raise ValueError("Use a separate public validation reference")
        _, features, predictions = _decision_candidates(ex, None, min_n_eff)
        reference = _decision_panel(ex, target)
        losses = []
        for pred in predictions:
            shift, calibration = _panel_losses(pred, reference)
            chosen = int(pred[0].argmin())
            regret = reference[0][chosen] - reference[0].min()
            losses.append(shift + calibration + regret)
        chosen_partitions = np.argmin(features @ np.asarray(grid).T, axis=0)
        by_house.setdefault(ex.household_id, []).append(np.asarray(losses)[chosen_partitions])
    if len(by_house) < 2:
        raise ValueError("Household cross-fitting requires at least two distinct households")
    house_loss = np.stack([np.mean(values, axis=0) for values in by_house.values()])
    chosen = int(house_loss.mean(0).argmin())
    folds = []
    for fold, house in enumerate(by_house):
        train_loss = np.delete(house_loss, fold, axis=0).mean(0)
        idx = int(train_loss.argmin())
        folds.append(dict(household_id=house, weights=list(grid[idx]), loss=float(house_loss[fold, idx])))
    return dict(weights=list(grid[chosen]), folds=folds,
                crossfit_loss=float(np.mean([row['loss'] for row in folds])))
