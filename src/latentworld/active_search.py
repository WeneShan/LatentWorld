"""Sequential search with exact marginal controls and one-step particle rollouts."""
import numpy as np


def permute_marginals_exact(draws, rng):
    """Destroy row alignment while retaining each column's exact histogram."""
    draws = np.asarray(draws)
    shuf = draws.copy()
    k = int(draws.max(initial=0)) + 1
    for j in range(draws.shape[1]):
        shuf[:, j] = rng.permutation(draws[:, j])
        assert np.array_equal(np.bincount(draws[:, j], minlength=k),
                              np.bincount(shuf[:, j], minlength=k))
    return shuf


def _pair_counts(particles):
    n, q, k = particles.shape
    a = particles.reshape(n, q * k)
    return (a.T @ a).reshape(q, k, q, k)


def _cramers_v(pairs, counts, n):
    k = counts.shape[-1]
    denom = counts[:, :, None, None] * counts[None, None, :, :]
    phi2 = (pairs.astype(np.float64)**2 / denom.clip(min=1e-12)).sum(axis=(1, 3)) - 1
    corrected = (phi2 - (k - 1)**2 / max(n - 1, 1)).clip(min=0)
    v = np.sqrt(corrected / max(k - 1, 1)).clip(0, 1)
    np.fill_diagonal(v, 0)
    return v


def _posterior(counts, allowed, p0, strength, kappa_0):
    """Broadcast over actual or hypothetical histories, with trailing [Q, K]."""
    prior = allowed * p0
    mass = prior.sum(-1, keepdims=True)
    prior = np.where(mass > 0, prior, allowed)
    prior /= np.where(mass > 0, mass, allowed.sum(-1, keepdims=True).clip(min=1))
    valid = counts * allowed
    n = valid.sum(axis=-1, keepdims=True)
    v = strength[..., None]
    concentration = kappa_0 * (1 - v) / v.clip(min=1e-4)
    total = n + concentration
    joint = (valid + concentration * prior) / np.where(total > 0, total, 1)
    return np.where((v > 1e-6) & (n > 0), joint, prior)


def _rollout_costs(candidates, prob, counts, pairs, allowed, found, p0, v, strength, kappa_0):
    j, a = candidates.T
    # V has a zero diagonal, so adding the action object never couples it to itself.
    next_strength = np.maximum(strength, v[j])
    plus_counts = pairs[j, a]
    minus_allowed = np.broadcast_to(allowed, plus_counts.shape).copy()
    minus_allowed[np.arange(len(j)), j, a] = False
    plus = _posterior(plus_counts, allowed, p0, next_strength, kappa_0)
    minus = _posterior(counts - plus_counts, minus_allowed, p0, next_strength, kappa_0)
    ranks = np.arange(allowed.shape[1], 0, -1)
    hit_remaining = (np.sort(plus, axis=-1) @ ranks) * ~found
    hit_remaining[np.arange(len(j)), j] = 0
    miss_remaining = (np.sort(minus, axis=-1) @ ranks) * ~found
    hit = prob[j, a]
    return 1 + hit * hit_remaining.sum(-1) + (1 - hit) * miss_remaining.sum(-1)


def run_search_episode(draws, truth, k, rng, *, policy='active', kappa_0=16.0):
    """Search until all objects have actually been checked at their true site."""
    draws, truth = np.asarray(draws), np.asarray(truth)
    if (draws.ndim != 2 or not all(draws.shape) or truth.shape != (draws.shape[1],)
            or k < 1 or not np.issubdtype(draws.dtype, np.integer)
            or not np.issubdtype(truth.dtype, np.integer)
            or draws.min() < 0 or draws.max() >= k or truth.min() < 0 or truth.max() >= k):
        raise ValueError('Expected nonempty integer configurations and truth in [0, k)')
    if policy not in ('raw_greedy', 'reg_greedy', 'active') or not np.isfinite(kappa_0) or kappa_0 < 0:
        raise ValueError('Invalid search policy or prior concentration')

    n, q = draws.shape
    onehot = np.eye(k, dtype=np.float32)[draws]
    counts = onehot.sum(0, dtype=np.float64)
    p0 = (counts + 1 / k) / (n + 1)
    if policy != 'raw_greedy':
        pairs = _pair_counts(onehot)
        v = _cramers_v(pairs, counts, n)
    alive = np.ones(n, dtype=bool)
    checked = np.zeros((q, k), dtype=bool)
    found = np.zeros(q, dtype=bool)
    checks = 0
    result = {}
    while True:
        allowed = ~checked
        if policy == 'raw_greedy':
            # The 1e-6 mass per consistent joint state factorizes over allowed sites.
            sizes = np.where(found, 1, allowed.sum(-1))
            pseudo_mass = 1e-6 * sizes.prod(dtype=np.float64)
            prob = (counts + pseudo_mass * allowed / sizes[:, None]) / (alive.sum() + pseudo_mass)
        else:
            constrained = checked.any(-1)
            strength = np.max(v, axis=1, where=constrained[None, :], initial=0)
            prob = _posterior(counts, allowed, p0, strength, kappa_0)

        if checks == 1:
            other = np.arange(q) != result['first_obj']
            shift = np.abs(prob[other] - before[other]).sum(-1) * 0.5
            result['post_check1_other_l1_shift'] = float(shift.mean()) if other.any() else 0.0
        if found.all():
            break

        candidates = np.argwhere(allowed & ~found[:, None])
        hits = prob[tuple(candidates.T)]
        if policy == 'active':
            costs = _rollout_costs(candidates, prob, counts, pairs, allowed, found, p0, v, strength, kappa_0)
            keep = costs <= costs.min() + 1e-9
            candidates, hits = candidates[keep], hits[keep]
        # Match legacy tolerance and row-major order for the raw policy.
        tol = 1e-12 if policy == 'raw_greedy' else 0
        tied = candidates[hits >= hits.max() - tol]
        j, a = tied[0] if len(tied) == 1 else tied[rng.integers(len(tied))]
        hit = bool(truth[j] == a)
        if checks == 0:
            result.update(first_obj=int(j), first_alt=int(a), first_hit=hit)
            before = prob
        checked[j, a] = True
        found[j] = hit
        alive &= (draws[:, j] == a) == hit
        remaining = onehot[alive]
        counts = remaining.sum(0, dtype=np.float64)
        if policy == 'active' and not found.all():
            pairs = _pair_counts(remaining)
        checks += 1

    result['checks'] = float(checks)
    result.update({f'found_at_{budget}': float(checks <= budget) for budget in (6, 8, 10, 12)})
    return result
