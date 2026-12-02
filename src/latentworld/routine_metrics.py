"""Paired fixed-budget search with four targets and disjoint public site pairs."""
from itertools import combinations, product
import numpy as np
from .routine_data import answer, private_house, public_house


def _budget_plans(budget):
    # With disjoint public site pairs a successful plan must inspect at least
    # one site per object. Each additional check covers its other alternative.
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    plans = []
    for single in combinations(range(4), 8-budget):
        for values in product((0, 1), repeat=len(single)):
            plans.append((bits[:, single] == values).all(axis=1))
    return np.asarray(plans, dtype=np.int64)


_PLANS = {budget: _budget_plans(budget) for budget in range(5, 8)}


def optimal_success(probabilities):
    """Expected Bayes success before seeing the outcome, given an exact law."""
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (16,) or (p < 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError('Expected a probability distribution over 16 placements')
    return {'expected4': float(p.max()), **{'expected'+str(b): float((plans @ p).max())
                                            for b, plans in _PLANS.items()}}


def budget_success(counts, true_index):
    results = {}
    for budget, plans in _PLANS.items():
        mass = plans @ counts
        best = mass == mass.max()
        results['found'+str(budget)] = float(plans[best, true_index].mean())
    return results


def shuffle_objects(x, rng):
    return np.stack([rng.permutation(column) for column in x.T], axis=1)


def brier(counts, true_index):
    n = int(counts.sum())
    return float(1 + counts @ (counts - 1) / (n * (n - 1)) - 2 * counts[true_index] / n)


def linked_mode_scores(counts, true_index):
    """Mass and tie-averaged plan validity for the two complementary linked configurations."""
    counts = np.asarray(counts)
    modes = [true_index, 15 - true_index]
    best = counts == counts.max()
    return float(counts[modes].sum()/counts.sum()), float(best[modes].sum()/best.sum())


def score(x, truth, include_counts=False):
    x, truth = np.asarray(x, dtype=np.int64), np.asarray(truth, dtype=np.int64)
    n, q = x.shape
    if q != 4 or truth.shape != (q,) or n < 2 or not np.isin(x, (0, 1)).all():
        raise ValueError('Expected valid four-object configurations')
    weights = 1 << np.arange(q)
    counts = np.bincount(x @ weights, minlength=2**q)
    key = int(truth @ weights)
    # Every potentially successful four-furniture plan covers exactly one
    # configuration. Integrate over tied optimal plans at decision time.
    best = counts == counts.max()
    ones = x.sum(0)
    right = np.where(truth == 1, ones, n-ones)
    pairs = [brier(np.bincount(x[:, a]*2+x[:, b], minlength=4), truth[a]*2+truth[b])
             for a, b in combinations(range(q), 2)]
    result = dict(found4=float(best[key]/best.sum()), **budget_success(counts, key), joint_brier=brier(counts, key),
                  pair_brier=float(np.mean(pairs)), single_top1=float(np.mean((right > n/2) + 0.5*(right == n/2))))
    if include_counts:
        result.update(configuration_counts=counts.tolist(), true_configuration=key)
    return result


def record(f, t, seed, method, samples, include_counts=False):
    # Called after public-only forecasts have been drawn.
    history = public_house(f)
    if len(np.unique(history['support'][history['queries'][t]])) != 8:
        raise ValueError('Binary plans no longer map injectively to four-furniture searches')
    return dict(house=int(f.parent.name), step=t+1, seed=seed, method=method,
                family=private_house(f)['family'], reset=bool(history['reset'][t]),
                **score(samples, answer(f, t), include_counts))
