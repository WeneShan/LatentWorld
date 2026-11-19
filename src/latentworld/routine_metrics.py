"""Paired fixed-budget search with four targets and disjoint public site pairs."""
from itertools import combinations
import numpy as np
from .routine_data import answer, private_house, public_house


def shuffle_objects(x, rng):
    return np.stack([rng.permutation(column) for column in x.T], axis=1)


def brier(counts, true_index):
    n = int(counts.sum())
    return float(1 + counts @ (counts - 1) / (n * (n - 1)) - 2 * counts[true_index] / n)


def score(x, truth):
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
    return dict(found4=float(best[key]/best.sum()), joint_brier=brier(counts, key),
                pair_brier=float(np.mean(pairs)), single_top1=float(np.mean((right > n/2) + 0.5*(right == n/2))))


def record(f, t, seed, method, samples):
    # Called after public-only forecasts have been drawn.
    history = public_house(f)
    if len(np.unique(history['support'][history['queries'][t]])) != 8:
        raise ValueError('Binary plans no longer map injectively to four-furniture searches')
    return dict(house=int(f.parent.name), step=t+1, seed=seed, method=method,
                family=private_house(f)['family'], reset=bool(history['reset'][t]),
                **score(samples, answer(f, t)))
