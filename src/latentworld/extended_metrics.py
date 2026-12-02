"""Comprehensive multi-metric evaluation suite aligned with SGM (ICML 2023), MultiON, and probabilistic forecasting."""
from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=8)
def _digit_table(q, k):
    """Return [k^q, q] base-k digit matrix matching weights k**0, k**1, ..., k**(q-1)."""
    n_states = k ** q
    idx = np.arange(n_states, dtype=np.int64)
    digits = np.empty((n_states, q), dtype=np.int64)
    for j in range(q):
        digits[:, j] = (idx // (k ** j)) % k
    return digits


def encode_digits(x, k):
    q = x.shape[-1]
    weights = k ** np.arange(q, dtype=np.int64)
    return x @ weights


def brier_from_counts(counts, true_idx):
    n = int(counts.sum())
    return float(1.0 + counts @ (counts - 1) / (n * (n - 1)) - 2.0 * counts[true_idx] / n)


def nll_from_counts(counts, true_idx):
    """Symmetric Dirichlet-smoothed NLL (total pseudo-count 1.0 over k^q states, in nats)."""
    n = float(counts.sum())
    num_states = len(counts)
    p = (float(counts[true_idx]) + 1.0 / num_states) / (n + 1.0)
    return float(-math.log(p))


def rank_metrics_from_counts(counts, true_idx, hit_k):
    """Exact tie-averaged MRR, NDCG, and Hit@hit_k over all k^q configurations."""
    c_true = counts[true_idx]
    gt = int((counts > c_true).sum())
    eq = int((counts == c_true).sum())
    ranks = np.arange(gt + 1, gt + eq + 1, dtype=np.float64)
    mrr = float(np.mean(1.0 / ranks))
    ndcg = float(np.mean(1.0 / np.log2(ranks + 1.0)))
    hit_count = max(0, min(gt + eq, hit_k) - gt)
    hit_at_k = float(hit_count / eq)
    return mrr, ndcg, hit_at_k


def sequential_checks_to_find_all(counts, truth, q, k, rng):
    """Expected checks (SGM Task 3 AvgNumAttempts) under online belief-updating sequential search."""
    digits = _digit_table(q, k)
    # Tiny uniform smoothing ensures valid posterior conditioning even if all samples missed an outcome.
    weights = counts.astype(np.float64) + 1e-6
    found = np.zeros(q, dtype=bool)
    checked = np.zeros((q, k), dtype=bool)
    checks = 0
    while not found.all():
        total = weights.sum()
        best_p = -1.0
        best_sites = []
        for j in range(q):
            if found[j]:
                continue
            col = digits[:, j]
            for a in range(k):
                if checked[j, a]:
                    continue
                p = float(weights[col == a].sum() / total)
                if p > best_p + 1e-12:
                    best_p = p
                    best_sites = [(j, a)]
                elif abs(p - best_p) <= 1e-12:
                    best_sites.append((j, a))
        j, a = best_sites[0] if len(best_sites) == 1 else best_sites[int(rng.integers(len(best_sites)))]
        checked[j, a] = True
        checks += 1
        if truth[j] == a:
            found[j] = True
            weights = np.where(digits[:, j] == a, weights, 0.0)
        else:
            weights = np.where(digits[:, j] != a, weights, 0.0)
        if weights.sum() <= 0.0:
            # Fallback if smoothing underflowed: uniform over remaining consistent states.
            mask = np.ones(len(weights), dtype=bool)
            for jj in range(q):
                if found[jj]:
                    mask &= (digits[:, jj] == truth[jj])
                else:
                    for aa in range(k):
                        if checked[jj, aa]:
                            mask &= (digits[:, jj] != aa)
            weights = mask.astype(np.float64)
    return float(checks)


def score_extended(samples, truth, *, k, hit_k, tie_rng):
    """Compute Found-All, Progress, Avg Checks, MRR, NDCG, Hit@k, Joint Brier, Joint NLL, and Top-Conf."""
    x = np.asarray(samples, dtype=np.int64)
    y = np.asarray(truth, dtype=np.int64)
    n, q = x.shape
    num_states = k ** q
    counts = np.bincount(encode_digits(x, k), minlength=num_states)
    true_idx = int(encode_digits(y, k))

    max_c = counts.max()
    best_ids = np.flatnonzero(counts == max_c)
    found_all = float((best_ids == true_idx).mean())
    digits = _digit_table(q, k)
    progress = float((digits[best_ids] == y[None, :]).mean())
    top_conf = float(max_c / n)

    mrr, ndcg, hit_at_k = rank_metrics_from_counts(counts, true_idx, hit_k)
    avg_checks = sequential_checks_to_find_all(counts, y, q, k, tie_rng)
    joint_brier = brier_from_counts(counts, true_idx)
    joint_nll = nll_from_counts(counts, true_idx)

    return dict(
        found_all=found_all,
        progress=progress,
        avg_checks=avg_checks,
        mrr=mrr,
        ndcg=ndcg,
        hit_at_m=hit_at_k,
        joint_brier=joint_brier,
        joint_nll=joint_nll,
        top_conf=top_conf,
    )


def expected_calibration_error(confs, accs, n_bins=10):
    """Standard 10-bin Expected Calibration Error (Guo et al., ICML 2017)."""
    c = np.asarray(confs, dtype=np.float64)
    a = np.asarray(accs, dtype=np.float64)
    if len(c) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (c >= lo) & (c <= hi) if b == 0 else (c > lo) & (c <= hi)
        if in_bin.any():
            ece += (in_bin.sum() / len(c)) * abs(float(a[in_bin].mean()) - float(c[in_bin].mean()))
    return float(ece)
