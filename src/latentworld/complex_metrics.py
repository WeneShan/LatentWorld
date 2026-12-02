"""Metrics, exact Oracle, and public heuristics for Benchmark 2 (Q=6, K=4, 4096 joint states)."""
from itertools import combinations
import numpy as np

from .complex_data import answer, private_house, public_house
from .complex_routines import complex_training_marginals, exact_complex_oracle_posteriors


def encode_config(x, k=4):
    """Encode [..., Q] base-k digits into integer configuration indices in [0, k^Q)."""
    q = x.shape[-1]
    weights = k ** np.arange(q, dtype=np.int64)
    return x @ weights


def shuffle_objects(x, rng):
    return np.stack([rng.permutation(column) for column in x.T], axis=1)


def brier(counts, true_index):
    n = int(counts.sum())
    return float(1.0 + counts @ (counts - 1) / (n * (n - 1)) - 2.0 * counts[true_index] / n)


def valid_linked_modes(prefix, t, k=4):
    """Return the K valid configuration indices for a linked query (for post-hoc diagnostics only)."""
    pub = public_house(prefix)
    priv = private_house(prefix)
    q_ids = pub['queries'][t]
    mode_maps = np.asarray(priv['mode_maps'], dtype=np.int64)[q_ids]  # [Q, K]
    # mode m produces config mode_maps[:, m]
    return encode_config(mode_maps.T, k=k)


def score_complex(samples, truth, *, k=4, linked_modes=None):
    x = np.asarray(samples, dtype=np.int64)
    y = np.asarray(truth, dtype=np.int64)
    n, q = x.shape
    num_states = k ** q
    if y.shape != (q,) or n < 2 or (x < 0).any() or (x >= k).any():
        raise ValueError(f'Expected valid Q={q}, K={k} configurations')
    idx = encode_config(x, k=k)
    key = int(encode_config(y, k=k))
    counts = np.bincount(idx, minlength=num_states)
    best = counts == counts.max()
    found_all = float(best[key] / best.sum())

    # Single-object Top-1 accuracy (tie-averaged).
    single_hits = []
    for j in range(q):
        c_j = np.bincount(x[:, j], minlength=k)
        b_j = c_j == c_j.max()
        single_hits.append(float(b_j[y[j]] / b_j.sum()))

    # Pairwise Brier across all Q*(Q-1)/2 unordered pairs (each pair has K*K=16 states).
    pair_briers = [
        brier(np.bincount(x[:, a] * k + x[:, b], minlength=k * k), int(y[a] * k + y[b]))
        for a, b in combinations(range(q), 2)
    ]

    out = dict(
        found_all=found_all,
        single_top1=float(np.mean(single_hits)),
        joint_brier=brier(counts, key),
        pair_brier=float(np.mean(pair_briers)),
    )
    if linked_modes is not None:
        modes = np.asarray(linked_modes, dtype=np.int64)
        out['mode_mass'] = float(counts[modes].sum() / n)
        out['valid_plan'] = float(best[modes].sum() / best.sum())
    return out


def record_complex(prefix, t, seed, method, samples, *, k=4):
    pub = public_house(prefix)
    priv = private_house(prefix)
    q_ids = pub['queries'][t]
    if len(np.unique(pub['support'][q_ids])) != len(q_ids) * k:
        raise ValueError('Legal candidate sets within a query must be disjoint')
    modes = valid_linked_modes(prefix, t, k=k) if priv['family'] == 'linked' else None
    return dict(
        house=int(prefix.parent.name),
        step=t + 1,
        seed=seed,
        method=method,
        family=priv['family'],
        reset=bool(pub['reset'][t]),
        **score_complex(samples, answer(prefix, t), k=k, linked_modes=modes),
    )


def sample_independent_marginals(probs, count, rng):
    """Draw `count` independent Q-object samples from [Q, K] marginal probabilities."""
    q, k = probs.shape
    draws = np.empty((count, q), dtype=np.int64)
    for j in range(q):
        p = np.asarray(probs[j], dtype=np.float64)
        p = p / p.sum()
        draws[:, j] = rng.choice(k, size=count, p=p)
    return draws


def evaluate_baselines_for_house(prefix, eval_steps, cfg, seed, count):
    """Evaluate Random, Myopic, Frequentist, Bayesian (single-object), and Exact Joint Oracle."""
    pub = public_house(prefix)
    priv = private_house(prefix)
    history = pub['history']  # [T, N, K, 2]
    resets = pub['reset']
    queries = pub['queries']
    k = cfg['candidates_per_object']
    redraw = cfg['redraw']

    bayes_marg = complex_training_marginals(history, resets, redraw)
    ind_post, group_mode_post = exact_complex_oracle_posteriors(history, resets, redraw, queries, priv)
    coupled_all = np.asarray(priv['coupled'], dtype=bool)
    mode_maps = np.asarray(priv['mode_maps'], dtype=int)

    rows = []
    for t in eval_steps:
        q_ids = queries[t]
        q = len(q_ids)
        base_seed = [seed, int(prefix.parent.name), t]

        # 1. Random
        rng = np.random.default_rng(base_seed + [101])
        rand_draws = rng.integers(k, size=(count, q))
        rows.append(record_complex(prefix, t, seed, 'random', rand_draws, k=k))

        # 2. Myopic (most recent positive sighting up to step t; uniform if never seen)
        myopic_p = np.full((q, k), 1.0 / k, dtype=np.float64)
        for j, obj in enumerate(q_ids):
            seen_hist = history[:t + 1, obj, :, 1]  # [t+1, K]
            hits = np.flatnonzero(seen_hist.any(axis=1))
            if len(hits):
                last = seen_hist[hits[-1]]
                myopic_p[j] = last / last.sum()
        rng = np.random.default_rng(base_seed + [102])
        rows.append(record_complex(prefix, t, seed, 'myopic', sample_independent_marginals(myopic_p, count, rng), k=k))

        # 3. Frequentist (empirical fraction of sightings among inspections up to step t)
        freq_p = np.full((q, k), 1.0 / k, dtype=np.float64)
        for j, obj in enumerate(q_ids):
            seen_cnt = history[:t + 1, obj, :, 1].sum(axis=0).astype(np.float64)
            if seen_cnt.sum() > 0:
                freq_p[j] = seen_cnt / seen_cnt.sum()
        rng = np.random.default_rng(base_seed + [103])
        rows.append(record_complex(prefix, t, seed, 'frequentist', sample_independent_marginals(freq_p, count, rng), k=k))

        # 4. Bayesian single-object filter (independent marginals)
        rng = np.random.default_rng(base_seed + [104])
        rows.append(record_complex(prefix, t, seed, 'bayesian', sample_independent_marginals(bayes_marg[t, q_ids], count, rng), k=k))

        # 5. Exact Privileged Joint Oracle (knows family, coupled subset, and mode_maps)
        rng = np.random.default_rng(base_seed + [105])
        key = tuple(sorted(q_ids.tolist()))
        oracle_draws = np.empty((count, q), dtype=np.int64)
        c_mask = coupled_all[q_ids]
        if c_mask.any():
            mp = group_mode_post[key][t]
            mp = mp / mp.sum()
            chosen_modes = rng.choice(k, size=count, p=mp)
            for j, obj in enumerate(q_ids):
                if c_mask[j]:
                    oracle_draws[:, j] = mode_maps[obj, chosen_modes]
        for j, obj in enumerate(q_ids):
            if not c_mask[j]:
                p = ind_post[t, obj].astype(np.float64)
                p = p / p.sum()
                oracle_draws[:, j] = rng.choice(k, size=count, p=p)
        rows.append(record_complex(prefix, t, seed, 'routine_oracle', oracle_draws, k=k))
    return rows
