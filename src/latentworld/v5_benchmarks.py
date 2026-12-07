"""Blind synthetic E1/E2 households. All external decision times are one-based.

Each patrol observes the pre-transition state. The target at the same decision
time is the post-transition state. Only synthetic evaluator records have
private clocks, blocks, shifts, or targets. Training seeds never enter generation.
"""
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from .v5_factorized_search import (
    _spectral_partitions, exposure_mi_spectral, gate_threshold_cc, public_coexposure_counts,
)

FAMILIES = ('linked', 'mixed', 'independent')
SPLIT_SIZES = {'train': 192, 'val': 48, 'test': 192}
SMOKE_WORLD_SEED = 51001
WORLD_SEED = 51007
N_OBJECTS, N_SITES, K = 48, 24, 4


def split_household_id(split, household, *, benchmark='E1', shift='random', clock='local', smoke=False):
    if split not in SPLIT_SIZES or not isinstance(household, (int, np.integer)) or not 0 <= household < SPLIT_SIZES[split]:
        raise ValueError('Invalid V5 split or zero-based household index')
    if benchmark not in ('E1', 'E2') or shift not in ('fixed', 'random') or clock not in ('local', 'shared'):
        raise ValueError('Expected E1/E2, fixed/random shift and local/shared clock')
    design = 4 * (benchmark == 'E2') + 2 * (shift == 'random') + (clock == 'shared')
    return int(9_000_000 + 1_000_000 * bool(smoke) + 10_000 * design + 1_000 * tuple(SPLIT_SIZES).index(split) + household)


def _index(t, n):
    if not isinstance(t, (int, np.integer)) or not 1 <= t <= n:
        raise ValueError(f'Decision time must be an integer in 1..{n}')
    return int(t - 1)


@dataclass(frozen=True)
class PublicHousehold:
    support: np.ndarray             # [48,4] physical sites
    history: np.ndarray             # [time,48,4,(inspected,seen)] public perfect patrol
    queries: np.ndarray             # [time,Q] ordered object IDs
    inspections: np.ndarray         # [time,n_patrol] physical sites
    dist: np.ndarray                # [R+1,R+1] room-tree distances, hub last

    def prefix(self, t):
        """Cut public observations, inspection schedule and query tape at t."""
        s = _index(t, len(self.history)) + 1
        return PublicHousehold(self.support, self.history[:s], self.queries[:s],
                               self.inspections[:s], self.dist)

    def query_history(self, t):
        s = _index(t, len(self.history))
        return self.history[:s + 1, self.queries[s]]


@dataclass(frozen=True)
class EvaluationHousehold:
    family: str
    benchmark: str
    shift: str
    clock: str
    queries: np.ndarray
    block_ids: np.ndarray
    initial_slots: np.ndarray
    target_slots: np.ndarray
    target_sites: np.ndarray
    forced_by_block: np.ndarray
    redraw_by_block: np.ndarray

    def partition_at(self, t):
        query = self.queries[_index(t, len(self.queries))]
        ids = self.block_ids[query]
        return tuple(sorted(tuple(map(int, np.flatnonzero(ids == b))) for b in np.unique(ids)))

    def metadata_at(self, t):
        idx = _index(t, len(self.queries))
        query = self.queries[idx]
        ids = np.unique(self.block_ids[query])
        forced = self.forced_by_block[:idx + 1, ids].any(1)
        shifts = np.flatnonzero(forced)
        redrawn = self.redraw_by_block[:idx + 1, ids].any(1)
        redraw_steps = np.flatnonzero(redrawn)
        since_forced = int(idx - shifts[-1]) if shifts.size else None
        before = self.initial_slots if idx == 0 else self.target_slots[idx - 1]
        return dict(family=self.family, benchmark=self.benchmark, shift=self.shift, clock=self.clock,
                    is_forced_shift=bool(forced[-1]),
                    actual_displaced_count=int((before[query] != self.target_slots[idx, query]).sum()),
                    steps_since_shift=since_forced, steps_since_forced_shift=since_forced,
                    steps_since_redraw=int(idx-redraw_steps[-1]) if redraw_steps.size else None,
                    any_redraw=bool(redrawn[-1]),
                    forced_block_count=int(self.forced_by_block[idx, ids].sum()),
                    redrawn_block_count=int(self.redraw_by_block[idx, ids].sum()))


@dataclass(frozen=True)
class SyntheticHousehold:
    household_id: int
    public: PublicHousehold
    evaluation: EvaluationHousehold


def _regular_support(rng):
    """48x24 simple degree-(4,8) assignment via random degree-preserving switches.

    Each round pairs objects at random and offers a symmetric switch of one
    randomly chosen edge per object. Duplicate-neighbor proposals are rejected.
    Independent label permutations erase the initial labels of the regular graph.
    """
    support = np.arange(N_OBJECTS * K).reshape(N_OBJECTS, K) % N_SITES
    for _ in range(96):
        a, b = rng.permutation(N_OBJECTS).reshape(2, -1)
        ia, ib = rng.integers(K, size=(2, len(a)))
        sa, sb = support[a, ia], support[b, ib]
        ok = (support[a] != sb[:, None]).all(1) & (support[b] != sa[:, None]).all(1)
        support[a[ok], ia[ok]] = sb[ok]
        support[b[ok], ib[ok]] = sa[ok]
    support = rng.permutation(N_SITES)[support[rng.permutation(N_OBJECTS)]]
    return np.take_along_axis(support, rng.random(support.shape).argsort(axis=1), axis=1)


def _hidden_blocks(groups, family, benchmark, rng):
    ids = np.empty(N_OBJECTS, dtype=int)
    b = 0
    for group in groups:
        members = rng.permutation(group)
        if family == 'independent':
            sizes = [1] * len(group)
        elif family == 'mixed':
            sizes = [4, 1, 1] if benchmark == 'E1' else [4, 3, 1, 1, 1, 1, 1]
        elif benchmark == 'E1':
            sizes = [6]
        else:
            sizes = [6, 6] if rng.integers(2) == 0 else [4, 4, 4]
        for block in np.split(members, np.cumsum(sizes)[:-1]):
            ids[block] = b
            b += 1
    return ids


def _clock_tape(rng, nblocks, steps, shift, clock):
    # Fixed local clocks have coincident forced dates by experimental design.
    # Random local clocks have separate forced draws per latent block.
    n = nblocks if clock == 'local' else 1
    forced = np.zeros((steps, n), bool)
    for b in range(n):
        dates = np.array([10, 30, 60]) if shift == 'fixed' else rng.choice(np.arange(5, 61), 3, replace=False)
        forced[dates[dates <= steps] - 1, b] = True
    redraw = forced | (rng.random((steps, n)) < .20)
    return tuple(np.broadcast_to(x, (steps, nblocks)).copy() for x in (forced, redraw))


def generate_household(split, household, *, benchmark='E1', family=None, shift='random',
                       clock='local', seed=None, steps=60, inspections=6, smoke=False):
    """Generate one reproducible household; split indices are zero-based.

    Smoke fixtures retain world seed 51001 and occupy their own ID namespace.
    Formal splits use world seed 51007.
    Public layout, groups, query order and patrols are paired across E1 clock
    and shift designs. E2 support and hidden partitions use independent streams.
    On a shared redraw, each block samples an independent new categorical mode.
    A forced redraw can return a block to its previous mode. Over 60 steps
    each clock redraws at rate 3/60 + (57/60)*.20 in expectation. Query-any
    redraw probabilities differ when independent local clocks coexist.
    """
    house_id = split_household_id(split, household, benchmark=benchmark, shift=shift, clock=clock, smoke=smoke)
    if seed is None:
        seed = SMOKE_WORLD_SEED if smoke else WORLD_SEED
    family = FAMILIES[household % 3] if family is None else family
    if family == 'coupled':
        family = 'linked'
    if family not in FAMILIES or not 1 <= steps <= 60 or not 1 <= inspections <= N_SITES:
        raise ValueError('Unknown family, invalid horizon or patrol budget')
    entropy = [int(seed), tuple(SPLIT_SIZES).index(split), int(household), int(benchmark == 'E2')]
    if not smoke:
        entropy.append(1)  # Namespace stays disjoint even with a caller-supplied identical seed.
    groups_rng, support_rng, query_rng, patrol_rng, room_rng, block_rng, mapping_rng, clock_rng, mode_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(entropy).spawn(9)]
    q = 6 if benchmark == 'E1' else 12
    groups = groups_rng.permutation(N_OBJECTS).reshape(-1, q)
    queries = np.array([query_rng.permutation(groups[query_rng.integers(len(groups))]) for _ in range(steps)])
    if benchmark == 'E1':
        support = np.empty((N_OBJECTS, K), dtype=int)
        for group in groups:
            support[group] = support_rng.permutation(N_SITES).reshape(q, K)
    else:
        support = _regular_support(support_rng)
    room = room_rng.permutation(N_SITES) // 6
    dist = np.full((N_SITES + 1, N_SITES + 1), 5.25)
    dist[:-1, :-1] = np.where(room[:, None] == room[None], 3.5, 10.5)
    np.fill_diagonal(dist, 0.)
    patrol = np.array([patrol_rng.choice(N_SITES, inspections, replace=False) for _ in range(steps)])
    block_ids = _hidden_blocks(groups, family, benchmark, block_rng)
    nblocks = 1 + int(block_ids.max())
    forced, redraw = _clock_tape(clock_rng, nblocks, steps, shift, clock)
    maps = np.array([mapping_rng.permutation(K) for _ in range(N_OBJECTS)])
    modes = mode_rng.integers(K, size=nblocks)
    initial = maps[np.arange(N_OBJECTS), modes[block_ids]]
    # Draw all proposals independent of clock state, pairing shared/local arms.
    proposals = mode_rng.integers(K, size=(steps, nblocks))
    slots = np.empty((steps, N_OBJECTS), int)
    for s in range(steps):
        modes = np.where(redraw[s], proposals[s], modes)
        slots[s] = maps[np.arange(N_OBJECTS), modes[block_ids]]
    target = support[np.arange(N_OBJECTS), slots]
    visited = np.zeros((steps, N_SITES), bool)
    visited[np.arange(steps)[:, None], patrol] = True
    checked = visited[:, support]
    before = np.vstack((initial, slots[:-1]))
    seen = checked & (before[:, :, None] == np.arange(K))
    history = np.stack((checked, seen), axis=-1).astype(np.uint8)
    return SyntheticHousehold(house_id, PublicHousehold(support, history, queries, patrol, dist),
                              EvaluationHousehold(family, benchmark, shift, clock, queries, block_ids,
                                                  initial, slots, target, forced, redraw))


def public_model_batch(refs, max_steps=60, node_dim=48):
    """Build query-compact causal tensors for CleanSelectiveForecaster.encode.

    Node features are public permutation-equivariant summaries. Their first
    coordinates represent a constant, support degree, cumulative coverage/hits
    and mean room-tree distance. Remaining coordinates are zero. Training and
    evaluation use this same encoding.
    """
    import torch
    if not isinstance(max_steps, int) or max_steps < 1 or node_dim < 5:
        raise ValueError('Invalid model history window or node feature width')
    batch = []
    for pub, t in refs:
        if not isinstance(pub, PublicHousehold):
            raise TypeError('Pass a PublicHousehold to model input construction')
        s = _index(t, len(pub.history))
        query = pub.queries[s]
        support = pub.support[query]
        history = pub.history[max(0, s + 1 - max_steps):s + 1, query]
        n, q, k, _ = history.shape
        r = len(pub.dist) - 1
        events = np.zeros((q, k, max_steps, 2), np.float32)
        events[:, :, :n] = history.transpose(1, 2, 0, 3)
        objects = np.zeros((q, node_dim), np.float32)
        furniture = np.zeros((r, node_dim), np.float32)
        degrees = np.bincount(pub.support.ravel(), minlength=r)
        objects[:, 0] = furniture[:, 0] = 1.
        objects[:, 1] = degrees[support].mean(1) / len(pub.support)
        objects[:, 2:4] = history.mean((0, 2))
        furniture[:, 1] = degrees / len(pub.support)
        visits = pub.inspections[max(0, s + 1 - max_steps):s + 1]
        furniture[:, 2] = np.bincount(visits.ravel(), minlength=r) / n
        furniture[:, 3] = np.bincount(support.ravel(), history[..., 1].sum(0).ravel(),
                                       minlength=r) / (n * q)
        furniture[:, 4] = pub.dist[:r, :r].mean(1) / max(1., pub.dist.max())
        objects[:, 4] = furniture[support, 4].mean(1)
        batch.append(dict(objects=objects, furniture=furniture, seq_events=events,
                          seq_valid=np.arange(max_steps) < n, support=support, query=np.arange(q)))
    if not batch:
        raise ValueError('Expected at least one public model input')
    return {key: torch.from_numpy(np.stack([row[key] for row in batch])) for key in batch[0]}


def public_pair_counts(pub, t, *, redraw=.20):
    """Causal inverse-propensity weighted lag-zero hit tables in query slot space.

    Co-detection has propensity m/R at shared physical sites and m(m-1)/R(R-1)
    at distinct sites for the uniform patrol of m unique sites. Repeat
    co-detections after a gap g contribute an effective count 1-(1-redraw)^g.
    The effective sample size discounts both these repeats and unequal weights.
    """
    if not isinstance(pub, PublicHousehold) or not 0 < redraw <= 1:
        raise ValueError('Expected a public tape and redraw rate in (0,1]')
    s = _index(t, len(pub.history))
    support = pub.support[pub.queries[s]]
    seen = pub.query_history(t)[..., 1]
    n, q, k = seen.shape
    present = seen.any(2)
    observed = present[:, :, None] & present[:, None, :]
    np.einsum('tii->ti', observed)[:] = False
    lag = np.arange(n)[:, None, None]
    last = np.maximum.accumulate(np.where(observed, lag, -1), axis=0)
    previous = np.empty_like(last)
    previous[0] = -1
    previous[1:] = last[:-1]
    time, i, j = np.nonzero(observed)
    gaps = time - previous[time, i, j]
    independent = np.where(previous[time, i, j] < 0, 1., 1. - (1.-redraw) ** gaps)
    slots = seen.argmax(2)
    a, b = slots[time, i], slots[time, j]
    m, r = pub.inspections.shape[1], len(pub.dist) - 1
    propensity = np.where(support[i, a] == support[j, b], m/r, m*(m-1)/(r*(r-1)))
    if np.any(propensity <= 0):
        raise ValueError('Observation outside registered patrol design')
    inverse = 1. / propensity
    counts = np.zeros((q, q, k, k))
    np.add.at(counts, (i, j, a, b), independent * inverse)
    squared = np.zeros((q, q))
    np.add.at(squared, (i, j), independent * inverse ** 2)
    sums = counts.sum(axis=(2, 3))
    effective = np.divide(sums ** 2, squared, out=np.zeros_like(sums), where=squared > 0)
    return counts, effective


def support_adjacency(support):
    support = np.asarray(support)
    if support.ndim != 2 or not support.size or not np.issubdtype(support.dtype, np.integer):
        raise ValueError('Expected a nonempty support [Q,K]')
    adjacency = (support[:, None, :, None] == support[None, :, None, :]).any((2, 3))
    np.fill_diagonal(adjacency, False)
    return adjacency


def _groups(labels):
    return tuple(sorted(tuple(map(int, np.flatnonzero(labels == v))) for v in np.unique(labels)))


def two_color_partition(support):
    """Public two-coloring if possible; return None for a non-bipartite graph."""
    adj = support_adjacency(support)
    labels = np.full(len(adj), -1)
    for root in range(len(adj)):
        if labels[root] >= 0:
            continue
        labels[root] = 0
        queue = [root]
        for i in queue:
            for j in np.flatnonzero(adj[i]):
                if labels[j] < 0:
                    labels[j] = 1 - labels[i]
                    queue.append(j)
                elif labels[i] == labels[j]:
                    return None
    return _groups(labels)


def support_only_partition(support):
    """Fixed public support heuristic for the audit: a greedy maximum cut.

    Pair overlaps encouraged opposite labels on the older composite benchmark.
    Degree and query index break ties. This comparator always emits a partition;
    exact two-coloring and its abstentions are reported separately.
    """
    adj = support_adjacency(support)
    q = len(adj)
    order = np.lexsort((np.arange(q), -adj.sum(1)))
    labels = np.full(q, -1)
    sizes = np.zeros(2, int)
    for i in order:
        peers = adj[i] & (labels >= 0)
        conflicts = np.bincount(labels[peers], minlength=2)
        label = min(range(2), key=lambda a: (conflicts[a], sizes[a], a))
        labels[i] = label
        sizes[label] += 1
    return _groups(labels)


def support_spectral_partition(support, *, k=2):
    """Fixed-k normalized spectral clustering of the public overlap adjacency."""
    adjacency = support_adjacency(support)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(adjacency):
        raise ValueError('k must be in 1..Q')
    return _spectral_partitions(adjacency.astype(float))[k - 1]


def support_shortcut_audit(pub, t):
    s = _index(t, len(pub.history))
    support = pub.support[pub.queries[s]]
    adj = support_adjacency(support)
    q = len(adj)
    tri = int(np.trace(np.linalg.matrix_power(adj.astype(np.int64), 3)) // 6)
    colors = two_color_partition(support)
    return dict(support_density=float(adj.sum() / (q*(q-1))), triangle_count=tri,
                has_triangle=bool(tri), bipartite=colors is not None,
                coloring_abstained=colors is None, coloring_partition=colors,
                support_partition=support_only_partition(support),
                support_spectral_partition=support_spectral_partition(support))


def partition_recovery(predicted, actual):
    """ARI and pair F1 with the protocol's identical-degenerate conventions."""
    q = sum(map(len, actual))
    pairsets = []
    for partition in (predicted, actual):
        members = [i for group in partition for i in group]
        if sorted(members) != list(range(q)) or not all(partition):
            raise ValueError('Partition must cover the queried objects exactly once')
        pairsets.append({p for group in partition for p in combinations(sorted(group), 2)})
    pred, truth = pairsets
    shared = len(pred & truth)
    n = q * (q - 1) // 2
    expected = len(pred) * len(truth) / n if n else 0.
    denom = .5 * (len(pred) + len(truth)) - expected
    return dict(ari=float((shared - expected) / denom) if denom else float(pred == truth),
                pair_f1=float(2 * shared / (len(pred) + len(truth))) if pred or truth else 1.,
                precision=float(shared / len(pred)) if pred else float(not truth),
                recall=float(shared / len(truth)) if truth else float(not pred),
                predicted_positive_pairs=len(pred), true_positive_pairs=len(truth),
                matched_positive_pairs=shared, true_all_singleton=not truth,
                predicted_all_singleton=not pred)


def history_only_partition(pub, t, *, k=2):
    """Observed slot association only, with no support graph or patrol geometry."""
    hits = pub.query_history(t)[..., 1]
    observed_slots = np.where(hits.any(2), hits.argmax(2), -1)
    counts, eff = public_coexposure_counts(observed_slots, hits.shape[2])
    return exposure_mi_spectral(counts, eff, k=k)


def history_markov_partition(history, *, hazard=.24, prior_link=.5, cutoff=.8):
    """Generator-informed diagnostic based solely on causal public patrols.

    H1 redraws a common uniform category with a stationary unknown bijection
    (uniform over all 4! alignments). H0 redraws the two categories independently.
    Both models condition on the same public inspection schedule, integrating
    over any legal slots consistent with each object's sightings and misses.
    This pairwise comparison approximates the generator's private forced clocks
    by a constant per-step redraw rate. Its connected components form a partition.
    """
    history = np.asarray(history)
    if (history.ndim != 4 or history.shape[-2:] != (4, 2) or not 1 <= len(history) <= 60
            or not 0 < hazard <= 1 or not 0 < prior_link < 1 or not 0 < cutoff < 1):
        raise ValueError('Expected at most 60 public K=4 patrol observations and valid probabilities')
    checked, seen = history[..., 0].astype(bool), history[..., 1].astype(bool)
    allowed = np.where(seen.any(2, keepdims=True), seen, ~checked)
    if not allowed.any(2).all() or np.any(seen & ~checked) or (seen.sum(2) > 1).any():
        raise ValueError('Impossible public observation inside a patrol window')
    _, q, k = allowed.shape
    i, j = np.triu_indices(q, 1)
    aligns = np.array(list(permutations(range(k))))
    # The unnormalized forward vector carries the likelihood of the entire
    # prefix. With T <= 60 the probability scale is well within float64.
    unary = np.full((q, k), 1. / k)
    shared = np.full((len(i), len(aligns), k), 1. / k)
    for possible in allowed:
        unary *= possible
        shared *= possible[i, None, :] & possible[j][:, aligns]
        unary = (1.-hazard) * unary + (hazard/k) * unary.sum(1, keepdims=True)
        shared = (1.-hazard) * shared + (hazard/k) * shared.sum(2, keepdims=True)
    linked = prior_link * shared.sum(2).mean(1)
    separate = (1.-prior_link) * unary.sum(1)[i] * unary.sum(1)[j]
    scores = np.zeros((q, q))
    scores[i, j] = scores[j, i] = linked / (linked + separate)
    groups = gate_threshold_cc(scores, np.ones_like(scores), cutoff, 0.)
    return groups, scores


def shortcut_recovery_audit(house, t, *, history_k=2):
    """Evaluator-only support/history comparison. Call after forecast selection."""
    pub = house.public
    audit = support_shortcut_audit(pub, t)
    truth = house.evaluation.partition_at(t)
    q = len(pub.queries[t-1])
    adj = support_adjacency(pub.support[pub.queries[t-1]])
    within = np.zeros_like(adj)
    for group in truth:
        within[np.ix_(group, group)] = True
    i, j = np.triu_indices(q, 1)
    same = within[i, j]
    audit.update(support_recovery=partition_recovery(audit['support_partition'], truth),
                 support_spectral_recovery=partition_recovery(audit['support_spectral_partition'], truth),
                 history_recovery=partition_recovery(history_only_partition(pub, t, k=history_k), truth),
                 within_overlap_pairs=int((adj[i, j] & same).sum()),
                 across_overlap_pairs=int((adj[i, j] & ~same).sum()),
                 within_pairs=int(same.sum()), across_pairs=int((~same).sum()))
    audit['history_markov_recovery'] = None
    audit['history_markov_partition'] = None
    if t == 60:
        groups, _ = history_markov_partition(pub.query_history(t))
        audit['history_markov_partition'] = groups
        audit['history_markov_recovery'] = partition_recovery(groups, truth)
    return audit
