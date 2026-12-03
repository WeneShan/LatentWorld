"""Multi-candidate (K=4), multi-mode, heterogeneous (linked/mixed/independent) SGM household routines."""
import numpy as np

FAMILIES_V2 = ('linked', 'mixed', 'independent')


def complex_search_tasks(cfg, scene, steps):
    """Build 8 disjoint public groups of Q=6 objects and the public query schedule."""
    n = cfg['objects']
    q = cfg['group_size']
    if n % q != 0:
        raise ValueError(f'Object count {n} must be divisible by group_size {q}')
    rng = np.random.default_rng([cfg['query_seed'], scene])
    groups = rng.permutation(n).reshape(-1, q)
    queries = []
    for _ in range(steps):
        g = int(rng.integers(len(groups)))
        queries.append(rng.permutation(groups[g]).tolist())
    return groups, queries


class ComplexHouseholdRoutines:
    """Q=6 objects per group, K=4 disjoint legal sites per object, 4-mode linked/mixed/independent dynamics."""

    def __init__(self, groups, sites, family, rng, *, k=4, mixed_coupled=4):
        if family not in FAMILIES_V2:
            raise ValueError(family)
        self.groups = np.asarray(groups, dtype=int)
        self.family = family
        self.k = int(k)
        self.q = self.groups.shape[1]
        n = self.groups.size
        if sites != self.q * self.k:
            raise ValueError(f'Expected sites={self.q * self.k} for disjoint Q={self.q}, K={self.k} supports')
        self.support = np.empty((n, self.k), dtype=int)
        # Every group of Q=6 objects partitions all 24 furniture sites into 6 disjoint K=4 candidate sets.
        for g in self.groups:
            self.support[g] = rng.permutation(sites).reshape(self.q, self.k)

        # Private per-object bijection from hidden mode m in {0..K-1} to legal alternative index in {0..K-1}.
        self.mode_maps = np.stack([rng.permutation(self.k) for _ in range(n)])
        # Private coupled mask per group: all Q for linked, random mixed_coupled for mixed, 0 for independent.
        self.coupled = np.zeros(n, dtype=bool)
        if family == 'linked':
            self.coupled[:] = True
        elif family == 'mixed':
            for g in self.groups:
                chosen = rng.choice(g, size=mixed_coupled, replace=False)
                self.coupled[chosen] = True

        # Initial hidden state: one shared mode per group (used by coupled objects) + per-object alt indices.
        self.group_modes = rng.integers(self.k, size=len(self.groups))
        self.alts = rng.integers(self.k, size=n)
        for gi, g in enumerate(self.groups):
            m = self.group_modes[gi]
            for obj in g:
                if self.coupled[obj]:
                    self.alts[obj] = self.mode_maps[obj, m]

    def locations(self):
        return self.support[np.arange(len(self.alts)), self.alts]

    def advance(self, rng, redraw):
        """With probability redraw, resample hidden mode (coupled) or alt index (independent) uniformly over K."""
        for gi, g in enumerate(self.groups):
            if rng.random() < redraw:
                self.group_modes[gi] = int(rng.integers(self.k))
            m = self.group_modes[gi]
            for obj in g:
                if self.coupled[obj]:
                    self.alts[obj] = self.mode_maps[obj, m]
                elif rng.random() < redraw:
                    self.alts[obj] = int(rng.integers(self.k))
        return self.locations()

    def private_metadata(self):
        return dict(
            family=self.family,
            coupled=self.coupled.astype(int).tolist(),
            mode_maps=self.mode_maps.tolist(),
        )


def complex_public_inspections(tape):
    """[world step, object, K legal alternatives, (inspected, seen)] from exhaustive public sensor events."""
    support = np.asarray(tape['support'], dtype=int)
    n_obj, k = support.shape
    sites = {key: i for i, key in enumerate(tape['candidates'])}
    objects = {row['description']: i for i, row in enumerate(tape['objects'])}
    history = np.zeros((len(tape['windows']), n_obj, k, 2), dtype=np.uint8)
    for step, window in enumerate(tape['windows']):
        for index in window:
            event = tape['steps'][index]['observation']
            if not event['exhaustive'] or event['detection_probability'] != 1:
                raise ValueError('A missing detection is only evidence in a complete inspection')
            site = sites[event['location']]
            history[step, :, :, 0] |= (support == site)
            for row in event['records']:
                obj = objects[row['description']]
                match = support[obj] == site
                if match.sum() != 1:
                    raise ValueError('Observed location outside the public candidate set')
                history[step, obj, match, 1] = 1
    return history


def _inspection_posterior(prior, window):
    inspected = window[..., 0].astype(bool)
    seen = window[..., 1].astype(bool)
    seen_any = seen.any(axis=1, keepdims=True)
    # If seen at one alternative, only that alternative is consistent; otherwise any uninspected alternative is possible.
    possible = np.where(seen_any, seen, ~inspected)
    posterior = prior * possible
    mass = posterior.sum(axis=1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError('Mutually inconsistent observations in the same window')
    return posterior / mass


def complex_training_marginals(history, resets, redraw):
    """Exact K-alternative single-object Bayesian filter using ONLY public inspections and redraw schedule."""
    _, n_obj, k, _ = history.shape
    prior = np.full((n_obj, k), 1.0 / k, dtype=np.float32)
    results = []
    for window, reset in zip(history, resets):
        posterior = _inspection_posterior(prior, window)
        if reset:
            prior = np.full_like(prior, 1.0 / k)
        else:
            prior = (1.0 - redraw) * posterior + (redraw / k)
        results.append(prior.copy())
    return np.stack(results)


def exact_complex_oracle_posteriors(history, resets, redraw, queries, private_meta):
    """Exact privileged Bayes posterior over K^Q configurations for linked/mixed/independent dynamics."""
    steps, _, k, _ = history.shape
    coupled_all = np.asarray(private_meta['coupled'], dtype=bool)
    mode_maps = np.asarray(private_meta['mode_maps'], dtype=int)
    # Track exact single-object posteriors (for independent objects) AND per-group mode posteriors (for coupled objects).
    ind_post = complex_training_marginals(history, resets, redraw)

    # Identify unique groups via queries (each query is a permutation of one group).
    group_key_to_objs = {}
    for q in queries:
        key = tuple(sorted(q))
        group_key_to_objs[key] = np.asarray(key, dtype=int)

    # Filter exact mode posterior p(m_t | obs_{1:t}) for every group that has coupled objects.
    group_mode_post = {}
    for key, objs in group_key_to_objs.items():
        c_objs = objs[coupled_all[objs]]
        if len(c_objs) == 0:
            continue
        prior = np.full(k, 1.0 / k, dtype=np.float64)
        traj = []
        for t in range(steps):
            # Likelihood of observing window at step t given mode m in {0..k-1}
            like = np.ones(k, dtype=np.float64)
            for obj in c_objs:
                insp = history[t, obj, :, 0].astype(bool)
                seen = history[t, obj, :, 1].astype(bool)
                seen_any = seen.any()
                possible = seen if seen_any else ~insp
                like *= possible[mode_maps[obj]]
            post = prior * like
            total = post.sum()
            if total <= 0:
                raise ValueError('Inconsistent coupled mode observations')
            post /= total
            if resets[t]:
                prior = np.full(k, 1.0 / k, dtype=np.float64)
            else:
                prior = (1.0 - redraw) * post + (redraw / k)
            traj.append(prior.copy())
        group_mode_post[key] = np.stack(traj)

    return ind_post, group_mode_post
