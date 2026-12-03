"""Online Smoothed Chow-Liu Forest (classical graphical structure-learning baseline) and edge AUROC/AUPRC utilities."""
import numpy as np

from .complex_routines import complex_training_marginals


def _effective_pair_table(hist_q, resets, redraw, *, use_partial=True):
    """Build strictly causal lag=0 co-observation tables C[Q, Q, K, K] and n_eff[Q, Q].

    hist_q: [T, Q, K, 2] (inspected, seen) for the queried Q objects up to step t inclusive.
    resets: [T] public redraw flags (reset[s] occurs AFTER observation at step s).
    """
    steps, q, k, _ = hist_q.shape
    stay = 1.0 - float(redraw)
    counts = np.zeros((q, q, k, k), dtype=np.float64)
    n_eff = np.zeros((q, q), dtype=np.float64)
    has_seen = np.zeros((q, q), dtype=bool)
    stay_prod = np.zeros((q, q), dtype=np.float64)

    for s in range(steps):
        insp = hist_q[s, :, :, 0] > 0.5  # [Q, K]
        seen = hist_q[s, :, :, 1] > 0.5  # [Q, K]
        seen_any = seen.any(axis=1)      # [Q]
        insp_any = insp.any(axis=1)      # [Q]
        # Consistent candidate set S_i(s): singleton if seen, else uninspected candidates.
        possible = np.where(seen_any[:, None], seen, ~insp)  # [Q, K]
        card = possible.sum(axis=1)  # [Q]
        # Informative observation: either seen or eliminated at least one candidate (0 < |S_i| < K).
        informative = seen_any if not use_partial else (insp_any & (card > 0) & (card < k))

        for i in range(q):
            if not informative[i]:
                continue
            pi = possible[i].astype(np.float64) / float(card[i])
            for j in range(i + 1, q):
                if not informative[j]:
                    continue
                w = (1.0 - stay_prod[i, j]) if has_seen[i, j] else 1.0
                pj = possible[j].astype(np.float64) / float(card[j])
                outer = np.outer(pi, pj) * w
                counts[i, j] += outer
                counts[j, i] += outer.T
                n_eff[i, j] += w
                n_eff[j, i] += w
                has_seen[i, j] = has_seen[j, i] = True
                stay_prod[i, j] = stay_prod[j, i] = 1.0

        # Step s's public reset happens AFTER observation at step s.
        factor = 0.0 if bool(resets[s]) else stay
        stay_prod *= factor

    return counts, n_eff


def _smoothed_mi_and_potentials(counts, alpha):
    """Compute smoothed pairwise joint P_ij(a, c), MI(i, j), and normalized affinity P_ij / (P_i P_j)."""
    q, _, k, _ = counts.shape
    mi = np.zeros((q, q), dtype=np.float64)
    affinity = np.ones((q, q, k, k), dtype=np.float64)
    for i in range(q):
        for j in range(i + 1, q):
            table = counts[i, j] + float(alpha)
            p_ij = table / table.sum()
            p_i = p_ij.sum(axis=1, keepdims=True)
            p_j = p_ij.sum(axis=0, keepdims=True)
            prod = np.clip(p_i * p_j, 1e-12, None)
            ratio = p_ij / prod
            val = float(np.sum(p_ij * np.log(np.clip(ratio, 1e-12, None))))
            mi[i, j] = mi[j, i] = max(0.0, val)
            affinity[i, j] = ratio
            affinity[j, i] = ratio.T
    return mi, affinity


def _kruskal_forest(scores):
    """Maximum-weight spanning forest over edges with positive score."""
    q = scores.shape[0]
    parent = list(range(q))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    candidates = []
    for i in range(q):
        for j in range(i + 1, q):
            if scores[i, j] > 0.0:
                candidates.append((float(scores[i, j]), i, j))
    candidates.sort(reverse=True)

    edges = []
    for _, i, j in candidates:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            edges.append((i, j))
    return edges


def exact_forest_posterior_and_sample(unary_probs, edges, affinity, *, beta=1.0, samples=1024, rng=None):
    """Exact tree sum-product belief propagation + exact ancestral sampling on a forest.

    unary_probs: [Q, K] positive probabilities (exact single-object Bayesian posteriors).
    edges: list of (u, v) undirected forest edges.
    affinity: [Q, Q, K, K] pairwise ratios P_ij / (P_i P_j).
    returns: samples [N, Q] int64.
    """
    q, k = unary_probs.shape
    if rng is None:
        rng = np.random.default_rng(0)
    adj = [[] for _ in range(q)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    visited = [False] * q
    draws = np.empty((samples, q), dtype=np.int64)
    u_safe = np.clip(unary_probs.astype(np.float64), 1e-12, None)

    for root in range(q):
        if visited[root]:
            continue
        # BFS to orient tree from root.
        order = [root]
        parent = {root: -1}
        children = {root: []}
        visited[root] = True
        head = 0
        while head < len(order):
            u = order[head]
            head += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    children[u].append(v)
                    children[v] = []
                    order.append(v)

        # Bottom-up exact sum-product messages m[v -> parent[v]] of shape [K].
        # node_prod[v] = u_v * prod_{w in children[v]} m[w -> v]
        node_prod = {}
        msg_to_parent = {}
        for v in reversed(order):
            prod = u_safe[v].copy()
            for w in children[v]:
                prod *= msg_to_parent[w]
            s = prod.sum()
            if s > 0:
                prod /= s
            node_prod[v] = prod
            p = parent[v]
            if p != -1:
                psi = np.power(np.clip(affinity[p, v], 1e-12, None), float(beta))  # [K_p, K_v]
                m = psi @ prod
                ms = m.sum()
                msg_to_parent[v] = (m / ms) if ms > 0 else np.full(k, 1.0 / k)

        # Top-down exact ancestral sampling.
        root_dist = node_prod[root]
        root_dist = root_dist / root_dist.sum()
        draws[:, root] = rng.choice(k, size=samples, p=root_dist)
        for v in order[1:]:
            p = parent[v]
            psi = np.power(np.clip(affinity[p, v], 1e-12, None), float(beta))  # [K_p, K_v]
            cond_tables = psi * node_prod[v][None, :]  # [K_p, K_v]
            row_sums = cond_tables.sum(axis=1, keepdims=True)
            cond_tables = np.where(row_sums > 0, cond_tables / np.clip(row_sums, 1e-12, None), 1.0 / k)
            # Vectorized categorical sampling conditioned on draws[:, p].
            probs = cond_tables[draws[:, p]]  # [samples, K]
            cdf = np.cumsum(probs, axis=1)
            cdf[:, -1] = 1.0
            u_rand = rng.random((samples, 1))
            draws[:, v] = (u_rand > cdf).sum(axis=1)

    return draws


class OnlineChowLiuForest:
    """Strictly causal online smoothed Chow-Liu Forest over public inspection histories."""

    def __init__(self, *, redraw=0.2, alpha=0.1, mi_thresh=0.15, beta=1.0, use_partial=True, min_n_eff=1.0):
        self.redraw = float(redraw)
        self.alpha = float(alpha)
        self.mi_thresh = float(mi_thresh)
        self.beta = float(beta)
        self.use_partial = bool(use_partial)
        self.min_n_eff = float(min_n_eff)

    def fit_query(self, history, resets, query, t):
        """Infer exact single-object Bayesian unaries, MI score matrix, and forest edges strictly from steps 0..t."""
        q = np.asarray(query, dtype=int)
        h_prefix = history[:t + 1, q]
        r_prefix = resets[:t + 1]
        unary = complex_training_marginals(h_prefix, r_prefix, self.redraw)[t]  # [Q, K]
        counts, n_eff = _effective_pair_table(h_prefix, r_prefix, self.redraw, use_partial=self.use_partial)
        mi, affinity = _smoothed_mi_and_potentials(counts, self.alpha)
        scores = np.where(n_eff >= self.min_n_eff, mi - self.mi_thresh, -1.0)
        edges = _kruskal_forest(scores)
        return dict(unary=unary, mi=mi, n_eff=n_eff, affinity=affinity, edges=edges)

    def sample(self, history, resets, query, t, *, samples=1024, rng=None):
        state = self.fit_query(history, resets, query, t)
        draws = exact_forest_posterior_and_sample(
            state['unary'], state['edges'], state['affinity'], beta=self.beta, samples=samples, rng=rng
        )
        return draws, state


def binary_auroc_auprc(y_true, y_score):
    """Exact AUROC and Average Precision (AUPRC) without external sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan'), float('nan')

    # Sort descending by score; handle ties via average rank for exact AUROC.
    order = np.argsort(-s, kind='mergesort')
    y_sorted = y[order]
    s_sorted = s[order]

    # Exact AUPRC (step-function average precision over distinct score thresholds).
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    # Find indices where score changes (end of tie groups)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct, len(s_sorted) - 1]
    tps = tp[thresh_idx]
    fps = fp[thresh_idx]
    recalls = np.r_[0.0, tps / n_pos]
    precisions = np.r_[1.0, tps / np.clip(tps + fps, 1, None)]
    auprc = float(np.sum((recalls[1:] - recalls[:-1]) * precisions[1:]))

    # Exact AUROC (trapezoidal integration over distinct thresholds).
    tprs = np.r_[0.0, tps / n_pos]
    fprs = np.r_[0.0, fps / n_neg]
    auroc = float(np.trapz(tprs, fprs))
    return auroc, auprc
