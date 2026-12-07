"""Prospective public-patrol selector, source-only calibration, and nested action menus."""
from contextlib import nullcontext
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import comb
from pathlib import Path

from bstar_io import FROZEN_V5_HASH, ROOT, allowed_bstar_hashes, assert_frozen, ensure_writable, source_fingerprint

import numpy as np
import torch

from bstar_packed_tree import PackedGeneralBeliefs, replay_general_batch
from latentworld import v5_factorized_search as fs
from latentworld.v5_batch_replay import COST_TIE_ATOL, _tensor_library
from latentworld.v5_benchmarks import generate_household
from latentworld.v5_models import V5SelectiveForecaster, build_deployment, structure_scores
from v5_experiment_io import atomic_path, encode, file_lock, keyed_seed
from v5_synthetic import base_belief, device_batch, target

DEV_WORLD_SEED = 52017
TEST_WORLD_SEED = 52027
B_MAX = 6
M_CTRL = ("analytic_product", "monolithic", "chow_liu_tree", "clock_m2_singleton")
M_BSTAR = M_CTRL + ("bstar_05", "bstar_10", "bstar_15")
MULTIPLIERS = dict(zip(M_BSTAR[4:], (.5, 1., 1.5)))
assert_frozen()


def load_frozen(args, design):
    """Open the formal checkpoint read-only, even when exercising a smoke world."""
    path = (Path(args.fit_dir) / "formal" / FROZEN_V5_HASH / "-".join(design)
            / str(args.seed) / "D1H1" / "model.pt")
    with path.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        stream.seek(0)
        record = torch.load(stream, map_location="cpu", weights_only=True)
    model = V5SelectiveForecaster(48, 60)
    model.load_state_dict(record["state"])
    model.bstar_checkpoint_sha256 = digest
    model.bstar_design_seed = (tuple(design), args.seed)
    return model.to(args.device).eval(), digest


def world(design, split, index, smoke=False):
    if split not in ("train", "val", "test"):
        raise ValueError("Unrecognized source/evaluation split")
    return generate_household(split, index, benchmark=design[0], shift=design[1], clock=design[2],
                              seed=TEST_WORLD_SEED if split == "test" else DEV_WORLD_SEED, smoke=smoke)


def _hazard(model):
    return float(model.logit_hazard.detach().sigmoid().clamp(.01, .95))


@torch.inference_mode()
def forecast(args, model, pub_or_house, t, n, *, timer=None):
    """Build the actual N-draw bank. The random stream depends only on public inputs."""
    pub = getattr(pub_or_house, "public", pub_or_house)
    timed = timer.timed if timer is not None else lambda _: nullcontext()
    with timed("encoding"):
        cond = model.condition_public(device_batch([(pub, t)], args.device))
        history = pub.query_history(t)
        support = pub.support[pub.queries[t-1]]
        public_key = hashlib.sha256(support.tobytes() + history.tobytes()).hexdigest()
    with timed("shared_forecast_sampling"):
        gen = torch.Generator(device=args.device).manual_seed(keyed_seed("bstar-bank", args.seed, t, public_key))
        if args.smoke:
            # Both small smoke prefixes end on an RNG boundary. Larger banks
            # use the forecaster's normal chunks after the first 32 samples.
            cuts = [v for v in (16, 32) if v < n] + [n]
            draws = np.concatenate([model.sample(cond, end-start, generator=gen)[0]
                                    for start, end in zip([0]+cuts[:-1], cuts)])
        else:
            # Formal budgets are all multiples of the forecaster's fixed 128-draw chunk.
            draws = model.sample(cond, n, generator=gen)[0]
        base = base_belief(draws, support, len(pub.dist)-1)
        gate = structure_scores(cond)[0].cpu().numpy()
        seen = history[..., 1].astype(bool)
        last = np.full(len(support), -1, dtype=int)
        for j in range(len(last)):
            dates = np.flatnonzero(seen[:, j].any(1))
            if len(dates):
                last[j] = support[j, seen[dates[-1], j].argmax()]
    return base, draws, gate, last


@lru_cache(maxsize=4)
def _maps(k):
    return np.array(list(product(range(k), repeat=k)), dtype=np.int64)


@torch.inference_mode()
def matched_null_soft_map_llr(allowed_np, hazard, device="cpu", eta=.05):
    """Fixed-map forward likelihood, symmetrized over which object is the parent.

    The extra, completely unobserved object supplies both orientations of each
    matched unary marginal. Normalization preserves the posterior over maps.
    """
    allowed = np.asarray(allowed_np)
    if (allowed.ndim != 3 or allowed.shape[2] != 4 or not np.isin(allowed, (0, 1)).all()
            or not allowed.any(axis=2).all() or not 0 < hazard <= 1 or not 0 < eta <= 1):
        raise ValueError("Expected nonempty categorical masks with K=4 and valid hazard/noise")
    t, q, k = allowed.shape
    masks = np.concatenate((allowed, np.ones((t, 1, k), bool)), axis=1)
    x = torch.as_tensor(masks, dtype=torch.float64, device=device)
    maps = torch.as_tensor(_maps(k), device=device)
    left, right = np.triu_indices(q+1, 1)
    parent = torch.as_tensor(np.r_[left, right], device=device)
    child = torch.as_tensor(np.r_[right, left], device=device)
    alpha = torch.full((len(parent), len(maps), k), 1./k, dtype=torch.float64, device=device)
    log_likelihood = alpha.new_zeros(len(parent))
    for frame in x:
        child_emit = (1-eta)*frame[:, maps] + eta*frame.mean(1)[:, None, None]
        alpha = alpha * frame[parent, None, :] * child_emit[child]
        norm = alpha.sum(2).mean(1)
        log_likelihood += norm.log()
        alpha = alpha / norm[:, None, None]
        alpha = (1-hazard)*alpha + hazard*alpha.mean(2, keepdim=True)
    forward, reverse = log_likelihood.chunk(2)
    pair_logs = (torch.logaddexp(forward, reverse) - np.log(2.)).cpu().numpy()
    symmetric = np.zeros((q+1, q+1))
    symmetric[left, right] = symmetric[right, left] = pair_logs
    unary = symmetric[:q, q]
    llr = symmetric[:q, :q] - (unary[:, None] + unary[None, :])
    missing = allowed.all(axis=(0, 2))
    llr[missing, :] = llr[:, missing] = 0.
    np.fill_diagonal(llr, 0.)
    return llr


def _sync_and_cv(history, hazard, draws):
    """Causal HMM change-synchrony correlation (sightings + misses) and split-half MI in nats."""
    checked, seen = history[..., 0].astype(bool), history[..., 1].astype(bool)
    allowed = np.where(seen.any(2, keepdims=True), seen, ~checked).astype(float)
    t_len, q, k = allowed.shape
    informative = checked.any(2)
    change_prob = np.full((t_len, q), float(hazard))
    u_prev = np.full((q, k), 1.0 / k)
    for tau in range(t_len):
        poss = allowed[tau]
        if tau > 0:
            z_stay = (u_prev * poss).sum(1)
            z_red = poss.mean(1)
            denom = (1.0 - hazard) * z_stay + hazard * z_red
            change_prob[tau] = np.where(
                informative[tau] & (denom > 0),
                hazard * z_red / np.maximum(denom, 1e-300),
                hazard,
            )
            prior = (1.0 - hazard) * u_prev + (hazard / k)
        else:
            prior = u_prev
        up = prior * poss
        su = up.sum(1, keepdims=True)
        u_prev = np.where(su > 0, up / np.maximum(su, 1e-300), prior)

    left, right = np.triu_indices(q, 1)
    sync = np.zeros((q, q))
    for i, j in zip(left, right):
        both = informative[:, i] & informative[:, j]
        nb = float(both.sum())
        if nb >= 2:
            ca = change_prob[both, i] - change_prob[both, i].mean()
            cb = change_prob[both, j] - change_prob[both, j].mean()
            norm = np.sqrt((ca @ ca) * (cb @ cb))
            if norm > 1e-12:
                sync[i, j] = sync[j, i] = float((ca @ cb) / norm) * (nb / (nb + 3.0))

    n = len(draws)
    if n < 2 or draws.shape != (n, q) or not np.issubdtype(draws.dtype, np.integer) or np.any((draws < 0) | (draws >= k)):
        raise ValueError("Expected at least two query-ordered slot draws from the active budget")
    def hist(bank):
        ids = bank[:, left] * k + bank[:, right] + np.arange(len(left))*k*k
        return np.bincount(ids.ravel(), minlength=len(left)*k*k).reshape(-1, k, k)
    halves = (hist(draws[:n//2]), hist(draws[n//2:]))
    scores = np.zeros(len(left))
    for training, held in (halves, halves[::-1]):
        table = training + .5
        p = table / table.sum((1, 2), keepdims=True)
        log_ratio = np.log(p / (p.sum(1, keepdims=True)*p.sum(2, keepdims=True)))
        scores += .5*(held*log_ratio).sum((1, 2))/held.sum((1, 2))
    cv = np.zeros((q, q))
    cv[left, right] = cv[right, left] = scores
    return sync, cv


def causal_evidence_matched(pub, t, hazard, draws, gate_scores, device="cpu", *, precomputed_llr=None):
    history = pub.query_history(t)
    if precomputed_llr is None:
        checked, seen = history[..., 0].astype(bool), history[..., 1].astype(bool)
        allowed = np.where(seen.any(2, keepdims=True), seen, ~checked)
        llr = matched_null_soft_map_llr(allowed, hazard, device)
    else:
        llr = precomputed_llr
    q = len(llr)
    adj = llr - np.log(max(q-1, 1))
    post = np.exp(-np.logaddexp(0., -adj))
    active = np.maximum(0., 2*post-1.)
    signed = np.clip(adj, -4., 12.) / 4
    sync, cv = _sync_and_cv(history, hazard, np.asarray(draws))
    gate = np.asarray(gate_scores, dtype=float)
    if gate.shape != (q, q) or not np.isfinite(gate).all():
        raise ValueError("Invalid gate matrix")
    gate = .5*(gate + gate.T)
    centered = gate - gate[np.triu_indices(q, 1)].mean()
    np.fill_diagonal(centered, 0.)
    evidence = dict(llr=llr, adj_llr=adj, post_p=post, active_p=active, signed_bf=signed,
                    sync_corr=sync, split_half_cv_mi=cv, centered_gate=centered,
                    gated_sync=active*sync, gated_cv=active*np.maximum(cv, 0.), gated_gate=active*centered)
    return evidence


@lru_cache(maxsize=8)
def _subsets(q, b_max):
    if not 1 <= q <= 12 or b_max < 1:
        raise ValueError("Supported scope is 1 through 12 objects with positive block width")
    masks = np.arange(1 << q)
    members = ((masks[:, None] >> np.arange(q)) & 1).astype(bool)
    sizes = members.sum(1)
    i, j = np.triu_indices(q, 1)
    coeff = (members[:, i] & members[:, j]) * (2/np.maximum(1, sizes))[:, None]
    coeff[sizes > b_max] = 0
    complexity = np.where((sizes >= 2) & (sizes <= b_max), sizes-1, 0)
    return members, sizes, coeff, complexity


def build_subset_features(q, ev, b_max=B_MAX):
    _, _, coeff, complexity = _subsets(q, b_max)
    upper = np.triu_indices(q, 1)
    pairs = np.column_stack([ev[key][upper] for key in ("signed_bf", "gated_sync", "gated_cv", "gated_gate")])
    return np.column_stack((coeff @ pairs, complexity))


@lru_cache(maxsize=8)
def _dp_schedule(q, b_max):
    _, sizes, _, _ = _subsets(q, b_max)
    layers = []
    for size in range(1, q+1):
        states = np.flatnonzero(sizes == size)
        choices = []
        for state in states.tolist():
            anchor = state & -state
            remainder = state ^ anchor
            sub = remainder
            blocks = []
            while True:
                if sub.bit_count() < b_max:
                    blocks.append(sub | anchor)
                if sub == 0:
                    break
                sub = (sub-1) & remainder
            choices.append(blocks[::-1])  # Prefer the smallest mask for exact ties.
        blocks = np.asarray(choices, dtype=np.int32)
        layers.append((states, blocks, states[:, None] ^ blocks))
    return layers


def solve_bounded_subset_dp(scores, q, b_max=B_MAX):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (1 << q,):
        raise ValueError("Expected one block score per bit mask")
    dp = np.zeros(1 << q)
    parent = np.zeros(1 << q, dtype=np.int32)
    for states, blocks, remainders in _dp_schedule(q, b_max):
        candidate = scores[blocks] + dp[remainders]
        pick = candidate.argmax(axis=1)
        row = np.arange(len(states))
        dp[states] = candidate[row, pick]
        parent[states] = blocks[row, pick]
    part = []
    state = (1 << q)-1
    while state:
        block = int(parent[state])
        part.append(tuple(i for i in range(q) if block & (1 << i)))
        state ^= block
    return tuple(part)


def observed_block_gains_bounded(base, pub, t, b_max=B_MAX):
    """Compute all retained-block evidence masses using an exact superset sum."""
    if not 1 <= t <= 59 or t >= len(pub.history):
        raise ValueError("A source next-patrol observation is required")
    query = pub.queries[t-1]
    checked, seen = np.asarray(pub.history[t, query], dtype=bool).transpose(2, 0, 1)
    allowed = np.where(seen.any(1, keepdims=True), seen, ~checked)
    q = len(query)
    members, sizes, _, _ = _subsets(q, b_max)
    evidence = np.ones_like(base.product)
    evidence[np.arange(q)[:, None], pub.support[query]] = allowed
    accepted = evidence[np.arange(q), base.states].astype(int)
    masks = accepted @ (1 << np.arange(q))
    mass = np.bincount(masks, weights=base.weights, minlength=1 << q)
    for bit in range(q):
        view = mass.reshape(-1, 2, 1 << bit)
        view[:, 0] += view[:, 1]
    one = (evidence*base.marginals()).sum(1)
    tail = (evidence*base.product).sum(1)
    if np.any(one <= 0) or np.any(tail <= 0):
        raise ValueError("Censored patrol contradicts the supported base belief")
    joint = base.empirical_weight*mass + base.fallback_weight*np.exp(members @ np.log(tail))
    gains = np.log(joint) - members @ np.log(one)
    gains[(sizes < 2) | (sizes > b_max)] = 0.
    return gains


def predictive_partition(q, ev, lock, *, multiplier=1., bf_only=False):
    features = build_subset_features(q, ev)
    if bf_only:
        score = features[:, 0] - lock["lam_bf"]*features[:, 4]
    else:
        score = features @ lock["weights"] - multiplier*lock["lam"]*features[:, 4]
    return solve_bounded_subset_dp(score, q)


@torch.inference_mode()
def initial_panel(beliefs, dist, device, horizon=None):
    """Nominal ten-route initial decision using the deployed planner and its tie order."""
    q, r = beliefs[0].shape
    h = 2*r if horizon is None else horizon
    b = len(beliefs)
    packed = PackedGeneralBeliefs(beliefs, device)
    marginal = torch.as_tensor(np.stack([v.marginals() for v in beliefs]), device=device)
    distances = torch.as_tensor(np.asarray(dist), dtype=torch.float64, device=device).expand(b, -1, -1)
    pos = torch.full((b,), r, device=device)
    active = torch.ones((b, q), dtype=torch.bool, device=device)
    counts = torch.zeros((b, r), dtype=torch.long, device=device)
    detect = torch.full_like(marginal, .85)
    full = torch.as_tensor([v.full_map for v in beliefs], device=device)
    routes, keep = _tensor_library(marginal, distances, pos, active, counts, h, 2, detect, full)
    costs = packed.costs(routes, pos, active, distances, detect, 100., two_visits=True)
    best = costs.masked_fill(~keep, torch.inf).min(1).values
    pick = (keep & (costs <= best[:, None]+COST_TIE_ATOL)).to(torch.int64).argmax(1)
    rows = torch.arange(b, device=device)
    return costs[rows, pick].cpu().numpy(), routes[rows, pick, 0].cpu().numpy()


@lru_cache(maxsize=8)
def _equality_probes(q, r):
    # Cheap necessary conditions for equality. These never establish equality
    # themselves and never enter the learned features.
    return np.random.default_rng(314159).uniform(.4, 1., size=(3, q, r))


def _pair_marginal(belief, u, v, su, sv):
    """Exact [|su|, |sv|] pairwise marginal table of any FactorizedBelief via expectation_batch."""
    q, r = belief.shape
    grid_u, grid_v = np.meshgrid(su, sv, indexing="ij")
    flat_u, flat_v = grid_u.ravel(), grid_v.ravel()
    ev = np.ones((len(flat_u), q, r))
    ev[:, u, :] = 0.0
    ev[:, v, :] = 0.0
    rows = np.arange(len(flat_u))
    ev[rows, u, flat_u] = 1.0
    ev[rows, v, flat_v] = 1.0
    return belief.expectation_batch(ev).reshape(len(su), len(sv))


def _certifiable_overlap(gl, gr, supports):
    """Whether fs._collision(gl, gr, r) computes the exact inner product in bounded work."""
    if len(gl) == len(gr) == 1:
        a, b = gl[0], gr[0]
        if a is b:
            return True
        if (a.indices == b.indices and isinstance(a.distribution, fs.TreeDistribution)
                and isinstance(b.distribution, fs.TreeDistribution)
                and a.distribution.parents == b.distribution.parents):
            return True
    if (len(gl) == 1 and isinstance(gl[0].distribution, fs.legacy.Belief)) or (
            len(gr) == 1 and isinstance(gr[0].distribution, fs.legacy.Belief)):
        return True
    costs = []
    for side in (gl, gr):
        if all(isinstance(b.distribution, fs.legacy.Belief) for b in side):
            work = 1
            for b in side:
                work *= 1 + len(b.distribution.states)
                if work > 16384:
                    break
            costs.append(work)
    if costs and min(costs) <= 16384:
        return True
    scope = sorted({i for b in gl for i in b.indices})
    joint_states = 1
    for i in scope:
        joint_states *= max(1, len(supports[i]))
        if joint_states > 65536:
            return False
    return True


def _same_joint(left, right, supports):
    """Numerical L2 equivalence check via exact overlap inner products (1e-12 relative squared-L2 tolerance) without O(K^Q) blowup."""
    if left is right:
        return True
    if left.shape != right.shape:
        return False
    norm_l = float(left._square_norm)
    norm_r = float(right._square_norm)
    norm_ref = max(norm_l, norm_r)
    if norm_ref <= 0.0 or not np.isclose(norm_l, norm_r, rtol=2e-13, atol=0.0):
        return False
    unary = left.marginals()
    if not np.allclose(unary, right.marginals(), rtol=2e-13, atol=1e-14):
        return False
    for pl in left.components:
        for pr in right.components:
            for gl, gr in fs._overlap_groups(pl, pr):
                if not _certifiable_overlap(gl, gr, supports):
                    return False
    cross = 0.0
    for wl, pl in zip(left.weights, left.components):
        for wr, pr in zip(right.weights, right.components):
            c_prod = 1.0
            for gl, gr in fs._overlap_groups(pl, pr):
                c_prod *= float(fs._collision(gl, gr, left.shape[1]))
            cross += float(wl) * float(wr) * c_prod
    l2_sq = norm_l + norm_r - 2.0 * cross
    return abs(l2_sq) <= 1e-12 * norm_ref


def candidate_menu(base, ev, last, dist, lock, device, menu=M_BSTAR):
    """Distinct menu projections, hard partitions (None for tree/mixture), and anchored features.

    The public gain proxy sums fitted pair gains on represented edges, adjusted
    by their endpoint degrees. Tree edges and clock-mediated edges use the same
    descriptor as a hard block. Actual route cost is computed on the full belief.
    """
    if tuple(menu) not in (M_CTRL, M_BSTAR):
        raise ValueError("Expected the locked control or nested B* menu")
    q = len(base.product)
    product_part = tuple((i,) for i in range(q))
    parts = dict(analytic_product=product_part, monolithic=(tuple(range(q)),),
                 chow_liu_tree=None, clock_m2_singleton=None)
    features = build_subset_features(q, ev)
    predictions = features @ lock["weights"]
    by_multiplier = {}
    for name in menu:
        if name in MULTIPLIERS:
            penalty = lock["lam"]*MULTIPLIERS[name]
            if penalty not in by_multiplier:
                by_multiplier[penalty] = solve_bounded_subset_dp(predictions-penalty*features[:, 4], q)
            parts[name] = by_multiplier[penalty]

    beliefs, distinct, edge_masks, mode_flags = {}, {}, [], []
    unique, signatures = [], {}
    unary = base.marginals()
    supports = [np.flatnonzero(p > 0.) for p in unary]
    probes = _equality_probes(*unary.shape)
    full_pairs = np.triu_indices(q, 1)
    i, j = full_pairs
    for name in menu:
        part = parts[name]
        key = part if part is not None else name
        if key in distinct:
            beliefs[name] = beliefs[distinct[key]]
            continue
        if name == "chow_liu_tree":
            belief = build_deployment(name, base)
            tree = belief.components[0][0].distribution
            retained = (np.asarray(tree.parents)[i] == j) | (np.asarray(tree.parents)[j] == i)
            # Product-valued edges carry no dependence. A fully independent
            # tree is exactly the Product candidate up to floating-point noise.
            for child in tree.order[1:]:
                parent = tree.parents[child]
                rows = tree.tables[child][unary[parent] > 0.]
                if np.allclose(rows, unary[child], rtol=0., atol=1e-14):
                    retained &= ~(((i == parent) & (j == child)) | ((j == parent) & (i == child)))
            if not retained.any():
                beliefs[name] = beliefs["analytic_product"]
                continue
        elif name == "clock_m2_singleton":
            belief = build_deployment("learned_clock_m2", base, partition=product_part, clock_reference=last)
            # A pair participates in global clock dependence only when both
            # unaries vary by component. A degenerate mixture is Product.
            marginals = np.stack([np.vstack([block.distribution.marginals() for block in comp])
                                  for comp in belief.components])
            varies = (np.ptp(marginals, axis=0) > 1e-14).any(1)
            retained = varies[i] & varies[j]
            if not retained.any():
                beliefs[name] = beliefs["analytic_product"]
                continue
        else:
            belief = fs.project_belief(base, part)
            labels = np.empty(q, dtype=int)
            for k, block in enumerate(part):
                labels[list(block)] = k
            retained = labels[i] == labels[j]
        signature = belief.expectation_batch(probes)
        alias = next((other for other in unique
                      if np.allclose(signature, signatures[other], rtol=2e-13, atol=0.)
                      and _same_joint(belief, beliefs[other], supports)), None)
        if alias is not None:
            beliefs[name] = beliefs[alias]
            distinct[key] = alias
            continue
        distinct[key] = name
        beliefs[name] = belief
        unique.append(name)
        signatures[name] = signature
        edge_masks.append(retained)
        mode_flags.append((name == "chow_liu_tree", name == "clock_m2_singleton"))

    horizon = 4 if lock.get("smoke", False) else None
    costs, sites = initial_panel([beliefs[name] for name in unique], dist, device, horizon)
    pair_gain = predictions[(1 << i) | (1 << j)]
    panel_horizon = horizon if horizon is not None else 2*base.product.shape[1]
    normalization = 100. + panel_horizon * (1.+np.max(dist))
    vectors = {}
    for k, name in enumerate(unique):
        mask = edge_masks[k]
        degrees = np.bincount(np.r_[i[mask], j[mask]], minlength=q)
        strength = mask / np.sqrt(np.maximum(1, degrees[i]*degrees[j]))
        vectors[id(beliefs[name])] = np.array([
            strength @ pair_gain, costs[k]/normalization, sites[k] != sites[0],
            strength @ np.maximum(ev["split_half_cv_mi"][i, j], 0.),
            strength @ ev["signed_bf"][i, j], *mode_flags[k], np.count_nonzero(degrees)/q])
    anchor = vectors[id(beliefs["analytic_product"])]
    psi = {name: vectors[id(beliefs[name])] - anchor for name in menu}
    return beliefs, parts, psi


def choose_mode(menu, psi, lock):
    menu = tuple(menu)
    if menu not in (M_CTRL, M_BSTAR):
        raise ValueError("Unrecognized decision menu")
    threshold = lock["tau_ctrl"] if menu == M_CTRL else lock["tau_bstar"]
    scores = np.array([psi[name] @ lock["theta"] for name in menu])
    best = int(scores.argmin())
    return menu[best] if scores[best] < -threshold else "analytic_product"


def _bounded_fit(gram, rhs, mass):
    scale = np.sqrt(gram.diagonal()/mass)
    scale = np.where(scale > 1e-12, scale, 1.)
    hessian = gram / np.outer(scale, scale) + 10.*np.eye(5)
    linear = rhs / scale
    # The four one-sided bounds define only 16 faces. The global minimizer
    # solves the unconstrained normal equations on one of these faces.
    constrained = np.array([0, 1, 2, 4])
    signs = np.array([1., 1., 1., -1.])
    best, best_objective = None, np.inf
    for face in range(1 << len(constrained)):
        free = np.ones(5, dtype=bool)
        free[constrained[((face >> np.arange(4)) & 1).astype(bool)]] = False
        w = np.zeros(5)
        w[free] = np.linalg.solve(hessian[np.ix_(free, free)], linear[free])
        if np.any(signs*w[constrained] < 0.):
            continue
        objective = .5*w @ hessian @ w - w @ linear
        if objective < best_objective:
            best, best_objective = w, objective
    return best / scale, scale


def _source_tables(args, design, model, budget, indices, times):
    for index in indices:
        h = world(design, "train", index, args.smoke)
        for t in times:
            base, draws, gate, _ = forecast(args, model, h.public, t, budget)
            ev = causal_evidence_matched(h.public, t, _hazard(model), draws, gate, args.device)
            q = len(gate)
            yield index, build_subset_features(q, ev), observed_block_gains_bounded(base, h.public, t)


def _grid_gains(score, complexity, gains, q, grid):
    """Partitions maximizing affine scores at both endpoints win throughout the interval."""
    values = np.empty(len(grid))
    def optimum(k):
        part = solve_bounded_subset_dp(score - grid[k]*complexity, q)
        masks = tuple(sum(1 << i for i in block) for block in part)
        return masks, gains[list(masks)].sum()
    def fill(lo, hi, left, right):
        values[lo], values[hi] = left[1], right[1]
        if left[0] == right[0]:
            values[lo:hi+1] = left[1]
        elif hi-lo > 1:
            mid = (hi+lo)//2
            center = optimum(mid)
            fill(lo, mid, left, center)
            fill(mid, hi, center, right)
    fill(0, len(grid)-1, optimum(0), optimum(len(grid)-1))
    return values


def _part_calibration(args, design, model, budget):
    q = 6 if design[0] == "E1" else 12
    times = (2,) if args.smoke else ((12, 24, 36, 48) if q == 6 else (15, 35, 55))
    training = range(2 if args.smoke else 144)
    holdout = range(2, 3) if args.smoke else range(144, 192)
    _, sizes, _, complexity = _subsets(q, B_MAX)
    max_s = min(q, B_MAX)
    row_weight = np.zeros(len(sizes))
    for size in range(2, max_s+1):
        row_weight[sizes == size] = 1./((max_s-1)*comb(q, size))
    gram, rhs, mass = np.zeros((5, 5)), np.zeros(5), 0.
    for _, x, y in _source_tables(args, design, model, budget, training, times):
        gram += x.T @ (row_weight[:, None]*x)
        rhs += x.T @ (row_weight*y)
        mass += row_weight.sum()
    weights, scale = _bounded_fit(gram, rhs, mass)
    grid = np.linspace(0., .05, 101)
    objectives = np.zeros((2, len(holdout), len(grid)))
    for index, x, y in _source_tables(args, design, model, budget, holdout, times):
        for arm, score in enumerate((x @ weights, x[:, 0])):
            objectives[arm, index-holdout.start] += _grid_gains(score, complexity, y, q, grid) / len(times)
    chosen = []
    for tab in objectives:
        means = tab.mean(0)
        best = means.argmax()
        se = tab[:, best].std(ddof=1)/np.sqrt(len(tab)) if len(tab) > 1 else 0.
        chosen.append(float(grid[np.flatnonzero(means >= means[best]-.5*se)[-1]]))
    return dict(weights=weights.tolist(), rms=scale.tolist(), lam=chosen[0], lam_bf=chosen[1],
                partition_ridge=10., partition_fit_households=len(training),
                lambda_households=len(holdout), fit_steps=list(times))


def _decision_fit(records):
    gram = np.zeros((8, 8))
    rhs = np.zeros(8)
    for _, x, delta, unique in records:
        xx = x[unique]
        gram += xx.T @ xx / len(xx)
        rhs += xx.T @ delta[unique] / len(xx)
    scale = np.sqrt(gram.diagonal()/len(records))
    scale = np.where(scale > 1e-12, scale, 1.)
    return np.linalg.solve(gram/np.outer(scale, scale) + 10.*np.eye(8), rhs/scale)/scale


def _decision_calibration(args, design, model, budget, lock):
    n_house = 2 if args.smoke else 48
    times = (3,) if args.smoke else (15, 35, 55)
    folds = 2 if args.smoke else 8
    records = []
    for index in range(n_house):
        house = world(design, "val", index, args.smoke)
        for t in times:
            base, draws, gate, last = forecast(args, model, house.public, t, budget)
            ev = causal_evidence_matched(house.public, t, lock["hazard"], draws, gate, args.device)
            beliefs, _, psi = candidate_menu(base, ev, last, house.public.dist, lock, args.device)
            ids = [id(beliefs[name]) for name in M_BSTAR]
            unique = [k for k in range(len(ids)) if ids.index(ids[k]) == k]
            # Only the simulator receives the evaluation tape, after all candidates
            # and causal features have been fixed. Its public terminal cost is the target.
            y = target(house, t)
            coin = keyed_seed("bstar-dev-inspections", DEV_WORLD_SEED, design[0], index, t)
            episodes = replay_general_batch(
                [beliefs[M_BSTAR[k]] for k in unique], np.tile(y, (len(unique), 1)),
                house.public.dist, [coin]*len(unique), device=args.device,
                H_max=4 if args.smoke else None, return_trace=False)
            costs = {ids[k]: ep["penalized_cost"] for k, ep in zip(unique, episodes, strict=True)}
            delta = np.array([costs[key]-costs[ids[0]] for key in ids])
            records.append((index, np.stack([psi[name] for name in M_BSTAR]), delta, unique))
    grid = np.linspace(0., 1.5, 61)
    oof = np.zeros((2, n_house, len(grid)))
    for fold in range(folds):
        theta = _decision_fit([rec for rec in records if rec[0] % folds != fold])
        for index, x, delta, _ in records:
            if index % folds != fold:
                continue
            pred = x @ theta
            for arm, menu in enumerate((M_CTRL, M_BSTAR)):
                best = pred[:len(menu)].argmin()
                oof[arm, index] += np.where(pred[best] < -grid, delta[best], 0.) / len(times)
    # Larger abstention margin wins exact validation ties.
    means = oof.mean(1)
    tau = [float(grid[np.flatnonzero(curve == curve.min())[-1]]) for curve in means]
    return dict(theta=_decision_fit(records).tolist(), tau_ctrl=tau[0], tau_bstar=tau[1],
                decision_ridge=10., decision_folds=folds, decision_households=n_house,
                decision_steps=list(times), fold_by="household_index_mod_number_of_folds",
                ctrl_oof_delta=means[0].tolist(), bstar_oof_delta=means[1].tolist())


def _lock_matches(lock, identity):
    allowed = allowed_bstar_hashes()
    for key, value in identity.items():
        if key == "implementation_hash":
            if lock.get(key) not in allowed:
                return False
        elif lock.get(key) != value:
            return False
    return True


def calibrate_bstar_lock(args, design, model, draw_budget):
    """Read or atomically fit a development-only lock for these exact weights and N."""
    assert_frozen()
    if model.bstar_design_seed != (tuple(design), args.seed) or draw_budget < 2:
        raise ValueError("Requested lock and frozen checkpoint do not match")
    lock_dir = Path(args.lock_dir) if args.lock_dir else ROOT/"runs/bstar_locks"
    path = ensure_writable(lock_dir / ("smoke" if args.smoke else "formal") / FROZEN_V5_HASH
                           / "-".join(design) / f"seed{args.seed}" / f"N{draw_budget}" / "bstar-lock.json")
    identity = dict(frozen_v5_hash=FROZEN_V5_HASH, checkpoint_sha256=model.bstar_checkpoint_sha256,
                    implementation_hash=source_fingerprint(), dev_world_seed=DEV_WORLD_SEED,
                    design=list(design), seed=int(args.seed), draw_budget=int(draw_budget),
                    smoke=bool(args.smoke))
    with file_lock(path.with_suffix(".lock")):
        if path.exists():
            lock = json.loads(path.read_text())
            if not _lock_matches(lock, identity):
                raise ValueError("Stale or incompatible B* lock; use a distinct lock directory")
            return lock
        lock = dict(identity, hazard=_hazard(model))
        lock.update(_part_calibration(args, design, model, draw_budget))
        lock.update(_decision_calibration(args, design, model, draw_budget, lock))
        with atomic_path(path) as tmp:
            tmp.write_text(encode(lock) + "\n")
        return lock


def calibrate_bstar_locks(args, design, model, budgets):
    """Fit or load development-only locks for all requested budgets, sharing max-budget sampling."""
    assert_frozen()
    budgets = tuple(int(b) for b in budgets)
    if len(budgets) == 1:
        return {budgets[0]: calibrate_bstar_lock(args, design, model, budgets[0])}
    lock_dir = Path(args.lock_dir) if args.lock_dir else ROOT / "runs/bstar_locks"
    paths = {}
    identities = {}
    for b in budgets:
        p = ensure_writable(lock_dir / ("smoke" if args.smoke else "formal") / FROZEN_V5_HASH
                            / "-".join(design) / f"seed{args.seed}" / f"N{b}" / "bstar-lock.json")
        paths[b] = p
        identities[b] = dict(frozen_v5_hash=FROZEN_V5_HASH, checkpoint_sha256=model.bstar_checkpoint_sha256,
                             implementation_hash=source_fingerprint(), dev_world_seed=DEV_WORLD_SEED,
                             design=list(design), seed=int(args.seed), draw_budget=int(b),
                             smoke=bool(args.smoke))
    # Serialize multi-budget lock creation per (design, seed) via a single group lock
    group_lock = ensure_writable(lock_dir / ("smoke" if args.smoke else "formal") / FROZEN_V5_HASH
                                 / "-".join(design) / f"seed{args.seed}" / "multi-budget.lock")
    with file_lock(group_lock):
        out = {}
        missing = []
        for b in budgets:
            if paths[b].exists():
                lk = json.loads(paths[b].read_text())
                if not _lock_matches(lk, identities[b]):
                    raise ValueError("Stale or incompatible B* lock; use a distinct lock directory")
                out[b] = lk
            else:
                missing.append(b)
        if not missing:
            return out
        if args.smoke:
            for b in missing:
                out[b] = calibrate_bstar_lock(args, design, model, b)
            return out
        # Formal multi-budget pass: sample max(missing) once per (dev_house, t) since formal budgets
        # are multiples of 128 and share exact prefixes!
        max_b = max(missing)
        haz = _hazard(model)
        q = 6 if design[0] == "E1" else 12
        times = (12, 24, 36, 48) if q == 6 else (15, 35, 55)
        training = range(144)
        holdout = range(144, 192)
        _, sizes, _, complexity = _subsets(q, B_MAX)
        max_s = min(q, B_MAX)
        row_weight = np.zeros(len(sizes))
        for size in range(2, max_s + 1):
            row_weight[sizes == size] = 1.0 / ((max_s - 1) * comb(q, size))

        grams = {b: np.zeros((5, 5)) for b in missing}
        rhss = {b: np.zeros(5) for b in missing}
        masses = {b: 0.0 for b in missing}
        for index in training:
            h = world(design, "train", index, False)
            for t in times:
                biggest, bank, gate, _ = forecast(args, model, h.public, t, max_b)
                sup = h.public.support[h.public.queries[t - 1]]
                r = len(h.public.dist) - 1
                llr = None
                for b in missing:
                    draws = bank[:b]
                    base = biggest if b == max_b else base_belief(draws, sup, r)
                    ev = causal_evidence_matched(h.public, t, haz, draws, gate, args.device, precomputed_llr=llr)
                    llr = ev["llr"]
                    x = build_subset_features(q, ev)
                    y = observed_block_gains_bounded(base, h.public, t)
                    grams[b] += x.T @ (row_weight[:, None] * x)
                    rhss[b] += x.T @ (row_weight * y)
                    masses[b] += row_weight.sum()

        part_fits = {b: _bounded_fit(grams[b], rhss[b], masses[b]) for b in missing}
        grid = np.linspace(0.0, 0.05, 101)
        objectives = {b: np.zeros((2, len(holdout), len(grid))) for b in missing}
        for index in holdout:
            h = world(design, "train", index, False)
            for t in times:
                biggest, bank, gate, _ = forecast(args, model, h.public, t, max_b)
                sup = h.public.support[h.public.queries[t - 1]]
                r = len(h.public.dist) - 1
                llr = None
                for b in missing:
                    draws = bank[:b]
                    base = biggest if b == max_b else base_belief(draws, sup, r)
                    ev = causal_evidence_matched(h.public, t, haz, draws, gate, args.device, precomputed_llr=llr)
                    llr = ev["llr"]
                    x = build_subset_features(q, ev)
                    y = observed_block_gains_bounded(base, h.public, t)
                    w_b = part_fits[b][0]
                    for arm, score in enumerate((x @ w_b, x[:, 0])):
                        objectives[b][arm, index - holdout.start] += _grid_gains(score, complexity, y, q, grid) / len(times)

        partial_locks = {}
        for b in missing:
            chosen = []
            for tab in objectives[b]:
                means = tab.mean(0)
                best = means.argmax()
                se = tab[:, best].std(ddof=1) / np.sqrt(len(tab))
                chosen.append(float(grid[np.flatnonzero(means >= means[best] - 0.5 * se)[-1]]))
            w_b, sc_b = part_fits[b]
            partial_locks[b] = dict(identities[b], hazard=haz, weights=w_b.tolist(), rms=sc_b.tolist(),
                                    lam=chosen[0], lam_bf=chosen[1], partition_ridge=10.0,
                                    partition_fit_households=len(training), lambda_households=len(holdout),
                                    fit_steps=list(times))

        # Decision calibration on val[0:48] sharing max_b forecast + llr across missing budgets!
        val_times = (15, 35, 55)
        folds = 8
        records_by_b = {b: [] for b in missing}
        for index in range(48):
            house = world(design, "val", index, False)
            for t in val_times:
                biggest, bank, gate, last = forecast(args, model, house.public, t, max_b)
                sup = house.public.support[house.public.queries[t - 1]]
                r = len(house.public.dist) - 1
                y_true = target(house, t)
                coin = keyed_seed("bstar-dev-inspections", DEV_WORLD_SEED, design[0], index, t)
                llr = None
                for b in missing:
                    draws = bank[:b]
                    base = biggest if b == max_b else base_belief(draws, sup, r)
                    ev = causal_evidence_matched(house.public, t, haz, draws, gate, args.device, precomputed_llr=llr)
                    llr = ev["llr"]
                    lk = partial_locks[b]
                    beliefs, _, psi = candidate_menu(base, ev, last, house.public.dist, lk, args.device)
                    ids = [id(beliefs[name]) for name in M_BSTAR]
                    unique = [k for k in range(len(ids)) if ids.index(ids[k]) == k]
                    episodes = replay_general_batch(
                        [beliefs[M_BSTAR[k]] for k in unique], np.tile(y_true, (len(unique), 1)),
                        house.public.dist, [coin] * len(unique), device=args.device, return_trace=False)
                    costs = {ids[k]: ep["penalized_cost"] for k, ep in zip(unique, episodes, strict=True)}
                    delta = np.array([costs[key] - costs[ids[0]] for key in ids])
                    records_by_b[b].append((index, np.stack([psi[name] for name in M_BSTAR]), delta, unique))

        tgrid = np.linspace(0.0, 1.5, 61)
        for b in missing:
            recs = records_by_b[b]
            oof = np.zeros((2, 48, len(tgrid)))
            for fold in range(folds):
                theta = _decision_fit([rec for rec in recs if rec[0] % folds != fold])
                for index, x, delta, _ in recs:
                    if index % folds != fold:
                        continue
                    pred = x @ theta
                    for arm, menu in enumerate((M_CTRL, M_BSTAR)):
                        best = pred[:len(menu)].argmin()
                        oof[arm, index] += np.where(pred[best] < -tgrid, delta[best], 0.0) / len(val_times)
            means = oof.mean(1)
            tau = [float(tgrid[np.flatnonzero(curve == curve.min())[-1]]) for curve in means]
            lk = partial_locks[b]
            lk.update(theta=_decision_fit(recs).tolist(), tau_ctrl=tau[0], tau_bstar=tau[1],
                      decision_ridge=10.0, decision_folds=folds, decision_households=48,
                      decision_steps=list(val_times), fold_by="household_index_mod_number_of_folds",
                      ctrl_oof_delta=means[0].tolist(), bstar_oof_delta=means[1].tolist())
            with file_lock(paths[b].with_suffix(".lock")), atomic_path(paths[b]) as tmp:
                tmp.write_text(encode(lk) + "\n")
            out[b] = lk
        return out
