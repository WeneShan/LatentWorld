"""Replan on physical maps with scaled hub edges and compare paired closed-loop policies."""

import numpy as np

from .b2_stage2_replay import ENTROPY_GRID, VOI_GRID
from .voi_query_planner import run_policy_sweep

SCALES = (.5, .75, 1., 1.25, 1.5)
PRICES = (1, 6)
TARGET_RATES = (.25, .5)
GRIDS = {"voi": VOI_GRID["room_travel"], "entropy": ENTROPY_GRID}
COMPONENTS = ("total_cost", "travel_meters", "visits", "asks", "ask_cost")


def _apsp_with_hub(graph, centers, scale):
    matrix = graph.copy()
    matrix[centers, -1] = matrix[-1, centers] = 3.5 * scale
    for k in range(len(matrix)):
        matrix = np.minimum(matrix, matrix[:, k, None] + matrix[None, k, :])
    return matrix


def _b2_graph(public):
    from .b2_blind_interactive import _topology, cost_maps

    if isinstance(public, dict) and "context" in public:
        _, rooms = _topology(public)
        _, room = np.unique(rooms, return_inverse=True)
        base = cost_maps(public)["room_travel"]
    else:
        base = np.asarray(public["room_travel"] if isinstance(public, dict) else public)
        if base.shape != (25,25):
            raise ValueError("Expected a frozen B2 24-site room map including the hub")
        # In the frozen tree only sites in the same room are exactly 3.5 apart.
        _, room = np.unique(base[:24,:24] <= 3.5, axis=0, return_inverse=True)
    if not np.array_equal(np.bincount(room), [6]*4):
        raise ValueError("Expected four B2 rooms with six physical sites each")
    centers = np.arange(24,28)
    graph = np.full((29,29), np.inf)
    np.fill_diagonal(graph, 0.)
    sites = np.arange(24)
    graph[sites, centers[room]] = graph[centers[room], sites] = 1.75
    return graph, centers, np.r_[sites,28], base


def _homer_graph(public):
    if "floorplan" in public:
        public = public["floorplan"]
    base = np.asarray(public["dist"])
    r, hub = int(public["num_receptacles"]), int(public["hub_idx"])
    centers = np.arange(r, hub)
    if hub != len(base)-1 or base.shape != (hub+1,hub+1):
        raise ValueError("Invalid HOMER floorplan dimensions")
    labels = public["rec_labels"][r:hub]
    if len(labels) != len(centers) or any(not name.startswith("center@") for name in labels):
        raise ValueError("Missing ordered HOMER room-center labels")
    rooms = np.asarray(public["rec_rooms"])
    graph = np.full(base.shape, np.inf)
    np.fill_diagonal(graph, 0.)
    covered = np.zeros(r, dtype=bool)
    for center, label in zip(centers, labels):
        inside = np.r_[np.flatnonzero(rooms == label.removeprefix("center@")), center]
        covered[inside[:-1]] = True
        # Every room attaches to the hallway only through its center. Its internal
        # metric closure is therefore identical at every scale. Keeping precisely
        # that subgraph retains CLOSE shortcuts and zero-length floor edges; an
        # old shortest-path distance between different rooms is never a direct edge.
        graph[np.ix_(inside,inside)] = base[np.ix_(inside,inside)]
    if rooms.shape != (r,) or not covered.all():
        raise ValueError("Every physical site needs its original HOMER room center")
    return graph, centers, np.arange(hub+1), base


def scaled_distances(benchmark, floorplan_or_tape):
    """Replace only hub-to-room edges and recompute shortest paths for every scale."""
    if benchmark == "b2":
        graph, centers, keep, original = _b2_graph(floorplan_or_tape)
    elif benchmark == "homer":
        graph, centers, keep, original = _homer_graph(floorplan_or_tape)
    else:
        raise ValueError("benchmark must be b2 or homer")
    maps = {s: _apsp_with_hub(graph, centers, s)[np.ix_(keep,keep)] for s in SCALES}
    if not np.array_equal(maps[1.], original):
        raise ValueError("Rebuilt unscaled distance matrix differs from the frozen source")
    return maps


def _grid_policies():
    return {(rule,i): (rule,0.,tau) for rule, grid in GRIDS.items() for i,tau in enumerate(grid)}


def validation_replay(joint, truth, dist):
    """For each locked-grid candidate return [asks, physical cost] at nominal scale."""
    runs = run_policy_sweep(joint,truth,dist,len(dist)-1,policies=_grid_policies())
    return {rule: [[runs[rule,i]["asks"], runs[rule,i]["total_cost"]] for i in range(len(grid))]
            for rule,grid in GRIDS.items()}


def fit_thresholds(rows, *, locked_c6=None):
    """Minimize validation physical cost + fee times asks; ties take the larger threshold."""
    rows = list(rows)
    if not rows:
        raise ValueError("A validation lock requires at least one episode")
    lock = {}
    for rule, grid in GRIDS.items():
        data = np.asarray([row[rule] for row in rows])
        if (data.shape != (len(rows),len(grid),2) or not np.isfinite(data).all()
                or not np.isin(data[:,:,0], [0,1]).all() or (data[:,:,1] < 0).any()):
            raise ValueError("Invalid validation grid outcomes")
        lock[rule] = {}
        for price in PRICES:
            if price == 6 and locked_c6 is not None:
                threshold = locked_c6[rule]
                if threshold not in grid:
                    raise ValueError("Archived Stage 2 lock falls outside its prespecified grid")
            else:
                loss = (data[:,:,1] + price * data[:,:,0]).mean(axis=0)
                index = len(grid)-1-np.argmin(loss[::-1])
                threshold = grid[index]
            lock[rule][str(price)] = threshold
    return lock


def _physical(row, truth, price=0.):
    if not row["found_all"]:
        raise RuntimeError("Physical retrieval failed to finish")
    first_site = int(next(step["pos"] for step in row["trace"] if step["action"] == "visit"))
    out = {key:row[key] for key in ("travel_meters","visits","asks","found_all","ask_object",
                                    "ask_visit","ask_answer","ask_voi","ask_entropy")}
    out.update(first_site=first_site, first_hit=bool(np.any(truth == first_site)),
               total_cost=row["travel_meters"]+row["visits"]+price*row["asks"])
    return out


def sensitivity_replay(joint, shuffled, truth, maps, thresholds, *, old_entropy_c6=None):
    """Replay each scale on identical frozen beliefs; fee only enters an arm's locked trigger/cost."""
    if set(maps) != set(SCALES):
        raise ValueError("Stage 3 requires all prespecified map scales")
    truth = np.asarray(truth)
    policies = _grid_policies()
    policies["no_ask"] = ("none",0.,0.)
    # The price paid does not alter navigation conditional on a threshold. Replay
    # each unique rule/threshold once and reprice its physical trajectory below.
    indices = {rule: {tau:(rule,i) for i,tau in enumerate(grid)} for rule,grid in GRIDS.items()}
    for rule, grid in GRIDS.items():
        if any(thresholds[rule][str(price)] not in grid for price in PRICES):
            raise ValueError("Expected a validation-locked threshold in the prespecified grid")
    if old_entropy_c6 is not None and old_entropy_c6 not in indices["entropy"]:
        if not np.isfinite(old_entropy_c6):
            raise ValueError("Invalid archived HOMER entropy threshold")
        indices["entropy"][old_entropy_c6] = "old_entropy"
        policies["old_entropy"] = ("entropy",0.,old_entropy_c6)
    out = {}
    for s in SCALES:
        dist = maps[s]
        hub = len(dist)-1
        runs = run_policy_sweep(joint,truth,dist,hub,policies=policies,return_trace=True)
        control = run_policy_sweep(shuffled,truth,dist,hub,policies={"no_ask":policies["no_ask"]},
                                   return_trace=True)["no_ask"]
        panel = dict(no_ask=dict(joint=_physical(runs["no_ask"],truth), shuffled=_physical(control,truth)),
                     prices={}, grid={})
        for rule, grid in GRIDS.items():
            panel["grid"][rule] = [[runs[rule,i]["asks"],runs[rule,i]["travel_meters"]] for i in range(len(grid))]
        for price in PRICES:
            arms = {}
            for rule in GRIDS:
                tau = thresholds[rule][str(price)]
                arms[rule] = _physical(runs[indices[rule][tau]],truth,price)
            if price == 6:
                arms["raw_voi"] = _physical(runs[indices["voi"][6]],truth,6)
                if old_entropy_c6 is not None:
                    arms["old_entropy"] = _physical(runs[indices["entropy"][old_entropy_c6]],truth,6)
            panel["prices"][str(price)] = arms
        out[str(s)] = panel
    return {"scales":out}


def _interpolated(curves, target):
    """Mix adjacent fixed-order policies for each resampled curve independently."""
    rates, walks = curves[:, :, 0], curves[:, :, 1]
    if (not np.isfinite(curves).all() or (np.diff(rates, axis=1) > 1e-12).any()
            or (rates < -1e-12).any() or (rates > 1 + 1e-12).any()):
        raise ValueError("Rates must decrease along the fixed threshold grid")
    rows = np.arange(len(curves))
    exact = np.isclose(rates, target, atol=1e-12, rtol=0)
    has_exact = exact.any(axis=1)
    right = np.argmax((rates < target) | exact, axis=1)
    left = np.maximum(0, right - 1)
    high, low = rates[rows, left], rates[rows, right]
    fraction = np.divide(high - target, high - low, out=np.zeros_like(high), where=high > low)
    result = walks[rows, left] + fraction * (walks[rows, right] - walks[rows, left])
    result[has_exact] = walks[rows[has_exact], exact[has_exact].argmax(axis=1)]
    in_range = (rates[:, 0] >= target) & (rates[:, -1] <= target)
    return np.where(has_exact | in_range, result, np.nan)


def interpolate_walk(curve, target):
    """Return None outside rate support. On an exact plateau take its first threshold."""
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 2 or curve.shape[1] != 2 or not len(curve) or not 0 <= target <= 1:
        raise ValueError("Expected a nonempty [threshold,(rate,walk)] curve and valid target rate")
    value = _interpolated(curve[None, :, :], target)[0]
    return float(value) if np.isfinite(value) else None


def _metrics(outcome, price):
    meters, visits, asks = (outcome[k] for k in ("travel_meters", "visits", "asks"))
    charge = asks * price
    cost = outcome["total_cost"]
    if (not outcome["found_all"] or asks not in (0, 1) or visits < 1 or meters < 0
            or not np.isfinite((meters, visits, cost)).all() or abs(cost - meters - visits - charge) > 1e-9):
        raise ValueError("Inconsistent physical trajectory or paid cost")
    return (cost, meters, visits, asks, charge)


def _ci(values):
    point, boot = values[0], values[1:]
    valid = boot[np.isfinite(boot)]
    interval = np.quantile(valid, [.025, .975]).tolist() if len(valid) and np.isfinite(point) else None
    return dict(mean=float(point) if np.isfinite(point) else None, ci95=interval, valid_reps=len(valid))


def _components(matrix):
    return {name: _ci(matrix[:, j]) for j, name in enumerate(COMPONENTS)}


def _weights(strata, replications, seed):
    """Row zero gives the point estimate. All later rows resample paired clusters."""
    rng = np.random.default_rng(seed)
    keys = list(strata)
    weights = np.zeros((1 + replications, len(keys)), dtype=float)
    weights[0] = 1.
    for group in sorted(set(strata.values())):
        cols = [i for i, key in enumerate(keys) if strata[key] == group]
        weights[1:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1. / len(cols)), size=replications)
    return weights / len(keys)


def summarize(rows, benchmark, *, replications=10000, seed=20261205):
    """Average within cluster and share stratified cluster draws across every threshold, arm and scale."""
    if benchmark not in ("homer", "b2") or replications <= 0:
        raise ValueError("Expected homer or b2 and positive replications")
    names = [("no_ask", "joint"), ("no_ask", "shuffled"), ("1", "voi"), ("1", "entropy"),
             ("6", "voi"), ("6", "entropy"), ("6", "raw_voi")]
    if benchmark == "homer":
        names.append(("6", "old_entropy"))
    means, curves, counts, strata = {}, {}, {}, {}
    total = 0
    for row in rows:
        house = row["house"]
        cluster = house if benchmark == "b2" else (house, row["day"])
        stratum = row["family"] if benchmark == "b2" else house
        if cluster in strata and strata[cluster] != stratum:
            raise ValueError("Cluster changes stratum")
        scores = np.empty((len(SCALES), len(names), len(COMPONENTS)))
        operating = np.empty((len(SCALES), len(GRIDS), len(ENTROPY_GRID), 2))
        for k, s in enumerate(SCALES):
            panel = row["scales"][str(s)]
            for i, (cell, rule) in enumerate(names):
                if cell == "no_ask":
                    scores[k, i] = _metrics(panel[cell][rule], 0)
                else:
                    scores[k, i] = _metrics(panel["prices"][cell][rule], int(cell))
            for j, rule in enumerate(GRIDS):
                curve = np.asarray(panel["grid"][rule])
                if (curve.shape != (len(GRIDS[rule]), 2) or not np.isin(curve[:, 0], [0, 1]).all()
                        or np.any(curve[:, 1] < 0) or not np.isfinite(curve).all()
                        or (np.diff(curve[:, 0]) > 0).any()):
                    raise ValueError("Invalid physical threshold curve or non-nested ask triggers")
                operating[k, j] = curve
        if cluster not in counts:
            counts[cluster] = 0
            strata[cluster] = stratum
            means[cluster] = np.zeros_like(scores)
            curves[cluster] = np.zeros_like(operating)
        means[cluster] += scores
        curves[cluster] += operating
        counts[cluster] += 1
        total += 1
    if not counts:
        raise ValueError("No held-out records")
    ordered = sorted(counts)
    strata = {c: strata[c] for c in ordered}
    m = np.stack([means[c] / counts[c] for c in ordered])
    g = np.stack([curves[c] / counts[c] for c in ordered])
    weights = _weights(strata, replications, seed)
    out = dict(clusters=len(ordered), episodes=total, replications=replications,
               strata={str(v): sum(s == v for s in strata.values()) for v in sorted(set(strata.values()))},
               scales={})
    for k, s in enumerate(SCALES):
        batch = (weights @ m[:, k].reshape(len(ordered), -1)).reshape(-1, len(names), len(COMPONENTS))
        joint, shuffled = batch[:, 0], batch[:, 1]
        panel = dict(G_nav=_ci(shuffled[:, 0] - joint[:, 0]),
                     no_ask=dict(joint=_components(joint), shuffled=_components(shuffled)),
                     prices={}, matched_rate={})
        for c in map(str, PRICES):
            arms = {rule: batch[:, i] for i, (cell, rule) in enumerate(names) if cell == c}
            price = dict(policies={rule: _components(x) for rule, x in arms.items()},
                         no_ask_minus_paid={rule: _components(joint - x) for rule, x in arms.items()},
                         entropy_minus_voi=_components(arms["entropy"] - arms["voi"]))
            for rule in ("raw_voi", "old_entropy"):
                if rule in arms:
                    price[rule + "_minus_voi"] = _components(arms[rule] - arms["voi"])
            panel["prices"][c] = price
        both = (weights @ g[:, k].reshape(len(ordered), -1)).reshape(-1, 2, len(ENTROPY_GRID), 2)
        for target in TARGET_RATES:
            voi, entropy = (_interpolated(both[:, j], target) for j in (0, 1))
            paired = np.isfinite(voi) & np.isfinite(entropy)
            voi, entropy = np.where(paired, voi, np.nan), np.where(paired, entropy, np.nan)
            panel["matched_rate"][str(target)] = dict(voi_walk=_ci(voi), entropy_walk=_ci(entropy),
                                                      entropy_minus_voi_walk=_ci(entropy - voi))
        out["scales"][str(s)] = panel
    return out
