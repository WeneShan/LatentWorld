"""HOMER+ fixed-world shared-occlusion filter and planner comparison."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from bstar_io import ROOT, run_cli
import numpy as np
import torch
import v5_run_e4_homer as e4
from latentworld import v5_factorized_search as fs
from latentworld.v5_batch_replay import COST_TIE_ATOL, compact_routes
from latentworld.voi_query_planner import independent_belief
from v5_synthetic import _TreeBlock
from v5_experiment_io import SEEDS


PROBE_ARMS = ("monolithic_srf", "chow_liu_srf_projection", "analytic_product")
CLOSED_ARMS = (*PROBE_ARMS, "ecrom_hmm")
DETECTION_RATES = (.85, .70)


def _site_detection(value, q, r):
    # V5 accepts per-object vectors too. Here a length-R vector denotes a
    # per-site sensor even on a small fixture with Q == R.
    array = np.asarray(value)
    return fs._detection_grid(array[None, :] if array.shape == (r,) else array, (q, r))


def _planner_belief(belief):
    """Use the V5 vectorized scalar-tree contractions, including after conditioning."""
    if any(isinstance(b.distribution, fs.TreeDistribution) and not isinstance(b, _TreeBlock)
           for component in belief.components for b in component):
        components = [[_TreeBlock(b.indices, b.distribution)
                       if isinstance(b.distribution, fs.TreeDistribution) else b
                       for b in component] for component in belief.components]
        return fs.FactorizedBelief.mixture(belief.weights, components)
    return belief


def fixed_env_occlusion_replay(belief, truth, dist, seed, *, plan_det, plan_gate,
                              filter_det, filter_gate, env_det, env_gate, hub=None,
                              physical_site_ids=None, max_revisits=2, horizon=None,
                              return_trace=False):
    """One policy execution with independently specified planning, update and physical sensors."""
    belief = _planner_belief(belief)
    q, r = belief.shape
    pos = r if hub is None else hub
    dist = fs._physical_map(dist, pos, r)
    truth = np.asarray(truth)
    if truth.shape != (q,) or not np.issubdtype(truth.dtype, np.integer) or np.any((truth < 0) | (truth >= r)):
        raise ValueError("Invalid physical state")
    site_ids = np.arange(r) if physical_site_ids is None else np.asarray(physical_site_ids)
    if site_ids.shape != (r,) or not np.issubdtype(site_ids.dtype, np.integer) or len(np.unique(site_ids)) != r:
        raise ValueError("Expected a unique physical ID per site")
    plan_det, filter_det, env_det = (_site_detection(x, q, r) for x in (plan_det, filter_det, env_det))
    plan_gate, filter_gate, env_gate = (fs._gate_vector(x, r) for x in (plan_gate, filter_gate, env_gate))
    if not isinstance(max_revisits, (int, np.integer)) or max_revisits <= 0:
        raise ValueError("Invalid visit cap")
    horizon = r * max_revisits if horizon is None else fs._integer_limit(horizon, "horizon")
    reference = belief.marginals().copy()
    active = np.ones(q, bool)
    counts = np.zeros(r, int)
    trace = []
    travel = 0.
    first_site = None
    for step in range(horizon):
        if not active.any():
            break
        routes = compact_routes(reference, dist, pos, active, counts, horizon-step,
                                max_revisits, plan_det * plan_gate, full_map=belief.full_map)
        if not routes.shape[1]:
            break
        costs = fs.route_expected_costs(belief, routes, pos, active, dist, plan_det,
                                        fail_penalty=100., p_open_vis=plan_gate)
        pick = np.flatnonzero(costs <= costs.min() + COST_TIE_ATOL)[0]
        site = int(routes[pick, 0])
        travel += dist[pos, site]
        pos = site
        counts[site] += 1
        site_id = int(site_ids[site])
        visit = int(counts[site])
        if first_site is None:
            first_site = site_id
        opened = fs._inspection_coin(seed, site_id, visit, 0) < env_gate[site]
        hit = np.array([opened and active[j] and truth[j] == site and
                        fs._inspection_coin(seed, site_id, visit, j+1) < env_det[j, site]
                        for j in range(q)])
        if return_trace:
            # Eligibility uses the reference filter immediately before the visit.
            n_support = np.count_nonzero(active & (belief.marginals()[:, site] > 0))
            trace.append(dict(site=site, physical_site_id=site_id, visit=visit, step=step+1,
                              active=active.tolist(), detected=hit.tolist(), support_count=int(n_support)))
        _, belief = belief.condition_visit_shared_occlusion(site, hit, filter_gate[site],
                                                            filter_det, unfound=active)
        reference[active, site] *= 1 - filter_gate[site] * filter_det[active, site]
        reference[hit] = 0.
        reference[hit, site] = 1.
        active &= ~hit
        if belief is None:
            break
        reference /= reference.sum(axis=1, keepdims=True)
    visits = int(counts.sum())
    complete = not active.any()
    out = dict(found_all=complete, total_cost=float(travel + visits), travel_meters=float(travel),
               visits=visits, revisits=visits - int(np.count_nonzero(counts)), asks=0,
               first_site=first_site, penalized_cost=float(travel + visits + 100 * (not complete)),
               impossible_observation=belief is None)
    if return_trace:
        out["trace"] = trace
    return out


def posterior_probe_rows(arms, truth, trace, *, d, env_gate):
    """Teacher-force both filters on the reference action/observation history.

    Gain for an unresolved, undetected peer compares its full updated probability
    to its own-miss posterior under the same pre-visit belief.
    """
    truth = np.asarray(truth)
    env_gate = np.asarray(env_gate)
    for arm in PROBE_ARMS:
        for filt in ("exact_shared_filter", "matched_indep_filter"):
            posterior = _planner_belief(arms[arm])
            exact = filt == "exact_shared_filter"
            gates = env_gate if exact else np.ones_like(env_gate)
            detect = np.broadcast_to(d if exact else d*env_gate, posterior.shape)
            for event in trace:
                site = event["site"]
                hit = np.asarray(event["detected"], dtype=bool)
                active = np.asarray(event["active"], dtype=bool)
                prior = posterior
                _, posterior = prior.condition_visit_shared_occlusion(site, hit, gates[site],
                                                                       detect, unfound=active)
                if posterior is None:
                    raise ValueError("Positive physical observation has zero filter probability")
                if env_gate[site] == 1 or event["support_count"] < 2:
                    continue
                peers = np.flatnonzero(active & ~hit)
                gain = None
                if len(peers):
                    before = prior.marginals()
                    effective = gates[site] * detect[peers, site]
                    own = before[peers, truth[peers]] * (1-effective*(truth[peers] == site))
                    own /= 1-effective*before[peers, site]
                    full = posterior.marginals()[peers, truth[peers]]
                    gain = float(np.mean(np.log(full) - np.log(own)))
                scores = posterior.forecast_scores(truth)
                yield dict(arm=arm, filter=filt, visit_step=event["step"],
                           physical_site_id=event["physical_site_id"], visit_ordinal=event["visit"],
                           detected=event["detected"], active=event["active"],
                           reference_support_count=event["support_count"], eligible_peers=len(peers),
                           posterior_nll=scores["joint_nll"], posterior_brier=scores["joint_brier"],
                           unseen_peer_gain=gain)


def configure(parser):
    parser.add_argument("--homer-root", type=Path, default=ROOT.parent/"datasets"/"HOMER_PLUS")
    parser.add_argument("--native-cache", type=Path, default=e4.native.DEFAULT_CACHE_DIR)
    parser.add_argument("--bbox", type=Path, default=ROOT/"assets/virtualhome/vh_custom_scene2_3d_bboxes.json")
    parser.add_argument("--folds-dir", type=Path, default=ROOT/"results/2026-12-06_v5_e4_homer/folds")
    parser.add_argument("--fold-mode", choices=("within", "loho", "all"), default="all")
    parser.add_argument("--held-out", choices=e4.HOUSES)


def _fold_model(data, cfg, args, mode, holdout):
    fold_seed = args.seed * 79 + 7 * e4.HOUSES.index(holdout) + int(mode == "loho")
    prefix = f"{mode}-{holdout}-{fold_seed}-"
    paths = sorted(args.folds_dir.glob(prefix + "*.pt"))
    if len(paths) != 1:
        raise ValueError(f"Expected one immutable checkpoint for {prefix}, found {len(paths)}")
    path, = paths
    identity = path.stem[len(prefix):]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != identity or len(identity) != 64:
        raise ValueError("Invalid source fold identity")
    model = e4.new_srf(data, cfg, args.device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), hashlib.sha256(path.read_bytes()).hexdigest()


def _stationarity(rec, t, query, physical_objects):
    """Counts on all adjacent known frames of the query's objects, plus its target instant."""
    series = rec[:, query]
    known = (series[1:] >= 0) & (series[:-1] >= 0)
    equal = (series[1:] == series[:-1]) & known
    return [dict(object_id=int(obj), adjacent_equal=int(equal[:, j].sum()),
                 adjacent_known=int(known[:, j].sum()), target_equal=int(equal[t-1, j]),
                 target_known=int(known[t-1, j])) for j, obj in enumerate(physical_objects)]


def _episode_arms(base, hmm_base, sites):
    base = e4.restricted(base, sites)
    q = base.product.shape[0]
    singles = tuple((i,) for i in range(q))
    return dict(monolithic_srf=fs.project_belief(base, (tuple(range(q)),)),
                chow_liu_srf_projection=fs.chow_liu_tree(base),
                analytic_product=fs.project_belief(base, singles),
                ecrom_hmm=fs.project_belief(e4.restricted(hmm_base, sites), singles))


def _episode_rows(data, layout, model, hmm, maps, cfg, args, mode, holdout, day, observed, sha):
    tag = 101 + e4.HOUSES.index(holdout)
    j = 0  # One preregistered seed-specific query per fold and household-day.
    _, t, query = e4.query_ref(data["num_objects"], day, j, args.seed+2026,
                               len(observed["history"]), cfg.q, tag)
    ep_seed = int(np.random.SeedSequence([args.seed, tag, day, j]).generate_state(1)[0])
    physical_objects = [layout.node_ids[layout.obj_indices[i]] for i in data["objects"][query]]
    common = dict(mode=mode, household=holdout, day=day, episode=j, query_step=t,
                  query=physical_objects, checkpoint_sha256=sha, episode_seed=ep_seed)
    key = f"{mode}/{holdout}/{day}/{j}"
    yield dict(common, experiment="stationarity", row_id=key+"/stationarity",
               counts=_stationarity(observed["rec"], t, query, physical_objects))
    base, _, _ = e4.forecast(model, data, observed["history"], t, query, cfg, ep_seed, args.device)
    probabilities = hmm.physical_marginals(observed["history"], query, t, window=cfg.window)
    support = np.broadcast_to(np.arange(probabilities.shape[1]), probabilities.shape)
    hmm_base = independent_belief(probabilities, support, np.ones_like(support, bool), probabilities.shape[1])
    truth = observed["rec"][t, query]
    if np.any(truth < 0):
        raise ValueError("Missing physical target in the query")
    for geom, (sites, dist, hub) in maps.items():
        geom_key = f"{key}/{geom}"
        covered = bool(np.isin(truth, sites).all())
        cell = dict(common, geometry=geom)
        yield dict(cell, experiment="coverage", row_id=geom_key+"/coverage", eligible=covered)
        if not covered:
            continue
        physical_ids = np.asarray(layout.rec_ids)[sites]
        remap = np.full(data["num_receptacles"], -1)
        remap[sites] = np.arange(len(sites))
        y = remap[truth]
        arms = _episode_arms(base, hmm_base, sites)
        gates = np.where(np.isin(physical_ids, e4.SHARED_SITE_IDS), .85, 1.)
        plain = np.ones_like(gates)
        for d in DETECTION_RATES:
            kw = dict(hub=hub, physical_site_ids=physical_ids, env_det=d, env_gate=gates,
                      horizon=3 if args.smoke else 2*len(sites))
            sensor_key = f"{geom_key}/d{d:.2f}"
            for arm, belief in arms.items():
                for plan_shared, filter_shared in product((True, False), repeat=2):
                    reference = arm == "analytic_product" and plan_shared and filter_shared
                    out = fixed_env_occlusion_replay(
                        belief, y, dist, ep_seed, plan_det=d if plan_shared else d*gates,
                        plan_gate=gates if plan_shared else plain, filter_det=d if filter_shared else d*gates,
                        filter_gate=gates if filter_shared else plain, return_trace=reference, **kw)
                    trail = out.pop("trace", ())
                    if reference:
                        out["reference_probe_steps"] = [event["step"] for event in trail
                                                        if gates[event["site"]] < 1 and event["support_count"] >= 2]
                    yield dict(cell, arm=arm, experiment="closed_loop", d=d,
                               planner_shared=plan_shared, filter_shared=filter_shared,
                               row_id=f"{sensor_key}/{arm}/p{int(plan_shared)}f{int(filter_shared)}", **out)
                    if reference:
                        for probe in posterior_probe_rows(arms, y, trail, d=d, env_gate=gates):
                            yield dict(cell, experiment="posterior_probe", d=d,
                                       row_id=f"{sensor_key}/probe/{probe['visit_step']}/{probe['arm']}/{probe['filter']}",
                                       **probe)


def worker(args):
    layout = e4.native.NativeLayout.from_common(json.loads((args.homer_root/"common_data.json").read_text()))
    modes = ("within", "loho") if args.fold_mode == "all" else (args.fold_mode,)
    holdouts = (args.held_out,) if args.held_out else (e4.HOUSES[:1] if args.smoke else e4.HOUSES)
    days = (60,) if args.smoke else range(10)
    part = "train" if args.smoke else "test"
    cfg = SimpleNamespace(q=2 if args.smoke else 6, samples=16 if args.smoke else 1024, width=96, window=48)
    for house in e4.HOUSES:
        source = args.homer_root/house/"processed_seqLM_coarse/common_data.json"
        if e4.native.NativeLayout.from_common(json.loads(source.read_text())) != layout:
            raise ValueError("HOMER+ canonical inventories differ")
    counter = 0
    for mode, holdout in product(modes, holdouts):
        work = [day for i, day in enumerate(days) if (counter+i) % args.num_shards == args.shard_idx]
        counter += len(days)
        if not work:
            continue
        sources = (holdout,) if mode == "within" else tuple(h for h in e4.HOUSES if h != holdout)
        data, train = e4.source_training(args.homer_root, sources, range(55), layout, args.native_cache)
        # ECROM uses only source-day physical trajectories for its train-only transition estimator.
        data["splits"] = {"train": {"rec": np.stack([x["parent_rec"][:, data["objects"]] for x in train])}}
        del train
        model, sha = _fold_model(data, cfg, args, mode, holdout)
        hmm = e4.native.ECROMHMMFilter(data, clock_blind=True, dock_gap=18)
        maps = e4.geometries(data, args.bbox)
        for day in work:
            native_day = e4.native_day(args.homer_root, holdout, part, day, layout, args.native_cache)
            observed = e4.public_day(data, native_day, holdout, part, day)
            yield from _episode_rows(data, layout, model, hmm, maps, cfg, args, mode, holdout, day, observed, sha)


def _paired_summary(values):
    """Within episode, then within household-day, then equally across routines."""
    if not values:
        return dict(episodes=0, household_days=0, mean=None, ci95=None, paired_episode_mean=None)
    by_day = defaultdict(list)
    for (house, day, seed, episode), value in values.items():
        by_day[house, day].append(value)
    by_house = defaultdict(list)
    for (house, day), rows in sorted(by_day.items()):
        by_house[house].append(float(np.mean(rows)))
    rng = np.random.default_rng(5001)
    replicas = np.zeros(10000)
    house_means = {}
    for house, days in sorted(by_house.items()):
        days = np.asarray(days)
        house_means[house] = float(days.mean())
        indices = rng.integers(len(days), size=(len(replicas), len(days)))
        replicas += days[indices].mean(1)/len(by_house)
    return dict(episodes=len(values), household_days=len(by_day), mean=float(np.mean(list(house_means.values()))),
                ci95=np.quantile(replicas, [.025, .975]).tolist(), household_means=house_means,
                paired_episode_mean=float(np.mean(list(values.values()))))


def _closed_summary(episodes):
    # Cell order is (plan_shared, filter_shared). Differences always run shared minus independent.
    contrasts = {
        "filter_given_shared_plan": {(True, True): 1, (True, False): -1},
        "filter_given_independent_plan": {(False, True): 1, (False, False): -1},
        "plan_given_shared_filter": {(True, True): 1, (False, True): -1},
        "plan_given_independent_filter": {(True, False): 1, (False, False): -1},
        "joint_shared_minus_independent": {(True, True): 1, (False, False): -1},
        "interaction": {(True, True): 1, (True, False): -1, (False, True): -1, (False, False): 1},
    }
    designs = set(product((True, False), repeat=2))
    if any(set(cells) != designs for cells in episodes.values()):
        raise ValueError("Incomplete E4 planner/filter factorial")
    metrics = ("penalized_cost", "travel_meters", "visits", "revisits", "found_all", "total_cost")
    levels = {}
    for plan_shared, filt_shared in sorted(designs):
        name = f"plan_{int(plan_shared)}_filter_{int(filt_shared)}"
        levels[name] = {metric: _paired_summary({key: x[plan_shared, filt_shared][metric]
                                                 for key, x in episodes.items()}) for metric in metrics}
    delta = {}
    for name, weights in contrasts.items():
        delta[name] = {metric: _paired_summary({
            key: sum(w * cells[tag][metric] for tag, w in weights.items())
            for key, cells in episodes.items()}) for metric in metrics}
    return dict(cells=levels, paired_contrasts=delta)


def _probe_summary(visits):
    output = {}
    metrics = ("posterior_nll", "posterior_brier", "unseen_peer_gain")
    filters = {"exact_shared_filter", "matched_indep_filter"}
    for metric in metrics:
        by_episode = defaultdict(list)
        by_filter = {label: defaultdict(list) for label in filters}
        n = 0
        for (house, day, seed, episode, step), pair in visits.items():
            if set(pair) != filters:
                raise ValueError("Unpaired E4 posterior diagnostics")
            shared = pair["exact_shared_filter"]
            matched = pair["matched_indep_filter"]
            for key in ("physical_site_id", "detected", "active", "eligible_peers"):
                if shared[key] != matched[key]:
                    raise ValueError("Reference observations differ between filters")
            if shared[metric] is None and matched[metric] is None:
                continue
            ep = (house, day, seed, episode)
            by_episode[ep].append(shared[metric] - matched[metric])
            for label, row in pair.items():
                by_filter[label][ep].append(row[metric])
            n += 1
        def summarize(group):
            return _paired_summary({k: np.mean(v) for k, v in group.items()})
        output[metric] = dict(eligible_visits=n, shared_minus_matched=summarize(by_episode),
                              **{label: summarize(group) for label, group in by_filter.items()})
    return output


def _ratio(equal, known):
    return dict(unchanged=int(equal), known_adjacent=int(known), rate=float(equal/known) if known else None)


def _check_panel(args, units, geometry_units, closed, probes):
    """Detect missing whole cells as well as partially written factorials or probe pairs."""
    if args is not None:
        seeds = (args.seed,) if args.seed is not None else ((41,) if args.smoke else SEEDS)
        modes = ("within", "loho") if args.fold_mode == "all" else (args.fold_mode,)
        houses = (args.held_out,) if args.held_out else (e4.HOUSES[:1] if args.smoke else e4.HOUSES)
        days = (60,) if args.smoke else range(10)
        expected = set(product(modes, houses, days, seeds, (0,)))
        if units != expected:
            raise ValueError("Incomplete prespecified E4 household-day/seed panel")
    expected_groups = set()
    expected_probes = set()
    for mode in {unit[0] for unit in units}:
        scheduled = {unit[1:] for unit in units if unit[0] == mode}
        if geometry_units[mode, "topological_covered"] != geometry_units[mode, "euclidean_xyz_covered"]:
            raise ValueError("Covered geometries disagree on eligibility")
        for geom in e4.GEOMETRIES:
            decisions = geometry_units[mode, geom]
            if decisions.keys() != scheduled or (geom == "topological_31" and not all(decisions.values())):
                raise ValueError("Missing geometry eligibility or incomplete full-map coverage")
            eligible = {k for k, valid in decisions.items() if valid}
            for d in DETECTION_RATES:
                ref_visits = set()
                for arm in CLOSED_ARMS:
                    group = (mode, geom, d, arm)
                    if eligible:
                        expected_groups.add(group)
                    entries = closed.get(group, {})
                    if entries.keys() != eligible:
                        raise ValueError("Incomplete E4 closed-loop episode matrix")
                    if arm == "analytic_product":
                        for ep, records in entries.items():
                            reference = records.get((True, True))
                            if reference is None:
                                raise ValueError("Missing shared Product reference trajectory")
                            ref_visits.update((*ep, step) for step in reference["reference_probe_steps"])
                for arm in PROBE_ARMS:
                    group = (mode, geom, d, arm)
                    if ref_visits:
                        expected_probes.add(group)
                    if probes.get(group, {}).keys() != ref_visits:
                        raise ValueError("Incomplete E4 common-trajectory probe matrix")
    if closed.keys() != expected_groups or probes.keys() != expected_probes:
        raise ValueError("Unexpected E4 study cell")


def report(rows, args=None):
    geometry_units = defaultdict(dict)
    units = set()
    folds = {}
    probes = defaultdict(lambda: defaultdict(dict))
    closed = defaultdict(lambda: defaultdict(dict))
    # Frame-to-frame rates are geometry-, sensor-, filter- and representation-independent.
    unique_counts = defaultdict(dict)
    repeated_counts = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for row in rows:
        mode, house, day, seed, episode = (row[k] for k in ("mode", "household", "day", "seed", "episode"))
        fold = f"{mode}/{house}/seed{seed}"
        if folds.setdefault(fold, row["checkpoint_sha256"]) != row["checkpoint_sha256"]:
            raise ValueError("Inconsistent E4 fold provenance")
        key = (house, day, seed, episode)
        kind = row["experiment"]
        if kind == "stationarity":
            if (mode, *key) in units:
                raise ValueError("Duplicate E4 stationarity unit")
            units.add((mode, *key))
            for obj in row["counts"]:
                n, d = obj["adjacent_equal"], obj["adjacent_known"]
                object_day = (house, day, obj["object_id"])
                if unique_counts[mode].setdefault(object_day, (n, d)) != (n, d):
                    raise ValueError("Inconsistent E4 physical stationarity counts")
                repeated_counts[mode] += (n, d, obj["target_equal"], obj["target_known"])
        elif kind == "coverage":
            panel = geometry_units[mode, row["geometry"]]
            if key in panel:
                raise ValueError("Duplicate E4 geometry unit")
            panel[key] = row["eligible"]
        elif kind in ("posterior_probe", "closed_loop"):
            group = (mode, row["geometry"], row["d"], row["arm"])
            if kind == "closed_loop":
                records, variant = closed[group][key], (row["planner_shared"], row["filter_shared"])
            else:
                records, variant = probes[group][(*key, row["visit_step"])], row["filter"]
            if variant in records:
                raise ValueError("Duplicate E4 policy evaluation")
            records[variant] = row
        else:
            raise ValueError(f"Unexpected E4 record {kind}")
    _check_panel(args, units, geometry_units, closed, probes)
    coverage = defaultdict(lambda: [0, 0])
    for (mode, geom), panel in geometry_units.items():
        for (house, day, seed, episode), valid in panel.items():
            counts = coverage[mode, geom, seed]
            counts[0] += int(valid)
            counts[1] += 1
    fields = ("mode", "geometry", "conditional_detection", "arm")
    stationarity = {}
    for mode, (n, d, target_n, target_d) in sorted(repeated_counts.items()):
        unique_n, unique_d = np.sum(list(unique_counts[mode].values()), axis=0)
        stationarity[mode] = dict(unique_queried_object_days=len(unique_counts[mode]),
                                  all_adjacent_unique_queried_object_days=_ratio(unique_n, unique_d),
                                  all_adjacent_query_weighted=_ratio(n, d),
                                  target_frame_vs_previous=_ratio(target_n, target_d))
    probe_tables = []
    for group in sorted(closed):
        if group[-1] in PROBE_ARMS:
            probe_tables.append(dict(zip(fields, group), **_probe_summary(probes.get(group, {}))))
    return dict(checkpoints=folds, bootstrap_seed=5001, bootstrap_replicates=10000,
                cluster="paired episode and seed, averaged within day, resampled days within routine, macro across routines",
                sensor=dict(shared_physical_site_ids=list(e4.SHARED_SITE_IDS), shared_open_probability=.85,
                            other_open_probability=1., conditional_detection=list(DETECTION_RATES),
                            matched_cabinet_rates=[.85*d for d in DETECTION_RATES]),
                coverage_per_seed=[dict(mode=mode, geometry=geom, seed=seed, eligible=n, total=total)
                                   for (mode, geom, seed), (n, total) in sorted(coverage.items())],
                stationarity=stationarity, posterior_probe=probe_tables,
                closed_loop=[dict(zip(fields, group), **_closed_summary(cells))
                             for group, cells in sorted(closed.items())])


if __name__ == "__main__":
    run_cli("e4_occlusion", worker, configure=configure, report=report)
