"""E4. Native closed-door HOMER+ forecasts, imperfect retrieval and household transfer."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/".deps/discrete_flow")]

from latentworld import homer_stage1 as native
from latentworld.homer_closed_loop import homer_srf_objective, make_homer_batch, sample_homer_srf
from latentworld.v5_factorized_search import (
    _inspection_coin, chow_liu_tree, decision_aligned_selector, fit_selector_weights,
    project_belief,
)
from latentworld.voi_query_planner import Belief, condition, independent_belief, init_belief
from v5_experiment_io import atomic_path, encode, file_lock, run_cli
from v5_synthetic import panel_for, scalar_replay
from latentworld.v5_batch_replay import LIBRARY_VERSION

HOUSES = ("HouseholdA", "HouseholdB", "HouseholdC")
GEOMETRIES = ("topological_31", "topological_covered", "euclidean_xyz_covered")
SENSORS = ("perfect", "independent_085", "independent_070", "shared_open", "matched_independent",
           "shared_open_070", "matched_independent_070")
ARMS = ("analytic_product", "learned_factorized", "chow_liu_longitudinal", "chow_liu_srf_projection", "ecrom_hmm", "monolithic_srf")
SHARED_SITE_IDS = (17, 117)  # Public bathroom cabinet and kitchen cupboard in the shared scene.
SELECTOR_GRID = [np.array(w)/4. for w in product(range(5), repeat=4) if sum(w) == 4]


def native_day(root, house, part, day, layout, cache):
    """Read an aligned source-day cache only if its raw-file fingerprint agrees."""
    location = root / house
    name = f"{day:03}"
    raw = location / f"routines_{part}" / f"{name}.json"
    pt = location / "processed_seqLM_coarse" / part / f"{name}.pt"
    key = native._day_key(raw, pt, layout)
    if cache is not None:
        existing = cache / f"day-{key}.npz"
        if existing.is_file():
            with np.load(existing, allow_pickle=False) as archive:
                return {k: archive[k] for k in archive.files}
    return native.read_native_day(raw, pt, layout)


def source_training(root, sources, train_days, layout, cache):
    provenance, days = [], []
    for house in sources:
        for day in train_days:
            provenance.append((house, "train", day))
            days.append(native_day(root, house, "train", day, layout, cache))
    world = native._stack_days(days)
    rec = world["parent_rec"]
    r = len(layout.rec_ids)
    objects, locations = [], []
    for j in range(rec.shape[-1]):
        ids, counts = np.unique(rec[..., j], return_counts=True)
        if len(ids) >= 2 and ids.min() >= 0:
            objects.append(j)
            locations.append(ids[np.argsort(-counts, kind="stable")[:4]])
    if not objects:
        raise ValueError("Training folds have no mobile query objects")
    support = np.array([np.pad(s, (0, 4-len(s)), mode="edge") for s in locations])
    counts = np.array([len(s) for s in locations])
    floor = native._public_floorplan(layout, days[0])
    oi = [layout.obj_indices[j] for j in objects]
    obj_emb, rec_emb = native._features(root / sources[0] / "processed_seqLM_coarse", oi, layout, floor)
    occluders = np.array([layout.rec_ids.index(node) for node in SHARED_SITE_IDS])
    return dict(objects=np.array(objects), support=support, valid_alt=np.arange(4) < counts[:, None],
                k_counts=counts, k_max=4, num_objects=len(objects), num_receptacles=r,
                obj_emb=obj_emb, rec_emb=rec_emb, floor=floor, layout=layout,
                exterior=native.fit_exterior_prior(world, layout)[objects],
                occluders=occluders, training_provenance=provenance), days


def public_day(data, world, house, part, day):
    """Simulate native_closed patrol evidence. Return latent outcomes on separate axes."""
    take = data["objects"]
    rec = world["parent_rec"][:, take]
    placement = world["placement"][:, take]
    source = dict(parent_rec=rec[None], placement=placement[None], door=world["door"][None])
    seed = [2026, HOUSES.index(house), int(part == "test"), day]
    visits = native._patrol_visits(1, len(rec), data["num_receptacles"], 2, seed)
    history = native.make_patrol_events(source, visits, data["exterior"], support=data["support"],
                                        valid_alt=data["valid_alt"], rng_key=seed)[0]
    match = (rec[..., None] == data["support"]) & data["valid_alt"]
    slot = np.where(match.any(axis=-1), match.argmax(axis=-1), -1)
    return dict(rec=rec, slot=slot, history=history)


def pack(days):
    return {key: np.stack([day[key] for day in days]) for key in ("rec", "slot", "history")}


def query_ref(n_objects, day, j, seed, steps, q, tag):
    # No household-specific test frequency, mobility label or forecast enters episode selection.
    rng = np.random.default_rng([seed, day, j, tag])
    return day, int(rng.integers(18, steps)), rng.choice(n_objects, size=q, replace=False)


def new_srf(data, cfg, device):
    return native.Stage1SelectiveForecaster(data["num_objects"], data["num_receptacles"],
                                            data["obj_emb"].shape[1], data["rec_emb"].shape[1],
                                            width=cfg.width, k=data["k_max"]).to(device)


def train_srf(data, cfg, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 701])
    model = new_srf(data, cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    slots = data["splits"]["train"]["slot"]
    for _ in range(cfg.updates):
        refs = []
        for _ in range(cfg.batch):
            day = int(rng.integers(slots.shape[0]))
            t = int(rng.integers(18, slots.shape[1]))
            allowed = np.flatnonzero(slots[day, t] >= 0)
            if len(allowed) < cfg.q:
                raise ValueError("Source training day has too few eligible slot targets")
            refs.append((day, t, rng.choice(allowed, size=cfg.q, replace=False)))
        batch = make_homer_batch(data, "train", refs, window=cfg.window, dock_gap=18,
                                 clock_blind=True, device=device)
        y = batch.pop("targets")
        loss = homer_srf_objective(model, model.condition_from_batch(batch), y, "flow", gate_l1=.004)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.no_grad()
def forecast(model, data, day_public, t, query, cfg, seed, device, *, dock_gap=18):
    # The native batch packer also packs a target. An inert array enforces the
    # information boundary before the model is called.
    public = dict(data, splits={"public": dict(history=day_public[None],
                      slot=np.full(day_public.shape[:2], -1, dtype=int)[None])})
    batch = make_homer_batch(public, "public", [(0, t, query)], window=cfg.window,
                             dock_gap=dock_gap, clock_blind=True, device=device)
    batch.pop("targets")
    cond = model.condition_from_batch(batch)
    generator = torch.Generator(device=device).manual_seed(seed)
    draws = sample_homer_srf(model, cond, cfg.samples, "flow", generator=generator)[0]
    base = init_belief(draws, data["support"][query], data["valid_alt"][query], data["num_receptacles"])
    n_eff = native.pair_exposure_stats(batch["events"], batch["valid_alt"], batch["valid_steps"],
                                       model.logit_hazard.sigmoid().clamp(.01, .95)).n_eff[0]
    return base, cond[4][0].cpu().numpy(), n_eff.cpu().numpy()


def decision_example(data, base, gate, n_eff, label):
    # The full native metric also has room waypoints. Keep the physical-site
    # submatrix and append the artificial hub used by the common panel builder.
    r = data["num_receptacles"]
    site_and_hub = np.r_[np.arange(r), data["floor"]["hub_idx"]]
    metric = data["floor"]["dist"][np.ix_(site_and_hub, site_and_hub)]
    return panel_for(base, metric, gate, n_eff, None, label)


def lock_selector(model, data, validation, cfg, seed, device, *, within):
    cfg = SimpleNamespace(**{**vars(cfg), "samples": cfg.val_samples})
    examples, targets = [], []
    target_hash = hashlib.sha256()
    for k, (house, day, row) in enumerate(validation):
        tag = HOUSES.index(house) + 401
        for i in range(cfg.val_episodes):
            _, t, query = query_ref(data["num_objects"], day, i, 92, len(row["history"]), cfg.q, tag)
            draw_seed = seed + 1301*k+i
            base, gates, n_eff = forecast(model, data, row["history"], t, query, cfg, draw_seed, device)
            label = f"{house}/day{day}" if within else house
            examples.append(decision_example(data, base, gates, n_eff, label))
            # Same trained network, target epoch and random draw bank, with the
            # last 18 public patrol frames subsequently revealed on validation days.
            target, _, _ = forecast(model, data, row["history"], t, query, cfg, draw_seed, device,
                                    dock_gap=0)
            targets.append(target)
            target_hash.update(json.dumps([house, day, t, list(map(int,query))]).encode())
            for array in (target.states, target.weights, target.product):
                target_hash.update(array.tobytes())
    lock = fit_selector_weights(examples, targets, SELECTOR_GRID, min_n_eff=2.)
    lock.update(n=len(targets), target="undocked source-validation public forecast",
                target_sha256=target_hash.hexdigest(), decision_panel="three rotated full-length nominal sweeps",
                crossfit_unit="source day" if within else "source household")
    return lock


def locked_fold(data, validation, cfg, fold_seed, args, mode, holdout):
    """Share exactly one source-only fit between episode shards of this fold."""
    train_sources = sorted({h for h, _, _ in data["training_provenance"]})
    val_sources = sorted({h for h, _, _ in validation})
    if train_sources != val_sources or (mode == "loho" and holdout in train_sources):
        raise ValueError("Held-out fold isolation violated")
    digest = hashlib.sha256(encode([args.code_hash, mode, holdout, vars(cfg), fold_seed,
                                     data["training_provenance"], train_sources, val_sources]).encode())
    # Bind the actual source arrays and code, including any native loader changes
    # outside the V5 harness fingerprint. No test-day path or state is an input.
    for path in (Path(native.__file__), ROOT/"src/latentworld/homer_closed_loop.py"):
        digest.update(path.read_bytes())
    for array in (data["support"], data["objects"], data["obj_emb"], data["rec_emb"], data["exterior"],
                  data["floor"]["dist"], data["splits"]["train"]["history"], data["splits"]["train"]["rec"]):
        digest.update(np.ascontiguousarray(array).tobytes())
    for h, day, row in validation:
        digest.update(encode([h, day]).encode())
        digest.update(np.ascontiguousarray(row["history"]).tobytes())
    identity = digest.hexdigest()
    path = args.output_dir / "folds" / f"{mode}-{holdout}-{fold_seed}-{identity}.pt"
    with file_lock(path.with_suffix(".lock")):
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError("Source-only fold checkpoint fingerprint differs")
            model = new_srf(data, cfg, args.device)
            model.load_state_dict(saved["model"])
            return model.eval(), saved["selector"], identity
        model = train_srf(data, cfg, fold_seed, args.device)
        lock = lock_selector(model, data, validation, cfg, fold_seed, args.device, within=mode == "within")
        # Normalize numpy scalar values before torch's restricted checkpoint reader.
        lock = json.loads(encode(lock))
        with atomic_path(path) as tmp:
            torch.save(dict(identity=identity, selector=lock,
                            model={k:v.detach().cpu() for k,v in model.state_dict().items()}), tmp)
        return model, lock, identity


def geometries(data, bbox_file):
    ids = data["layout"].rec_ids
    nodes = json.loads(bbox_file.read_text())["nodes_by_id"]
    covered, centers = [], []
    for i, key in enumerate(ids):
        box = nodes.get(str(key), {}).get("bounding_box") or {}
        if "center" in box:
            covered.append(i)
            centers.append(box["center"])
    if len(covered) != 29 or set(ids)-{ids[i] for i in covered} != {999, 1002}:
        raise ValueError("Expected 29 aligned public receptacles and missing IDs 999, 1002")
    covered = np.array(covered)
    xyz = np.array(centers)
    # Both covered-map variants share one explicit start. On the metric graph it
    # is its synthetic hub; in xyz space we use the centroid of all covered sites.
    xyz = np.vstack([xyz, xyz.mean(axis=0)])
    xyz_dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    full, hub = data["floor"]["dist"], data["floor"]["hub_idx"]
    rows = np.r_[covered, hub]
    return {"topological_31": (np.arange(len(ids)), full, hub),
            "topological_covered": (covered, full[np.ix_(rows, rows)], len(covered)),
            "euclidean_xyz_covered": (covered, xyz_dist, len(covered))}


def restricted(base, sites):
    if len(sites) == base.product.shape[1]:
        return base
    # Condition each raw forecast on every location belonging to the common
    # coverage subset, then relabel physical IDs identically in both geometries.
    keep = np.zeros_like(base.product)
    keep[:, sites] = 1
    _, b = condition(base, keep)
    if b is None:
        raise ValueError("No forecast mass on covered map")
    remap = np.full(base.product.shape[1], -1)
    remap[sites] = np.arange(len(sites))
    tail = b.product[:, sites].copy()
    tail /= tail.sum(axis=1, keepdims=True)
    return Belief(remap[b.states], b.weights, b.empirical_weight, tail,
                  b.trained_sites[:, sites], b.fallback_weight)


def raw_beliefs(model, hmm, forest, data, day_history, t, query, cfg, seed, device):
    base, gate, n_eff = forecast(model, data, day_history, t, query, cfg, seed, device)
    prob = hmm.physical_marginals(day_history, query, t, window=cfg.window)
    sites = np.broadcast_to(np.arange(prob.shape[1]), prob.shape)
    valid = np.ones_like(sites, dtype=bool)
    hbelief = independent_belief(prob, sites, valid, prob.shape[1], floor=1e-6)
    tree_draws = forest.sample_physical(day_history, query, t, window=cfg.window,
                                        samples=cfg.samples, rng=np.random.default_rng([seed, 19]))
    cbelief = init_belief(tree_draws, sites, valid, prob.shape[1])
    return base, hbelief, cbelief, gate, n_eff


def policies(raw, sites, partition):
    base, hmm, chow, gates, n_eff = raw
    base = restricted(base, sites)
    q = len(gates)
    mono, independent = (tuple(range(q)),), tuple((j,) for j in range(q))
    arms = dict(analytic_product=project_belief(base, independent),
                learned_factorized=project_belief(base, partition),
                chow_liu_longitudinal=project_belief(restricted(chow, sites), mono),
                chow_liu_srf_projection=chow_liu_tree(base),
                ecrom_hmm=project_belief(restricted(hmm, sites), independent),
                monolithic_srf=project_belief(base, mono))
    max_diff = max(np.max(np.abs(arms[key].marginals() - base.marginals()))
                   for key in ("learned_factorized", "analytic_product", "monolithic_srf", "chow_liu_srf_projection"))
    if max_diff > 1e-12:
        raise ValueError("SRF projection changed its single-object marginals")
    return arms, partition, float(max_diff)


def sensor_grid(name, sites, hidden_gate_sites, q):
    if name in ("perfect", "independent_085", "independent_070"):
        return dict(det_prob={"perfect": 1., "independent_085": .85, "independent_070": .7}[name],
                    p_open_vis=1.)
    gate = np.where(np.isin(sites, hidden_gate_sites), .85, 1.)
    d = .70 if name.endswith("_070") else .85
    if name.startswith("shared_open"):
        return dict(det_prob=d, p_open_vis=gate)
    return dict(det_prob=np.broadcast_to(d*gate, (q, len(sites))), p_open_vis=1.)


def common_peer_gain(belief, truth, site, params, episode_seed, physical_site_id):
    q, r = belief.shape
    visible = float(np.broadcast_to(params["p_open_vis"], (r,))[site])
    detect = np.broadcast_to(params["det_prob"], (q, r))
    hits = np.array([truth[j] == site and _inspection_coin(episode_seed, physical_site_id, 1, j+1) < detect[j, site]
                     for j in range(q)])
    hits &= _inspection_coin(episode_seed, physical_site_id, 1, 0) < visible
    _, post = belief.condition_visit_shared_occlusion(site, hits, visible, detect)
    peers = np.flatnonzero(~hits)
    if not len(peers):
        return None, 0
    full = post.marginals()
    terms = []
    for j in peers:
        own = np.ones((q, r))
        own[j, site] = 1. - visible*detect[j, site]
        _, own_post = belief.condition(own)
        terms.append(np.log(full[j, truth[j]]) - np.log(own_post.marginals()[j, truth[j]]))
    return float(np.mean(terms)), len(terms)


def day_summary(clusters, metrics):
    """Average within household-days, bootstrap days within each household and macro-average."""
    rng = np.random.default_rng(5001)
    by_house = defaultdict(list)
    for (house, _), group in sorted(clusters.items()):
        by_house[house].append(np.mean(group, axis=0))
    means, replicas, folds = [], [], {}
    n = len(metrics)
    for house, day_means in by_house.items():
        values = np.stack(day_means)
        mean = values.mean(axis=0)
        folds[house] = dict(days=len(values), means=dict(zip(metrics, mean[:n])),
                            paired_minus_monolithic=dict(zip(metrics, mean[n:])))
        means.append(mean)
        sample = rng.integers(len(values), size=(10000, len(values)))
        replicas.append(values[sample].mean(axis=1))
    mean = np.mean(means, axis=0)
    lo, hi = np.quantile(np.mean(replicas, axis=0), [.025, .975], axis=0)
    estimates = [dict(mean=x, ci95=[a, b]) for x, a, b in zip(mean, lo, hi)]
    return dict(folds=folds, household_days=len(clusters), mean=dict(zip(metrics, estimates[:n])),
                paired_minus_monolithic=dict(zip(metrics, estimates[n:])))


def report(rows):
    """Paired episode differences, equal-day household means, equal-fold summaries."""
    metrics = ("penalized_cost", "total_cost", "travel_meters", "inspections", "revisits",
               "found_all", "joint_nll", "joint_brier", "single_top1")
    cells = defaultdict(dict)
    peer_by_cell = defaultdict(dict)
    eligible = defaultdict(set)
    omitted = defaultdict(set)
    for row in rows:
        group = (row["mode"], row["geometry"])
        episode = (row["household"], row["day"], row["episode"], row["seed"])
        if not row["eligible"]:
            omitted[group].add(episode)
            continue
        eligible[group].add(episode)
        arms = cells[(*group, row["sensor"], *episode)]
        arm = row["arm"]
        if arm in arms:
            raise ValueError("Duplicate E4 estimate in paired episode")
        arms[arm] = np.array([row[m] for m in metrics], float)
        peer_by_cell[(*group, row["sensor"], *episode)][arm] = row["unseen_peer_gain"]

    days = defaultdict(lambda: defaultdict(list))
    peer_days = defaultdict(lambda: defaultdict(list))
    for episode_id, arms in cells.items():
        mode, geom, sensor, house, day, _, _ = episode_id
        gain = peer_by_cell[episode_id]
        if set(arms) != set(ARMS):
            raise ValueError("Incomplete E4 method cell")
        for name, values in arms.items():
            days[mode, geom, sensor, name][house, day].append(
                np.r_[values, values-arms["monolithic_srf"]])
            if gain[name] is not None:
                peer_days[mode, geom, sensor, name][house, day].append(
                    [gain[name], gain[name]-gain["monolithic_srf"]])
    summary = {}
    for key, clusters in days.items():
        result = day_summary(clusters, metrics)
        peers = peer_days[key]
        result["unseen_peer_log_gain"] = dict(
            eligible_episodes=sum(map(len, peers.values())), eligible_household_days=len(peers),
            estimates=day_summary(peers, ["nats_per_peer"]) if peers else None)
        summary["/".join(key)] = result
    coverage = {"/".join(key): dict(eligible=len(eligible[key]), omitted=len(omitted[key]))
                for key in sorted(eligible.keys() | omitted.keys())}
    return dict(metrics=summary, episode_geometry_coverage=coverage, bootstrap_seed=5001,
                bootstrap_replicates=10000, cluster="household-day, stratified by household",
                geometry_scope="three routines share the same scene; XYZ distances are Euclidean")


def configure(parser):
    parser.add_argument("--homer-root", type=Path, default=ROOT.parent/"datasets"/"HOMER_PLUS")
    parser.add_argument("--native-cache", type=Path, default=native.DEFAULT_CACHE_DIR)
    parser.add_argument("--bbox", type=Path, default=ROOT/"assets/virtualhome/vh_custom_scene2_3d_bboxes.json")
    parser.add_argument("--fold-mode", choices=["all", "within", "loho"], default="all")
    parser.add_argument("--held-out", choices=HOUSES)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--episodes-per-day", type=int)


def worker(args):
    smoke = args.smoke
    cfg = SimpleNamespace(q=2 if smoke else 6, samples=12 if smoke else 1024, val_samples=12 if smoke else 256,
                          width=12 if smoke else 96, window=24 if smoke else 48,
                          batch=1 if smoke else 32, val_episodes=1,
                          updates=args.updates if args.updates is not None else (1 if smoke else 600))
    episode_count = args.episodes_per_day if args.episodes_per_day is not None else 1
    if min(cfg.updates, episode_count) < 1:
        raise ValueError("Expected positive training updates and episodes per day")
    root = args.homer_root
    layout = native.NativeLayout.from_common(json.loads((root/"common_data.json").read_text()))
    for house in HOUSES:
        official = root / house / "processed_seqLM_coarse/common_data.json"
        if native.NativeLayout.from_common(json.loads(official.read_text())) != layout:
            raise ValueError("Household canonical inventory or grid mismatch")
    train_days = range(2 if smoke else 55)
    val_days = range(55, 57 if smoke else 65)
    eval_source = "train" if smoke else "test"
    test_days = (60,) if smoke else range(10)
    modes = ["within", "loho"] if args.fold_mode == "all" else [args.fold_mode]
    holdouts = [args.held_out] if args.held_out else HOUSES
    offset = 0
    for mode in modes:
        for holdout in holdouts:
            units = [(day, j) for day in test_days for j in range(episode_count)]
            work = [(day, j) for n, (day, j) in enumerate(units, offset)
                    if n % args.num_shards == args.shard_idx]
            offset += len(units)
            if not work:
                continue
            sources = (holdout,) if mode == "within" else tuple(h for h in HOUSES if h != holdout)
            data, train = source_training(root, sources, train_days, layout, args.native_cache)
            data["splits"] = dict(train=pack([public_day(data, d, h, part, day)
                        for d, (h, part, day) in zip(train, data["training_provenance"], strict=True)]))
            val = [(h, day, public_day(data, native_day(root, h, "train", day, layout, args.native_cache),
                                       h, "train", day)) for h in sources for day in val_days]
            fold_seed = args.seed * 79 + 7 * HOUSES.index(holdout) + int(mode == "loho")
            srf, lock, identity = locked_fold(data, val, cfg, fold_seed, args, mode, holdout)
            hmm = native.ECROMHMMFilter(data, clock_blind=True, dock_gap=18)
            forest = native.Stage1ChowLiuForest(data, hmm, clock_blind=True, mi_thresh=.02)
            maps = geometries(data, args.bbox)
            metadata = dict(fit_households=list(sources), validation_households=list(sources),
                            train_days=list(train_days), val_days=list(val_days), held_out=holdout,
                            query_selection="seeded uniform time and source-trained mobile object pool",
                            clock_blind=True, dock_gap=18, source="native_closed", map_sites=len(layout.rec_ids),
                            covered_sites=maps["euclidean_xyz_covered"][0].size, excluded_ids=[999,1002],
                            geometry_shared_across_households=True,
                            topology_source=f"{sources[0]}/train/000 static room and CLOSE edges",
                            topology_sha256=hashlib.sha256(data["floor"]["dist"].tobytes()).hexdigest(),
                            euclidean_hub="unweighted centroid of covered XYZ centers",
                            shared_site_policy="fixed public bathroom cabinet 17 and cupboard 117",
                            shared_open=.85, conditional_detect=[.85, .70],
                            occluder_ids=[layout.rec_ids[s] for s in data["occluders"]],
                            library=LIBRARY_VERSION, selector="decision_aligned", validation=lock, fit_updates=cfg.updates,
                            training_seed=fold_seed, samples=cfg.samples, validation_samples=cfg.val_samples, smoke=smoke,
                            evaluation_source=eval_source, evaluation_days=list(test_days),
                            formal_data_reuse="official test days previously used in repository HOMER+ experiments; "
                                              "early implementation smoke read official day 0 before smoke moved to train day 60",
                            fold_fit_sha256=identity, bbox_sha256=hashlib.sha256(args.bbox.read_bytes()).hexdigest(),
                            public_rec_ids=list(layout.rec_ids), covered_rec_ids=[layout.rec_ids[s]
                                for s in maps["euclidean_xyz_covered"][0]])
            state_hash = hashlib.sha256()
            for tensor in srf.state_dict().values():
                state_hash.update(tensor.detach().cpu().numpy().tobytes())
            metadata["srf_weights_sha256"] = state_hash.hexdigest()
            metadata["support_sha256"] = hashlib.sha256(data["support"].tobytes()).hexdigest()
            day_cache = {}
            for day, j in work:
                if day not in day_cache:
                    test_world = native_day(root, holdout, eval_source, day, layout, args.native_cache)
                    day_cache[day] = public_day(data, test_world, holdout, eval_source, day)
                observed = day_cache[day]
                # Reuse closed, complete episodes after interrupted evaluation. All
                # private test fields here feed only the replay cache identity.
                digest = hashlib.sha256(encode([identity, metadata["bbox_sha256"], day, j]).encode())
                for array in (observed["rec"], observed["history"]):
                    digest.update(np.ascontiguousarray(array).tobytes())
                cache_file = args.output_dir/"episodes"/mode/holdout/f"{day}-{j}-{digest.hexdigest()}.json"
                if cache_file.exists():
                    payload = json.loads(cache_file.read_bytes())
                    if hashlib.sha256(encode(payload["rows"]).encode()).hexdigest() != payload["sha256"]:
                        raise ValueError("Invalid E4 episode checksum")
                    yield from payload["rows"]
                    continue
                records = []
                tag = 101 + HOUSES.index(holdout)
                _, t, query = query_ref(data["num_objects"], day, j, args.seed+2026, len(observed["history"]), cfg.q, tag)
                ep_seed = int(np.random.SeedSequence([args.seed, tag, day, j]).generate_state(1)[0])
                raw = raw_beliefs(srf, hmm, forest, data, observed["history"], t, query, cfg,
                                  ep_seed, args.device)
                ex = decision_example(data, raw[0], raw[3], raw[4], holdout)
                learned_part = decision_aligned_selector(ex, weights=lock["weights"])
                truth = observed["rec"][t, query]
                if np.any(truth < 0):
                    raise ValueError("Unmapped retrieval truth in evaluation query")
                common = dict(seed=args.seed, mode=mode, household=holdout, day=day, episode=j, step=t,
                              query=[layout.node_ids[layout.obj_indices[x]] for x in data["objects"][query]],
                              truth=[layout.rec_ids[x] for x in truth], protocol=metadata)
                for geom, (sites, dist, hub) in maps.items():
                    covered = bool(np.isin(truth, sites).all())
                    key = f"{args.seed}/{mode}/{holdout}/{day}/{j}/{geom}"
                    if not covered:
                        records.append(dict(common, row_id=key+"/ineligible", geometry=geom, eligible=False,
                                            reason="true receptacle missing XYZ", arm=None, sensor=None))
                        continue
                    y = np.array([np.where(sites == x)[0][0] for x in truth])
                    arms, part, diff = policies(raw, sites, learned_part)
                    reference = arms["monolithic_srf"].marginals()
                    probe = int((reference.sum(axis=0)/(1. + dist[hub, :len(sites)])).argmax())
                    physical_ids = np.asarray(layout.rec_ids)[sites]
                    for arm, belief in arms.items():
                        scores = belief.forecast_scores(y)
                        for sensor in SENSORS:
                            params = sensor_grid(sensor, sites, data["occluders"], cfg.q)
                            peer_gain, peers = common_peer_gain(belief, y, probe, params, ep_seed, int(physical_ids[probe]))
                            cap = 1 if sensor == "perfect" else 2
                            horizon = min(3, len(sites)*cap) if smoke else len(sites)*cap
                            out = scalar_replay(belief, y, dist, ep_seed, params["det_prob"], params["det_prob"],
                                                1., None, cap, horizon, p_open_vis=params["p_open_vis"],
                                                hub=hub, physical_site_ids=physical_ids)
                            records.append(dict(common, row_id=f"{key}/{arm}/{sensor}", geometry=geom, eligible=True,
                                       arm=arm, sensor=sensor, horizon=horizon, max_visits_per_site=cap,
                                       selector_partition=[list(x) for x in part],
                                       partition=[list(block.indices) for block in belief.components[0]],
                                       max_marginal_error=diff,
                                       common_probe_physical_id=layout.rec_ids[sites[probe]],
                                       unseen_peer_gain=peer_gain, eligible_peers=peers,
                                       **scores, **out))
                checksum = hashlib.sha256(encode(records).encode()).hexdigest()
                with atomic_path(cache_file) as tmp:
                    tmp.write_text(encode(dict(rows=records, sha256=checksum)))
                yield from records


if __name__ == "__main__":
    run_cli("e4_homer", worker, configure=configure, report=report)
