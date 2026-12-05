"""Stage 1 paired HOMER+ evaluation. Launch only inside an allocated Slurm GPU job."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import fcntl
import gzip
import hashlib
import json
import os
import tempfile

import numpy as np
import torch

from latentworld.active_search import permute_marginals_exact
from latentworld.homer_closed_loop import (
    build_eval_episodes, exact_shortest_tour_meters, homer_srf_objective,
    homer_vanilla_objective, make_homer_batch, sample_training_refs,
)
from latentworld.homer_stage1 import (
    DEFAULT_CACHE_DIR, ECROMHMMFilter, Stage1ChowLiuForest, Stage1SelectiveForecaster,
    Stage1VanillaForecaster, load_stage1_household,
)
from latentworld.voi_query_planner import (
    forecast_scores, independent_belief, init_belief, run_policy_sweep,
)
from run_upgrade3_homer import (
    HOUSEHOLDS, SEEDS, _ep_rng, _forecast_metrics, infer_neural_episodes, verify_gpu_allocation,
)

PRICES = (2, 4, 6, 8, 12)
METHODS = ('srf', 'srf_shuffled', 'slate_entropy', 'ecrom_hmm', 'chow_liu', 'vanilla_flow')
SENSORS = ('native_closed', 'transparent')
EPSILONS = (.005, .02, .08)
BETAS = (.25, 1., 4.)
# Ordered from always to never. Endpoints are also evaluated on validation.
ENTROPY_GRID = (-1., 0., .025, .05, .1, .2, .4, .8, 1.6, 4., 1.e9)
VOI_GRID = (-1., 0., *PRICES, 1.e9)
INSPECT = 1.
HMM_FLOOR = 1.e-6
BASE = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--homer-root', type=Path, default=Path('/gpfs/work/cpt/jiachenhou23/datasets/HOMER_PLUS'))
    p.add_argument('--run', type=Path, default=BASE / 'runs/stage1_interactive_srf')
    p.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument('--sensors', '--sensor', nargs='+', choices=SENSORS, default=list(SENSORS))
    p.add_argument('--updates', type=int, default=2400)
    p.add_argument('--validate-every', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--width', type=int, default=96)
    p.add_argument('--window', type=int, default=48)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--gate-l1', type=float, default=.004)
    p.add_argument('--gate-warmup', type=int, default=600)
    p.add_argument('--dock-gap', type=int, default=18)
    p.add_argument('--clock-blind', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--patrol-per-step', type=int, default=2)
    p.add_argument('--patrol-seed', type=int, default=2026)
    p.add_argument('--p-unknown', type=float, default=0.)
    p.add_argument('--open-exposure', type=float, default=1.)
    p.add_argument('--p-det', type=float, default=1.)
    p.add_argument('--eval-samples', type=int, default=1024)
    p.add_argument('--sel-samples', type=int, default=256)
    a = p.parse_args(argv)
    if min(a.updates, a.validate_every, a.batch_size, a.width, a.window, a.patrol_per_step) < 1 or min(a.eval_samples, a.sel_samples) < 2:
        p.error('positive sizes and at least two forecast draws required')
    if not all(0 <= v <= 1 for v in (a.p_unknown, a.open_exposure, a.p_det)) or a.dock_gap < 0:
        p.error('invalid sensing, answer probability, or dock gap')
    return a


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_rows(path, rows):
    with atomic_path(path) as tmp, gzip.open(tmp, 'wt', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return [json.loads(line) for line in f]


def config(args):
    # Hash the actual implementation, including uncommitted changes. Refuse mixed-protocol resumes.
    files = [Path(__file__), BASE/'scripts/run_upgrade3_homer.py',
             *(BASE/'src/latentworld'/name for name in ('homer_stage1.py', 'voi_query_planner.py',
                                                       'homer_closed_loop.py', 'active_search.py', 'complex_flow.py',
                                                       'blind_routine_flow.py', 'complex_graphical.py', 'extended_metrics.py'))]
    return dict(parameters={k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                            if k not in ('run', 'sensors', 'cache_dir')},
                code_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                runtime=dict(torch=str(torch.__version__), numpy=str(np.__version__), cuda=torch.version.cuda),
                train_days=55, validation_days=10, test_days=10, households=list(HOUSEHOLDS),
                seeds=list(SEEDS), prices=list(PRICES), primary_price=6, inspect_cost=INSPECT,
                episodes_per_test_day=18, query_size=6, ask_budget=1, methods=list(METHODS),
                route_metric='HOMER+ modeled floorplan shortest paths in metres',
                route_pool='parent greedy, forced first at every unvisited site, top two conditional proposals per target',
                valuation='all answer branches; exact over empirical particles and analytic product tail',
                hmm_planner_uniform_floor=HMM_FLOOR, entropy_units='mean marginal entropy reduction in nats',
                response='accurate location with probability 1-p_unknown; independent nonresponse consumes the question',
                sensor_comparison='paired Stage 1 public-map arms; legacy published headroom is contextual only',
                cost='travel_meters + visits + ask_price * asks',
                estimand='average of within-household-day paired episode and seed differences',
                confidence='pointwise two-sided 95% t(29), fixed households',
                rate_ci='1000 paired household-stratified day bootstraps; interpolation on common rate support',
                episode_coordinates='query and truth are native node IDs; ask_object indexes query, ask_answer indexes public_rec_ids',
                test_tasks='six coupled, six mixed and six general per day, held fixed across seeds and sensors',
                threshold_selection='validation mean total cost per price; ties choose higher entropy threshold',
                smoothing_selection='minimum validation SRF physical joint NLL; shared across particle methods',
                epsilon_grid=list(EPSILONS), beta_grid=list(BETAS), entropy_grid=list(ENTROPY_GRID),
                voi_grid=list(VOI_GRID), go_rule='native_closed lower CI bounds of G_nav, Delta_srf(6), DiD(6) all > 0')


def verify_or_create(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f'Incompatible resume metadata at {path}. Use a separate --run directory.')
    else:
        write_json(path, value)


def train_model(kind, path, data, val_eps, args, seed, device):
    salt = sum(map(ord, data['household'])) * 17 + sum(map(ord, kind))
    torch.manual_seed(seed * 1009 + salt)
    rng = np.random.default_rng([seed, salt])
    cls = Stage1SelectiveForecaster if kind == 'srf' else Stage1VanillaForecaster
    model = cls(data['num_objects'], data['num_receptacles'], data['obj_emb'].shape[1],
                data['rec_emb'].shape[1], width=args.width, k=data['k_max'], p_det=args.p_det).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    step, best_loss, best, history = 0, float('inf'), None, []
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        step, best, history = saved['step'], saved['best'], saved['history']
        best_loss = min(x['val_brier'] for x in history)
        if step < args.updates:
            model.load_state_dict(saved['current'])
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(saved['cuda_rng'], device)
            rng.bit_generator.state = saved['numpy_rng']
    for i in range(step + 1, args.updates + 1):
        model.train()
        batch = make_homer_batch(data, 'train', sample_training_refs(data, args.batch_size, rng),
                                 window=args.window, dock_gap=args.dock_gap, clock_blind=args.clock_blind,
                                 device=device)
        cond = model.condition_from_batch(batch)
        if kind == 'srf':
            ramp = 1. if args.updates <= args.gate_warmup else max(0., (i - args.gate_warmup)/(args.updates - args.gate_warmup))
            loss = homer_srf_objective(model, cond, batch['targets'], 'flow', gate_l1=args.gate_l1*ramp)
        else:
            loss = homer_vanilla_objective(model, cond, batch['targets'], 'flow')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if i % args.validate_every and i != args.updates:
            continue
        preds = infer_neural_episodes(model, kind, 'flow', data, 'val', val_eps, args, args.sel_samples, seed, device)
        values = [_forecast_metrics(draws, data['splits']['val']['slot'][ep['day'], ep['step'], ep['query']],
                                    data['k_counts'][ep['query']], data['k_max'])['joint_brier']
                  for ep, draws, _, _ in preds]
        brier = float(np.mean(values))
        history.append(dict(step=i, val_brier=brier))
        if brier < best_loss:
            best_loss = brier
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        with atomic_path(path) as tmp:
            torch.save(dict(step=i, current=model.state_dict(), best=best, history=history,
                            optimizer=optimizer.state_dict(), numpy_rng=rng.bit_generator.state,
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None), tmp)
    model.load_state_dict(best)
    return model.eval()


def ep_rng(ep, seed, tag):
    return _ep_rng(seed, ep['household'], ep['day'], ep['step'], ep['episode_id'], tag)


def particles(data, q, draws, smooth):
    return init_belief(draws, data['support'][q], data['valid_alt'][q], data['num_receptacles'], **smooth)


def classical_models(data, args, blend=.08, mi=.02):
    hmm = ECROMHMMFilter(data, tod_blend=blend, clock_blind=args.clock_blind, dock_gap=args.dock_gap, p_det=args.p_det)
    return hmm, Stage1ChowLiuForest(data, hmm, mi_thresh=mi, clock_blind=args.clock_blind)


def tune(data, val_eps, model, args, seed, device):
    preds = infer_neural_episodes(model, 'srf', 'flow', data, 'val', val_eps, args, args.eval_samples, seed, device)
    val = data['splits']['val']
    smooth_trials = []
    for epsilon in EPSILONS:
        for beta in BETAS:
            smooth = dict(epsilon=epsilon, beta=beta)
            losses = [forecast_scores(particles(data, ep['query'], draws, smooth),
                                      val['rec'][ep['day'], ep['step'], ep['query']])['joint_nll']
                      for ep, draws, _, _ in preds]
            smooth_trials.append(dict(**smooth, nll=float(np.mean(losses))))
    best = min(smooth_trials, key=lambda x: x['nll'])
    smooth = dict(epsilon=best['epsilon'], beta=best['beta'])
    totals = np.zeros((len(PRICES), len(ENTROPY_GRID)))
    policies = {str(i): ('entropy', 0., t) for i, t in enumerate(ENTROPY_GRID)}
    for ep, draws, _, _ in preds:
        q = ep['query']
        results = run_policy_sweep(particles(data, q, draws, smooth), val['rec'][ep['day'], ep['step'], q],
                                   data['floorplan']['dist'], data['floorplan']['hub_idx'], policies=policies,
                                   p_unknown=args.p_unknown, rng=ep_rng(ep, seed, 701))
        for i in range(len(ENTROPY_GRID)):
            row = results[str(i)]
            totals[:, i] += row['travel_meters'] + INSPECT*row['visits'] + np.array(PRICES)*row['asks']
    thresholds = {str(c): ENTROPY_GRID[min(range(len(ENTROPY_GRID)), key=lambda j: (totals[i,j], -j))]
                  for i, c in enumerate(PRICES)}
    return dict(smooth=smooth, smoothing_trials=smooth_trials, thresholds=thresholds,
                entropy_val_costs=(totals/len(val_eps)).tolist(), validation_count=len(val_eps))


def beliefs_for_episode(data, ep, split, models, srf_draws, vanilla_draws, lock, args, seed):
    q, t = ep['query'], ep['step']
    smooth = lock['smooth']
    history = data['splits'][split]['history'][ep['day']]
    hmm, chow = models
    probs = hmm.physical_marginals(history, q, t, window=args.window)
    physical = np.broadcast_to(np.arange(probs.shape[1]), probs.shape)
    indep = independent_belief(probs, physical, np.ones_like(probs, dtype=bool), probs.shape[1], floor=HMM_FLOOR)
    tree_draws = chow.sample_physical(history, q, t, window=args.window, samples=args.eval_samples, rng=ep_rng(ep, seed, 703))
    shuffled = permute_marginals_exact(srf_draws, ep_rng(ep, seed, 705))
    return {'srf': particles(data, q, srf_draws, smooth), 'srf_shuffled': particles(data, q, shuffled, smooth),
            'vanilla_flow': particles(data, q, vanilla_draws, smooth), 'ecrom_hmm': indep,
            'chow_liu': init_belief(tree_draws, physical, np.ones_like(probs, dtype=bool), probs.shape[1], **smooth)}


def evaluate(data, sensor, eps, models, classical, lock, args, seed, device):
    predictions = [infer_neural_episodes(models[kind], kind, 'flow', data, 'test', eps, args,
                                         args.eval_samples, seed, device) for kind in ('srf', 'vanilla')]
    for (ep, srf, _, _), (_, vanilla, _, _) in zip(*predictions, strict=True):
        q = ep['query']
        truth = data['splits']['test']['rec'][ep['day'], ep['step'], q]
        dist, hub = data['floorplan']['dist'], data['floorplan']['hub_idx']
        base = dict(sensor=sensor, household=data['household'], seed=seed, day=ep['day'], step=ep['step'],
                    episode_id=ep['episode_id'], family=ep['family'], query=data['object_node_ids'][q].tolist(),
                    truth=data['public_rec_ids'][truth].tolist(),
                    out_of_slot=int((data['splits']['test']['slot'][ep['day'], ep['step'], q] < 0).sum()),
                    oracle_m=exact_shortest_tour_meters(dist, hub, truth),
                    oracle_visits=len(set(truth.tolist())))
        beliefs = beliefs_for_episode(data, ep, 'test', classical, srf, vanilla, lock, args, seed)
        if not np.allclose(beliefs['srf'].marginals(), beliefs['srf_shuffled'].marginals(), rtol=0., atol=1.e-12):
            raise ArithmeticError('Column shuffle changed physical marginals')
        for method, belief in beliefs.items():
            arms = [(method, 'voi', VOI_GRID, list(PRICES))]
            if method == 'srf':
                arms.append(('slate_entropy', 'entropy', ENTROPY_GRID, [lock['thresholds'][str(c)] for c in PRICES]))
            policies = {'none': ('none', 0., 0.)}
            for name, rule, grid, cutoffs in arms:
                for price, threshold in zip(PRICES, cutoffs):
                    policies[f'{name}/{price}'] = (rule, price, threshold)
                for i, threshold in enumerate(grid):
                    policies[f'{name}/curve/{i}'] = (rule, 0., threshold)
            results = run_policy_sweep(belief, truth, dist, hub, policies=policies,
                                       inspect_cost=INSPECT, p_unknown=args.p_unknown, rng=ep_rng(ep, seed, 701))
            metrics = forecast_scores(belief, truth)
            for name, _, grid, _ in arms:
                curve = [results[f'{name}/curve/{i}'] for i in range(len(grid))]
                yield dict(**base, method=name, forecast=metrics, no_ask=results['none'],
                           paid={str(c): results[f'{name}/{c}'] for c in PRICES},
                           curve=[[r['asks'], r['travel_meters']] for r in curve])


def paired_index(rows, *, require_full=True):
    """Verify exact episode-level pairing before any averaging (including equal frequencies)."""
    by_key = {}
    for row in rows:
        key = (row['household'], row['day'], row['episode_id'], row['seed'])
        group = by_key.setdefault(key, {})
        method = row['method']
        if method in group or method not in METHODS:
            raise ValueError(f'Duplicate or unexpected {method} at {key}')
        if set(row['paid']) != {str(p) for p in PRICES}:
            raise ValueError(f'Incomplete price grid at {key}')
        group[method] = row
    scenario = {}
    for key, group in by_key.items():
        if set(group) != set(METHODS):
            raise ValueError(f'Incomplete method pairing at {key}')
        ref = group['srf']
        signature = (ref['sensor'], ref['step'], ref['family'], ref['query'], ref['truth'])
        if scenario.setdefault(key[:3], signature) != signature:
            raise ValueError(f'Mismatched task across seeds at {key[:3]}')
        for row in group.values():
            if any(row[k] != ref[k] for k in ('sensor', 'family', 'step', 'query', 'truth', 'oracle_m', 'oracle_visits')):
                raise ValueError(f'Mismatched physical episode at {key}')
            for price, result in [(0, row['no_ask']), *((c, row['paid'][str(c)]) for c in PRICES)]:
                total = result['travel_meters'] + INSPECT*result['visits'] + price*result['asks']
                if (not result['found_all'] or result['asks'] not in ((0, 1) if price else (0,))
                        or not np.isclose(result['total_cost'], total)
                        or result['visits'] < row['oracle_visits'] or result['travel_meters'] + 1e-8 < row['oracle_m']):
                    raise ValueError(f'Invalid physical result at {key}/{row["method"]}/{price}')
        if ref['no_ask'] != group['slate_entropy']['no_ask']:
            raise ValueError(f'Matched-belief no-query paths differ at {key}')
    if require_full:
        expected = {(hh, d, d*18+i, seed) for hh in HOUSEHOLDS for d in range(10) for i in range(18) for seed in SEEDS}
        if set(by_key) != expected:
            raise ValueError('Test manifest must contain all 1620 paired episodes')
    return by_key


def day_means(index, fn):
    days = defaultdict(list)
    for key, group in sorted(index.items()):
        days[key[:2]].append(fn(group))
    return {k: np.mean(v, axis=0) for k, v in days.items()}


def day_ci(means):
    # Production requires exactly 30 independent day clusters. Keep the per-day
    # differences in the artifact so every reported interval is reproducible.
    # Two-sided Student quantiles at probability .975 for df=1..29 (maximum 30 days).
    critical = (12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624,
                2.306004, 2.262157, 2.228139, 2.200985, 2.178813, 2.160369, 2.144787,
                2.131450, 2.119905, 2.109816, 2.100922, 2.093024, 2.085963, 2.079614,
                2.073873, 2.068658, 2.063899, 2.059539, 2.055529, 2.051831, 2.048407, 2.045230)
    x = np.array(list(means.values()), dtype=float)
    if not 2 <= len(x) <= 30 or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('A paired interval needs at least two finite day means')
    mean = float(x.mean())
    half = float(critical[len(x)-2]*x.std(ddof=1)/np.sqrt(len(x)))
    households = sorted({k[0] for k in means})
    by_house = {hh: float(np.mean([v for (h, _), v in means.items() if h == hh])) for hh in households}
    return dict(mean=mean, ci95=[mean-half, mean+half], n_days=len(x), household_means=by_house,
                days={f'{hh}/{d}': float(v) for (hh,d), v in means.items()})


def paired_summary(index):
    def ci(fn):
        return day_ci(day_means(index, fn))

    def cost(group, method, price):
        r = group[method]
        return (r['paid'][str(price)] if price else r['no_ask'])['total_cost']

    def saving(group, method, price):
        return cost(group, method, 0) - cost(group, method, price)

    out = dict(n_paired_episodes=len(index), G_nav=ci(lambda g: cost(g,'srf_shuffled',0)-cost(g,'srf',0)),
               prices={}, methods={})
    out['G_walk_m'] = ci(lambda g: g['srf_shuffled']['no_ask']['travel_meters'] - g['srf']['no_ask']['travel_meters'])
    for c in PRICES:
        out['prices'][str(c)] = dict(
            Delta_srf=ci(lambda g: saving(g,'srf',c)),
            Delta_shuffled=ci(lambda g: saving(g,'srf_shuffled',c)),
            DiD=ci(lambda g: saving(g,'srf',c)-saving(g,'srf_shuffled',c)),
            competitor_minus_srf={m: ci(lambda g: cost(g,m,c)-cost(g,'srf',c)) for m in METHODS if m != 'srf'})
    for m in METHODS:
        metrics = {}
        for price in (0, *PRICES):
            arm = lambda g: g[m]['paid'][str(price)] if price else g[m]['no_ask']
            metrics[str(price)] = {k: ci(lambda g: arm(g)[k]) for k in
                                   ('total_cost', 'travel_meters', 'visits', 'asks', 'found_at_15m',
                                    'found_at_20m', 'found_at_25m', 'found_at_30m', 'found_at_35m')}
        ref = next(iter(index.values()))[m]
        out['methods'][m] = dict(C_no_ask=metrics['0']['total_cost'], arms=metrics,
                                 forecast={k: ci(lambda g: g[m]['forecast'][k]) for k in ref['forecast']})
    out['go_at_6m'] = all(x['ci95'][0] > 0 for x in (out['G_nav'], out['prices']['6']['Delta_srf'],
                                                      out['prices']['6']['DiD']))
    return out


def interpolate_rate(points, target):
    # Fixed threshold order breaks duplicate-rate ties. Never select a point
    # on the basis of test distance. Interpolation corresponds to policy mixing.
    rates, first = np.unique(points[:, 0], return_index=True)
    if target < rates[0] or target > rates[-1]:
        return None
    return float(np.interp(target, rates, points[first, 1]))


def rate_curve(index, *, replications=1000):
    groups, operating = {}, {}
    for m in METHODS:
        means = day_means(index, lambda g: np.asarray(g[m]['curve']))
        groups[m] = np.array(list(means.values()))
        paid = day_means(index, lambda g: [[g[m]['paid'][str(c)]['asks'],
                                            g[m]['paid'][str(c)]['travel_meters']] for c in PRICES])
        operating[m] = np.array(list(paid.values()))  # [day, price, (ask rate, distance)]
    days = list(means)
    rng = np.random.default_rng(2030)
    # Resample the same days for every threshold, method and seed.
    strata = [[i for i,(h,_) in enumerate(days) if h == hh] for hh in sorted({k[0] for k in days})]
    ix = np.concatenate([rng.choice(s, (replications,len(s)), replace=True) for s in strata], axis=1)
    boot = {m: a[ix].mean(1) for m,a in groups.items()}
    curves = {m: a.mean(0) for m,a in groups.items()}
    def compare(target, srf_distance, target_draws, distance_draws, method):
        competitor = interpolate_rate(curves[method], target)
        estimate = None if competitor is None or srf_distance is None else competitor - srf_distance
        draws = []
        for curve, rate, distance in zip(boot[method], target_draws, distance_draws):
            value = interpolate_rate(curve, rate)
            if value is not None and distance is not None:
                draws.append(value - distance)
        eligible = estimate is not None and len(draws) == replications
        return dict(competitor_minus_srf_m=estimate, target_rate=float(target), valid_bootstraps=len(draws),
                    requested_bootstraps=replications, ci95=np.quantile(draws, [.025, .975]).tolist() if eligible else None)

    matched = {}
    for target in (0., .1, .25, .5, .75, 1.):
        distances = [interpolate_rate(curve, target) for curve in boot['srf']]
        matched[str(target)] = {
            method: compare(target, interpolate_rate(curves['srf'], target), [target]*replications, distances, method)
            for method in METHODS if method != 'srf'
        }
    # At each price compare the actual deployed SRF policy to a competitor at its achieved rate.
    # Its estimated rate and distance move together in every paired bootstrap draw.
    actual = operating['srf'].mean(0)
    draws = operating['srf'][ix].mean(1)
    at_price = {}
    for i, price in enumerate(PRICES):
        at_price[str(price)] = {
            method: compare(*actual[i], draws[:, i, 0], draws[:, i, 1], method)
            for method in METHODS if method != 'srf'
        }
    return dict(thresholds={m: list(ENTROPY_GRID if m == 'slate_entropy' else VOI_GRID) for m in METHODS},
                points={m: a.tolist() for m, a in curves.items()}, matched_distance=matched,
                matched_at_srf_paid_rate=at_price,
                paid_operating_points={m: dict(zip(map(str, PRICES), values.mean(0).tolist()))
                                       for m, values in operating.items()})


def ceilings(indices):
    measures = {
        'oracle_m': lambda r: r['oracle_m'],
        'oracle_cost': lambda r: r['oracle_m']+INSPECT*r['oracle_visits'],
        'navigation_m': lambda r: r['no_ask']['travel_meters'],
        'distance_headroom_m': lambda r: r['no_ask']['travel_meters']-r['oracle_m'],
        'cost_headroom': lambda r: r['no_ask']['total_cost']-r['oracle_m']-INSPECT*r['oracle_visits'],
        'single_top1': lambda r: r['forecast']['single_top1'],
    }
    out = {s:{k:day_ci(day_means(index, lambda g: f(g['srf']))) for k,f in measures.items()}
           for s,index in indices.items()}
    if set(indices) == set(SENSORS):
        native, transparent = (indices[s] for s in SENSORS)
        if native.keys() != transparent.keys():
            raise ValueError('Unpaired sensor arms')
        merged = {}
        for key, g in native.items():
            r, ref = g['srf'], transparent[key]['srf']
            if any(r[k] != ref[k] for k in ('step','family','query','truth','oracle_m','oracle_visits')):
                raise ValueError(f'Sensor pairing mismatch at {key}')
            merged[key] = (r, ref)
        out['native_minus_transparent'] = {k:day_ci(day_means(merged, lambda pair: f(pair[0])-f(pair[1])))
                                           for k,f in measures.items()}
    return out


def markdown(summaries, ceiling, rates):
    def fmt(x):
        return f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
    lines = ['# Interactive SRF · Stage 1 Go/No-Go', '',
             '每种传感模式下，各方法共享 1,620 个配对回合。主检验以 30 个住户日为统计单位。'
             'G_nav、Δ、DiD 的正值表示节省。原生闭柜模式下，只有 G_nav、Δ SRF(6)、DiD(6) '
             '的 95% 区间下界均大于零才判为 Go。', '']
    lines.extend(['历史 Upgrade 3 中 SRF 的行走余量为 0.9142 m（23.4225 − 22.5083）。'
                  '本表的曝光效应用同一公共地图、巡检轨迹和规划器重跑的两种传感模式计算。', ''])
    for sensor, s in summaries.items():
        status = ('Go' if s['go_at_6m'] else 'No-Go') if sensor=='native_closed' else '透明巡检对照'
        lines += [f'## {sensor} · {status}', '', f"纯导航增益 G_nav 为 {fmt(s['G_nav'])}。",
                  f"SRF 禁问行走至全知最短路的余量为 {fmt(ceiling[sensor]['distance_headroom_m'])} m。", '',
                  '| 问价 (m) | Δ SRF | Δ Shuffled | DiD |', '|---:|---:|---:|---:|']
        for c, row in s['prices'].items():
            lines += ['| '+' | '.join([c, *(fmt(row[k]) for k in ('Delta_srf','Delta_shuffled','DiD'))])+' |']
        lines += ['', '| 方法 | 禁问总代价 | 6 m 总代价 | 6 m 行走 | 6 m 问率 |',
                  '|---|---:|---:|---:|---:|']
        for m, row in s['methods'].items():
            arm = row['arms']['6']
            lines += ['| '+' | '.join([m,fmt(row['C_no_ask']), *(fmt(arm[k]) for k in ('total_cost','travel_meters','asks'))])+' |']
        lines += ['', '| 同问率行走差 (基线 − SRF)，m | 25% | 50% | 75% |','|---|---:|---:|---:|']
        for m in METHODS[1:]:
            vals = []
            for t in ('0.25','0.5','0.75'):
                d = rates[sensor]['matched_distance'][t][m]
                vals.append(fmt(dict(mean=d['competitor_minus_srf_m'],ci95=d['ci95'])) if d['ci95'] else '超出共同支持')
            lines += ['| '+' | '.join([m,*vals])+' |']
        lines += ['']
    if 'native_minus_transparent' in ceiling:
        lines += ['相对透明巡检，闭柜巡检的行走余量变化为 '+fmt(ceiling['native_minus_transparent']['distance_headroom_m'])+' m。','']
    return '\n'.join(lines)+'\n'


def validation_classical(data, episodes, args):
    """Freeze HMM time blending and tree MI cutoff using validation only."""
    val = data['splits']['val']
    # A blinded filter still interpolates its stationary train marginal after a transition.
    trials = []
    for blend in (.02,.08,.2):
        hmm = ECROMHMMFilter(data, tod_blend=blend, clock_blind=args.clock_blind, dock_gap=args.dock_gap,
                             p_det=args.p_det)
        scores = []
        for ep in episodes:
            q, t, day = ep['query'], ep['step'], ep['day']
            p = hmm.physical_marginals(val['history'][day], q, t, window=args.window)
            probability = p[np.arange(len(q)), val['rec'][day, t, q]]
            scores.append(np.mean(-np.log((1 - HMM_FLOOR) * probability + HMM_FLOOR / p.shape[1])))
        trials.append((float(np.mean(scores)), blend))
    _, blend = min(trials)
    mi_trials = []
    for mi in (.01,.03,.06):
        _, tree = classical_models(data, args, blend, mi)
        scores = []
        for ep in episodes:
            q, t, day = ep['query'], ep['step'], ep['day']
            draws = tree.sample_physical(val['history'][day], q, t, window=args.window,
                                         samples=args.sel_samples, rng=ep_rng(ep, 41, 713))
            # Exact Brier of the empirical physical joint, without allocating R**Q.
            unique, counts = np.unique(draws, axis=0, return_counts=True)
            freq = counts / len(draws)
            scores.append(1 + freq@freq - 2*freq[(unique==val['rec'][day,t,q]).all(1)].sum())
        mi_trials.append((float(np.mean(scores)), mi))
    return dict(blend=blend, mi=min(mi_trials)[1], val_hmm_nll=trials, val_tree_brier=mi_trials)


def load_or_fit(path, fit):
    if not path.is_file():
        write_json(path, fit())
    return json.loads(path.read_text())


def run_household(args, sensor, hh, device):
    target = args.run/'shards'/sensor/hh
    data = load_stage1_household(args.homer_root, hh, cache_dir=args.cache_dir, sensor=sensor,
                                 patrol_seed=args.patrol_seed, patrol_per_step=args.patrol_per_step,
                                 open_exposure=args.open_exposure, p_det=args.p_det)
    if [len(data['splits'][s]['slot']) for s in ('train','val','test')] != [55,10,10]:
        raise ValueError('Production requires chronological 55/10/10 splits')
    verify_or_create(target/'audit.json', data['audit'])
    val_eps = build_eval_episodes(data, 'val', per_day_per_family=3, seed=2026)
    tests = build_eval_episodes(data, 'test', per_day_per_family=6, seed=2027)
    params = load_or_fit(target/'classical.json', lambda: validation_classical(data, val_eps, args))
    classical = classical_models(data, args, params['blend'], params['mi'])
    for seed in SEEDS:
        directory = target/str(seed)
        days = [d for d in range(10) if not (directory/f'day_{d}.jsonl.gz').is_file()]
        if not days:
            continue
        models = {kind: train_model(kind, directory/f'{kind}.pt', data, val_eps, args, seed, device)
                  for kind in ('srf','vanilla')}
        lock = load_or_fit(directory/'validation.json', lambda: tune(data, val_eps, models['srf'], args, seed, device))
        for day in days:
            eps = [ep for ep in tests if ep['day'] == day]
            rows = list(evaluate(data, sensor, eps, models, classical, lock, args, seed, device))
            if len(paired_index(rows, require_full=False)) != 18:
                raise ValueError(f'Incomplete test day {day}')
            write_rows(directory/f'day_{day}.jsonl.gz', rows)
            print(f'{sensor} {hh} seed={seed} day={day} complete', flush=True)


def publish(args, protocol):
    indices, audits, locks = {}, {}, {}
    for sensor in SENSORS:
        path = args.run/'shards'/sensor
        shards = [path/h/str(s)/f'day_{d}.jsonl.gz' for h in HOUSEHOLDS for s in SEEDS for d in range(10)]
        if not all(f.is_file() for f in shards):
            if sensor in args.sensors:
                raise RuntimeError(f'Incomplete requested sensor {sensor}')
            continue
        rows = [r for f in shards for r in read_rows(f)]
        indices[sensor] = paired_index(rows)
        audits[sensor] = {h:json.loads((path/h/'audit.json').read_text()) for h in HOUSEHOLDS}
        locks[sensor] = {h:dict(classical=json.loads((path/h/'classical.json').read_text()),
                                seeds={str(s):json.loads((path/h/str(s)/'validation.json').read_text()) for s in SEEDS})
                         for h in HOUSEHOLDS}
    write_artifacts(args.run, protocol, indices, audits, locks)


def write_artifacts(directory, protocol, indices, audits, locks):
    summary = {s:paired_summary(index) for s,index in indices.items()}
    rate = {s:rate_curve(index) for s,index in indices.items()}
    ceiling = ceilings(indices)
    if len(audits) == 2 and any(audits[SENSORS[0]][hh]['paired_world'] != audits[SENSORS[1]][hh]['paired_world'] for hh in HOUSEHOLDS):
        raise RuntimeError('Sensor arms differ in source data, public map or patrol visits')
    write_rows(directory/'episodes.jsonl.gz', (r for index in indices.values() for group in index.values() for r in group.values()))
    write_json(directory/'paired_summary.json', summary)
    write_json(directory/'rate_curve.json', rate)
    planning = {}
    for sensor, index in indices.items():
        planning[sensor] = {}
        for method in METHODS:
            method_audit = {}
            for c in PRICES:
                paid = [g[method]['paid'][str(c)] for g in index.values()]
                method_audit[str(c)] = dict(
                    episodes=len(paid), asked=sum(r['asks'] for r in paid),
                    unknown=sum(r['asks'] and r['ask_answer'] == -1 for r in paid),
                    oos_answers=sum(r['oos_answer'] for r in paid),
                    exhausted_episodes=sum(r['empirical_exhausted'] for r in paid))
            planning[sensor][method] = method_audit
    write_json(directory/'ceiling_and_audit.json', dict(planner_audit=planning,
        ceilings=ceiling, native_data_audit=audits,
        legacy_reference=dict(srf_lookahead_m=23.4225, oracle_m=22.5083, headroom_m=.9142,
                              source='results/2026-12-04_upgrade3_homer_closed_loop/upgrade3_homer_docked_report.md')))
    with atomic_path(directory/'go_nogo_report.md') as tmp:
        tmp.write_text(markdown(summary, ceiling, rate))
    artifacts = ('episodes.jsonl.gz', 'paired_summary.json', 'rate_curve.json', 'ceiling_and_audit.json', 'go_nogo_report.md')
    hashes = {}
    for name in artifacts:
        digest = hashlib.sha256()
        with (directory/name).open('rb') as artifact:
            for chunk in iter(lambda: artifact.read(1024*1024), b''):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    write_json(directory/'protocol.json', dict(**protocol, completed_sensors=list(indices), validation_locks=locks,
                                              artifact_sha256=hashes))


def main(argv=None):
    args = parse_args(argv)
    device = verify_gpu_allocation()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run/'.stage1.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another process owns {args.run}') from error
        protocol = config(args)
        verify_or_create(args.run/'configuration.json', protocol)
        for sensor in dict.fromkeys(args.sensors):
            for hh in HOUSEHOLDS:
                run_household(args, sensor, hh, device)
        publish(args, protocol)


if __name__ == '__main__':
    main()
