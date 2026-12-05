"""Run the paired blind Benchmark 2 confirmation. --cpu-smoke is a separate tiny protocol."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.append(str(ROOT / '.deps/discrete_flow'))

import b2_blind_training as training
from latentworld.active_search import permute_marginals_exact
from latentworld.b2_blind_interactive import cost_maps, prepare_split
from latentworld.blind_routine_flow import BlindBayesianFilter, public_house
from latentworld.common import digest, read_json, write_json
from latentworld.complex_data import evaluations, private_house
from latentworld.complex_graphical import binary_auroc_auprc
from latentworld.complex_routines import FAMILIES_V2
from latentworld.voi_query_planner import forecast_scores, independent_belief, probe_substitute, run_policy_sweep
from run_upgrade3_homer import verify_gpu_allocation

COSTS = {'unit_check': (1, 1.5, 2, 3, 4), 'room_travel': (2, 4, 6, 8, 12)}
PRIMARY = {'unit_check': 2, 'room_travel': 6}
# Finite endpoints encode always/never. Ties at a trigger keep inspecting.
ENTROPY = (-1., 0., .04, .08, .16, .25, .4, .6, .8, 1., 1.4, 2.)
VOI = {'unit_check': (-1., 0., .5, 1., 1.5, 2., 3., 4., 1e5),
       'room_travel': (-1., 0., 1., 2., 4., 6., 8., 12., 20., 1e5)}
METHODS = ('clean_flow', 'clean_flow_shuffled', 'slate_entropy', 'clean_ar', 'clean_ar_shuffled',
           'vanilla_blind_flow', 'vanilla_blind_ar', 'blind_chow_liu', 'blind_bayesian')
DEFAULT_RUN = ROOT / 'runs/b2_confirmatory_20261205'


def configuration(smoke):
    cfg = read_json(ROOT / 'configs/complex_routines_v2.json')
    for key in ('codec', 'normalizer', 'protocol'):
        del cfg[key]
    cfg['offsets']['test'] = 7800000
    cfg.update(smoke=smoke, methods=list(METHODS), costs=COSTS, primary=PRIMARY)
    if smoke:
        cfg.update(train=3, val=3, test=3, steps=2, times=[2], ordinary_eval=[1], seeds=[41],
                   updates=1, validate_every=1, batch_size=2, width=8, evaluation_samples=8,
                   selection_samples=8)
    return cfg


def freeze_protocol(run, cfg):
    import flow_matching

    paths = [Path(__file__), Path(training.__file__), ROOT / 'configs/complex_routines_v2.json',
             ROOT / 'requirements-joint-location.txt', ROOT / 'scripts/run_upgrade3_homer.py',
             ROOT / 'vendor/sgm/priors/detailed_prior_graph.pickle']
    paths.extend(ROOT / 'src/latentworld' / (name + '.py') for name in
                 ('b2_blind_interactive', 'voi_query_planner', 'blind_routine_flow', 'complex_routines',
                  'complex_flow', 'complex_v4_flow', 'complex_v3_flow', 'complex_metrics', 'complex_graphical',
                  'complex_data', 'active_search', 'extended_metrics', 'common'))
    paths.extend(sorted((ROOT / 'vendor/sgm/memsearch').glob('*.py')))
    flow_root = Path(flow_matching.__file__).resolve().parent
    flow_hash = digest({str(p.relative_to(flow_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(flow_root.rglob('*.py'))})
    spec = dict(config=cfg, inputs={str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in paths},
                versions=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                              flow_matching_source_hash=flow_hash, cuda=torch.version.cuda,
                              cudnn=torch.backends.cudnn.version(), cudnn_deterministic=torch.backends.cudnn.deterministic,
                              cublas_workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
                              accelerator='cpu' if cfg['smoke'] else torch.cuda.get_device_name(0)),
                encoder='Deterministic 48-dimensional public semantic, support/topology and causal patrol features. '
                        'All four neural models start from scratch. No LG-VAE checkpoint or normalizer.',
                eval_order='Freeze all seeds, forecasters, smoothing and entropy thresholds on validation first. '
                           'One slot-draw array per predictor/seed/house/step across both maps and all prices.',
                maps=dict(hub_to_room=3.5, room_to_furniture=1.75, inspect_cost=1, p_unknown=0, ask_budget=1),
                thresholds=dict(entropy=ENTROPY, voi=VOI),
                selection='Joint Brier with 256 draws at checkpoint selection (production). Lock smoothing '
                          'by exact mixture joint NLL and entropy thresholds by realized validation cost '
                          'at the deployed sample size. Shuffled and entropy arms inherit parent smoothing. '
                          'Blind Bayesian uses its exact positive independent marginals.',
                features='16 signed hash coordinates for node type, label and category, 16 for public '
                         'support neighbors and rooms, 16 causal inspection features with half-lives 1,4,16,64.',
                inference='Candidates share a route library before observing the answer. Replan after physical '
                          'inspections. Neither the room tour nor the multivariate Bellman policy is claimed optimal.',
                shadow='At the paid trigger enumerate uniform orders of remaining legal sites for that object. '
                       'Report expected physical cost without an ask, replaying the matched continuation.',
                statistics='First average paired seeds and steps within household. Percentile household bootstrap '
                           'within each family, identical cluster weights across arms. Descriptive secondary CIs.',
                primary_contrast='(C_clean_none-C_clean_paid) - (C_shuffle_none-C_shuffle_paid). '
                                 'Flow primary, AR replication. Positive favors selective coupling.',
                cell='Forced redraw schedule versus ordinary schedule (ordinary may also redraw stochastically).')
    key = digest(spec)
    path = run / 'b2_protocol.json'
    if path.exists() and read_json(path)['protocol_hash'] != key:
        raise ValueError('Existing run has different code, configuration or environment. Choose a fresh --run.')
    if not path.exists():
        write_json(path, dict(protocol_hash=key, **spec))
    return key


def query_data(ref):
    prefix, step = ref
    pub = public_house(prefix)
    query = pub['queries'][step]
    support = pub['support'][query]
    if support.shape != (6, 4) or not np.array_equal(np.sort(support.ravel()), np.arange(24)):
        raise ValueError('Each evaluation group must partition the 24 sites into six public supports')
    truth = np.asarray(private_house(prefix)['target'][step])[query]
    return support, truth


def tune_entropy(predictions, smoothing):
    """Same validation trajectories for every threshold. Minimize mean realized total cost by price."""
    loss = {mode: np.zeros((len(prices), len(ENTROPY))) for mode, prices in COSTS.items()}
    maps = {}
    for ref, draws, _ in predictions:
        prefix, _ = ref
        if prefix.parent.parent.name != 'val':
            raise ValueError('Entropy thresholds require validation households')
        if prefix not in maps:
            maps[prefix] = cost_maps(read_json(prefix.with_suffix('.public.json.gz')))
        support, truth = query_data(ref)
        belief = training.b2_belief(draws, support, 24, **smooth_params(smoothing))
        policies = {i: ('entropy', 0., h) for i, h in enumerate(ENTROPY)}
        for mode, prices in COSTS.items():
            episodes = run_policy_sweep(belief, truth, maps[prefix][mode], 24, policies=policies)
            for i, row in episodes.items():
                loss[mode][:, i] += row['total_cost'] + np.asarray(prices) * row['asks']
    if not maps:
        raise ValueError('Empty validation set')
    # Prefer the larger (more conservative) threshold on exact cost ties.
    return {mode: {str(c): ENTROPY[len(ENTROPY)-1-np.argmin(values[::-1])]
                   for c, values in zip(COSTS[mode], costs)} for mode, costs in loss.items()}


def smooth_params(lock):
    return {key: lock[key] for key in ('epsilon', 'beta')}


def fit_and_lock(run, cfg, train, val, device):
    cache = run / 'node_cache'
    refs = evaluations(val, cfg)
    baseline_path = run / 'baseline_validation.json'
    if not baseline_path.exists():
        write_json(baseline_path, training.lock_baselines(refs, cfg))
    classical = read_json(baseline_path)
    locks, models, diagnostics = {}, {}, {}
    for seed in cfg['seeds']:
        models[seed], diagnostics[seed] = {}, {}
        lock_path = run / f'validation_{seed}.json'
        for method in training.MODEL_NAMES:
            model, meta = training.train_model(method, seed, cfg, train, refs, run, device, node_cache=cache)
            models[seed][method], diagnostics[seed][method] = model, meta
        if not lock_path.exists():
            params = {}
            for method, model in models[seed].items():
                pred = list(training.neural_predictions(model, method, refs, cfg, seed, cfg['evaluation_samples'],
                                                        device, node_cache=cache))
                params[method] = training.lock_smoothing(pred, cfg)
                if method == 'clean_flow':
                    thresholds = tune_entropy(pred, params[method])
            forest = ((ref, *training.classical_prediction('blind_chow_liu', ref, classical, seed,
                                                            cfg['evaluation_samples'])) for ref in refs)
            params['blind_chow_liu'] = training.lock_smoothing(forest, cfg)
            write_json(lock_path, dict(smoothing=params, entropy=thresholds))
        locks[seed] = read_json(lock_path)
    return models, classical, locks, diagnostics


def policy_grid(mode, entropy_lock, use_entropy):
    prices = COSTS[mode]
    grid = {'none': ('none', 0., 0.)}
    for i, c in enumerate(prices):
        grid[f'p{i}'] = ('voi', c, c)
        if use_entropy:
            grid[f'e{i}'] = ('entropy', c, entropy_lock[str(c)])
    for i, threshold in enumerate(VOI[mode]):
        grid[f'v{i}'] = ('voi', 0., threshold)
    if use_entropy:
        for i, threshold in enumerate(ENTROPY):
            grid[f'h{i}'] = ('entropy', 0., threshold)
    return grid


def compact(row):
    return {k: row[k] for k in ('total_cost', 'travel_meters', 'visits', 'asks', 'ask_object', 'ask_visit',
                                 'ask_voi', 'empirical_exhausted', 'found_all')}


def evaluate_belief(belief, truth, maps, lock, with_entropy):
    outputs, entropy_outputs = {}, {}
    for mode, prices in COSTS.items():
        dist = maps[mode]
        sweep = run_policy_sweep(belief, truth, dist, 24, policies=policy_grid(mode, lock['entropy'][mode],
                                 with_entropy), return_trace=True)
        for is_entropy in ([False, True] if with_entropy else [False]):
            grid = ENTROPY if is_entropy else VOI[mode]
            curve = []
            for i in range(len(grid)):
                row = sweep[f"{'h' if is_entropy else 'v'}{i}"]
                curve.append([row['asks'], row['visits'], row['travel_meters']])
            paid = {}
            for i, c in enumerate(prices):
                row = sweep[f"{'e' if is_entropy else 'p'}{i}"]
                result = compact(row)
                if not is_entropy:
                    sub = probe_substitute(row, belief, truth, dist, 24, ask_cost=c, cost_model=mode)
                    result['probe_cost'] = float(sub['total_cost'])
                    if mode == 'unit_check' and result['probe_cost'] - row['total_cost'] > row['asks'] * (1.5-c) + 1e-8:
                        raise ArithmeticError('Matched physical substitute violated the unit-check bound')
                paid[str(c)] = result
            (entropy_outputs if is_entropy else outputs)[mode] = dict(no_ask=compact(sweep['none']),
                                                                       paid=paid, curve=curve)
    return outputs, entropy_outputs


def predict_house_neural(prefix, seed, models, cfg, cache, device):
    refs = evaluations([prefix], cfg)
    out = {}
    for m, model in models.items():
        preds = list(training.neural_predictions(model, m, refs, cfg, seed, cfg['evaluation_samples'],
                                                 device, node_cache=cache))
        if [r for r, _, _ in preds] != refs:
            raise RuntimeError('Prediction stream order differs from test manifest')
        out[m] = [(draws, edges) for _, draws, edges in preds]
    return out


def evaluate_house_from_preds(prefix, seed, neural_preds, classical, lock, cfg):
    refs = evaluations([prefix], cfg)
    maps = cost_maps(read_json(prefix.with_suffix('.public.json.gz')))
    streams = {m: iter(items) for m, items in neural_preds.items()}
    pub, priv = public_house(prefix), private_house(prefix)
    records = []
    for ref in refs:
        _, t = ref
        q = pub['queries'][t]
        support, truth = query_data(ref)
        legal = np.zeros((6, 24), dtype=bool)
        legal[np.arange(6)[:, None], support] = True
        row = dict(house=int(prefix.parent.name), step=t+1, seed=seed, family=priv['family'],
                   timing='redraw' if t+1 in cfg['times'] else 'ordinary', methods={})
        for method in (*training.MODEL_NAMES, 'blind_chow_liu', 'blind_bayesian'):
            variants = {}
            if method == 'blind_bayesian':
                filt = BlindBayesianFilter(**classical[method])
                p = filt.probabilities(pub['history'][:t+1], q, t)
                variants[method] = (independent_belief(p, support, np.ones_like(support, bool), 24,
                                                        floor=0., legal_sites=legal), None)
                edges = {}
            else:
                if method in streams:
                    draws, edges = next(streams[method])
                else:
                    draws, edges = training.classical_prediction(method, ref, classical, seed, cfg['evaluation_samples'])
                arrays = {method: draws}
                if method in ('clean_flow', 'clean_ar'):
                    rng = np.random.default_rng([seed, row['house'], t, 88001])
                    arrays[method+'_shuffled'] = permute_marginals_exact(draws, rng)
                for name, draws_slot in arrays.items():
                    variants[name] = (training.b2_belief(draws_slot, support, 24,
                                      **smooth_params(lock['smoothing'][method])),
                                      hashlib.sha256(draws_slot.astype('u1').tobytes()).hexdigest())
            for name, (belief, sample_hash) in variants.items():
                forecast = forecast_scores(belief, truth)
                modes, entropy_modes = evaluate_belief(belief, truth, maps, lock, name == 'clean_flow')
                row['methods'][name] = dict(forecast=forecast, draws_sha256=sample_hash, modes=modes)
                if entropy_modes:
                    row['methods']['slate_entropy'] = dict(forecast=forecast, draws_sha256=sample_hash,
                                                            modes=entropy_modes)
            if priv['family'] == 'mixed' and '|g*R|' in edges:
                a, b = np.triu_indices(len(q), 1)
                coupled = np.asarray(priv['coupled'], bool)[q]
                row['edge_labels'] = (coupled[a] & coupled[b]).tolist()
                row.setdefault('edge_scores', {})[method] = np.asarray(edges['|g*R|'])[a,b].tolist()
        records.append(row)
    return records


def evaluate_house(prefix, seed, models, classical, lock, cfg, cache, device):
    neural_preds = predict_house_neural(prefix, seed, models, cfg, cache, device)
    return evaluate_house_from_preds(prefix, seed, neural_preds, classical, lock, cfg)


def _eval_shard_worker(args):
    prefix, seed, neural_preds, classical, lock, cfg, shard_id, path = args
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    batch = evaluate_house_from_preds(prefix, seed, neural_preds, classical, lock, cfg)
    validate_shard(batch, prefix, seed, cfg)
    write_json(path, dict(shard_id=shard_id, records=batch))
    return batch


def metrics(row, mode):
    """All contrasts are formed within the same house, step, seed and physical world."""
    vals, deltas, no_ask = {}, {}, {}
    for method in METHODS:
        arm = row['methods'][method]
        data = arm['modes'][mode]
        base = data['no_ask']
        no_ask[method] = base['total_cost']
        vals.update({f'{method}/forecast/{k}': v for k, v in arm['forecast'].items()})
        vals[f'{method}/C_no_ask'] = base['total_cost']
        vals[f'{method}/no_ask_travel'] = base['travel_meters']
        vals[f'{method}/no_ask_visits'] = base['visits']
        for c in COSTS[mode]:
            point = data['paid'][str(c)]
            if not base['found_all'] or not point['found_all']:
                raise ValueError('Incomplete physical retrieval')
            ask = point['asks']
            if not np.isclose(point['total_cost'], point['travel_meters'] + point['visits'] + ask*c):
                raise ValueError('Incorrect paid physical cost')
            d = base['total_cost'] - point['total_cost']
            deltas[method, c] = d
            prefix = f'{method}/{c}/'
            vals.update({prefix + k: point[k] for k in ('total_cost','asks','visits','travel_meters')})
            vals[prefix + 'Delta'] = d
            if mode == 'unit_check':
                for budget in (6, 8, 10, 12):
                    vals[prefix + f'FA@{budget}'] = int(point['visits'] <= budget)
            if 'probe_cost' in point:
                vals[prefix + 'probe_minus_paid'] = point['probe_cost'] - point['total_cost']
                vals[prefix + 'probe_cost'] = point['probe_cost']
                vals[prefix + 'triggered_with_model_voi_above_1.5'] = int(ask and point['ask_voi'] > 1.5+1e-10)
    for parent in ('clean_flow', 'clean_ar'):
        shuffle = parent + '_shuffled'
        vals[parent+'/G_nav'] = no_ask[shuffle] - no_ask[parent]
        for c in COSTS[mode]:
            vals[f'{parent}/{c}/DiD'] = deltas[parent,c] - deltas[shuffle,c]
    for c in COSTS[mode]:
        flow_cost = no_ask['clean_flow'] - deltas['clean_flow',c]
        for m in METHODS:
            vals[f'vs_clean_flow/{m}/{c}/excess_paid_cost'] = no_ask[m] - deltas[m,c] - flow_cost
    return vals


def bootstrap_weights(families, reps):
    """Each replicate draws the original number of households within every family."""
    rng = np.random.default_rng(20261205)
    fam = np.asarray(families)
    weights = np.zeros((reps, len(fam)))
    for family in sorted(set(fam)):
        ix = np.flatnonzero(fam == family)
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), size=reps)
    return weights / len(fam)


def mixed_edges(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['family'] == 'mixed':
            groups[r['house'], r['step']].append(r)
    out = {}
    for model in ('clean_flow', 'clean_ar'):
        labels, scores = [], []
        for group in groups.values():
            labels.extend(group[0]['edge_labels'])
            scores.extend(np.mean([r['edge_scores'][model] for r in group], axis=0))
        if labels:
            auc, ap = binary_auroc_auprc(labels, scores)
            out[model] = dict(auroc=float(auc), auprc=float(ap), edges=len(scores),
                              positive_prevalence=float(np.mean(labels)))
    return out


def paired_summary(rows, reps):
    result = {}
    for mode in COSTS:
        totals, counts, families = {}, defaultdict(int), {}
        names = None
        for row in rows:
            values = metrics(row, mode)
            if names is None:
                names = tuple(values)
            key = row['house'], row['timing']
            families[row['house']] = row['family']
            if key not in totals:
                totals[key] = np.zeros(len(names))
            totals[key] += [values[name] for name in names]
            counts[key] += 1
        cells = {}
        for family in ('all', *FAMILIES_V2):
            ids = sorted(h for h, f in families.items() if family == 'all' or f == family)
            if not ids:
                continue
            weights = bootstrap_weights([families[h] for h in ids], reps)
            for phase in ('all', 'redraw', 'ordinary'):
                timings = ('ordinary', 'redraw') if phase == 'all' else (phase,)
                mat = np.array([np.mean([totals[h, t]/counts[h, t] for t in timings], axis=0) for h in ids])
                lower, upper = np.quantile(weights @ mat, [.025,.975], axis=0)
                key = 'overall' if (family, phase) == ('all','all') else '/'.join((family,phase))
                cells[key] = dict(houses=len(ids), metrics={k: dict(mean=float(m), ci95=[float(lo),float(hi)])
                       for k, m, lo, hi in zip(names, mat.mean(axis=0), lower, upper)})
        result[mode] = cells
    return dict(paired_records=len(rows), unique_tasks=len({(r['house'], r['step']) for r in rows}),
                households=len({r['house'] for r in rows}), bootstrap_reps=reps, mechanisms=result,
                mixed_gate_times_relation=mixed_edges(rows))


def interpolate_curves(points, rate):
    """Interpolate each bootstrap's adjacent operating points, including its endpoints.

    Thresholds decrease along the reversed array. With identical empirical ask rates the
    nested triggers use identical ask indicators but can ask at different times. Use the
    higher threshold on a rate tie, a rule fixed independently of realized costs.
    """
    curves = np.asarray(points)[:, ::-1, :]
    x = curves[:, :, 0]
    if np.any(np.diff(x, axis=1) < -1e-10):
        raise ValueError('Non-nested rate curve')
    rate = np.broadcast_to(rate, (len(x),))
    if np.any((rate < x[:,0]-1e-10) | (rate > x[:,-1]+1e-10)):
        raise ValueError('Rate is outside observed support')
    hi = np.argmax(x >= rate[:, None]-1e-12, axis=1)
    loc = np.arange(len(x))
    # First occurrence on a plateau for both ends of a mixing segment.
    lower_rate = x[loc, np.maximum(0,hi-1)]
    lo = np.argmax(x >= lower_rate[:,None]-1e-12, axis=1)
    dx = x[loc,hi] - x[loc,lo]
    frac = np.divide(rate-x[loc,lo], dx, out=np.zeros(len(x)), where=dx > 1e-12)
    low, high = curves[loc,lo,1:], curves[loc,hi,1:]
    return low + frac[:,None]*(high-low)


def rate_curve(rows, reps):
    ids = sorted({r['house'] for r in rows})
    by_house = defaultdict(list)
    for row in rows:
        by_house[row['house']].append(row)
    weights = np.vstack((np.full(len(ids), 1/len(ids)),
                         bootstrap_weights([by_house[h][0]['family'] for h in ids], reps)))
    output = {}
    for mode, prices in COSTS.items():
        curves, operating = {}, {}
        for m in METHODS:
            vals = np.array([np.mean([r['methods'][m]['modes'][mode]['curve'] for r in by_house[h]], axis=0)
                             for h in ids])
            curves[m] = (weights @ vals.reshape(len(ids),-1)).reshape(len(weights),-1,3)
            vals = np.array([np.mean([[[p[k] for k in ('asks','visits','travel_meters')]
                                   for p in (r['methods'][m]['modes'][mode]['paid'][str(c)] for c in prices)]
                                   for r in by_house[h]], axis=0) for h in ids])
            operating[m] = (weights @ vals.reshape(len(ids),-1)).reshape(len(weights),-1,3)
        matches = {}
        def compare(label, rates, target):
            block = {}
            for m in METHODS:
                if m == 'clean_flow':
                    continue
                diff = interpolate_curves(curves[m], rates)-target
                values = np.column_stack((diff, diff.sum(axis=1)))
                block[m] = {k: dict(mean=float(col[0]), ci95=np.quantile(col[1:], [.025,.975]).tolist())
                            for k,col in zip(('visits','travel_meters','physical_cost'), values.T)}
            matches[label] = block
        for rate in (.1,.25,.5,.75):
            compare(str(rate), rate, interpolate_curves(curves['clean_flow'], rate))
        for i,c in enumerate(prices):
            point = operating['clean_flow'][:,i]
            compare(f'at_clean_flow_price_{c}', point[:,0], point[:,1:])
        output[mode] = dict(columns=['ask_rate','visits','travel_meters'],
                            thresholds={m: ENTROPY if m=='slate_entropy' else VOI[mode] for m in METHODS},
                            points={m: a[0].tolist() for m,a in curves.items()},
                            paid_points={m: dict(zip(map(str,prices), a[0].tolist())) for m,a in operating.items()},
                            competitor_minus_clean_at_matched_rate=matches)
    return output


def write_report(run, summary, diagnostics, smoke):
    title = 'Benchmark 2 CPU smoke test' if smoke else 'Benchmark 2 blind Joint-VoI confirmation'
    lines = ['# '+title, '', f"{summary['households']} households, {summary['unique_tasks']} distinct tasks, "
             f"{summary['paired_records']} paired seed–task records.",
             '', 'All four forecasters were trained from scratch with the same deterministic 48-dimensional '
             'public-context and patrol-history features. Both cost mechanisms use the same prediction draws. '
             'The Shuffled arms preserve every sampled marginal. SLaTe-PRO-style marginal entropy reduction '
             'uses the Clean Flow belief and a separate validation-selected threshold for each map and price.',
             '', 'Positive DiD measures how much more net value a question adds with Clean Flow than with its '
             'shuffled counterpart. Intervals resample paired households within each dynamics family.',
             '', '| Mechanism | Ask price | No-ask cost | Navigation gain | Net query gain | Flow DiD [95% CI] | AR DiD [95% CI] | Ask rate |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    def ci(record):
        lo,hi = record['ci95']
        return f"{record['mean']:.3f} [{lo:.3f}, {hi:.3f}]"
    if smoke:
        lines[2] += ' One household per family gives degenerate bootstrap intervals in this integration test.'
    for mode, prices in COSTS.items():
        data = summary['mechanisms'][mode]['overall']['metrics']
        for c in prices:
            k = f'clean_flow/{c}/'
            price = f'**{c}**' if c == PRIMARY[mode] else str(c)
            lines.append(f"| {mode} | {price} | {data['clean_flow/C_no_ask']['mean']:.3f} | "
                         f"{ci(data['clean_flow/G_nav'])} | {ci(data[k+'Delta'])} | {ci(data[k+'DiD'])} | "
                         f"{ci(data[f'clean_ar/{c}/DiD'])} | {data[k+'asks']['mean']:.1%} |")
    lines.extend(['', '| Predictor and question policy | Unit cost at 2 | Unit ask rate | Room cost at 6 | Room ask rate |',
                  '|---|---:|---:|---:|---:|'])
    for name in METHODS:
        u = summary['mechanisms']['unit_check']['overall']['metrics']
        r = summary['mechanisms']['room_travel']['overall']['metrics']
        lines.append(f"| {name} | {ci(u[name+'/2/total_cost'])} | {u[name+'/2/asks']['mean']:.1%} | "
                     f"{ci(r[name+'/6/total_cost'])} | {r[name+'/6/asks']['mean']:.1%} |")
    at_two = summary['mechanisms']['unit_check']['overall']['metrics']['clean_flow/2/probe_minus_paid']
    at_six = summary['mechanisms']['room_travel']['overall']['metrics']['clean_flow/6/probe_minus_paid']
    lines.extend(['', 'The matched probe substitute physically locates the queried object before following the '
                  'matched answer continuation. Under unit checks its uniform-order expected extra checks are '
                  'bounded by 1.5 before deducting the question price. At unit price 2 the measured substitute '
                  f'minus paid cost is {ci(at_two)} checks across all tasks (including ties without a trigger); '
                  f'under room travel at price 6 m the measured substitute minus paid cost is {ci(at_six)} m. '
                  'The room metric has no 1.5 m bound. All measured gains concern the implemented '
                  'finite route library.',
                  '', '| Family / timing | Unit DiD at 2 | Room DiD at 6 |',
                  '|---|---:|---:|'])
    for cell in summary['mechanisms']['unit_check']:
        u = summary['mechanisms']['unit_check'][cell]['metrics']['clean_flow/2/DiD']
        r = summary['mechanisms']['room_travel'][cell]['metrics']['clean_flow/6/DiD']
        lines.append(f'| {cell} | {ci(u)} | {ci(r)} |')
    lines.extend(['', '| Mixed-edge score | AUROC | AUPRC | Positive fraction |','|---|---:|---:|---:|'])
    for m,val in summary['mixed_gate_times_relation'].items():
        lines.append(f"| {m} | {val['auroc']:.3f} | {val['auprc']:.3f} | {val['positive_prevalence']:.3f} |")
    lines.extend(['','| Seed | Model | Validation-selected update | Selected hazard | Final hazard |',
                  '|---:|---|---:|---:|---:|'])
    for seed, models in diagnostics.items():
        for method, meta in models.items():
            if method.startswith('clean_'):
                lines.append(f"| {seed} | {method} | {meta['selected']} | {meta['hazard']:.4f} | "
                             f"{meta['validation'][-1]['hazard']:.4f} |")
    tmp = run / 'b2_voi_report.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(run / 'b2_voi_report.md')


def validate_shard(rows, prefix, seed, cfg):
    expected = [(int(prefix.parent.name), t+1, seed) for _, t in evaluations([prefix], cfg)]
    if [(r['house'], r['step'], r['seed']) for r in rows] != expected:
        raise ValueError('Test shard does not match the registered task identities')
    for row in rows:
        if set(row['methods']) != set(METHODS):
            raise ValueError('Incomplete predictor panel')
        for m in METHODS:
            data = row['methods'][m]['modes']
            if set(data) != set(COSTS) or any(set(data[k]['paid']) != set(map(str, C)) for k,C in COSTS.items()):
                raise ValueError('Incomplete paired mechanism or price panel')


def inference_id(models, classical, lock):
    """Bind resumed predictions to the selected weights and locked settings."""
    weights = hashlib.sha256()
    for method in sorted(models):
        for key, parameter in sorted(models[method].state_dict().items()):
            weights.update(f'{method}/{key}\0'.encode())
            weights.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest([weights.hexdigest(), classical, lock])


def run_experiment(run, cfg, device, *, eval_workers=1):
    if eval_workers < 1:
        raise ValueError('eval_workers must be >= 1')
    key = freeze_protocol(run, cfg)
    dataset, cache = run / 'dataset', run / 'node_cache'
    def prepare(split):
        return prepare_split(dataset, cache, split, cfg[split], cfg['offsets'][split], cfg)
    train, val = prepare('train'), prepare('val')
    models, classical, locks, diagnostics = fit_and_lock(run,cfg,train,val,device)
    protocol = read_json(run / 'b2_protocol.json')
    sources = {s: inference_id(models[s], classical, locks[s]) for s in cfg['seeds']}
    protocol.update(validation=dict(classical=classical, by_seed=locks), fits=diagnostics, inference_ids=sources)
    write_json(run / 'b2_protocol.json', protocol)
    test = prepare('test')
    rows = []
    pool = ProcessPoolExecutor(max_workers=eval_workers, mp_context=mp.get_context('spawn')) if eval_workers > 1 else None
    try:
        for seed in cfg['seeds']:
            by_house = {}
            inflight = []
            for prefix in test:
                path = run / 'paired_shards' / str(seed) / (prefix.parent.name+'.json.gz')
                shard_id = digest([key, sources[seed], read_json(prefix.parent/'complete.json')['sha256']])
                if path.exists():
                    shard = read_json(path)
                    if shard['shard_id'] != shard_id:
                        raise ValueError(f'Test shard does not match fitted predictors and household inputs: {path}')
                    batch = shard['records']
                    validate_shard(batch, prefix, seed, cfg)
                    by_house[prefix] = batch
                elif pool is None:
                    batch = evaluate_house(prefix, seed, models[seed], classical, locks[seed], cfg, cache, device)
                    validate_shard(batch, prefix, seed, cfg)
                    write_json(path, dict(shard_id=shard_id, records=batch))
                    by_house[prefix] = batch
                else:
                    neural_preds = predict_house_neural(prefix, seed, models[seed], cfg, cache, device)
                    fut = pool.submit(_eval_shard_worker,
                                      (prefix, seed, neural_preds, classical, locks[seed], cfg, shard_id, path))
                    inflight.append((prefix, fut))
                    if len(inflight) >= eval_workers * 2:
                        done_prefix, done_fut = inflight.pop(0)
                        batch = done_fut.result()
                        validate_shard(batch, done_prefix, seed, cfg)
                        by_house[done_prefix] = batch
            for done_prefix, done_fut in inflight:
                batch = done_fut.result()
                validate_shard(batch, done_prefix, seed, cfg)
                by_house[done_prefix] = batch
            print(f'Completed test evaluation for seed={seed} ({len(test)} households)', flush=True)
            for prefix in test:
                rows.extend(by_house[prefix])
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    reps = 32 if cfg['smoke'] else 1000
    summary = paired_summary(rows, reps)
    summary['training'] = diagnostics
    rate = rate_curve(rows, reps)
    tmp = run / 'b2_episodes.jsonl.gz.tmp'
    with gzip.open(tmp, 'wt', compresslevel=3) as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(run / 'b2_episodes.jsonl.gz')
    write_json(run / 'b2_paired_summary.json', summary)
    write_json(run / 'b2_rate_curve.json', rate)
    write_report(run, summary, diagnostics, cfg['smoke'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--cpu-smoke', action='store_true', help='Tiny two-step, three-house-per-split integration test')
    parser.add_argument('--eval-workers', type=int, default=1, help='Parallel CPU worker processes for test policy sweeps')
    args = parser.parse_args(argv)
    run = args.run or (DEFAULT_RUN.with_name(DEFAULT_RUN.name+'_smoke') if args.cpu_smoke else DEFAULT_RUN)
    if args.cpu_smoke and run.resolve() == DEFAULT_RUN.resolve():
        parser.error('Choose a separate directory for the CPU smoke test')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cpu') if args.cpu_smoke else verify_gpu_allocation()
    if args.cpu_smoke:
        torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    with (run / '.b2.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_experiment(run, configuration(args.cpu_smoke), device, eval_workers=args.eval_workers)


if __name__ == '__main__':
    main()
