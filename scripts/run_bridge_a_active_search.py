"""Lock active-search shrinkage on validation and compare policies on paired test draws."""

from bridge_experiment import (
    SEEDS, SEARCH_METRICS, arguments, ci_table, comparisons, experiment, independent_ordinary_transfer, neural_rows,
    neural_samples, save_report, score, search_summary, search_tables, stream,
)
from latentworld.active_search import run_search_episode
from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, evaluations, households, public_house
from latentworld.complex_graphical import OnlineChowLiuForest
from latentworld.complex_metrics import sample_independent_marginals
from latentworld.complex_routines import complex_training_marginals
from latentworld.complex_v4_flow import V4BeliefPropLocalGateForecaster
from latentworld.medium_data import load_pt

POLICIES = ('raw_greedy', 'reg_greedy', 'active')
MODELS = ('v4_flow', 'v4_ar')
BASELINES = ('chow_liu_forest', 'bayesian')


def v4_samples(args, refs, cfg, device, seed, method, count):
    from run_complex_v3_val import condition_v3

    model = V4BeliefPropLocalGateForecaster(cfg['width'], cfg['steps'], k=cfg['candidates_per_object'],
                                            relation_window=60, redraw=cfg['redraw']).to(device)
    model.load_state_dict(load_pt(args.run / str(seed) / f'{method}.pt')['model'])
    return neural_samples(model, condition_v3, refs, cfg, args.v2_run / 'cache', device, seed,
                          method.split('_')[-1], count)


def lock_search(args, cfg, device):
    path = args.run / 'active_search_locked.json'
    if path.exists():
        return read_json(path)
    refs = evaluations(households(args.dataset, 'val', cfg), cfg)
    totals = dict.fromkeys((0., 4., 8., 16., 32., 64.), 0.)
    for ref, draws, _, _ in v4_samples(args, refs, cfg, device, 41, 'v4_flow', cfg['selection_samples']):
        truth = answer(*ref)
        for kappa in totals:
            episode = run_search_episode(draws, truth, cfg['candidates_per_object'], stream(41, ref, 555),
                                         policy='active', kappa_0=kappa)
            totals[kappa] += episode['checks']
    lock = dict(kappa_0=min(totals, key=totals.get), seed=41, samples=cfg['selection_samples'],
                val_queries=len(refs), mean_checks={str(k): v / len(refs) for k, v in totals.items()})
    write_json(path, lock)
    return lock


def evaluate(args, cfg, device, seed, kappa):
    dest = args.run / str(seed) / 'bridge_a_active_test.json.gz'
    if dest.exists():
        return read_json(dest)
    refs = evaluations(households(args.dataset, 'test', cfg), cfg)
    k, count = cfg['candidates_per_object'], cfg['evaluation_samples']
    locked = read_json(args.run / 'chow_liu_locked.json')['best']
    forest = OnlineChowLiuForest(redraw=cfg['redraw'], **{key: locked[key] for key in
                                                          ('alpha', 'beta', 'mi_thresh', 'use_partial')})
    rows = []
    for method in MODELS:
        samples = v4_samples(args, refs, cfg, device, seed, method, count)
        rows.extend(neural_rows(method, samples, seed, k, POLICIES, kappa))
    for ref in refs:
        f, t = ref
        pub = public_house(f)
        query = pub['queries'][t]
        hist, flags = pub['history'][:t + 1], pub['reset'][:t + 1]
        draws, _ = forest.sample(hist, flags, query, t, samples=count, rng=stream(seed, ref, 61001))
        rows.append(score(ref, seed, 'chow_liu_forest', draws, k, POLICIES, kappa))
        probs = complex_training_marginals(hist[:, query], flags, cfg['redraw'])[-1]
        draws = sample_independent_marginals(probs, count, stream(seed, ref, 104))
        rows.append(score(ref, seed, 'bayesian', draws, k, POLICIES, kappa))
    write_json(dest, rows)
    return rows


def report(run, rows, lock):
    summary = search_summary(rows, POLICIES)
    lines = ['# Bridge A active joint search', '',
             f"Validation selected κ₀ = {lock['kappa_0']:g} on 48 houses. "
             'Test results cover 192 houses and three seeds, with 1,024 shared draws per neural/shuffled pair.',
             'FA@b is the fraction of episodes with all objects found within b checks.']
    search_tables(lines, summary, per_cell=True)
    transfer = independent_ordinary_transfer(lines, rows, MODELS, POLICIES)
    cis = comparisons(rows, MODELS, BASELINES, ('active',), SEARCH_METRICS)
    ci_table(lines, cis)
    summary.update(validation=lock, independent_ordinary_transfer=transfer, paired_ci95=cis)
    save_report(run, 'bridge_a_summary.json', 'bridge_a_active_search_report.md', summary, lines)


def main():
    args = arguments(__doc__)
    with experiment(args, 'bridge_a') as (cfg, device):
        lock = lock_search(args, cfg, device)
        rows = []
        for seed in SEEDS:
            rows.extend(evaluate(args, cfg, device, seed, lock['kappa_0']))
        report(args.run, rows, lock)


if __name__ == '__main__':
    main()
