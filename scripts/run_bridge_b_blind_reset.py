"""Train and compare blind joint forecasters with validation-locked classical filters."""
from argparse import Namespace
from collections import defaultdict
from itertools import product
import os
import random

import numpy as np
import torch

from bridge_experiment import (
    SEEDS, arguments, ci_table, comparisons, experiment, independent_ordinary_transfer,
    means, neural_rows, neural_samples,
    paired_ci, sample_counts, save_report, score, search_summary, search_tables, stream, table,
)
from latentworld.blind_routine_flow import (
    BlindBayesianFilter, BlindChowLiuForest, BlindVanillaForecaster, CleanSelectiveForecaster,
    blind_vanilla_objective, clean_pair_objective, public_batch_blind, public_house, sample_blind_bayesian,
)
from latentworld.common import read_json, write_json
from latentworld.complex_data import answer as query_answer, evaluations, households
from latentworld.complex_flow import sample_k
from latentworld.complex_graphical import (
    _kruskal_forest, binary_auroc_auprc, exact_forest_posterior_and_sample,
)
from latentworld.extended_metrics import brier_from_counts
from latentworld.medium_data import load_pt, save_pt

MODELS = ('clean_flow', 'clean_ar')
VANILLA_BASELINES = ('vanilla_blind_flow', 'vanilla_blind_ar')
BASELINES = ('blind_chow_liu', 'blind_bayesian', *VANILLA_BASELINES)
POLICIES = ('raw_greedy', 'active')
FORECAST_METRICS = ('joint_brier', 'hit_at_4', 'joint_nll')
SEARCH_METRICS = ('checks', 'found_at_8', 'found_at_10')
DISPLAY_LABELS = {
    'clean_flow': 'clean_flow (Ours-Flow)',
    'clean_ar': 'clean_ar (Ours-AR)',
    'clean_flow_shuffled': 'clean_flow_shuffled (Ablation: Shuffled)',
    'clean_ar_shuffled': 'clean_ar_shuffled (Ablation: Shuffled)',
    'vanilla_blind_flow': 'vanilla_blind_flow (Baseline: Vanilla Flow)',
    'vanilla_blind_ar': 'vanilla_blind_ar (Baseline: Vanilla AR)',
    'blind_chow_liu': 'blind_chow_liu (Baseline: Chow-Liu)',
    'blind_bayesian': 'blind_bayesian (Baseline: Single-Obj Bayes)',
}


def answer(prefix, t):
    return query_answer(prefix, t, public=public_house(prefix))


def lock_baselines(args, cfg, output_dir):
    path = args.run / 'blind_baselines_locked.json'
    if path.exists():
        return read_json(path)
    path = output_dir / path.name
    if path.exists():
        return read_json(path)
    refs = evaluations(households(args.dataset, 'val', cfg), cfg)
    bayes_grid = (0.08, 0.15, 0.22, 0.28, 0.35, 0.45)
    filters = {r: BlindBayesianFilter(r) for r in bayes_grid}
    bayes = dict.fromkeys(bayes_grid, 0.)
    forest = defaultdict(float)
    k = cfg['candidates_per_object']
    for ref in refs:
        f, t = ref
        pub, truth = public_house(f), answer(f, t)
        hist = pub['history'][:t + 1]
        query = pub['queries'][t]
        for redraw, bayesian in filters.items():
            prob = bayesian.probabilities(hist, query, t).astype(float)
            prob /= prob.sum(-1, keepdims=True)
            # Exact Brier for a product distribution (sum of squared joint masses factorizes).
            bayes[redraw] += 1 + (prob**2).sum(-1).prod() - 2 * prob[np.arange(len(query)), truth].prod()
        for redraw, alpha in product((0.15, 0.22, 0.28, 0.35), (0.05, 0.15)):
            clf = BlindChowLiuForest(redraw_eff=redraw, alpha=alpha)
            state = clf.fit_query(hist, query, t)
            for threshold in (0.02, 0.05, 0.15):
                edges = _kruskal_forest(np.where(state['n_eff'] >= clf.forest.min_n_eff,
                                                  state['mi'] - threshold, -1))
                for beta in (1., 1.5, 2.):
                    draws = exact_forest_posterior_and_sample(
                        state['unary'], edges, state['affinity'], beta=beta,
                        samples=cfg['selection_samples'], rng=stream(41, ref, 61001))
                    forest[redraw, alpha, threshold, beta] += brier_from_counts(*sample_counts(draws, truth, k))
    keys = ('redraw_eff', 'alpha', 'mi_thresh', 'beta')
    forest_trials = [dict(zip(keys, params), use_partial=False, val_joint_brier=val / len(refs))
                     for params, val in forest.items()]
    active_path = args.run / 'active_search_locked.json'
    lock = dict(blind_bayesian=dict(redraw_eff=min(bayes, key=bayes.get)),
                blind_chow_liu=dict(zip(keys, min(forest, key=forest.get)), use_partial=False),
                bayesian_trials=[dict(redraw_eff=r, val_joint_brier=v / len(refs)) for r, v in bayes.items()],
                forest_trials=forest_trials, val_queries=len(refs), selection_samples=cfg['selection_samples'],
                kappa_0=read_json(active_path)['kappa_0'] if active_path.exists() else 16.,
                kappa_source='active_search_locked.json' if active_path.exists() else 'search default')
    write_json(path, lock)
    return lock


def condition_blind(model, refs, cfg, cache_root, device):
    from run_complex_v3_val import load_cache

    pub = public_batch_blind(refs, cfg['steps'])
    nodes = [load_cache(cache_root, f) for f, _ in refs]
    objects, furniture = (torch.stack([row[key][t] for row, (_, t) in zip(nodes, refs)]).to(device)
                          for key in ('objects', 'furniture'))
    latent = model.encode(objects, furniture, pub['seq_events'].to(device), pub['seq_valid'].to(device),
                          pub['support'].to(device))
    return model.condition(latent, pub['query'].to(device))


@torch.no_grad()
def vanilla_samples(model, refs, cfg, cache, device, seed, alg, count):
    model.eval()
    for i in range(0, len(refs), 8):
        chunk = refs[i:i + 8]
        cond = condition_blind(model, chunk, cfg, cache, device)
        sample_seed = int(stream(seed, chunk[0], 910).integers(2**63 - 1))
        generator = torch.Generator(device=device).manual_seed(sample_seed)
        draws = sample_k(model, cond, count, alg, generator=generator)
        keys = cond[1]
        d = keys.shape[-1]
        key_sim = torch.einsum('niad,njcd->nijac', keys, keys).abs().mean(dim=(-1, -2)) / (d ** 0.5)
        yield from zip(chunk, draws, key_sim.cpu().numpy())


def validation_brier(model, refs, cfg, cache, device, seed, alg, *, vanilla=False):
    values = []
    if vanilla:
        for ref, draws, _ in vanilla_samples(model, refs, cfg, cache, device, seed, alg, cfg['selection_samples']):
            values.append(brier_from_counts(*sample_counts(draws, answer(*ref), model.k)))
    else:
        for ref, draws, _, _ in neural_samples(model, condition_blind, refs, cfg, cache, device, seed, alg,
                                               cfg['selection_samples']):
            values.append(brier_from_counts(*sample_counts(draws, answer(*ref), model.k)))
    return float(np.mean(values))


def make_model(cfg, device, method='clean_flow'):
    cls = BlindVanillaForecaster if method in VANILLA_BASELINES else CleanSelectiveForecaster
    return cls(cfg['width'], cfg['steps'], k=cfg['candidates_per_object']).to(device)


def blind_training_refs(files, cfg, seed, step):
    """Reuse a family-balanced panel for 16 updates and draw each time uniformly."""
    block_rng = random.Random(f'{seed}/homes/{(step - 1) // 16}')
    panel = [house for family in range(3) for house in block_rng.sample(files[family::3], 2)]
    rng = random.Random(f'{seed}/examples/{step}')
    return [(rng.choice(panel), rng.randrange(cfg['steps'])) for _ in range(cfg['batch_size'])]


def fit(args, cfg, device, seed, method):
    folder = args.run / str(seed)
    folder.mkdir(exist_ok=True)
    dest, meta = folder / f'{method}.pt', folder / f'{method}_fit.json'
    if meta.exists():
        if not dest.is_file():
            raise FileNotFoundError(dest)
        return
    from train_joint_medium import update

    torch.manual_seed(seed)
    is_vanilla = method in VANILLA_BASELINES
    model = make_model(cfg, device, method)

    # Immutable checkpoints hold both model and recovery state. The two names point to snapshots.
    last = folder / f'{method}_last.pt'
    snapshots = folder / f'{method}_checkpoints'
    snapshots.mkdir(exist_ok=True)
    resume = sorted(snapshots.glob('step_*.pt'))
    for alias in (last, dest):
        if alias.is_symlink() and alias.resolve().parent == snapshots.resolve():
            continue
        if alias.exists() or alias.is_symlink():
            raise FileExistsError(f'Existing checkpoint belongs to a different run: {alias}')
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    start, history = 0, []
    if resume:
        state = load_pt(resume[-1])
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'], device)
        start, history = state['step'], state['validation']
    train = households(args.dataset, 'train', cfg)
    val = evaluations(households(args.dataset, 'val', cfg), cfg)
    alg = method.split('_')[-1]
    cache = args.v2_run / 'cache'
    for step in range(start + 1, cfg['updates'] + 1):
        model.train()
        refs = blind_training_refs(train, cfg, seed, step)
        condition = condition_blind(model, refs, cfg, cache, device)
        truth = torch.from_numpy(np.stack([answer(*r) for r in refs])).to(device)
        loss = (blind_vanilla_objective(model, condition, truth, alg) if is_vanilla
                else clean_pair_objective(model, condition, truth, alg))
        update(opt, loss)
        if step == 1 or step % 500 == 0:
            if hasattr(model, 'logit_hazard'):
                haz = float(model.logit_hazard.detach().sigmoid())
                print(f'{method} seed={seed} step={step} loss={float(loss.detach()):.4f} hazard={haz:.4f}', flush=True)
            else:
                print(f'{method} seed={seed} step={step} loss={float(loss.detach()):.4f}', flush=True)
        if step % cfg['validate_every']:
            continue
        metric = validation_brier(model, val, cfg, cache, device, seed, alg) if not is_vanilla else validation_brier(
            model, val, cfg, cache, device, seed, alg, vanilla=True)
        haz_val = float(model.logit_hazard.detach().sigmoid()) if hasattr(model, 'logit_hazard') else None
        history.append(dict(step=step, val_joint_brier=metric, hazard=haz_val))
        snapshot = snapshots / f'step_{step:06}.pt'
        save_pt(snapshot, dict(**history[-1], model=model.state_dict(), optimizer=opt.state_dict(),
                               validation=history, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(device)))
        _point_checkpoint(last, snapshot)
        best = min(history, key=lambda h: h['val_joint_brier'])
        _point_checkpoint(dest, snapshots / f"step_{best['step']:06}.pt")
        print(f'{method} seed={seed} step={step} validation Brier={metric:.5f}', flush=True)

    # Repair either pointer if interrupted after an atomic snapshot write.
    _point_checkpoint(last, snapshots / f"step_{cfg['updates']:06}.pt")
    best = min(history, key=lambda h: h['val_joint_brier'])
    _point_checkpoint(dest, snapshots / f"step_{best['step']:06}.pt")
    write_json(meta, dict(selected=best['step'], hazard=best['hazard'], val_joint_brier=best['val_joint_brier'],
                          validation=history))


def _point_checkpoint(alias, snapshot):
    if alias.is_symlink() and alias.resolve() == snapshot.resolve():
        return
    temp = alias.with_suffix('.link.tmp')
    if temp.is_symlink():
        temp.unlink()
    temp.symlink_to(snapshot.relative_to(alias.parent))
    os.replace(temp, alias)


def evaluate(args, cfg, device, seed, lock):
    dest = args.run / str(seed) / 'blind_eval_test.json.gz'
    refs = evaluations(households(args.dataset, 'test', cfg), cfg)
    k, count = cfg['candidates_per_object'], cfg['evaluation_samples']
    if dest.exists():
        base_rows = read_json(dest)
    else:
        base_rows = []
        for method in MODELS:
            model = make_model(cfg, device, method)
            model.load_state_dict(load_pt(args.run / str(seed) / f'{method}.pt')['model'])
            samples = neural_samples(model, condition_blind, refs, cfg, args.v2_run / 'cache', device, seed,
                                     method.split('_')[-1], count)
            base_rows.extend(neural_rows(method, samples, seed, k, POLICIES, lock['kappa_0'], forecasting=True))
        clf = BlindChowLiuForest(**lock['blind_chow_liu'])
        for ref in refs:
            f, t = ref
            pub = public_house(f)
            hist, query = pub['history'][:t + 1], pub['queries'][t]
            draws, state = clf.sample(hist, query, t, samples=count, rng=stream(seed, ref, 61001))
            base_rows.append(score(ref, seed, 'blind_chow_liu', draws, k, POLICIES, lock['kappa_0'],
                                   forecasting=True, edges={'MI': state['mi']}))
            draws = sample_blind_bayesian(hist, query, t, lock['blind_bayesian']['redraw_eff'], count,
                                          stream(seed, ref, 104))
            base_rows.append(score(ref, seed, 'blind_bayesian', draws, k, POLICIES, lock['kappa_0'], forecasting=True))
        write_json(dest, base_rows)

    van_dest = args.run / str(seed) / 'vanilla_blind_eval_test.json.gz'
    if van_dest.exists():
        van_rows = read_json(van_dest)
    else:
        van_rows = []
        for method in VANILLA_BASELINES:
            model = make_model(cfg, device, method)
            model.load_state_dict(load_pt(args.run / str(seed) / f'{method}.pt')['model'])
            samples = vanilla_samples(model, refs, cfg, args.v2_run / 'cache', device, seed,
                                      method.split('_')[-1], count)
            for ref, draws, key_sim in samples:
                van_rows.append(score(ref, seed, method, draws, k, POLICIES, lock['kappa_0'],
                                      forecasting=True, edges={'|K*K|': key_sim}))
        write_json(van_dest, van_rows)
    return base_rows + van_rows


def edge_metrics(rows):
    # Average scores for the same query edge over seeds before pooling mixed houses.
    by_query = defaultdict(list)
    for r in rows:
        if 'edge_scores' in r:
            by_query[r['method'], r['house'], r['step']].append(r)
    pools = defaultdict(lambda: ([], []))
    for (method, _, _), group in by_query.items():
        for name in group[0]['edge_scores']:
            labels, scores = pools[f'{method} ({name})']
            labels.extend(group[0]['edge_labels'])
            scores.extend(np.mean([r['edge_scores'][name] for r in group], axis=0))
    return {m: dict(zip(('AUROC', 'AUPRC'), binary_auroc_auprc(labels, scores)))
            for m, (labels, scores) in pools.items()}


def report(run, rows, lock):
    summary = search_summary(rows, POLICIES)
    lines = ['# Bridge B blind changepoint forecasting', '',
             f"Active search used κ₀ = {lock['kappa_0']:g} ({lock['kappa_source']}). "
             'Forecasting and search use 1,024 samples per query and three seeds across 192 test houses.']
    by_cell = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_cell[row['method']][row['cell']].append(row)
    forecasting = {}
    for method, cells in by_cell.items():
        cell_values = {cell: means(group, FORECAST_METRICS) for cell, group in cells.items()}
        overall = means(list(cell_values.values()), FORECAST_METRICS)
        overall['ordinary_brier'] = float(np.mean([v['joint_brier'] for c, v in cell_values.items()
                                                   if c.endswith('_ordinary')]))
        forecasting[method] = dict(overall=overall, cells=cell_values)
    fmt = lambda m: DISPLAY_LABELS.get(m, m)
    table(lines, 'Forecasting', ['Predictor', '6-cell Brier ↓', 'Ord-3 Brier ↓', 'Hit@4 ↑', 'Joint NLL ↓'],
          ([fmt(m), *(v['overall'][key] for key in ('joint_brier', 'ordinary_brier', 'hit_at_4', 'joint_nll'))]
           for m, v in forecasting.items()))
    edges = edge_metrics(rows)
    table(lines, 'Hidden edges in mixed houses (seed-averaged scores)',
          ['Predictor', 'AUROC ↑', 'AUPRC ↑'], ([m.replace('|', r'\|'), v['AUROC'], v['AUPRC']] for m, v in edges.items()))
    search_tables(lines, summary, per_cell=True, labels=DISPLAY_LABELS)

    transfer = independent_ordinary_transfer(lines, rows, MODELS, POLICIES)
    diag = []
    diag_metrics = ('post_check1_other_l1_shift', *SEARCH_METRICS)
    for method, cells in by_cell.items():
        for cell in ('linked_redraw', 'mixed_redraw'):
            for policy in POLICIES:
                group = cells[cell]
                misses = [r['search'][policy] for r in group if not r['search'][policy]['first_hit']]
                diag.append(dict(cell=cell, method=method, policy=policy, episodes=len(group), misses=len(misses),
                                 **means(misses, diag_metrics)))
    lines.extend(['', 'Each diagnostic row conditions on that predictor and policy missing its first check. '
                  'The shift is the mean total variation distance for the other objects.'])
    table(lines, 'First-check misses at unannounced redraws',
          ['Cell', 'Predictor', 'Policy', 'Episodes', 'Misses', 'Other-object shift', 'Avg checks', 'FA@8', 'FA@10'],
          ([r['cell'], fmt(r['method']), *(r[k] for k in ('policy', 'episodes', 'misses', *diag_metrics))] for r in diag))
    cis = comparisons(rows, MODELS, BASELINES, POLICIES, SEARCH_METRICS, FORECAST_METRICS)
    ordinary = [r for r in rows if r['cell'].endswith('_ordinary')]
    for m in MODELS:
        for other in (m + '_shuffled', *BASELINES):
            cis.append(dict(left=m, right=other, policy=None, right_policy=None, metric='ordinary_brier',
                            **paired_ci(ordinary, m, other, 'joint_brier')))
    ci_table(lines, cis)
    summary.update(validation=lock, forecasting=forecasting, mixed_edges=edges, first_miss=diag,
                   independent_ordinary_transfer=transfer, paired_ci95=cis)
    save_report(run, 'bridge_b_summary.json', 'bridge_b_blind_changepoint_report.md', summary, lines, overwrite=True)


def main():
    args = arguments(__doc__)
    output = Namespace(**vars(args))
    output.run = args.run / 'blind_uniform_l1'
    with experiment(output, 'bridge_b') as (cfg, device):
        lock = lock_baselines(args, cfg, output.run)
        for seed in SEEDS:
            for method in (*MODELS, *VANILLA_BASELINES):
                fit(output, cfg, device, seed, method)
        rows = []
        for seed in SEEDS:
            rows.extend(evaluate(output, cfg, device, seed, lock))
        report(output.run, rows, lock)


if __name__ == '__main__':
    main()
