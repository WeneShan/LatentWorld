"""Shared sampling, paired-household statistics and reporting for the bridge runners."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
import torch

from latentworld.active_search import permute_marginals_exact, run_search_episode
from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, private_house, public_house
from latentworld.complex_flow import sample_pairs_k
from latentworld.extended_metrics import (
    brier_from_counts, encode_digits, nll_from_counts, rank_metrics_from_counts,
)

SEEDS = (41, 42, 43)
SEARCH_METRICS = ('checks', 'found_at_6', 'found_at_8', 'found_at_10', 'found_at_12')
CHECK_LABELS = ('Avg Checks ↓', 'FA@6 ↑', 'FA@8 ↑', 'FA@10 ↑', 'FA@12 ↑')


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--run', type=Path, default=Path('runs/complex_v3_val_20261202'))
    parser.add_argument('--v2-run', type=Path, default=Path('runs/complex_routines_v2_20261201'))
    parser.add_argument('--dataset', type=Path,
                        default=Path('/gpfs/work/cpt/haoranzheng23/dataset/complex_routines_v2_20261201'))
    return parser.parse_args()


@contextmanager
def experiment(args, name):
    nodes = os.environ.get('SLURM_JOB_NODELIST')
    if not os.environ.get('SLURM_JOB_ID') or not nodes:
        raise RuntimeError('Run inside a Slurm GPU compute step')
    hosts = subprocess.check_output(['scontrol', 'show', 'hostnames', nodes], text=True).split()
    if socket.gethostname().split('.')[0] not in {h.split('.')[0] for h in hosts} or not torch.cuda.is_available():
        raise RuntimeError('Run on the allocated GPU node')
    torch.set_num_threads(1)
    cfg = read_json(args.v2_run / 'protocol.json')
    required = dict(val=48, test=192, seeds=list(SEEDS), updates=4000, validate_every=1000,
                    evaluation_samples=1024, selection_samples=256)
    if any(cfg[key] != value for key, value in required.items()):
        raise ValueError('The supplied protocol differs from the bridge benchmark')
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / f'.{name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield cfg, torch.device('cuda:0')


def stream(seed, ref, purpose):
    prefix, t = ref
    return np.random.default_rng([seed, int(prefix.parent.name), t, purpose])


@torch.no_grad()
def neural_samples(model, condition_fn, refs, cfg, cache, device, seed, alg, count):
    model.eval()
    for i in range(0, len(refs), 8):
        chunk = refs[i:i + 8]
        cond = condition_fn(model, chunk, cfg, cache, device)
        # Seed each chunk from its first query, independent of training RNG state.
        sample_seed = int(stream(seed, chunk[0], 910).integers(2**63 - 1))
        generator = torch.Generator(device=device).manual_seed(sample_seed)
        draws = sample_pairs_k(model, cond, count, alg, generator=generator)
        rel_mag = cond[3].abs().mean(dim=(-1, -2))
        yield from zip(chunk, draws, cond[4].cpu().numpy(), rel_mag.cpu().numpy())


def sample_counts(draws, truth, k):
    return np.bincount(encode_digits(draws, k), minlength=k**len(truth)), int(encode_digits(truth, k))


def score(ref, seed, method, draws, k, policies, kappa, *, forecasting=False, edges=None):
    """Attach family, redraw and hidden edge labels only on the scoring side."""
    f, t = ref
    pub, priv = public_house(f), private_house(f)
    truth = answer(f, t)
    family = priv['family']
    cell = family + ('_redraw' if pub['reset'][t] else '_ordinary')
    row = dict(house=int(f.parent.name), step=t + 1, seed=seed, method=method, cell=cell, search={})
    for policy in policies:
        ep = run_search_episode(draws, truth, k, stream(seed, ref, 555), policy=policy, kappa_0=kappa)
        if family == 'mixed':
            ep['mixed_first_check_coupled'] = bool(priv['coupled'][pub['queries'][t][ep['first_obj']]])
        row['search'][policy] = ep
    if forecasting:
        counts, key = sample_counts(draws, truth, k)
        row.update(joint_brier=brier_from_counts(counts, key), joint_nll=nll_from_counts(counts, key),
                   hit_at_4=rank_metrics_from_counts(counts, key, 4)[2])
    if edges is not None and family == 'mixed':
        coupled = np.asarray(priv['coupled'], dtype=bool)[pub['queries'][t]]
        left, right = np.triu_indices(len(coupled), 1)
        row['edge_scores'] = {name: matrix[left, right].tolist() for name, matrix in edges.items()}
        row['edge_labels'] = (coupled[left] & coupled[right]).tolist()
    return row


def neural_rows(method, samples, seed, k, policies, kappa, forecasting=False):
    for ref, draws, gate, rel_mag in samples:
        edges = {'g_ij': gate, '|g*R|': rel_mag}
        shuffled = permute_marginals_exact(draws, stream(seed, ref, 88001))
        yield score(ref, seed, method, draws, k, policies, kappa, forecasting=forecasting,
                    edges=edges if forecasting else None)
        yield score(ref, seed, method + '_shuffled', shuffled, k, policies, kappa, forecasting=forecasting)


def table(lines, title, headers, rows):
    lines.extend(['', '## ' + title, '', '| ' + ' | '.join(headers) + ' |',
                  '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    for row in rows:
        values = ['—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v) for v in row]
        lines.append('| ' + ' | '.join(values) + ' |')


def means(rows, keys):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys} if rows else dict.fromkeys(keys)


def search_summary(rows, policies):
    groups = defaultdict(list)
    for row in rows:
        for policy in policies:
            groups[row['cell'], row['method'], policy].append(row['search'][policy])
    summary = defaultdict(dict)
    for (cell, method, policy), episodes in groups.items():
        entry = means(episodes, SEARCH_METRICS)
        entry['mixed_first_check_coupled_pct'] = (
            100 * np.mean([e['mixed_first_check_coupled'] for e in episodes]) if cell.startswith('mixed') else None)
        summary[cell].setdefault(method, {})[policy] = entry

    cells = list(summary.values())
    overall = {}
    for method in cells[0]:
        overall[method] = {}
        for policy in policies:
            items = [s[method][policy] for s in cells]
            entry = means(items, SEARCH_METRICS)
            entry['mixed_first_check_coupled_pct'] = float(np.mean([
                e['mixed_first_check_coupled_pct'] for e in items if e['mixed_first_check_coupled_pct'] is not None]))
            overall[method][policy] = entry
    return dict(overall=overall, cells=dict(summary))


def search_tables(lines, summary, *, per_cell, labels=None):
    fmt = (lambda m: m) if labels is None else (lambda m: labels.get(m, m))
    keys = (*SEARCH_METRICS, 'mixed_first_check_coupled_pct')
    groups = {'Overall six-cell macro average': summary['overall']}
    if per_cell:
        groups.update(summary['cells'])
    for title, group in groups.items():
        table(lines, title, ['Predictor', 'Policy', *CHECK_LABELS, 'Mixed 1st-check coupled hub %'],
              ([fmt(m), p, *(entry[k] for k in keys)] for m, policies in group.items() for p, entry in policies.items()))


def paired_ci(rows, left, right, metric, policy_left=None, policy_right=None):
    """Pair at the same house/seed/step and cluster the differences by household."""
    def panel(method, policy):
        return {(r['house'], r['seed'], r['step']): (r['search'][policy] if policy else r)[metric]
                for r in rows if r['method'] == method}
    a, b = panel(left, policy_left), panel(right, policy_right)
    if not a or a.keys() != b.keys():
        raise ValueError(f'Incomplete paired panel for {left} and {right}')
    by_house = defaultdict(list)
    for key in a:
        by_house[key[0]].append(a[key] - b[key])
    delta = np.array([np.mean(d) for d in by_house.values()])
    mean = float(delta.mean())
    half = float(1.96 * delta.std(ddof=1) / np.sqrt(len(delta)))
    return dict(houses=len(delta), delta=mean, lower=mean - half, upper=mean + half)


def independent_ordinary_transfer(lines, rows, models, policies):
    independent = [r for r in rows if r['cell'] == 'independent_ordinary']
    transfer = []
    for model in models:
        for policy in policies:
            ci = paired_ci(independent, model, model + '_shuffled', 'checks', policy, policy)
            transfer.append(dict(model=model, policy=policy, **ci, excess_checks_eliminated=ci['delta'] <= 0))
    table(lines, 'Independent ordinary negative transfer', ['Model', 'Policy', 'Excess checks vs shuffled',
                                                           '95% lower', '95% upper', 'Eliminated in sample?'],
          ([e['model'], e['policy'], e['delta'], e['lower'], e['upper'],
            'yes' if e['excess_checks_eliminated'] else 'no'] for e in transfer))
    return transfer


def comparisons(rows, neural, baselines, policies, metrics, forecast_metrics=()):
    cis = []
    for model in neural:
        for policy in policies:
            others = [(m, policy) for m in (model + '_shuffled', *baselines)]
            if policy == 'active':
                others.insert(0, (model, 'raw_greedy'))
            for other, other_policy in others:
                for metric in metrics:
                    cis.append(dict(left=model, right=other, policy=policy, right_policy=other_policy,
                                    metric=metric, **paired_ci(rows, model, other, metric, policy, other_policy)))
        for other in (model + '_shuffled', *baselines):
            for metric in forecast_metrics:
                cis.append(dict(left=model, right=other, policy=None, right_policy=None, metric=metric,
                                **paired_ci(rows, model, other, metric)))
    return cis


def ci_table(lines, cis):
    lines.extend(['', 'Differences are left minus right. Each house contributes one mean across its paired '
                  'seeds and steps. Intervals use the household standard error and a 1.96 multiplier.'])
    table(lines, 'Paired household differences', ['Left', 'Policy', 'Right', 'Policy', 'Metric', 'Houses',
                                                 'Delta', '95% lower', '95% upper'],
          ([r[k] for k in ('left', 'policy', 'right', 'right_policy', 'metric', 'houses', 'delta', 'lower', 'upper')]
           for r in cis))


def save_report(run, summary_name, report_name, summary, lines, *, overwrite=False):
    summary_path = run / summary_name
    if overwrite or not summary_path.exists():
        tmp_json = summary_path.with_suffix('.json.tmp')
        write_json(tmp_json, summary)
        tmp_json.replace(summary_path)
    report = run / report_name
    if overwrite or not report.exists():
        tmp = report.with_suffix('.md.tmp')
        tmp.write_text('\n'.join(lines) + '\n')
        tmp.replace(report)
