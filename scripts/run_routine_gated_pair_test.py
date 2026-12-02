"""Lock validation checkpoints and run held-out 96-household test evaluation against all SGM baselines."""
import argparse
from collections import defaultdict
import hashlib
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.medium_data import load_pt
from latentworld.routine_data import evaluations, households, private_house, public_batch, public_house
from latentworld.routine_gated_pair_flow import GatedPairRoutineForecaster
from latentworld.routine_metrics import linked_mode_scores
from report_routine_search import report
from train_routine_flow import fit_or_evaluate, load_cache

BASELINE_METHODS = (
    'flow', 'ar', 'nep', 'nep_gcn', 'nep_mlp',
    'myopic', 'frequentist', 'bayesian', 'priors', 'random', 'hms_static', 'routine_oracle',
)
EVAL_METHODS = ('gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'pair_ar')

DISPLAY_NAMES = {
    'gated_pair_flow': 'Gated Pair Flow (ours)',
    'gated_pair_ar': 'Gated Pair AR',
    'pair_flow': 'Pair Flow',
    'pair_ar': 'Pair AR',
    'flow': 'Original Flow',
    'ar': 'Original AR',
    'nep': 'NEP-HEAT',
    'nep_gcn': 'NEP-GCN',
    'nep_mlp': 'NEP-MLP',
    'myopic': 'Myopic',
    'frequentist': 'Frequentist',
    'bayesian': 'Bayesian',
    'priors': 'Priors',
    'random': 'Random',
    'hms_static': 'HMS (symbolic)',
    'routine_oracle': 'Oracle (known routine)',
    'gated_pair_flow_shuffled': 'Gated Pair Flow (shuffled)',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_budget_report(run, cfg, split='test'):
    keys = ['found' + str(b) for b in (4, 5, 6, 7)]
    methods = [*cfg['methods'], 'gated_pair_flow_shuffled']
    scores = {m: {} for m in methods}
    for seed in cfg['seeds']:
        for model in cfg['methods']:
            for row in read_json(run / str(seed) / f'{model}_{split}.json.gz'):
                if row['method'] in scores:
                    scores[row['method']][(row['house'], row['step'], row['seed'])] = row
    ref = scores['gated_pair_flow']
    expected = {
        (i, t, s)
        for i in range(cfg['offsets'][split], cfg['offsets'][split] + cfg[split])
        for t in cfg['times'] + cfg['ordinary_eval']
        for s in cfg['seeds']
    }
    if any(set(rows) != expected for rows in scores.values()):
        raise ValueError('Incomplete paired test records for budget table')
    results = {}
    lines = [
        '# Four targets found within a furniture-check budget (held-out test)',
        '',
        f'{split} · {cfg[split]} households · seeds {cfg["seeds"]} · four distinct targets per decision.',
        '',
        '| Dynamics | Step | Predictor | 4 checks | 5 checks | 6 checks | 7 checks |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for family in ('linked', 'independent'):
        for reset in (True, False):
            label = 'redraw' if reset else 'ordinary'
            cell = results[f'{family}_{label}'] = {}
            items = sorted(k for k, r in ref.items() if r['family'] == family and r['reset'] == reset)
            for m in methods:
                means = np.mean([[scores[m][k][key] for key in keys] for k in items], axis=0)
                cell[m] = dict(zip(keys, means.tolist()))
                lines.append(f'| {family} | {label} | {DISPLAY_NAMES[m]} | ' + ' | '.join(f'{v:.2%}' for v in means) + ' |')
            bayes_keys = ['expected' + str(b) for b in (4, 5, 6, 7)]
            bayes = np.mean([[scores['routine_oracle'][k][v] for v in bayes_keys] for k in items], axis=0)
            cell['oracle_conditional_expectation'] = dict(zip(bayes_keys, bayes.tolist()))
            lines.append(f'| {family} | {label} | Oracle (theoretical expectation) | ' + ' | '.join(f'{v:.2%}' for v in bayes) + ' |')
    write_json(run / f'{split}_budgets.json', results)
    (run / f'{split}_budgets.md').write_text('\n'.join(lines) + '\n')


def write_valid_mode_report(run, cfg, split='test'):
    methods = [*EVAL_METHODS, 'gated_pair_flow_shuffled']
    lines = [
        '# Linked redraw mode concentration and valid-plan rate (held-out test)',
        '',
        '48 unseen linked test households × 3 redraws × 3 seeds. Each valid routine has probability 50%.',
        '',
        '| Predictor | Sample mass on both valid configurations | Selected plan is valid | Conditional expected 4-found | Realized 4-found |',
        '|---|---:|---:|---:|---:|',
    ]
    summary = {}
    for m in methods:
        source = 'gated_pair_flow' if m == 'gated_pair_flow_shuffled' else m
        rows = []
        for seed in cfg['seeds']:
            for r in read_json(run / str(seed) / f'{source}_{split}.json.gz'):
                if r['method'] == m and r['family'] == 'linked' and r['reset']:
                    rows.append(r)
        scores = np.array([linked_mode_scores(r['configuration_counts'], r['true_configuration']) for r in rows])
        found4 = float(np.mean([r['found4'] for r in rows]))
        mass, valid = float(scores[:, 0].mean()), float(scores[:, 1].mean())
        summary[m] = dict(mode_mass=mass, valid_plan=valid, expected_found4=0.5 * valid, realized_found4=found4)
        lines.append(f'| {DISPLAY_NAMES[m]} | {mass:.2%} | {valid:.2%} | {0.5 * valid:.2%} | {found4:.2%} |')
    write_json(run / f'{split}_valid_modes.json', summary)
    (run / f'{split}_valid_modes.md').write_text('\n'.join(lines) + '\n')


@torch.no_grad()
def diagnose_test_gates(run, dataset, cfg, device):
    files = households(dataset, 'test', cfg)
    refs = evaluations(files, cfg)
    stats = {}
    md_lines = [
        '# Learned coupling gate diagnostics (96 held-out test households)',
        '',
        'No household family label is ever given to the model during training or inference.',
        '',
        '| Method | Family | Decision | Mean gate | Std gate | Step 10/9 | Step 30/29 | Step 60/59 |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    for method in ('gated_pair_flow', 'gated_pair_ar'):
        by_group = defaultdict(list)
        by_step = defaultdict(list)
        for seed in cfg['seeds']:
            model = GatedPairRoutineForecaster(cfg['width'], cfg['history']).to(device)
            ck = load_pt(run / str(seed) / f'{method}.pt')
            model.load_state_dict(ck['model'])
            model.eval()
            for i in range(0, len(refs), 8):
                chunk = refs[i:i + 8]
                public = public_batch(chunk, cfg['history'])
                nodes = [load_cache(run, f) for f, _ in chunk]
                objects, furniture = (
                    torch.stack([row[key][t] for row, (_, t) in zip(nodes, chunk)]).to(device)
                    for key in ('objects', 'furniture')
                )
                latent = model.encode(objects, furniture, public['history'].to(device), public['support'].to(device))
                gates = model.coupling_gate_values(
                    latent, public['query'].to(device), public['reset'].to(device)
                ).cpu().tolist()
                for (prefix, t), g in zip(chunk, gates):
                    family = private_house(prefix)['family']
                    reset = bool(public_house(prefix)['reset'][t])
                    label = 'redraw' if reset else 'ordinary'
                    by_group[(family, label)].append(g)
                    by_step[(family, label, t + 1)].append(g)
        stats[method] = {}
        for family in ('linked', 'independent'):
            for label in ('redraw', 'ordinary'):
                vals = by_group[(family, label)]
                step_nums = (10, 30, 60) if label == 'redraw' else (9, 29, 59)
                step_means = [float(np.mean(by_step[(family, label, s)])) for s in step_nums]
                stats[method][f'{family}_{label}'] = {
                    'mean': float(np.mean(vals)),
                    'std': float(np.std(vals)),
                    'by_step': dict(zip(map(str, step_nums), step_means)),
                }
                md_lines.append(
                    f'| {method} | {family} | {label} | {np.mean(vals):.4f} | {np.std(vals):.4f} '
                    f'| {step_means[0]:.4f} | {step_means[1]:.4f} | {step_means[2]:.4f} |'
                )
    write_json(run / 'test_gate_diagnostics.json', stats)
    (run / 'test_gate_diagnostics.md').write_text('\n'.join(md_lines) + '\n')


def run_test(run, gated_val, pair_val, parent, baselines, dataset):
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Run held-out test evaluation inside an allocated GPU job')
    cfg = read_json(parent / 'protocol.json')
    cfg['methods'] = [*EVAL_METHODS, *BASELINE_METHODS]
    write_json(run / 'protocol.json', cfg)

    (run / 'cache').mkdir(exist_ok=True)
    test_cache = run / 'cache' / 'test'
    source_cache = (parent / 'cache' / 'test').resolve(strict=True)
    if not test_cache.exists():
        test_cache.symlink_to(source_cache, target_is_directory=True)

    # Copy & SHA-256 lock all validation-selected checkpoints before touching the held-out test split.
    lock = {'protocol.json': sha256(run / 'protocol.json')}
    for seed in cfg['seeds']:
        folder = run / str(seed)
        folder.mkdir(exist_ok=True)
        for m in ('gated_pair_flow', 'gated_pair_ar'):
            src = gated_val / str(seed) / f'{m}.pt'
            dst = folder / f'{m}.pt'
            shutil.copyfile(src, dst)
            lock[f'{seed}/{m}.pt'] = sha256(dst)
        for m in ('pair_flow', 'pair_ar'):
            src = pair_val / str(seed) / f'{m}.pt'
            dst = folder / f'{m}.pt'
            shutil.copyfile(src, dst)
            lock[f'{seed}/{m}.pt'] = sha256(dst)
        for m in BASELINE_METHODS:
            src = baselines / str(seed) / f'{m}_test.json.gz'
            dst = folder / f'{m}_test.json.gz'
            if not src.exists():
                raise FileNotFoundError(f'Missing archived baseline test result: {src}')
            shutil.copyfile(src, dst)
    write_json(run / 'selection_locked.json', lock)

    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    for seed in cfg['seeds']:
        for method in EVAL_METHODS:
            torch.manual_seed(seed)
            print(f'evaluate {method}, seed {seed} (test)', flush=True)
            args = SimpleNamespace(
                phase='evaluate',
                method=method,
                seed=seed,
                split='test',
                run=run,
                dataset=dataset,
                save_counts=True,
            )
            fit_or_evaluate(args, cfg, device)

    report(run, cfg, 'test', reference='gated_pair_flow')
    write_valid_mode_report(run, cfg, 'test')
    write_budget_report(run, cfg, 'test')
    diagnose_test_gates(run, dataset, cfg, device)
    print('Completed', run / 'test_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'gated-val', 'pair-val', 'parent', 'baselines', 'dataset'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    run_test(
        args.run.resolve(),
        args.gated_val.resolve(),
        args.pair_val.resolve(),
        args.parent.resolve(),
        args.baselines.resolve(),
        args.dataset.resolve(),
    )
