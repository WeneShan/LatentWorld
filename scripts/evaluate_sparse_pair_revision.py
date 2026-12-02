"""Evaluate revising the first generated pair using frozen Flow and AR checkpoints."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.medium_data import load_pt
from latentworld.routine_data import evaluations, households
from latentworld.routine_metrics import linked_mode_scores, record
from latentworld.routine_pair_flow import (PairRoutineForecaster, SPARSE_MAX_PAIR_CHECKS,
                                         sample_pairs, sample_sparse_pairs, sparse_contexts)
from train_routine_flow import condition


EARLY_STEPS = (1, 2, 4, 8)
ALGORITHMS = ('flow', 'ar')
VARIANTS = ('base', 'revise', 'more_draws')


@torch.inference_mode()
def evaluate_panel(model, algorithm, seed, refs, cfg, parent, device, seed_offset):
    draws = cfg['evaluation_samples']
    if draws % 2:
        raise ValueError('Equal-compute control requires an even draw count')
    rows = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + seed_offset)
        revise_rng = torch.Generator(device=device).manual_seed(seed + seed_offset + 10000)
        extra_rng = torch.Generator(device=device).manual_seed(seed + seed_offset + 20000)
        for start in range(0, len(refs), 8):
            chunk = refs[start:start+8]
            cond, counts = condition(model, chunk, cfg, parent, device, with_pair_counts=True)
            initial, revised = sample_sparse_pairs(model, cond, draws, algorithm, counts, revision_generator=revise_rng)
            active = sparse_contexts(counts)
            more = {}
            if active.any():
                extra = sample_pairs(model, tuple(v[active] for v in cond), draws//2, algorithm, generator=extra_rng)
                more = dict(zip(active.nonzero().flatten().tolist(), extra))
            for i, (prefix, t) in enumerate(chunk):
                is_sparse = i in more
                expanded = np.concatenate((initial[i], more[i])) if is_sparse else initial[i]
                for variant, samples in zip(VARIANTS, (initial[i], revised[i], expanded)):
                    name = f'{algorithm}_{variant}'
                    row = record(prefix, t, seed, name, samples, include_counts=True)
                    calls = 3 if is_sparse and variant == 'revise' else 2
                    row.update(pair_checks=counts[i].tolist(), sparse=is_sparse, draws=len(samples),
                               sample_forward_calls=calls*len(samples))
                    if row['family'] == 'linked':
                        row['mode_mass'], row['valid_plan'] = linked_mode_scores(row['configuration_counts'],
                                                                                row['true_configuration'])
                    if variant == 'revise':
                        row['changed_draws'] = float((initial[i] != revised[i]).any(axis=1).mean())
                    rows.append(row)
    return rows


def verify_original(rows, parent, seed, algorithm):
    method = 'pair_'+algorithm
    archived = read_json(parent/str(seed)/(method+'_val.json.gz'))
    expected = {(r['house'], r['step']): r['configuration_counts'] for r in archived if r['method'] == method}
    actual = {(r['house'], r['step']): r['configuration_counts'] for r in rows if r['method'] == algorithm+'_base'}
    if actual != expected:
        raise ValueError(f'Frozen baseline did not reproduce the archived histograms for {method}, seed {seed}')


def summarize(rows, methods=None, comparisons=None):
    """Weight houses equally. Keep all observed seeds and decisions together when resampling a house."""
    if methods is None:
        methods = [f'{a}_{v}' for a in ALGORITHMS for v in VARIANTS]
    groups = {method: {} for method in methods}
    for row in rows:
        k = (row['house'], row['step'], row['seed'])
        group = groups[row['method']]
        if k in group:
            raise ValueError('Duplicate household, decision and seed')
        group[k] = row
    base = groups['flow_base']
    if any(group.keys() != base.keys() for group in groups.values()):
        raise ValueError('Unpaired sample panels')
    houses = sorted({k[0] for k in base})
    if not houses:
        return dict(households=0, decisions=0)
    keys_by_house = [[k for k in base if k[0] == house] for house in houses]
    fields = ['found4', 'joint_brier', 'single_top1', 'sample_forward_calls']
    if all(r['family'] == 'linked' for r in base.values()):
        fields.extend(('valid_plan', 'mode_mass'))
    values, metrics = {}, {}
    for method, group in groups.items():
        values[method] = np.array([[np.mean([group[k][field] for k in keys]) for field in fields]
                                   for keys in keys_by_house])
        metrics[method] = dict(zip(fields, values[method].mean(0).tolist()))
        if method.endswith('_revise'):
            metrics[method]['changed_draws'] = float(np.mean([np.mean([group[k]['changed_draws'] for k in keys])
                                                              for keys in keys_by_house]))
    if comparisons is None:
        comparisons = [('flow_revise', 'flow_base'), ('flow_revise', 'flow_more_draws'), ('flow_revise', 'ar_revise'),
                       ('ar_revise', 'ar_base'), ('ar_revise', 'ar_more_draws')]
    indices = np.random.default_rng(941).integers(len(houses), size=(5000, len(houses)))
    differences = {}
    for left, right in comparisons:
        delta = values[left] - values[right]
        intervals = np.quantile(delta[indices].mean(1), [.025, .975], axis=0)
        differences[left+' minus '+right] = {field: dict(mean=float(delta[:,i].mean()),
                                                         ci95=intervals[:,i].tolist()) for i,field in enumerate(fields)}
    return dict(households=len(houses), decisions=len({k[:2] for k in base}), seed_decisions=len(base),
                methods=metrics, paired_differences=differences)


def evaluation_slices(cfg):
    primary_time = cfg['times'][0]
    archive_steps = set(cfg['times'] + cfg['ordinary_eval'])
    return {
        'linked_redraw_sparse': lambda r: r['family'] == 'linked' and r['reset'] and r['sparse'],
        'linked_first_redraw': lambda r: r['family'] == 'linked' and r['step'] == primary_time,
        'linked_redraw_all': lambda r: r['family'] == 'linked' and r['reset'],
        'linked_redraw_dense': lambda r: r['family'] == 'linked' and r['reset'] and not r['sparse'],
        'linked_redraw_min_zero': lambda r: r['family'] == 'linked' and r['reset'] and min(r['pair_checks']) == 0,
        'linked_redraw_min_one': lambda r: r['family'] == 'linked' and r['reset'] and min(r['pair_checks']) == 1,
        'independent_redraw_sparse': lambda r: r['family'] == 'independent' and r['reset'] and r['sparse'],
        'linked_early_sparse': lambda r: r['family'] == 'linked' and r['step'] in EARLY_STEPS and r['sparse'],
        'independent_early_sparse': lambda r: r['family'] == 'independent' and r['step'] in EARLY_STEPS and r['sparse'],
        'linked_ordinary_sparse': lambda r: r['family'] == 'linked' and r['step'] in archive_steps and not r['reset'] and r['sparse'],
        'independent_ordinary_sparse': lambda r: r['family'] == 'independent' and r['step'] in archive_steps and not r['reset'] and r['sparse'],
    }


def subset_table(cells):
    lines = ['| Subset | Houses / decisions | Method | Found all in four | Joint Brier | Valid linked plan | Mass on linked modes |',
             '|---|---:|---|---:|---:|---:|---:|']
    for name, cell in cells.items():
        for method, m in cell.get('methods', {}).items():
            valid = format(m['valid_plan'], '.2%') if 'valid_plan' in m else '—'
            mass = format(m['mode_mass'], '.2%') if 'mode_mass' in m else '—'
            lines.append(f'| {name} | {cell["households"]} / {cell["decisions"]} | {method} | {m["found4"]:.2%} | '
                         f'{m["joint_brier"]:.4f} | {valid} | {mass} |')
    return lines


def write_report(run, rows, cfg):
    cells = {name: summarize([r for r in rows if select(r)]) for name, select in evaluation_slices(cfg).items()}
    write_json(run/'sparse_val_summary.json', cells)
    lines = ['# Pair revision under sparse public observations', '',
             'Validation households only. The table weights each household equally within its subset. The bootstrap resamples households.',
             'A decision is sparse if any of the six pairs has at most one shared inspection window in the last 24 steps.',
             'On sparse decisions the two-pass baseline uses 1,024 draws, the revision revisits the first generated pair, '
             'and the equal-compute control adds 512 fresh two-pass draws. Dense decisions reuse the baseline samples.', '',
             *subset_table(cells)]
    lines.extend(['', 'Paired differences for sparse linked redraws in percentage points.', '',
                  '| Comparison | Four-check difference [95% CI] | Valid-plan difference [95% CI] |',
                  '|---|---:|---:|'])
    for name, pair in cells['linked_redraw_sparse'].get('paired_differences', {}).items():
        entries = [f'{100*v["mean"]:+.2f} [{100*v["ci95"][0]:+.2f}, {100*v["ci95"][1]:+.2f}]'
                   for v in (pair['found4'], pair['valid_plan'])]
        lines.append(f'| {name} | {entries[0]} | {entries[1]} |')
    dest = run/'sparse_val_report.md'
    tmp = dest.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)


def evaluate_run(run, parent, dataset):
    if run == parent or not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Use a separate output directory in a GPU allocation')
    cfg = read_json(parent/'protocol.json')
    files = households(dataset, 'val', cfg)
    regular = evaluations(files, cfg)
    early = [(f, t-1) for f in files for t in EARLY_STEPS]
    if set(early) & set(regular):
        raise ValueError('Overlapping evaluation panels')
    paths = [f'{s}/pair_{a}.pt' for s in cfg['seeds'] for a in ALGORITHMS]
    design = dict(parent=str(parent), dataset=str(dataset), split='val', trainable_parameters_updated=0,
                  checkpoints={p: hashlib.sha256((parent/p).read_bytes()).hexdigest() for p in paths},
                  early_steps=list(EARLY_STEPS), original_steps=sorted(cfg['ordinary_eval']+cfg['times']),
                  sparse_max_pair_checks=SPARSE_MAX_PAIR_CHECKS, samples=cfg['evaluation_samples'], seeds=cfg['seeds'],
                  sparse_forward_budget_per_draw=[2, 3], equal_compute_extra_draws=cfg['evaluation_samples']//2)
    protocol = run/'sparse_protocol.json'
    if protocol.exists() and read_json(protocol) != design:
        raise ValueError('Output directory contains a different evaluation')
    write_json(protocol, design)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    rows = []
    for seed in cfg['seeds']:
        for algorithm in ALGORITHMS:
            dest = run/str(seed)/f'{algorithm}_val.json.gz'
            if not dest.exists():
                model = PairRoutineForecaster(cfg['width'], cfg['history']).to(device).eval()
                ck = load_pt(parent/str(seed)/f'pair_{algorithm}.pt')
                if ck['step'] != read_json(parent/str(seed)/f'pair_{algorithm}_fit.json')['selected']:
                    raise ValueError('Checkpoint differs from the selected step')
                model.load_state_dict(ck['model'])
                original_panel = evaluate_panel(model, algorithm, seed, regular, cfg, parent, device, 90001)
                verify_original(original_panel, parent, seed, algorithm)
                additional = evaluate_panel(model, algorithm, seed, early, cfg, parent, device, 190001)
                write_json(dest, original_panel + additional)
            entries = read_json(dest)
            if len(entries) != len(VARIANTS)*(len(regular)+len(early)):
                raise ValueError('Incomplete evaluation')
            rows.extend(entries)
            print(f'Scored {algorithm}, seed {seed}, {len(regular)+len(early)} household decisions', flush=True)
    write_report(run, rows, cfg)
    print('Completed', run/'sparse_val_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'parent', 'dataset'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    evaluate_run(args.run.resolve(), args.parent.resolve(), args.dataset.resolve())
