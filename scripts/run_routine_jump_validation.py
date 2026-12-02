"""Validate changes to the discrete jump law on the original paired Flow and AR panel."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from evaluate_sparse_pair_revision import EARLY_STEPS, evaluation_slices, subset_table, summarize
from latentworld.common import read_json, write_json
from latentworld.medium_data import load_pt
from latentworld.routine_data import evaluations, households
from latentworld.routine_jump_flow import COMMON_JUMP_PROBABILITY, sample_common
from latentworld.routine_metrics import linked_mode_scores
from latentworld.routine_pair_flow import PairRoutineForecaster
from run_routine_pair_validation import checksum
from train_routine_flow import evaluate, fit_or_evaluate


TRAIN_METHODS = ('pair_flow_events', 'pair_flow_coupled')
SEPARATE_ONLY = 'coupled_weights_separate_sampler'
COMMON_ONLY = 'coupled_weights_joint_readout'
PANEL_METHODS = ('flow_base', 'ar_base', *TRAIN_METHODS, SEPARATE_ONLY)
COMPARISONS = [('pair_flow_events', 'flow_base'), ('pair_flow_coupled', 'pair_flow_events'),
               ('pair_flow_coupled', 'flow_base'), ('pair_flow_coupled', 'ar_base'),
               ('pair_flow_coupled', SEPARATE_ONLY)]


def annotate(rows, controls, method, draws):
    for row in rows:
        base = controls[row['house'], row['step']]
        if any(row[field] != base[field] for field in ('true_configuration', 'family', 'reset', 'seed')):
            raise ValueError('Validation decision differs from the archived control')
        counts = row['configuration_counts']
        if sum(counts) != draws:
            raise ValueError('Incomplete configuration histogram')
        row.update(method=method, sparse=base['sparse'], pair_checks=base['pair_checks'], draws=draws,
                   sample_forward_calls=2 * row.get('separate_draws', draws))
        if row['family'] == 'linked':
            row['mode_mass'], row['valid_plan'] = linked_mode_scores(counts, row['true_configuration'])
    return rows


def run_validation(run, parent, baseline, dataset):
    if run in (parent, baseline) or not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Use a separate output directory inside an allocated GPU')
    cfg = read_json(parent/'protocol.json')
    archive = read_json(baseline/'sparse_protocol.json')
    if (str(parent) != archive['parent'] or str(dataset) != archive['dataset'] or
            cfg['evaluation_samples'] != archive['samples'] or cfg['seeds'] != archive['seeds']):
        raise ValueError('Different data, seeds or sampling budget in the archived controls')
    protocol = dict(parent=str(parent), baseline=str(baseline), dataset=str(dataset),
                    parent_config_sha256=checksum(parent/'protocol.json'), seeds=cfg['seeds'],
                    updates=cfg['updates'], draws=archive['samples'], common_clock=COMMON_JUMP_PROBABILITY,
                    selection='all original validation cells, lowest joint Brier', primary='linked_redraw_sparse',
                    secondary=['linked_redraw_all', 'independent_redraw_sparse', 'linked_early_sparse'],
                    methods=list(PANEL_METHODS), primary_metric='found4', comparison='paired validation households',
                    joint_score='sum of four learned unary and six learned pair potentials',
                    work='sample_forward_calls counts denoiser rows; common branch additionally scores 16 endpoints once per decision')
    run.mkdir(exist_ok=True, parents=True)
    spec = run/'jump_protocol.json'
    if spec.exists() and read_json(spec) != protocol:
        raise ValueError('Conflicting jump protocol')
    write_json(spec, protocol)
    (run/'cache').mkdir(exist_ok=True)
    for split in ('train', 'val'):
        source = (parent/'cache'/split).resolve(strict=True)
        link = run/'cache'/split
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source:
            raise ValueError(f'Mismatched {split} cache')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    files = households(dataset, 'val', cfg)
    original = evaluations(files, cfg)
    early = [(f,t-1) for f in files for t in EARLY_STEPS]
    all_rows = []
    for seed in cfg['seeds']:
        folder = run/str(seed)
        folder.mkdir(exist_ok=True)
        controls = {}
        for algorithm in ('ar', 'flow'):
            key = f'{seed}/pair_{algorithm}.pt'
            if checksum(parent/key) != archive['checkpoints'][key]:
                raise ValueError(f'Frozen baseline changed: {key}')
            rows = read_json(baseline/str(seed)/(algorithm+'_val.json.gz'))
            base_rows = [r for r in rows if r['method'] == algorithm+'_base']
            all_rows.extend(base_rows)
            if algorithm == 'flow':
                controls = {(r['house'],r['step']): r for r in base_rows}
        for method in TRAIN_METHODS:
            args = SimpleNamespace(run=run, dataset=dataset, phase='fit', method=method, seed=seed,
                                   split='val', save_counts=True)
            torch.manual_seed(seed)
            print(f'Training {method}, seed {seed}', flush=True)
            fit_or_evaluate(args, cfg, device)
            model = PairRoutineForecaster(cfg['width'], cfg['history']).to(device)
            model.load_state_dict(load_pt(folder/(method+'.pt'))['model'])
            for label in ((method, SEPARATE_ONLY) if method == 'pair_flow_coupled' else (method,)):
                sampler = 'pair_flow' if label == SEPARATE_ONLY else method
                if label == method:
                    saved = read_json(folder/(method+'_val.json.gz'))
                    panel = [r for r in saved if r['method'] == method]
                else:
                    panel = evaluate(model, original, cfg, run, device, seed, sampler, archive['samples'],
                                     False, include_counts=True)
                panel += evaluate(model, early, cfg, run, device, seed, sampler, archive['samples'],
                                  False, include_counts=True, seed_offset=190001)
                annotate(panel, controls, label, archive['samples'])
                write_json(folder/(label+'_panel.json.gz'), panel)
                all_rows.extend(panel)
    cells = {name: summarize([r for r in all_rows if select(r)], PANEL_METHODS, COMPARISONS)
             for name, select in evaluation_slices(cfg).items()}
    write_json(run/'jump_val_summary.json', cells)
    lines = ['# Discrete Flow jump-law validation', '',
             'All methods use the original public observation encoder and four-check planner. The primary '
             'subset has at most one shared inspection for at least one object pair over the preceding 24 steps.', '',
             *subset_table(cells), '', 'Sparse linked redraws, paired 95% household bootstrap intervals', '',
             '| Comparison | Four-check difference (pp) | Joint Brier difference |',
             '|---|---:|---:|']
    for name, difference in cells['linked_redraw_sparse']['paired_differences'].items():
        fields = []
        for field, scale in (('found4',100), ('joint_brier',1)):
            value = difference[field]
            lo, hi = value['ci95']
            fields.append(f'{value["mean"]*scale:+.4f} [{lo*scale:+.4f}, {hi*scale:+.4f}]')
        lines.append(f'| {name} | {fields[0]} | {fields[1]} |')
    dest = run/'jump_val_report.md'
    tmp = dest.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)
    print('Completed', dest, flush=True)


def compare_readouts(run, parent, baseline, dataset):
    """Hold all weights fixed and expose the two components of the mixed terminal law."""
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Expected an allocated GPU')
    protocol = read_json(run/'jump_protocol.json')
    if (str(parent), str(baseline), str(dataset)) != tuple(protocol[k] for k in ('parent','baseline','dataset')):
        raise ValueError('Readout controls require the original validation panel')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    cfg = read_json(parent/'protocol.json')
    files = households(dataset, 'val', cfg)
    panels = [(evaluations(files, cfg), 90001), ([(f,t-1) for f in files for t in EARLY_STEPS], 190001)]
    methods = ['flow_base', 'pair_flow_coupled', SEPARATE_ONLY, COMMON_ONLY]
    comparisons = [('pair_flow_coupled', COMMON_ONLY), ('pair_flow_coupled', SEPARATE_ONLY)]
    readouts = []
    for seed in cfg['seeds']:
        folder = run/str(seed)
        base = [r for r in read_json(baseline/str(seed)/'flow_val.json.gz') if r['method'] == 'flow_base']
        readouts.extend(base)
        controls = {(r['house'], r['step']): r for r in base}
        for method in ('pair_flow_coupled', SEPARATE_ONLY):
            readouts.extend(read_json(folder/(method+'_panel.json.gz')))
        model = PairRoutineForecaster(cfg['width'], cfg['history']).to(device)
        model.load_state_dict(load_pt(folder/'pair_flow_coupled.pt')['model'])
        rows = []
        for refs, offset in panels:
            rows.extend(evaluate(model, refs, cfg, run, device, seed, 'pair_flow_coupled', protocol['draws'],
                                 False, include_counts=True, seed_offset=offset, sampler_override=sample_common))
        for row in rows:
            row.update(separate_draws=0, common_draws=protocol['draws'])
        annotate(rows, controls, COMMON_ONLY, protocol['draws'])
        write_json(folder/(COMMON_ONLY+'_panel.json.gz'), rows)
        readouts.extend(rows)
    cells = {name: summarize([r for r in readouts if select(r)], methods, comparisons)
             for name, select in evaluation_slices(cfg).items()}
    write_json(run/'readout_val_summary.json', cells)
    lines = ['# Sampling with the same coupled Flow weights', '',
             'Each readout uses 1,024 draws per query. The joint-only readout directly samples the '
             '16 endpoint scores. The separate-only readout uses the two independent clocks.', '', *subset_table(cells)]
    (run/'readout_val_report.md').write_text('\n'.join(lines)+'\n')
    print('Completed', run/'readout_val_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'parent', 'baseline', 'dataset'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--readouts-only', action='store_true')
    args = parser.parse_args()
    paths = (args.run.resolve(), args.parent.resolve(), args.baseline.resolve(), args.dataset.resolve())
    if not args.readouts_only:
        run_validation(*paths)
    compare_readouts(*paths)
