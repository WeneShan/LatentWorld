"""Train and validate the coupling-gated relation memory module for both Flow and AR."""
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
from report_routine_search import report
from train_routine_flow import fit_or_evaluate, load_cache


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def diagnose_gates(run, dataset, cfg, device):
    """Measure learned coupling gate values on unseen validation households without family supervision."""
    files = households(dataset, 'val', cfg)
    refs = evaluations(files, cfg)
    stats = {}
    md_lines = [
        '# Learned coupling gate diagnostics (validation households)',
        '',
        'No household family label is ever given to the model during training or inference.',
        '',
        '| Method | Family | Decision | Mean gate | Std gate | Step 10 | Step 30 | Step 60 |',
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
                latent = model.encode(
                    objects,
                    furniture,
                    public['history'].to(device),
                    public['support'].to(device),
                )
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
    write_json(run / 'gate_diagnostics.json', stats)
    (run / 'gate_diagnostics.md').write_text('\n'.join(md_lines) + '\n')


def run_validation(run, parent, pair_parent, dataset):
    if run in (parent, pair_parent) or not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Use a new output directory inside a GPU allocation')
    locked = read_json(parent / 'selection_locked.json')
    if checksum(parent / 'protocol.json') != locked['protocol.json']:
        raise ValueError('Parent protocol differs from checkpoint selection')
    cfg = read_json(parent / 'protocol.json')
    pair_cfg = read_json(pair_parent / 'protocol.json')
    for key in ('schema', 'seeds', 'train', 'val', 'offsets', 'times', 'ordinary_eval', 'history', 'updates', 'width', 'lr'):
        if cfg[key] != pair_cfg[key]:
            raise ValueError(f'Pair baseline protocol mismatch on {key}')
    cfg['methods'] = ['gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'pair_ar', 'flow', 'ar']
    protocol = run / 'protocol.json'
    if protocol.exists() and read_json(protocol) != cfg:
        raise ValueError('Run directory already contains a different protocol')
    write_json(protocol, cfg)
    (run / 'cache').mkdir(exist_ok=True)
    for split in ('train', 'val'):
        dest = run / 'cache' / split
        source = (parent / 'cache' / split).resolve(strict=True)
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=True)
        if dest.resolve() != source:
            raise ValueError(f'Different {split} cache already exists')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    for seed in cfg['seeds']:
        folder = run / str(seed)
        folder.mkdir(exist_ok=True)
        for baseline in ('pair_flow', 'pair_ar', 'flow', 'ar'):
            src = pair_parent / str(seed) / f'{baseline}_val.json.gz'
            dst = folder / f'{baseline}_val.json.gz'
            if not src.exists():
                raise FileNotFoundError(f'Missing baseline validation file: {src}')
            if not dst.exists():
                shutil.copyfile(src, dst)
        for method in ('gated_pair_flow', 'gated_pair_ar'):
            torch.manual_seed(seed)
            print(f'fit {method}, seed {seed}', flush=True)
            args = SimpleNamespace(
                phase='fit',
                method=method,
                seed=seed,
                split='val',
                run=run,
                dataset=dataset,
                save_counts=True,
            )
            fit_or_evaluate(args, cfg, device)
    report(run, cfg, 'val', reference='gated_pair_flow')
    diagnose_gates(run, dataset, cfg, device)
    print('Completed', run / 'val_report.md', flush=True)
    print('Gate diagnostics', run / 'gate_diagnostics.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'parent', 'pair-parent', 'dataset'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    run_validation(
        args.run.resolve(),
        args.parent.resolve(),
        args.pair_parent.resolve(),
        args.dataset.resolve(),
    )
