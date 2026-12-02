"""Compare paired and single-object generation on the original validation households."""
import argparse
import hashlib
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from latentworld.common import read_json, write_json
from report_routine_search import report
from train_routine_flow import fit_or_evaluate


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_validation(run, parent, dataset):
    if run == parent or not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Use a new output directory inside a GPU allocation')
    locked = read_json(parent/'selection_locked.json')
    if checksum(parent/'protocol.json') != locked['protocol.json']:
        raise ValueError('Parent protocol differs from checkpoint selection')
    cfg = read_json(parent/'protocol.json')
    cfg['methods'] = ['pair_flow', 'pair_ar', 'flow', 'ar']
    protocol = run/'protocol.json'
    if protocol.exists() and read_json(protocol) != cfg:
        raise ValueError('Run directory already contains a different protocol')
    write_json(protocol, cfg)
    (run/'cache').mkdir(exist_ok=True)
    for split in ('train', 'val'):
        dest = run/'cache'/split
        source = (parent/'cache'/split).resolve(strict=True)
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=True)
        if dest.resolve() != source:
            raise ValueError(f'Different {split} cache already exists')
    torch.set_num_threads(1)
    for seed in cfg['seeds']:
        folder = run/str(seed)
        folder.mkdir(exist_ok=True)
        for method in cfg['methods']:
            phase = 'fit' if method.startswith('pair_') else 'evaluate'
            if phase == 'evaluate':
                key = f'{seed}/{method}.pt'
                if not (run/key).exists():
                    shutil.copyfile(parent/key, run/key)
                if checksum(run/key) != locked[key]:
                    raise ValueError(f'Checkpoint differs from selection lock: {key}')
            torch.manual_seed(seed)
            print(f'{phase} {method}, seed {seed}', flush=True)
            args = SimpleNamespace(phase=phase, method=method, seed=seed, split='val',
                                   run=run, dataset=dataset, save_counts=True)
            fit_or_evaluate(args, cfg, torch.device('cuda:0'))
    report(run, cfg, 'val', reference='pair_flow')
    print('Completed', run/'val_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'parent', 'dataset'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    run_validation(args.run.resolve(), args.parent.resolve(), args.dataset.resolve())
