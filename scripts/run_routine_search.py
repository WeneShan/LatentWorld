"""Collect paired-input SGM routine tasks, lock selections, and evaluate fresh households."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
from latentworld.common import ROOT, SGM_PYTHON, digest, read_json, worker_environment, write_json
from latentworld.household_routines import public_inspections
from latentworld.medium_data import search_tasks


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_house(tape, labels, cfg, seed, family):
    if set(tape) != {'seed', 'context', 'candidates', 'objects', 'steps', 'windows', 'queries', 'support', 'reset'}:
        raise ValueError('Invalid public fields')
    groups, queries = search_tasks(cfg, seed, cfg['steps'])
    sites = np.asarray(tape['support'])
    next_sites = np.asarray(labels['target'])
    before = np.vstack([labels['initial'], next_sites[:-1]])
    if (tape['seed'] != seed or tape['queries'] != queries or labels['family'] != family
            or tape['reset'] != [i + 1 in cfg['times'] for i in range(cfg['steps'])]):
        raise ValueError('Incorrect public schedule or split')
    if (sites.shape != (32, 2) or next_sites.shape != (cfg['steps'], 32)
            or not all(len(set(sites[group].ravel())) == 8 for group in groups)
            or not np.all((sites >= 0) & (sites < cfg['sites']))):
        raise ValueError('Incorrect public alternatives')
    old = (before[:, :, None] == sites)
    new = (next_sites[:, :, None] == sites)
    if not (old.sum(-1) == 1).all() or not (new.sum(-1) == 1).all():
        raise ValueError('Location outside support')
    if family == 'linked':
        flip = (before != next_sites)[:, groups]
        if not (flip == flip[:, :, :1]).all():
            raise ValueError('Partial flip in a linked group')
    history = public_inspections(tape)
    if not np.array_equal(history[..., 1], history[..., 0] * old):
        raise ValueError('A public sighting is misaligned with its pre-transition world')
    for window in tape['windows']:
        if len({tape['steps'][i]['observation']['location'] for i in window}) != cfg['inspections']:
            raise ValueError('Repeated or missing furniture inspection')


def main(args):
    run, data = args.run.resolve(), args.dataset.resolve()
    config = run / 'protocol.json'
    cfg = read_json(config)
    def launch(name, *params, legacy=False):
        cmd = [SGM_PYTHON if legacy else sys.executable, '-u', ROOT/'scripts'/name,
               '--config', config, '--dataset', data, *params]
        print('Starting', name, *params, flush=True)
        subprocess.run([str(p) for p in cmd], check=True, env=worker_environment() if legacy else None)

    def collect(split):
        marker = run/('audit_' + split + '.json')
        with (data/('.collect_' + split)).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if marker.exists():
                if read_json(marker)['protocol'] != digest(cfg):
                    raise ValueError('Changed data protocol')
                return
            locked = ['--lock', run/'selection_locked.json'] if split == 'test' else []
            launch('collect_joint_medium.py', '--split', split, *locked, legacy=True)
            for i in range(cfg[split]):
                seed = cfg['offsets'][split] + i
                prefix = data/split/str(seed)/'controlled'
                pub = read_json(prefix.with_suffix('.public.json.gz'))
                private = read_json(prefix.with_suffix('.labels.json.gz'))
                audit_house(pub, private, cfg, seed, ('linked', 'independent')[i % 2])
            write_json(marker, dict(protocol=digest(cfg), households=cfg[split],
                                    queries=cfg[split]*cfg['steps'], split=split))

    for name, expected in read_json(run/'generator_hashes.json').items():
        if sha(ROOT/name) != expected:
            raise ValueError('Generator differs from initial collection: ' + name)
    if args.phase == 'experiment':
        for name, expected in read_json(run/'source_manifest.json').items():
            if sha(ROOT/name) != expected:
                raise ValueError('Frozen source or pretrained weights changed: ' + name)
    for split in ('train', 'val'):
        collect(split)
    if args.phase == 'collect':
        return
    for split in ('train', 'val'):
        launch('train_routine_flow.py', 'encode', '--run', run, '--split', split)
    for seed in cfg['seeds']:
        for method in cfg['methods']:
            script = 'train_routine_nep.py' if method == 'nep' else 'train_routine_flow.py'
            launch(script, 'fit', '--run', run, '--method', method, '--seed', seed, legacy=method == 'nep')
    from report_routine_search import report
    report(run, cfg, 'val')
    selected = [run/str(seed)/(method+'.pt') for seed in cfg['seeds'] for method in cfg['methods']]
    lock = {str(p.relative_to(run)): sha(p) for p in selected + [config, run/'source_manifest.json']}
    locked = run/'selection_locked.json'
    if locked.exists() and read_json(locked) != lock:
        raise ValueError('Selected predictors have changed')
    write_json(locked, lock)
    collect('test')
    launch('train_routine_flow.py', 'encode', '--run', run, '--split', 'test')
    for seed in cfg['seeds']:
        for method in cfg['methods']:
            script = 'train_routine_nep.py' if method == 'nep' else 'train_routine_flow.py'
            launch(script, 'evaluate', '--run', run, '--method', method, '--seed', seed,
                   '--split', 'test', legacy=method == 'nep')
    report(run, cfg, 'test')
    print('Completed', run/'test_report.md', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('collect', 'experiment'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    main(parser.parse_args())
