#!/usr/bin/env python
"""Append training scenes with the existing SGM generator; preserve train/val.

Run collect and extract as separate SGM-Python processes: collection uses the
pilot generator's vendor checkout, replay uses the original extractor checkout.
No test files or simulator truth labels are read/written by this experiment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def new_train_seeds(manifest, total):
    train = {entry['seed'] for entry in manifest['splits']['train']}
    # Only metadata is consulted, never any validation/test trajectory here.
    reserved = {entry['seed'] for entries in manifest['splits'].values() for entry in entries}
    if total <= len(train):
        raise ValueError('Expansion must increase the training scene count')
    new, seed = [], max(train) + 1
    while len(train) + len(new) < total:
        if seed not in reserved:
            new.append(seed)
        seed += 1
    return new


def topology(rows):
    """Compare named topology and relation/node labels independent of row order."""
    return [(r['scene'], r['step'],
             sorted((n['key'], n['type']) for n in r['graph']['nodes']),
             sorted((e['source'], e['target'], e['relation']) for e in r['graph']['edges']))
            for r in rows]


def reuse_catalog(directory, protocol_path, plan):
    """Reuse only finalized tapes/targets with verified generator and run provenance."""
    if directory is None:
        if protocol_path is not None:
            raise ValueError('Reuse protocol requires a dataset')
        return {}, {}
    if protocol_path is None:
        raise ValueError('Reusing targets requires the previous training protocol')
    previous = json.loads((directory / 'manifest.json').read_text())
    for key in ('source_manifest_sha256', 'steps', 'probability', 'base_artifacts'):
        if previous[key] != plan[key]:
            raise ValueError(f'Reused dataset differs in {key}')
    if previous.get('test_accessed', True) or not previous.get('validation_byte_identical'):
        raise ValueError('Invalid reuse provenance')
    for name, digest in previous['code'].items():
        if Path(name).name == Path(__file__).name:
            continue  # This driver gains reuse support; generator/replay must not change.
        if plan['code'].get(name) != digest:
            raise ValueError(f'Generator/extractor source changed: {name}')
    trained = json.loads(protocol_path.read_text())
    if trained.get('test_accessed', True):
        raise ValueError('Invalid previous-run split provenance')
    targets = {}
    for name, info in trained['files'].items():
        path = Path(name)
        relative = path.relative_to(directory)
        if relative.parts[0] not in ('train', 'val'):
            raise ValueError('Only train/val reuse is permitted')
        targets[str(relative)] = info['sha256']
    entries = {entry['seed']: entry for entry in
               json.loads((directory / 'collection.json').read_text())['entries']}
    return entries, targets


def checked_copy(src, dst, digest):
    if sha(src) != digest:
        raise ValueError(f'Reuse checksum mismatch: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    if sha(dst) != digest:
        raise ValueError(f'Conflicting destination: {dst}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['collect', 'extract'])
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--base-artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--total-train', type=int, default=500)
    p.add_argument('--sgm-root', type=Path, default=ROOT.parent / 'reproduce/SGM')
    p.add_argument('--reuse-expanded', type=Path)
    p.add_argument('--reuse-protocol', type=Path)
    args = p.parse_args()
    args.source, args.base_artifacts, args.output = [x.resolve() for x in
        (args.source, args.base_artifacts, args.output)]
    if args.output in (args.source, args.base_artifacts):
        raise ValueError('Must write a new dataset')
    source_manifest = json.loads((args.source / 'manifest.json').read_text())
    seeds = new_train_seeds(source_manifest, args.total_train)
    files = [ROOT / 'src/latentworld/sgm_worker.py', ROOT / 'src/latentworld/common.py',
             ROOT / 'scripts/extract_sgm_agent_memory.py', Path(__file__)]
    for checkout in (ROOT / 'vendor/sgm', args.sgm_root):
        files += sorted((checkout / 'memsearch').glob('*.py'))
        files += sorted((checkout / 'configs').rglob('*.yaml'))
    plan = {'schema': 'lgvae_training_expansion_v1', 'test_accessed': False,
            'source': str(args.source), 'source_manifest_sha256': sha(args.source / 'manifest.json'),
            'base_artifacts': str(args.base_artifacts), 'train_scenes': args.total_train,
            'val_scenes': len(source_manifest['splits']['val']), 'new_train_seeds': seeds,
            'steps': source_manifest['steps'], 'probability': source_manifest['probability'],
            'code': {str(f): sha(f) for f in files}}
    if args.reuse_expanded:
        args.reuse_expanded = args.reuse_expanded.resolve()
        if args.output == args.reuse_expanded:
            raise ValueError('Cannot overwrite the reused dataset')
    reused_entries, reused_targets = reuse_catalog(args.reuse_expanded, args.reuse_protocol, plan)
    if args.reuse_expanded:
        plan['reuse_expanded'] = str(args.reuse_expanded)
        plan['reuse_protocol_sha256'] = sha(args.reuse_protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / 'expansion_plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing expansion has different provenance')
    else:
        if any(args.output.iterdir()):
            raise ValueError('Refusing nonempty output without matching provenance')
        write(plan_path, plan)
    if args.mode == 'collect':
        from latentworld.common import digest, read_json, write_json
        from latentworld.sgm_worker import collect_scene, config
        cfg = config()
        # Reproduce a historical training tape before generating any new scene.
        first = source_manifest['splits']['train'][0]
        public, _, _ = collect_scene(cfg, first['seed'], plan['steps'], plan['probability'])
        expected = read_json(args.source / (first['prefix'] + '.public.json.gz'))
        if digest(public) != digest(expected) or digest(expected) != first['observations_hash']:
            raise ValueError('Generator no longer reproduces pilot training tape; refusing confounded expansion')
        write(args.output / 'generator_audit.json', {
            'seed': first['seed'], 'public_hash': digest(public), 'historical_match': True,
            'steps': plan['steps'], 'probability': plan['probability'], 'test_accessed': False})
        entries = []
        for index, seed in enumerate(seeds):
            path = args.output / 'public' / f'scene_{seed:06d}.public.json.gz'
            if path.exists():
                public = read_json(path)
            elif seed in reused_entries:
                src = args.reuse_expanded / reused_entries[seed]['path']
                public = read_json(src)
                if digest(public) != reused_entries[seed]['public_hash']:
                    raise ValueError('Reused public tape differs from its recorded hash')
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, path)
            else:
                public, _, _ = collect_scene(cfg, seed, plan['steps'], plan['probability'])
                write_json(path, public)
            if public['seed'] != seed or len(public['steps']) != plan['steps']:
                raise ValueError('Incomplete public training tape')
            entries.append({'seed': seed, 'path': str(path.relative_to(args.output)),
                            'public_hash': digest(public)})
            print(json.dumps({'stage': 'collect', 'done': index + 1, 'total': len(seeds),
                              'seed': seed, 'test_accessed': False}), flush=True)
        write(args.output / 'collection.json', {'plan_sha256': sha(plan_path), 'entries': entries})
        return

    import torch
    from extract_sgm_agent_memory import _import_sgm, _load_json, _hash, extract_scene
    symbols = _import_sgm(args.sgm_root)
    collection = json.loads((args.output / 'collection.json').read_text())
    if collection['plan_sha256'] != sha(plan_path):
        raise ValueError('Collection provenance mismatch')
    # Verify the separate replay process agrees with the old topology artifacts.
    first = source_manifest['splits']['train'][0]
    replayed = extract_scene(_load_json(args.source / (first['prefix'] + '.public.json.gz')), symbols)
    historical = torch.load(args.base_artifacts / (first['prefix'] + '.pt'), map_location='cpu')
    if topology(replayed) != topology(historical):
        raise ValueError('SGM replay no longer matches historical graph topology')
    write(args.output / 'replay_audit.json', {'historical_topology_match': True,
          'scene': first['seed'], 'snapshots': len(replayed), 'test_accessed': False})
    originals = {}
    for split in ('train', 'val'):
        (args.output / split).mkdir(exist_ok=True)
        for entry in source_manifest['splits'][split]:
            relative = entry['prefix'] + '.pt'
            src, dst = args.base_artifacts / relative, args.output / relative
            if not dst.exists():
                shutil.copy2(src, dst)
            if sha(src) != sha(dst):
                raise ValueError(f'Original dataset changed: {relative}')
            originals[relative] = sha(src)
    for index, entry in enumerate(collection['entries']):
        public = _load_json(args.output / entry['path'])
        from latentworld.common import digest
        if digest(public) != entry['public_hash']:
            raise ValueError('Collected tape checksum mismatch')
        dst = args.output / 'train' / f"scene_{entry['seed']:06d}.pt"
        relative = str(dst.relative_to(args.output))
        if entry['seed'] in reused_entries:
            checked_copy(args.reuse_expanded / relative, dst, reused_targets[relative])
        if dst.exists():
            samples = torch.load(dst, map_location='cpu')
        else:
            samples = extract_scene(public, symbols)
            for sample in samples:
                sample['dataset_hash'] = _hash(collection)
            tmp = dst.with_suffix('.tmp')
            torch.save(samples, tmp)
            os.replace(tmp, dst)
        if (len(samples) != plan['steps'] or
                [r['step'] for r in samples] != list(range(1, plan['steps'] + 1)) or
                any(r['scene'] != entry['seed'] or r['test_accessed'] for r in samples)):
            raise ValueError('Incomplete extracted scene')
        print(json.dumps({'stage': 'extract', 'done': index + 1, 'total': len(seeds),
                          'seed': entry['seed'], 'snapshots': len(samples)}), flush=True)
    counts = {s: len(list((args.output / s).glob('scene_*.pt'))) for s in ('train', 'val')}
    if counts != {'train': args.total_train, 'val': plan['val_scenes']}:
        raise ValueError('Wrong final split counts')
    write(args.output / 'manifest.json', {**plan, 'splits': ['train', 'val'],
          'original_file_sha256': originals, 'scene_counts': counts,
          'reused_target_sha256': reused_targets,
          'snapshot_counts': {s: n * plan['steps'] for s, n in counts.items()},
          'validation_byte_identical': True, 'flow_started': False})
    print(json.dumps({'stage': 'expansion_complete', 'scene_counts': counts}), flush=True)


if __name__ == '__main__':
    main()
