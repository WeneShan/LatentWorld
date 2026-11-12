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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['collect', 'extract'])
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--base-artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--total-train', type=int, default=500)
    p.add_argument('--sgm-root', type=Path, default=ROOT.parent / 'reproduce/SGM')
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
          'snapshot_counts': {s: n * plan['steps'] for s, n in counts.items()},
          'validation_byte_identical': True, 'flow_started': False})
    print(json.dumps({'stage': 'expansion_complete', 'scene_counts': counts}), flush=True)


if __name__ == '__main__':
    main()
