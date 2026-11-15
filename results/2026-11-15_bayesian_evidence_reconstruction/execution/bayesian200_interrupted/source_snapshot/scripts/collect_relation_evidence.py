#!/usr/bin/env python
"""Two-process SGM collection/replay; public observations only are persisted."""
import argparse
import hashlib
import json
import copy
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from latentworld.common import read_json, write_json, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['collect', 'extract'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train', type=int, default=20)
    parser.add_argument('--val', type=int, default=5)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--extend-from', type=Path,
                        help='Copy verified old scenes/validation unchanged; collect only new train scenes')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.extend_from:
        args.extend_from = args.extend_from.resolve()
    if args.mode == 'collect':
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Refusing to overwrite collection')
        out.mkdir(parents=True, exist_ok=True)
        from latentworld.sgm_worker import collect_scene, config
        cfg = config()
        manifest = {'schema': 'relation_evidence_collection_v1', 'probability': 1.0,
                    'steps': args.steps, 'splits': {}, 'test_accessed': False,
                    'scope': 'one inspected location per step; perfect local detection, not full-world observation',
                    'generator_source': str(ROOT / 'vendor/sgm'),
                    'generator_sha256': hashlib.sha256((ROOT/'src/latentworld/sgm_worker.py').read_bytes()).hexdigest()}
        previous = None
        if args.extend_from:
            previous = read_json(args.extend_from/'manifest.json')
            if (previous['steps'] != args.steps or previous['probability'] != 1. or
                previous.get('test_accessed') is not False or
                previous['generator_sha256'] != manifest['generator_sha256'] or
                len(previous['splits']['val']) != args.val or
                len(previous['splits']['train']) >= args.train):
                raise ValueError('Extension requires identical observation protocol/validation and more train scenes')
            manifest['extends_dataset'] = str(args.extend_from.resolve())
            old_audit = read_json(args.extend_from/'replay_audit.json')
            manifest['inherited_graph_hashes'] = {}
        for split, count, first in [('train', args.train, 700000), ('val', args.val, 710000)]:
            manifest['splits'][split] = []
            for index in range(count):
                if previous and index < len(previous['splits'][split]):
                    entry = copy.deepcopy(previous['splits'][split][index])
                    if entry['seed'] != first+index:
                        raise ValueError('Old split does not have the expected seed ordering')
                    public_path = args.extend_from/entry['path']
                    if digest(read_json(public_path)) != entry['sha256']:
                        raise ValueError('Inherited public tape checksum mismatch')
                    graph_relative = f'graphs/{split}/scene_{entry["seed"]:06d}.pt'
                    old_graph = args.extend_from/graph_relative
                    expected = next(x['sha256'] for x in old_audit['scenes']
                                    if x['split'] == split and x['seed'] == entry['seed'])
                    if hashlib.sha256(old_graph.read_bytes()).hexdigest() != expected:
                        raise ValueError('Inherited graph checksum mismatch')
                    for source, relative in [(public_path, entry['path']), (old_graph, graph_relative)]:
                        target = out/relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                    manifest['inherited_graph_hashes'][graph_relative] = expected
                    manifest['splits'][split].append(entry)
                    print(json.dumps({'stage': 'reuse', 'split': split, 'scene': entry['seed']}), flush=True)
                    continue
                public, _, _ = collect_scene(cfg, first + index, args.steps, 1.0)
                relative = f'{split}/scene_{first + index:06d}.public.json.gz'
                write_json(out / relative, public)
                manifest['splits'][split].append({'path': relative, 'seed': first + index, 'sha256': digest(public)})
                print(json.dumps({'stage': 'collect', 'split': split, 'done': index + 1, 'total': count}), flush=True)
        write_json(out/'manifest.json', manifest)
    else:
        import torch
        from extract_sgm_agent_memory import _import_sgm, extract_scene
        root = ROOT.parent / 'reproduce/SGM'
        symbols = _import_sgm(root)
        manifest = read_json(out/'manifest.json')
        audit = {'test_accessed': False, 'updater_source': str(root), 'source_sha256': {}, 'scenes': []}
        for name in ('agents.py', 'graphs.py'):
            path = root/'memsearch'/name
            audit['source_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest.get('extends_dataset'):
            old_audit = read_json(Path(manifest['extends_dataset'])/'replay_audit.json')
            if old_audit['source_sha256'] != audit['source_sha256']:
                raise ValueError('Cannot mix inherited graphs with a changed SGM updater')
        for split in ('train', 'val'):
            for entry in manifest['splits'][split]:
                public = read_json(out/entry['path'])
                if digest(public) != entry['sha256']:
                    raise ValueError('Public tape checksum mismatch')
                path = out/'graphs'/split/f"scene_{entry['seed']:06d}.pt"
                if path.exists():
                    expected = manifest.get('inherited_graph_hashes', {}).get(str(path.relative_to(out)))
                    if expected is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                        raise FileExistsError('Unverified pre-existing graph: '+str(path))
                    rows = torch.load(path, map_location='cpu', weights_only=False)
                else:
                    rows = extract_scene(public, symbols)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(rows, path)
                audit['scenes'].append({'split': split, 'seed': entry['seed'], 'rows': len(rows),
                                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
                print(json.dumps({'stage': 'extract', 'scene': entry['seed'], 'rows': len(rows)}), flush=True)
        write_json(out/'replay_audit.json', audit)


if __name__ == '__main__':
    main()
