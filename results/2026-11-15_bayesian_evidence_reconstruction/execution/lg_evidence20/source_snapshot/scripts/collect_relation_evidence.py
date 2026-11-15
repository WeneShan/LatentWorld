#!/usr/bin/env python
"""Two-process SGM collection/replay; public observations only are persisted."""
import argparse
import hashlib
import json
from pathlib import Path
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
    args = parser.parse_args()
    out = args.output.resolve()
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
        for split, count, first in [('train', args.train, 700000), ('val', args.val, 710000)]:
            manifest['splits'][split] = []
            for index in range(count):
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
        for split in ('train', 'val'):
            for entry in manifest['splits'][split]:
                public = read_json(out/entry['path'])
                if digest(public) != entry['sha256']:
                    raise ValueError('Public tape checksum mismatch')
                rows = extract_scene(public, symbols)
                path = out/'graphs'/split/f"scene_{entry['seed']:06d}.pt"
                if path.exists():
                    raise FileExistsError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(rows, path)
                audit['scenes'].append({'split': split, 'seed': entry['seed'], 'rows': len(rows),
                                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
                print(json.dumps({'stage': 'extract', 'scene': entry['seed'], 'rows': len(rows)}), flush=True)
        write_json(out/'replay_audit.json', audit)


if __name__ == '__main__':
    main()
