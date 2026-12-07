"""V5 single-seed workers, content-checked shards, and deterministic aggregation."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import sqlite3
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (41, 42, 43, 44, 45)


def encode(value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'), default=convert)


def keyed_seed(*fields):
    return int.from_bytes(hashlib.sha256(encode(fields).encode()).digest()[:8], 'little') >> 1


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def fingerprint():
    sources = [*ROOT.glob('scripts/v5_*.py'), *ROOT.glob('src/latentworld/*.py'),
               ROOT/'docs/V5_PROTOCOL.md']
    h = hashlib.sha256()
    for p in sorted(sources):
        h.update(str(p.relative_to(ROOT)).encode() + b'\0' + p.read_bytes())
    return h.hexdigest()


def _rows(path, header):
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as f:
        if json.loads(f.readline()) != header:
            raise ValueError(f'Incompatible shard {path}')
        for line in f:
            record = json.loads(line)
            if '_end' in record:
                if record != {'_end': count, 'sha256': digest.hexdigest()} or f.read(1):
                    raise ValueError(f'Invalid checksum or row count in {path}')
                return
            digest.update(line)
            count += 1
            yield record
    raise ValueError(f'Missing completion record in {path}')


def run_cli(experiment, worker, *, configure=None, report=None):
    parser = argparse.ArgumentParser(description=experiment)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-idx', type=int, default=0)
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--fit-dir',type=Path,help='Optional shared directory for synthetic training/validation locks')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output-dir', '--output', type=Path)
    if configure:
        configure(parser)
    args = parser.parse_args()
    if not 0 <= args.shard_idx < args.num_shards or args.threads < 1:
        parser.error('Invalid worker index, shard count or thread count')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    args.device = 'cpu' if args.smoke else 'cuda'
    if args.output_dir is None:
        root = ROOT/'outputs/v5_smoke' if args.smoke else ROOT/'results'
        args.output_dir = root / ('2026-12-06_v5_' + experiment)
    args.output_dir = args.output_dir.resolve()
    args.code_hash = fingerprint()
    options = {k: json.loads(encode(v)) for k, v in vars(args).items()
               if k not in {'seed', 'shard_idx', 'aggregate', 'output_dir', 'fit_dir'}}
    def locate(seed, shard):
        name = f'seed{seed}-part{shard:04d}-of{args.num_shards:04d}.jsonl'
        return (args.output_dir/'shards'/name,
                dict(experiment=experiment, seed=seed, shard=shard, options=options))

    if args.aggregate:
        seeds = [args.seed] if args.seed is not None else ([41] if args.smoke else SEEDS)
        manifests = [locate(seed, i) for seed in seeds for i in range(args.num_shards)]
        missing = [str(p) for p, _ in manifests if not p.is_file()]
        if missing:
            parser.error(f'Missing {len(missing)} required shards, first: {missing[0]}')
        suffix = '' if args.seed is None else f'-seed{args.seed}'
        destination = args.output_dir / f'rows{suffix}.jsonl'
        counts = defaultdict(int)
        # Disk-backed canonical order is invariant to the number and arrival order
        # of shards. The unique index rejects overlapping work across workers.
        with tempfile.TemporaryDirectory() as staging:
            db = sqlite3.connect(str(Path(staging)/'rows.sqlite'))
            try:
                db.execute('CREATE TABLE rows(seed INTEGER, id TEXT, data TEXT, PRIMARY KEY(seed,id)) WITHOUT ROWID')
                for path, header in manifests:
                    for row in _rows(path,header):
                        if row['seed'] != header['seed']:
                            raise ValueError(f'Row seed mismatch in {path}')
                        db.execute('INSERT INTO rows VALUES (?,?,?)',
                                   (row['seed'],row['row_id'],encode(row)))
                        counts[row.get('experiment',experiment)] += 1
                    db.commit()
                with atomic_path(destination) as temp, temp.open('w') as f:
                    for (line,) in db.execute('SELECT data FROM rows ORDER BY seed,id'):
                        f.write(line+'\n')
            finally:
                db.close()
        summary = dict(options=options, seeds=list(seeds), shards=len(manifests),
                       counts=dict(counts), rows=sum(counts.values()))
        if report:
            with destination.open() as stream:
                summary['report'] = report(map(json.loads, stream))
        with atomic_path(args.output_dir / f'summary{suffix}.json') as tmp:
            tmp.write_text(encode(summary) + '\n')
        print(f'{destination}: {summary["rows"]} rows')
        return

    args.seed = args.seed or SEEDS[0]
    import torch
    torch.set_num_threads(args.threads)
    if not args.smoke and not torch.cuda.is_available():
        parser.error('Production worker requires an allocated GPU; use --smoke for a CPU check')
    path, header = locate(args.seed, args.shard_idx)
    with file_lock(path.with_suffix('.lock')):
        if path.exists():
            count = sum(1 for _ in _rows(path, header))
        else:
            digest = hashlib.sha256()
            count = 0
            seen = set()
            with atomic_path(path) as tmp, tmp.open('wb') as f:
                f.write((encode(header) + '\n').encode())
                for row in worker(args):
                    key = row['row_id']
                    if not isinstance(key, str) or not key or key in seen:
                        raise ValueError(f'Invalid or duplicate row_id {key}')
                    seen.add(key)
                    row = dict(row, seed=args.seed)
                    line = (encode(row) + '\n').encode()
                    f.write(line)
                    digest.update(line)
                    count += 1
                f.write((encode({'_end': count, 'sha256': digest.hexdigest()}) + '\n').encode())
    print(f'{path}: {count} rows')
