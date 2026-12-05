"""Frozen-model B2 Stage 2. Fit stopping rules on validation before opening fresh test households."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.append(str(ROOT / '.deps/discrete_flow'))
# Set before importing numerical libraries (also applies to spawned CPU workers).
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

import b2_stage2_source as source_io
from latentworld import b2_stage2_replay as replay
from latentworld.b2_blind_interactive import prepare_split
from latentworld.b2_stage2_statistics import freeze_bin_edges, write_reports
from latentworld.common import digest, read_json, write_json
from latentworld.complex_routines import FAMILIES_V2
from run_upgrade3_homer import verify_gpu_allocation

DEFAULT_RUN = ROOT / 'runs/b2_stage2_20261205'
SOURCE_RUN = ROOT / 'runs/b2_confirmatory_20261205'
TEST_OFFSET = 7900000
COSTS = replay.COSTS
ENTROPY_METHOD = replay.SLATE
ALL_METHODS = (*replay.BELIEF_METHODS, ENTROPY_METHOD)
P_LEVELS = (0., *replay.NONRESPONSE)


def fit_seed_thresholds(rows):
    """Fit all prices on their identical validation trajectories, including never/always ask."""
    if not rows or any(row['split'] != 'val' for row in rows):
        raise ValueError('Threshold selection requires nonempty validation-only episodes')
    if len({r['seed'] for r in rows}) != 1:
        raise ValueError('Thresholds are fitted separately for each model seed')
    thresholds, diagnostics = {}, {}
    for method in ALL_METHODS:
        thresholds[method], diagnostics[method] = {}, {}
        for mode, prices in COSTS.items():
            grid = replay.grid_for(method, mode)
            if len(grid) != 15 or not np.all(np.diff(grid) > 0):
                raise ValueError('Expected exactly 15 ordered thresholds')
            selected, cells = {}, {}
            for p in P_LEVELS if mode == 'room_travel' else (0.,):
                pk = str(p)
                runs = [r['methods'][method][mode]['grid'][pk] for r in rows]
                physical = np.array([[x['total_cost'] for x in row] for row in runs])
                asks = np.array([[x['asks'] for x in row] for row in runs])
                if physical.shape != (len(rows), len(grid)) or not np.isfinite(physical).all():
                    raise ValueError('Invalid validation threshold panel')
                # Two thresholds are behaviorally identical iff every task has
                # the same trigger (including object and number of prior inspections).
                triggers = np.array([[ (x['asks'], x['ask_object'], x['ask_visit'])
                                       for x in row] for row in runs], dtype=np.int32)
                distinct = len({triggers[:, i].tobytes() for i in range(len(grid))})
                selected[pk] = {}
                cells[pk] = dict(distinct_trigger_behaviors=distinct, tasks=len(runs),
                                 mean_ask_rate=asks.mean(0).tolist(), prices={})
                for price in prices if p == 0 else (6,):
                    loss = (physical + price * asks).mean(axis=0)
                    index = len(grid) - 1 - int(np.argmin(loss[::-1]))
                    selected[pk][str(price)] = grid[index]
                    cells[pk]['prices'][str(price)] = dict(mean_total_cost=loss.tolist(), selected_index=index)
            thresholds[method][mode] = selected
            diagnostics[method][mode] = cells
    return thresholds, diagnostics


def protocol_spec(source, device, smoke):
    """Bind replay implementation, physical inputs, frozen estimator, and stochastic design."""
    upstream = set(source.protocol.get('inputs', {}))
    upstream.update({'scripts/run_b2_blind_voi_confirmatory.py', 'scripts/b2_blind_training.py',
                     'src/latentworld/b2_blind_interactive.py', 'src/latentworld/voi_query_planner.py',
                     'src/latentworld/blind_routine_flow.py', 'src/latentworld/b2_stage2_replay.py',
                     'src/latentworld/b2_stage2_statistics.py',
                     'scripts/b2_stage2_source.py', str(Path(__file__).resolve().relative_to(ROOT))})
    inputs = {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in sorted(upstream)}
    import flow_matching
    flow_root = Path(flow_matching.__file__).resolve().parent
    flow_hash = digest({str(p.relative_to(flow_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(flow_root.rglob('*.py'))})
    cfg = source.cfg
    return dict(stage=2, smoke=smoke, source_manifest=source.manifest, manifest_sha256=source.manifest_sha256,
                source_protocol_hash=source.protocol['protocol_hash'], inference_ids=source.protocol['inference_ids'],
                validation_inputs=source.validation_sha256, inputs=inputs, seeds=cfg['seeds'],
                steps=sorted(cfg['ordinary_eval'] + cfg['times']), samples=cfg['evaluation_samples'],
                validation=dict(offset=7200000, count=cfg['val']), test=dict(offset=TEST_OFFSET, count=cfg['test']),
                grids={m: replay.grid_for('clean_flow', m) for m in COSTS} |
                      {'entropy': replay.grid_for(ENTROPY_METHOD, 'room_travel')},
                costs=COSTS, methods=ALL_METHODS, hub=24, inspect_cost=1, query_budget=1,
                units={'unit_check':'inspections','room_travel':'equivalent metres (1 per inspection)'},
                endpoints='Strict score > threshold. Select largest threshold among tied minimum validation costs.',
                estimation='Frozen selected best_model weights, baseline parameters and smoothing. '
                           'All policies, prices, environments and maps share a predictor sample within task.',
                order='Freeze validation thresholds and deciles across all model seeds before opening the test split.',
                calibration='At hub, no-ask cost minus physical cost of forced truthful answer to max-VoI object.',
                answer='NumPy PCG64 via default_rng([20261205, split_id, house, step, seed]).random(); '
                       'val=1, test=2, one-based step. U < p_env is unknown and incurs full fee.',
                nonresponse={'matched':[[p,p] for p in P_LEVELS], 'transfer':[[0.,p] for p in P_LEVELS[1:]],
                             'mode':'room_travel','price':6},
                audit='Common clean_flow and method-specific first sites. Exclude the site owner even on a miss. '
                      'Private truth and coupling labels enter only realized outcomes and the post-hoc audit.',
                primary=['raw_minus_calibrated','no_ask_minus_calibrated','calibrated_DiD'],
                primary_setting=dict(method='clean_flow', mode='room_travel', price=6, p_plan=0., p_env=0.),
                statistics='Average steps and seeds within each house. Paired family-stratified household bootstrap. '
                           'Two-sided centered bootstrap p, Holm over the three primary hypotheses.',
                bootstrap_reps=64 if smoke else 10000,
                versions=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                              flow_matching_source_hash=flow_hash, cuda=torch.version.cuda,
                              cudnn=torch.backends.cudnn.version(), cublas=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
                              device='cpu' if smoke else torch.cuda.get_device_name(device)))


def store_lock(path, value):
    if path.is_file():
        if digest(read_json(path)) != digest(value):
            raise ValueError(f'Frozen artifact differs on resume: {path}')
    else:
        write_json(path, value)


def episode_coin(split, house, step, seed):
    return float(np.random.default_rng([20261205, {'val':1, 'test':2}[split], house, step, seed]).random())


def replay_house(bundle, seed_lock, split, thresholds, shard_id, path):
    torch.set_num_threads(1)
    records = []
    for ep in bundle['episodes']:
        coin = episode_coin(split, ep['house'], ep['step'], ep['seed'])
        ep['beliefs'], hashes = source_io.build_beliefs(ep, seed_lock, return_hashes=True)
        if split == 'val':
            row = replay.validation_replay(ep, ep['maps'], coin)
        else:
            row = replay.test_replay(ep, ep['maps'], coin, thresholds)
        row.update(split=split, query_ids=np.asarray(ep['query']).tolist())
        row['draws_sha256'] = hashes
        records.append(row)
    write_json(path, dict(shard_id=shard_id, checksum=digest(records), records=records))


class ShardRows:
    """Repeatable stream in protocol order, independent of CPU completion order."""
    def __init__(self, paths, steps):
        self.paths, self.steps = paths, steps

    def __len__(self):
        return len(self.paths) * len(self.steps)

    def __iter__(self):
        for path in self.paths:
            yield from read_json(path)['records']


def verify_shard(path, shard_id, split, seed, house, cfg):
    shard = read_json(path)
    if shard['shard_id'] != shard_id or digest(shard['records']) != shard['checksum']:
        raise ValueError(f'Shard checksum / experiment identity mismatch: {path}')
    steps = sorted(cfg['ordinary_eval'] + cfg['times'])
    family = FAMILIES_V2[(house - (7200000 if split == 'val' else TEST_OFFSET)) % 3]
    ids = [(r['split'], r['seed'], r['house'], r['step'], r['family']) for r in shard['records']]
    if ids != [(split, seed, house, t, family) for t in steps]:
        raise ValueError(f'Unexpected episode identity: {path}')


def run_split(run, split, prefixes, cache, source, protocol_hash, device, pool, workers, locks=None):
    cfg = source.cfg
    paths = []
    lock_hash = digest(locks) if locks is not None else None
    for seed in cfg['seeds']:
        thresholds = locks['by_seed'][str(seed)] if locks is not None else None
        models = None
        queue = deque()
        def finish():
            future, args = queue.popleft()
            future.result()
            verify_shard(*args)
        for prefix in prefixes:
            house = int(prefix.parent.name)
            path = run / 'shards' / split / str(seed) / f'{house}.json.gz'
            inputs = read_json(prefix.parent / 'complete.json')['sha256']
            shard_id = digest([protocol_hash, lock_hash, inputs, split, house, seed])
            args = (path, shard_id, split, seed, house, cfg)
            if path.exists():
                verify_shard(*args)
            else:
                if models is None:
                    models = source_io.load_models(source, seed, device)
                bundle = source_io.predict_house_bundle(source, seed, models, prefix, cache, device)
                payload = (bundle, source.locks[seed], split, thresholds, shard_id, path)
                if pool is None:
                    replay_house(*payload)
                    verify_shard(*args)
                else:
                    queue.append((pool.submit(replay_house, *payload), args))
                    if len(queue) >= 2 * workers:
                        finish()
            paths.append(path)
        while queue:
            finish()
        print(f'{split} seed {seed}: {len(prefixes)} household shards verified', flush=True)
    return ShardRows(paths, sorted(cfg['ordinary_eval'] + cfg['times']))


def write_episodes(path, rows):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as file, gzip.GzipFile(fileobj=file, filename='', mode='wb', compresslevel=3, mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode())
    tmp.replace(path)


def run_experiment(run, source_path, smoke, workers, device):
    if smoke and (not source_path.exists() or not any(source_path.iterdir())):
        source_io.create_smoke_source(source_path)
    source = source_io.verify_source(source_path, smoke=smoke)
    spec = protocol_spec(source, device, smoke)
    protocol_hash = digest(spec)
    protocol_path = run / 'b2_stage2_protocol.json'
    if protocol_path.exists() and read_json(protocol_path)['protocol_hash'] != protocol_hash:
        raise ValueError('Existing Stage 2 output is bound to a different experiment')
    protocol = dict(protocol_hash=protocol_hash, **spec)
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    cfg = source.cfg
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'))
            if workers > 1 else None)
    try:
        validation = run_split(run, 'val', source.validation_prefixes, source.root / 'node_cache', source,
                               protocol_hash, device, pool, workers)
        locks = dict(protocol_hash=protocol_hash, by_seed={}, diagnostics={})
        for seed in cfg['seeds']:
            rows = list(ShardRows([p for p in validation.paths if p.parent.name == str(seed)], validation.steps))
            selected, diagnostic = fit_seed_thresholds(rows)
            locks['by_seed'][str(seed)] = selected
            locks['diagnostics'][str(seed)] = diagnostic
            del rows
        locks['calibration_bin_edges'] = freeze_bin_edges(validation)
        store_lock(run / 'stage2_validation_locks.json', locks)
        # Validations and bins for ALL seeds are frozen above this test-data boundary.
        test = prepare_split(run/'dataset', run/'node_cache', 'test', cfg['test'], TEST_OFFSET, cfg)
        confirm = run_split(run, 'test', test, run/'node_cache', source, protocol_hash, device, pool, workers, locks)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    write_episodes(run/'b2_stage2_episodes.jsonl.gz', confirm)
    write_reports(run, validation, confirm, locks, smoke=smoke)
    protocol.update(validation_locks_sha256=digest(locks), validation_records=len(validation),
                    paired_records=len(confirm), test_family_counts=dict(Counter(
                        read_json(prefix.parent/'complete.json')['family'] for prefix in test)))
    write_json(protocol_path, protocol)


def overlaps(a, b):
    return a == b or a in b.parents or b in a.parents


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, help='Read-only frozen Benchmark 2 source')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--eval-workers', type=int, default=1)
    parser.add_argument('--cpu-smoke', action='store_true', help='Isolated tiny fixture, 3 val and 3 test households')
    args = parser.parse_args(argv)
    run = (args.run or (DEFAULT_RUN.with_name(DEFAULT_RUN.name+'_smoke') if args.cpu_smoke else DEFAULT_RUN)).resolve()
    source = (args.source_run or (run.with_name(run.name+'_source') if args.cpu_smoke else SOURCE_RUN)).resolve()
    if args.eval_workers < 1 or overlaps(run, source) or overlaps(run, SOURCE_RUN.resolve()):
        parser.error('Expected positive worker count and separate source and output directories')
    if args.cpu_smoke and any(overlaps(p, formal.resolve()) for p in (run, source) for formal in (SOURCE_RUN, DEFAULT_RUN)):
        parser.error('Smoke inputs and outputs must be isolated from both official runs')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cpu') if args.cpu_smoke else verify_gpu_allocation()
    if args.cpu_smoke:
        torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    with (run / '.stage2.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_experiment(run, source, args.cpu_smoke, args.eval_workers, device)


if __name__ == '__main__':
    main()
