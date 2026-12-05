"""Part A only. Fit exact Q6 MRFs, then replay Q6 and composite Q12 blind search on paired new homes."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.append(str(ROOT/'.deps/discrete_flow'))
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

import b2_stage2_source as source_io
from b2_mrf_forecasts import compose_queries, deploy, predict_house
from b2_mrf_training import MRF_METHODS, profile_scaling, train_mrfs
from latentworld.b2_blind_interactive import prepare_split
from latentworld.b2_composite_replay import replay_episode
from latentworld.b2_mrf_statistics import write_reports
from latentworld.blind_routine_flow import public_house
from latentworld.common import digest, read_json, write_json
from latentworld.complex_data import evaluations, households
from latentworld.complex_routines import FAMILIES_V2
from run_b2_stage2_calibration import ShardRows, overlaps, store_lock, write_episodes
from run_upgrade3_homer import verify_gpu_allocation

DEFAULT_RUN = ROOT/'runs/b2_mrf_q12_20261205'
TEST_OFFSET = 8000000
PROTECTED = (source_io.DEFAULT_SOURCE, ROOT/'runs/b2_stage2_20261205', ROOT/'runs/stage1_gonogo_20261205')


def train_inputs(run, source, smoke):
    cfg = source.cfg
    # The formal split is strictly read-only. A miniature frozen source may contain only validation inputs.
    root = source.root
    if smoke and not (root/'dataset/train/manifest.json').exists():
        root = run
        prepare_split(root/'dataset', root/'node_cache', 'train', cfg['train'], cfg['offsets']['train'], cfg)
    prefixes = households(root/'dataset', 'train', cfg)
    manifest = read_json(root/'dataset/train/manifest.json')
    hashes = [source_io.validate_house_inputs(p, root/'node_cache', expected_protocol=manifest['protocol'],
              expected_family=FAMILIES_V2[i % 3]) for i, p in enumerate(prefixes)]
    return prefixes, root/'node_cache', digest([manifest, hashes])


def protocol_spec(source, train_hash, smoke, device):
    cfg = source.cfg
    files = set(source.protocol.get('inputs', {}))
    files.update('scripts/'+name+'.py' for name in ('run_b2_mrf_and_q12', 'b2_mrf_forecasts', 'b2_mrf_training',
                 'run_b2_stage2_calibration', 'b2_stage2_source', 'run_b2_blind_voi_confirmatory', 'b2_blind_training'))
    files.update('src/latentworld/'+name+'.py' for name in ('b2_exact_mrf_and_q12', 'b2_composite_replay',
                 'b2_mrf_statistics', 'b2_stage2_statistics', 'b2_blind_interactive', 'complex_routines',
                 'complex_flow', 'complex_v4_flow', 'blind_routine_flow', 'voi_query_planner', 'active_search'))
    import flow_matching
    library = Path(flow_matching.__file__).resolve().parent
    return dict(stage='Part A', smoke=smoke, source_manifest_sha256=source.manifest_sha256,
                source_manifest=source.manifest, source_protocol=source.protocol['protocol_hash'],
                best_model_inference_ids=source.protocol['inference_ids'],
                inputs={p: source_io._sha(ROOT/p) for p in sorted(files)}, train_sha256=train_hash,
                val_sha256=source.validation_sha256, seeds=cfg['seeds'],
                train=dict(offset=cfg['offsets']['train'], count=cfg['train']),
                validation=dict(offset=cfg['offsets']['val'], count=cfg['val']),
                test=dict(offset=TEST_OFFSET, count=cfg['test'], family_cycle=FAMILIES_V2),
                steps=sorted(cfg['ordinary_eval']+cfg['times']), samples=cfg['evaluation_samples'],
                train_config={k: cfg[k] for k in ('width','steps','lr','updates','batch_size','validate_every')},
                mrf=dict(methods=MRF_METHODS, k=4, q=6, gate_l1_selective=.02,
                         objective='exact normalized joint NLL; effective symmetric, double-centered, upper triangle',
                         selection='smallest full-validation exact joint Brier, earliest checkpoint on ties',
                         deployment='Independent categorical draws; tune epsilon/beta by validation mixture NLL'),
                query='Public catalogue; partner from sorted other groups with PCG64([84171,house,one_based_step]); '
                      'permute sorted union with independent PCG64([84172,house,one_based_step]).',
                deployment='For A/B/Q12 reuse original frozen model-specific Q6 smoothing. '
                           'Block product uses separate clean_flow A and B deployments and known public group membership.',
                maps=dict(hub=24, hub_to_room=3.5, room_to_furniture=1.75, inspection_cost=1, query_budget=0),
                first_visit='Common clean_flow room_travel first site. Exclude all owners including misses. '
                            'Condition both owners versus only the peer block owner in cross-block counterfactual.',
                edge_score='Ungated/selective MRF mean abs effective potential; clean mean abs gated relation; '
                           'vanilla mean abs scaled key dot product; Chow-Liu fitted MI. Shuffled uses deployed '
                           'pairwise MI including finite sampling noise; analytic Bayesian MI is zero. '
                           'Block product copies within-block SRF strengths with zero cross-block scores. '
                           'Raw strengths use model-specific units.',
                primary=['Q6A room_travel exact_mrf_ungated minus exact_mrf_selective',
                         'Q6A room_travel exact_mrf_ungated minus clean_flow',
                         'Q12 room_travel vanilla_blind_flow minus clean_flow'],
                interaction='(C12_vanilla-C12_clean - (C6A_vanilla-C6A_clean) - (C6B_vanilla-C6B_clean))/12',
                bootstrap_reps=64 if smoke else 10000,
                sampling_unit='Matched household; average paired seeds and steps first, stratify by family. '
                              'Two-sided centered p, Holm family of three primary tests.',
                versions=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                              flow_matching=digest({str(p.relative_to(library)): source_io._sha(p)
                                                   for p in sorted(library.rglob('*.py'))}),
                              cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                              device='cpu' if smoke else torch.cuda.get_device_name(device)))


def weight_digest(model):
    return digest({name: hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()
                   for name, t in model.state_dict().items()})


def replay_house(bundle, smoothing, identity, path):
    torch.set_num_threads(1)
    maps, episodes = bundle
    rows = []
    for ep in episodes:
        panels = ep.pop('panels')
        for panel in panels.values():
            deploy(panel, smoothing, ep['seed'], ep['house'], ep['step'])
        results = replay_episode(panels, maps, ep['family'])
        rows.append({**ep, **results})
    write_json(path, dict(identity=identity, checksum=digest(rows), records=rows))


def verify_shard(path, identity, house, seed, steps):
    shard = read_json(path)
    rows = shard['records']
    family = FAMILIES_V2[(house-TEST_OFFSET) % 3]
    expected = [(house, seed, step, family) for step in steps]
    if (shard['identity'] != identity or digest(rows) != shard['checksum'] or
            [(r['house'], r['seed'], r['step'], r['family']) for r in rows] != expected):
        raise ValueError(f'Corrupt or incompatible paired replay shard: {path}')


def replay_test(run, source, models_by_seed, locks, test, experiment_id, workers, device):
    cfg = source.cfg
    steps = sorted(cfg['times']+cfg['ordinary_eval'])
    paths = []
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) if workers > 1 else None
    try:
        for seed in cfg['seeds']:
            pending = deque()
            models = None
            smoothing = {**source.locks[seed]['smoothing'], **locks[seed]}
            def finish():
                future, verification = pending.popleft()
                future.result()
                verify_shard(*verification)
            for prefix in test:
                house = int(prefix.parent.name)
                path = run/'shards'/str(seed)/f'{house}.json.gz'
                inputs = read_json(prefix.parent/'complete.json')
                identity = digest([experiment_id, seed, house, inputs])
                verification = (path, identity, house, seed, steps)
                if path.exists():
                    verify_shard(*verification)
                else:
                    if models is None:
                        models = source_io.load_models(source, seed, device)
                    bundle = predict_house(prefix, run/'node_cache', models, models_by_seed[seed], source, seed, device)
                    args = (bundle, smoothing, identity, path)
                    if pool is None:
                        replay_house(*args)
                        verify_shard(*verification)
                    else:
                        pending.append((pool.submit(replay_house, *args), verification))
                        if len(pending) >= 2*workers:
                            finish()
                paths.append(path)
            while pending:
                finish()
            print(f'Verified {len(test)} paired household shards for seed {seed}', flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return ShardRows(paths, steps)


def run_experiment(run, source_path, smoke, workers, device):
    if smoke and (not source_path.exists() or not any(source_path.iterdir())):
        source_io.create_smoke_source(source_path)
    source = source_io.verify_source(source_path, smoke=smoke)
    train, cache, train_hash = train_inputs(run, source, smoke)
    spec = protocol_spec(source, train_hash, smoke, device)
    protocol_hash = digest(spec)
    protocol_file = run/'b2_mrf_q12_protocol.json'
    protocol = dict(protocol_hash=protocol_hash, **spec)
    if protocol_file.exists():
        if read_json(protocol_file)['protocol_hash'] != protocol_hash:
            raise ValueError('Part A protocol changed; choose a fresh output directory')
    else:
        write_json(protocol_file, protocol)
    cfg = source.cfg
    refs = evaluations(source.validation_prefixes, cfg)
    val_cache = source.root/'node_cache'
    mrfs, locks, fits = train_mrfs(cfg, train, refs, run, device, node_cache=val_cache,
                                  train_node_cache=cache, protocol_id=protocol_hash)
    freeze = dict(fits=fits, smoothing=locks, inference_ids={s: {m: weight_digest(v) for m,v in ms.items()}
                                                            for s,ms in mrfs.items()})
    store_lock(run/'mrf_validation_locks.json', freeze)
    experiment_id = digest([protocol_hash, freeze])
    scaling_path = run/'b2_mrf_q12_scaling.json'
    if not scaling_path.exists():
        ref, seed = refs[0], cfg['seeds'][0]
        prefix, t = ref
        query = compose_queries(cfg, int(prefix.parent.name), t+1, public_house(prefix)['queries'][t])['q12']
        frozen = source_io.load_models(source, seed, device)
        result = profile_scaling(mrfs[seed]['exact_mrf_selective'], frozen['clean_flow'], ref,
                                 {q: query[:q] for q in (4,6,8,10,12)}, cfg, val_cache, device, seed, smoke=smoke)
        write_json(scaling_path, dict(experiment_id=experiment_id, checksum=digest(result), profile=result,
                                      validation_house=int(prefix.parent.name), step=t+1, seed=seed,
                                      nested_query_order=query.tolist()))
        del frozen
    scaling = read_json(scaling_path)
    if scaling['experiment_id'] != experiment_id or digest(scaling['profile']) != scaling['checksum']:
        raise ValueError('Invalid scaling measurements for this experiment')
    # No independent test household enters model, smoothing or profiling selection.
    test = prepare_split(run/'dataset', run/'node_cache', 'test', cfg['test'], TEST_OFFSET, cfg)
    rows = replay_test(run, source, mrfs, locks, test, experiment_id, workers, device)
    write_episodes(run/'b2_mrf_q12_episodes.jsonl.gz', rows)
    write_reports(run, rows, spec['bootstrap_reps'])
    protocol.update(validation_locks_sha256=digest(freeze), paired_records=len(rows),
                    test_family_counts=dict(Counter(read_json(p.parent/'complete.json')['family'] for p in test)))
    write_json(protocol_file, protocol)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, help='Read-only frozen confirmatory source')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--cpu-smoke', action='store_true', help='Small, isolated end-to-end fixture')
    parser.add_argument('--eval-workers', type=int, default=1, help='CPU replay processes; inference stays in parent')
    args = parser.parse_args(argv)
    run = (args.run or (DEFAULT_RUN.with_name(DEFAULT_RUN.name+'_smoke') if args.cpu_smoke else DEFAULT_RUN)).resolve()
    source = (args.source_run or (run.with_name(run.name+'_source') if args.cpu_smoke else source_io.DEFAULT_SOURCE)).resolve()
    if args.eval_workers < 1 or overlaps(run, source) or any(overlaps(run, p.resolve()) for p in PROTECTED):
        parser.error('Expected positive replay workers and an output separate from frozen runs and source')
    if args.cpu_smoke and any(overlaps(p, forbidden.resolve()) for p in (run, source) for forbidden in (*PROTECTED, DEFAULT_RUN)):
        parser.error('CPU smoke requires isolated source and output paths')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cpu') if args.cpu_smoke else verify_gpu_allocation()
    if args.cpu_smoke:
        torch.set_num_threads(1)
    run.mkdir(parents=True, exist_ok=True)
    with (run/'.part_a.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_experiment(run, source, args.cpu_smoke, args.eval_workers, device)


if __name__ == '__main__':
    main()
