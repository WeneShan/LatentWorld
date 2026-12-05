"""Read-only Stage 1 HOMER+ source and day-bounded replay for Stage 3."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

import run_homer_interactive_srf as stage1
from latentworld import homer_stage1 as native
from latentworld.active_search import permute_marginals_exact
from latentworld.common import digest, read_json
from latentworld.homer_closed_loop import build_eval_episodes, exact_shortest_tour_meters
from latentworld.voi_query_planner import forecast_scores, independent_belief, init_belief, run_policy_sweep

DEFAULT_HOMER_SOURCE = Path(__file__).resolve().parents[1] / 'runs/stage1_gonogo_20261205'
DEFAULT_HOMER_CACHE = native.DEFAULT_CACHE_DIR
SENSOR = 'native_closed'
HOMER_SOURCE_SHA256 = 'c54673358a622b893308d6746c98a580d97d0cc431ce11d19261dd86a6fdb8e2'


@dataclass(frozen=True)
class HomerSource:
    root: Path
    cache_dir: Path
    homer_root: Path
    args: SimpleNamespace
    manifest: dict
    manifest_sha256: str
    input_manifest: dict
    input_sha256: str
    protocol: dict
    audits: dict
    locks: dict
    classical: dict


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _shard(household):
    return Path('shards') / SENSOR / household


def _source_manifest(root):
    files = [Path(n) for n in ('configuration.json','protocol.json','episodes.jsonl.gz','ceiling_and_audit.json')]
    for hh in stage1.HOUSEHOLDS:
        shard = _shard(hh)
        files += [shard/'audit.json',shard/'classical.json']
        for seed in stage1.SEEDS:
            sub = shard / str(seed)
            files.extend(sub/n for n in ('validation.json','srf.pt','vanilla.pt'))
            files.extend(sub/f'day_{d}.jsonl.gz' for d in range(10))
    return {str(f):_sha(root/f) for f in files}


def _input_manifest(homer_root, cache_dir, audits):
    """Only the day/patrol caches used by native_closed, plus the public inventories/embeddings."""
    files = {}
    for hh, audit in audits.items():
        directory = homer_root/hh
        proc = directory / 'processed_seqLM_coarse'
        public = proc / 'common_data.json'
        layout = native.NativeLayout.from_common(read_json(public))
        for f in (public, proc/'common_embedding_map.pt'):
            files['dataset/'+str(f.relative_to(homer_root))] = _sha(f)
        for part in ('train', 'test'):
            for raw, pt in native._day_inputs(directory, part):
                name = f'day-{native._day_key(raw,pt,layout)}.npz'
                files['cache/'+name] = _sha(cache_dir/name)
        for key in audit['split_keys'].values():
            name = f'patrol-{key}.npz'
            files['cache/'+name] = _sha(cache_dir/name)
    return files


def open_homer_source(root=DEFAULT_HOMER_SOURCE, cache_dir=DEFAULT_HOMER_CACHE, homer_root=None):
    root, cache_dir = Path(root).resolve(), Path(cache_dir).resolve()
    manifest = _source_manifest(root)
    archive_id = digest(manifest)
    if archive_id != HOMER_SOURCE_SHA256:
        raise ValueError(f'Frozen native HOMER+ source manifest mismatch: {archive_id}')
    cfg = read_json(root/'configuration.json')
    protocol = read_json(root/'protocol.json')
    if any(value != protocol[key] for key,value in cfg.items()):
        raise ValueError('Stage 1 protocol/configuration mismatch')
    args = SimpleNamespace(**cfg['parameters'])
    homer_root = Path(args.homer_root if homer_root is None else homer_root).resolve()
    locks, params, audits = {}, {}, {}
    for hh in stage1.HOUSEHOLDS:
        sub = root/_shard(hh)
        params[hh] = read_json(sub/'classical.json')
        audits[hh] = read_json(sub/'audit.json')
        locks[hh] = {s:read_json(sub/str(s)/'validation.json') for s in stage1.SEEDS}
        expected = dict(classical=params[hh], seeds={str(s):x for s,x in locks[hh].items()})
        if expected != protocol['validation_locks'][SENSOR][hh]:
            raise ValueError(f'Frozen validation settings mismatch for {hh}')
    files = _input_manifest(homer_root, cache_dir, audits)
    return HomerSource(root, cache_dir, homer_root, args, manifest, archive_id, files, digest(files),
                       protocol, audits, locks, params)


def _read_only_npz(path, build):
    # Never run the legacy parse/rebuild callback. Missing/corrupt data fails read-only.
    if path is None:
        raise ValueError('Frozen HOMER+ replay requires the original native cache')
    with np.load(path, allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def _with_globals(fn, context):
    """Bind an existing loader to private cache I/O without monkey-patching shared module state."""
    local = FunctionType(fn.__code__, context, fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def load_homer_inputs(source, hh):
    if hh not in source.audits:
        raise ValueError(f'Unknown frozen household {hh}')
    # Both the day loader and the final dataset loader resolve _cached_arrays
    # through this private namespace. Other processes and callers retain their original I/O.
    ctx = dict(vars(native), _cached_arrays=_read_only_npz)
    ctx['read_native_day'] = _with_globals(native.read_native_day, ctx)
    loader = _with_globals(native.load_stage1_household, ctx)
    args = source.args
    data = loader(source.homer_root, hh, cache_dir=source.cache_dir, sensor=SENSOR, patrol_seed=args.patrol_seed,
                  patrol_per_step=args.patrol_per_step, open_exposure=args.open_exposure, p_det=args.p_det)
    if data['audit'] != source.audits[hh]:
        raise ValueError(f'Native cache no longer reproduces the Stage 1 {hh} audit')
    return data


def _load_net(source, data, seed, kind, device):
    name = _shard(data['household']) / str(seed) / f'{kind}.pt'
    path = source.root/name
    if _sha(path) != source.manifest[str(name)]:
        raise ValueError(f'Frozen checkpoint changed at {path}')
    record = torch.load(path, map_location='cpu', weights_only=True)
    if record['step'] != source.args.updates or not record['history']:
        raise ValueError(f'Incomplete Stage 1 checkpoint at {path}')
    cls = native.Stage1SelectiveForecaster if kind == 'srf' else native.Stage1VanillaForecaster
    with torch.random.fork_rng(devices=[]):
        model = cls(data['num_objects'],data['num_receptacles'],data['obj_emb'].shape[1],data['rec_emb'].shape[1],
                    width=source.args.width,k=data['k_max'],p_det=source.args.p_det)
    model.load_state_dict(record['best'], strict=True)
    return model.eval().requires_grad_(False).to(device)


def _draw_sha(array):
    # Fix width/endianness for portability; physical public sites and slot indices are unsigned.
    return hashlib.sha256(np.asarray(array, dtype='<u2').tobytes(order='C')).hexdigest()


def _episode(source, data, seed, split, ep, srf, vanilla=None, classical=None):
    hh, d, t, q = data['household'], ep['day'], ep['step'], ep['query']
    settings = source.locks[hh][seed]
    smooth = settings['smooth']
    shuf = permute_marginals_exact(srf, stage1.ep_rng(ep,seed,705))
    beliefs = {m:stage1.particles(data,q,x,smooth) for m,x in [('srf',srf),('srf_shuffled',shuf)]}
    hashes = {'srf':_draw_sha(srf), 'srf_shuffled':_draw_sha(shuf)}
    # The entropy baseline has exactly the parent SRF belief.
    hashes['slate_entropy'] = hashes['srf']
    if vanilla is not None:
        history = data['splits'][split]['history'][d]
        hmm, chow = classical
        probs = hmm.physical_marginals(history,q,t,window=source.args.window)
        indices = np.broadcast_to(np.arange(probs.shape[1]),probs.shape)
        valid = np.ones_like(probs,bool)
        trees = chow.sample_physical(history,q,t,window=source.args.window,samples=source.args.eval_samples,
                                     rng=stage1.ep_rng(ep,seed,703))
        beliefs['ecrom_hmm'] = independent_belief(probs,indices,valid,probs.shape[1],floor=stage1.HMM_FLOOR)
        beliefs['chow_liu'] = init_belief(trees,indices,valid,probs.shape[1],**smooth)
        beliefs['vanilla_flow'] = stage1.particles(data,q,vanilla,smooth)
        hashes.update(vanilla_flow=_draw_sha(vanilla),chow_liu=_draw_sha(trees),ecrom_hmm=None)
    marg = beliefs['srf'].marginals()
    if not np.allclose(marg, beliefs['srf_shuffled'].marginals(), rtol=0,atol=1e-12):
        raise ValueError('SRF shuffle changed a physical marginal')
    truth = data['splits'][split]['rec'][d,t,q]
    previous = data['splits'][split]['rec'][d,max(t-1,0),q]
    rooms = np.asarray(data['floorplan']['rec_rooms'])
    return dict(split=split, sensor=SENSOR, household=hh, seed=seed, day=d, step=t, episode_id=ep['episode_id'],
                family=ep['family'], query=data['object_node_ids'][q].tolist(), truth=truth,
                truth_nodes=data['public_rec_ids'][truth].tolist(), beliefs=beliefs, draws_sha256=hashes,
                top1_confidence=float(marg.max(axis=1).mean()), top1_by_object=marg.max(axis=1),
                source_entropy_thresholds=settings['thresholds'], dist=data['floorplan']['dist'],
                hub=data['floorplan']['hub_idx'], public_rec_ids=data['public_rec_ids'],
                prev_truth=previous, active_motion=bool(np.any(truth != previous)),
                motion_object_count=int(np.count_nonzero(truth != previous)),
                moved_across_rooms=bool(np.any(rooms[truth] != rooms[previous])),
                cross_room_targets=bool(len(np.unique(rooms[truth])) > 1))


def iter_homer_days(source, data, seed, split, device, *, days=None):
    """Yield picklable day packets. Stage 1 used 16+2 per test day and one 90-task validation tape."""
    hh = data['household']
    if split not in ('val','test') or seed not in source.locks[hh]:
        raise ValueError('Unknown original split/seed')
    take = set(range(10) if days is None else days)
    if not take <= set(range(10)):
        raise ValueError('Expected original day indices 0..9')
    if not take:
        return
    srf = _load_net(source,data,seed,'srf',device)
    args = source.args
    def infer(model, kind, batch):
        return stage1.infer_neural_episodes(model,kind,'flow',data,split,batch,args,args.eval_samples,seed,device)
    def bundle(d, episodes):
        return dict(household=hh,seed=seed,day=d,split=split,episodes=episodes)

    if split == 'val':
        tasks = build_eval_episodes(data,split,per_day_per_family=3,seed=2026)
        # Day filtering must happen after sampling the original contiguous tape.
        episodes = {d:[] for d in take}
        calibration = source.locks[hh][seed]
        losses = []
        for ep, slots, _, _ in infer(srf,'srf',tasks):
            if ep['day'] in take:
                row = _episode(source,data,seed,split,ep,slots)
                episodes[ep['day']].append(row)
                belief = row['beliefs']['srf']
            else:
                belief = stage1.particles(data,ep['query'],slots,calibration['smooth'])
            truth = data['splits']['val']['rec'][ep['day'],ep['step'],ep['query']]
            losses.append(forecast_scores(belief,truth)['joint_nll'])
        saved = [x['nll'] for x in calibration['smoothing_trials']
                 if all(x[k] == v for k,v in calibration['smooth'].items())]
        if len(losses) != calibration['validation_count'] or len(saved) != 1 or not np.isclose(
                np.mean(losses),saved[0],rtol=0.,atol=1e-8):
            raise ValueError(f'Frozen validation forecasts fail original joint NLL replay for {hh}/{seed}')
        for d in sorted(take):
            yield bundle(d,episodes[d])
        return
    vanilla = _load_net(source,data,seed,'vanilla',device)
    classical = stage1.classical_models(data,args,source.classical[hh]['blend'],source.classical[hh]['mi'])
    tasks = build_eval_episodes(data,split,per_day_per_family=6,seed=2027)
    for d in sorted(take):
        refs = [ep for ep in tasks if ep['day'] == d]
        path = _shard(hh) / str(seed) / f'day_{d}.jsonl.gz'
        if _sha(source.root/path) != source.manifest[str(path)]:
            raise ValueError(f'Stage 1 frozen test shard changed: {path}')
        archive = stage1.paired_index(stage1.read_rows(source.root/path), require_full=False)
        rs, rv = infer(srf,'srf',refs), infer(vanilla,'vanilla',refs)
        episodes = []
        for ep, s, v in zip(refs,rs,rv,strict=True):
            ident = (hh,d,ep['episode_id'],seed)
            if s[0]['episode_id'] != ep['episode_id'] or v[0]['episode_id'] != ep['episode_id']:
                raise ValueError(f'Stage 1 sampler order mismatch at {ident}')
            row = _episode(source,data,seed,split,ep,s[1],v[1],classical)
            row['archive'] = archive.pop(ident)
            episodes.append(row)
        if archive or len(episodes) != 18:
            raise ValueError(f'Incomplete original test panel at {hh}/{seed}/{d}')
        yield bundle(d,episodes)


def _assert_record(expected, actual, label):
    if set(expected) != set(actual):
        raise ValueError(f'Stage 1 field mismatch at {label}')
    for key, saved in expected.items():
        value = actual[key]
        matches = np.isclose(saved,value,rtol=0,atol=1e-8) if isinstance(saved,float) else saved == value
        if not matches:
            raise ValueError(f'Stage 1 replay mismatch at {label}/{key}: archived {saved}, replayed {value}')


def verify_homer_episode(ep):
    """Compare archived forecasts and fixed-policy outcome/decision fields at the unscaled map."""
    if ep['split'] != 'test' or set(ep['archive']) != set(stage1.METHODS):
        raise ValueError('Expected a complete original test episode')
    if set(ep['beliefs']) != set(stage1.METHODS)-{'slate_entropy'}:
        raise ValueError('Missing original beliefs')
    dist, hub, truth = ep['dist'], ep['hub'], ep['truth']
    metadata = {k:ep[k] for k in ('sensor','household','seed','day','step','episode_id','family','query')}
    metadata.update(truth=ep['truth_nodes'], oracle_m=exact_shortest_tour_meters(dist,hub,truth),
                    oracle_visits=len(set(truth.tolist())))
    identity = f"{ep['household']}/{ep['seed']}/{ep['day']}/{ep['episode_id']}"
    for method, belief in ep['beliefs'].items():
        arms = [method,'slate_entropy'] if method == 'srf' else [method]
        policies = {'none':('none',0.,0.)}
        for arm in arms:
            for c in stage1.PRICES:
                entropy = arm == 'slate_entropy'
                threshold = ep['source_entropy_thresholds'][str(c)] if entropy else c
                policies[arm,str(c)] = ('entropy' if entropy else 'voi',c,threshold)
        measured = run_policy_sweep(belief,truth,dist,hub,policies=policies,inspect_cost=stage1.INSPECT,
                                    p_unknown=0.,rng=stage1.ep_rng(ep,ep['seed'],701))
        score = forecast_scores(belief,truth)
        for arm in arms:
            ref = ep['archive'][arm]
            label = f'{identity}/{arm}'
            _assert_record({k:ref[k] for k in metadata}, metadata, label+'/task')
            _assert_record(ref['forecast'],score,label+'/forecast')
            _assert_record(ref['no_ask'],measured['none'],label+'/no_ask')
            for c in stage1.PRICES:
                _assert_record(ref['paid'][str(c)],measured[arm,str(c)],label+f'/paid/{c}')
    return dict(verified=True, method_rows=6, policy_rows=36, draws_sha256=ep['draws_sha256'])
