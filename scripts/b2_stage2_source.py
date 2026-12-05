"""Authenticate the frozen B2 source and reproduce its forecasts for Stage 2."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import tempfile

import numpy as np
import torch

import b2_blind_training as training
from run_b2_blind_voi_confirmatory import (
    DEFAULT_RUN, configuration, inference_id, predict_house_neural, query_data, smooth_params,
)
from latentworld.active_search import permute_marginals_exact
from latentworld.b2_blind_interactive import cost_maps, prepare_split
from latentworld.blind_routine_flow import (
    BlindBayesianFilter, BlindVanillaForecaster, CleanSelectiveForecaster, public_house,
)
from latentworld.common import digest, read_json, write_json
from latentworld.complex_data import evaluations, private_house
from latentworld.complex_routines import FAMILIES_V2
from latentworld.voi_query_planner import independent_belief

DEFAULT_SOURCE = DEFAULT_RUN
FORMAL_MANIFEST_SHA256 = '01f18136efbad8e4633b36362a7a48b13a9bd0e90b5edff0b2ee423c46fa40e8'
FORMAL_SEEDS = (41, 42, 43)
SMOOTHED_METHODS = (*training.MODEL_NAMES, 'blind_chow_liu')


@dataclass(frozen=True)
class FrozenSource:
    root: Path
    cfg: dict
    protocol: dict
    manifest: dict
    manifest_sha256: str
    classical: dict
    locks: dict
    validation_prefixes: tuple
    validation_sha256: str


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _checkpoint(method, seed):
    return f'checkpoints/{method}/{seed}/last.pt'


def source_manifest(path, seeds=FORMAL_SEEDS):
    """Map relative immutable source filenames to SHA-256, before loading tensors."""
    names = ['b2_protocol.json', 'baseline_validation.json']
    for seed in seeds:
        names.append(f'validation_{seed}.json')
        names.extend(_checkpoint(m, seed) for m in training.MODEL_NAMES)
    return {name: _sha(Path(path) / name) for name in names}


def validate_house_inputs(prefix, node_cache, *, expected_protocol=None, expected_family=None):
    """Verify marker, public tape, labels and causal node cache without creating locks or repairing files."""
    prefix = Path(prefix)
    hid = int(prefix.parent.name)
    marker = read_json(prefix.parent / 'complete.json')
    if marker['seed'] != hid or marker['family'] not in FAMILIES_V2:
        raise ValueError(f'Invalid household identity at {prefix}')
    if expected_protocol is not None and marker['protocol'] != expected_protocol:
        raise ValueError(f'Household generation protocol mismatch at {prefix}')
    if expected_family is not None and marker['family'] != expected_family:
        raise ValueError(f'Family schedule mismatch at {prefix}')
    paths = [prefix.with_suffix('.public.json.gz'), prefix.with_suffix('.labels.json.gz'),
             Path(node_cache) / prefix.parent.parent.name / f'{hid}.pt']
    actual = {p.name: _sha(p) for p in paths}
    if actual != marker['sha256']:
        raise ValueError(f'Household artifact checksum mismatch at {prefix}')
    return digest(marker)


def _new_model(cfg, method):
    cls = CleanSelectiveForecaster if method.startswith('clean_') else BlindVanillaForecaster
    return cls(cfg['width'], cfg['steps'], k=cfg['candidates_per_object'])


def load_models(source, seed, device):
    """Load the validation-selected tensors on CPU, verify Stage 1's inference identity, then move to device."""
    if seed not in source.locks:
        raise ValueError(f'Unknown frozen seed {seed}')
    models = {}
    with torch.random.fork_rng(devices=[]):
        for method in training.MODEL_NAMES:
            record = torch.load(source.root / _checkpoint(method, seed), map_location='cpu', weights_only=True)
            model = _new_model(source.cfg, method)
            model.load_state_dict(record['best_model'], strict=True)
            models[method] = model.eval().requires_grad_(False)
    identity = inference_id(models, source.classical, source.locks[seed])
    if identity != source.protocol['inference_ids'][str(seed)]:
        raise ValueError(f'Selected best_model inference identity mismatch for seed {seed}')
    return {m: model.to(device) for m, model in models.items()}


def verify_source(path, *, smoke=False):
    """Read and authenticate all source models and validation inputs. Never visit the old test split."""
    path = Path(path).resolve()
    # Use a fixed inventory in formal mode, independent of any untrusted configuration.
    if smoke:
        if path == DEFAULT_SOURCE.resolve():
            raise ValueError('A smoke fixture must be separate from the formal source')
        seeds = tuple(read_json(path / 'b2_protocol.json')['config']['seeds'])
    else:
        seeds = FORMAL_SEEDS
    manifest = source_manifest(path, seeds)
    sha = digest(manifest)
    if not smoke and sha != FORMAL_MANIFEST_SHA256:
        raise ValueError(f'Formal 17-file source manifest SHA-256 mismatch: {sha}')
    protocol = read_json(path / 'b2_protocol.json')
    cfg = protocol['config']
    if bool(cfg['smoke']) != smoke or tuple(cfg['seeds']) != seeds:
        raise ValueError('Source profile/seed mismatch')
    classical = read_json(path / 'baseline_validation.json')
    locks = {seed: read_json(path / f'validation_{seed}.json') for seed in seeds}
    if protocol['validation'] != dict(classical=classical, by_seed={str(s): v for s, v in locks.items()}):
        raise ValueError('Frozen baseline or validation settings differ from the source protocol')
    val = path / 'dataset' / 'val'
    split = read_json(val / 'manifest.json')
    if any(split[k] != v for k, v in [('offset', cfg['offsets']['val']), ('layouts', cfg['val']),
                                      ('steps', cfg['steps']), ('schema', cfg['schema']), ('arms', ['controlled'])]):
        raise ValueError('Frozen validation split differs from source configuration')
    prefixes = tuple(val / str(split['offset'] + i) / 'controlled' for i in range(split['layouts']))
    marker_ids = [validate_house_inputs(f, path / 'node_cache', expected_protocol=split['protocol'],
                                        expected_family=FAMILIES_V2[i % len(FAMILIES_V2)])
                  for i, f in enumerate(prefixes)]
    source = FrozenSource(path, cfg, protocol, manifest, sha, classical, locks, prefixes,
                          digest([split, marker_ids]))
    for seed in seeds:
        load_models(source, seed, 'cpu')
    return source


def create_smoke_source(path):
    """Atomically publish an isolated fixture with fixed random weights; no optimizer or training steps."""
    path = Path(path).resolve()
    if path.is_relative_to(DEFAULT_SOURCE.resolve()) or DEFAULT_SOURCE.resolve().is_relative_to(path):
        raise ValueError('Smoke fixtures cannot be created at the formal source')
    if path.exists() and any(path.iterdir()):
        # Never replace, repair or mix an existing source.
        verify_source(path, smoke=True)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = configuration(True)
    classical = dict(blind_bayesian=dict(redraw_eff=.22),
                     blind_chow_liu=dict(redraw_eff=.22, alpha=.15, mi_thresh=.02, beta=1., use_partial=False))
    with tempfile.TemporaryDirectory(prefix='.stage2_fixture_', dir=path.parent) as staging:
        root = Path(staging) / 'source'
        prepare_split(root / 'dataset', root / 'node_cache', 'val', cfg['val'], cfg['offsets']['val'], cfg)
        lock = dict(smoothing={m: dict(epsilon=.02, beta=1.) for m in SMOOTHED_METHODS},
                    entropy={mode: {str(c): .05 for c in prices} for mode, prices in cfg['costs'].items()})
        write_json(root / 'baseline_validation.json', classical)
        ids, locks = {}, {}
        for seed in cfg['seeds']:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                models = {m: _new_model(cfg, m) for m in training.MODEL_NAMES}
            for m, model in models.items():
                file = root / _checkpoint(m, seed)
                file.parent.mkdir(parents=True)
                # The only loadable state is the inference snapshot.
                torch.save({'best_model': model.state_dict()}, file)
            ids[str(seed)] = inference_id(models, classical, lock)
            locks[str(seed)] = lock
            write_json(root / f'validation_{seed}.json', lock)
        write_json(root / 'b2_protocol.json', dict(config=cfg, fixture='untrained CPU smoke',
                   protocol_hash=digest(['stage2 smoke fixture v1', cfg]),
                   validation=dict(classical=classical, by_seed=locks), inference_ids=ids, fits={}))
        root.rename(path)
    return path


def predict_house_bundle(source, seed, models, prefix, node_cache, device):
    """Run Stage 1 inference in the parent, return CPU/NumPy inputs and separate scoring metadata.

    Only neural/graphical/public-history stages construct forecasts. Private
    fields are attached after inference for physical simulation and stratification.
    """
    prefix = Path(prefix)
    split = prefix.parent.parent.name
    if split == 'val':
        if prefix.resolve() not in source.validation_prefixes or Path(node_cache).resolve() != source.root/'node_cache':
            raise ValueError('Validation inference must use the verified frozen validation inputs')
    elif split == 'test':
        if (prefix.resolve().is_relative_to(source.root) or int(prefix.parent.name) < 7900000):
            raise ValueError('Stage 2 evaluation requires fresh held-out households')
    else:
        raise ValueError('Stage 2 forecasts support validation and fresh test only')
    cfg, hid = source.cfg, int(prefix.parent.name)
    public = public_house(prefix)
    maps = cost_maps(read_json(prefix.with_suffix('.public.json.gz')))
    neural = predict_house_neural(prefix, seed, models, cfg, Path(node_cache), device)
    episodes = []
    for i, ref in enumerate(evaluations([prefix], cfg)):
        t = ref[1]
        q = public['queries'][t]
        draws = {m: neural[m][i][0] for m in training.MODEL_NAMES}
        draws['blind_chow_liu'], _ = training.classical_prediction(
            'blind_chow_liu', ref, source.classical, seed, cfg['evaluation_samples'])
        bayes = BlindBayesianFilter(**source.classical['blind_bayesian']).probabilities(public['history'][:t+1], q, t)
        support, truth = query_data(ref)
        private = private_house(prefix)
        episodes.append(dict(house=hid, step=t+1, seed=seed, draws=draws,
                             bayes=bayes, support=support, maps=maps, query=q, truth=truth,
                             family=private['family'], coupled=np.asarray(private['coupled'], bool)[q],
                             timing='redraw' if t+1 in cfg['times'] else 'ordinary'))
    return dict(seed=seed, house=hid, episodes=episodes)


def build_beliefs(episode, lock, *, return_hashes=False):
    """Construct the eight Stage 1 beliefs and optionally audit the exact slot draws for each policy."""
    support = episode['support']
    legal = np.zeros((len(support), 24), dtype=bool)
    legal[np.arange(len(support))[:, None], support] = True
    beliefs = {'blind_bayesian': independent_belief(episode['bayes'], support, np.ones_like(support, bool), 24,
                                                   floor=0., legal_sites=legal)}
    hashes = {'blind_bayesian': None}
    for m in SMOOTHED_METHODS:
        draws = episode['draws'][m]
        sm = smooth_params(lock['smoothing'][m])
        variants = {m: draws}
        if m in ('clean_flow', 'clean_ar'):
            rng = np.random.default_rng([episode['seed'], episode['house'], episode['step']-1, 88001])
            variants[m+'_shuffled'] = permute_marginals_exact(draws, rng)
        for name, slot_draws in variants.items():
            beliefs[name] = training.b2_belief(slot_draws, support, 24, **sm)
            if return_hashes:
                hashes[name] = hashlib.sha256(slot_draws.astype('u1').tobytes()).hexdigest()
    if return_hashes:
        hashes['slate_entropy_15'] = hashes['clean_flow']
        return beliefs, hashes
    return beliefs
