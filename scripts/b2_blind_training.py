"""Fresh blind Benchmark 2 training and validation with public causal node features."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile

import numpy as np
import torch

from latentworld.blind_routine_flow import (
    BlindBayesianFilter, BlindChowLiuForest, BlindVanillaForecaster, CleanSelectiveForecaster,
    blind_vanilla_objective, clean_pair_objective, public_batch_blind, public_house,
)
from latentworld.complex_data import answer
from latentworld.complex_flow import sample_k, sample_pairs_k
from latentworld.complex_graphical import _kruskal_forest, exact_forest_posterior_and_sample
from latentworld.extended_metrics import brier_from_counts, encode_digits
from latentworld.voi_query_planner import init_belief

MODEL_NAMES = ('clean_flow', 'clean_ar', 'vanilla_blind_flow', 'vanilla_blind_ar')
EPSILONS = (.005, .02, .08)
BETAS = (.25, 1., 4.)


def _check_split(paths, split):
    if not paths or any(Path(path).parent.parent.name != split for path in paths):
        raise ValueError(f"Expected only {split} household prefixes")


def _stream(seed, ref, purpose):
    prefix, step = ref
    return np.random.default_rng([int(seed), int(prefix.parent.name), int(step), purpose])


def _answer(ref):
    prefix, t = ref
    return answer(prefix, t, public=public_house(prefix))


def _brier(draws, target, k):
    counts = np.bincount(encode_digits(draws, k), minlength=k**len(target))
    return brier_from_counts(counts, int(encode_digits(target, k)))


@lru_cache(maxsize=512)
def _node_features(cache_root, prefix):
    path = cache_root / prefix.parent.parent.name / (prefix.parent.name + '.pt')
    return torch.load(path, map_location='cpu', weights_only=True)


def _condition(model, refs, cfg, cache, device):
    batch = public_batch_blind(refs, cfg['steps'])
    rows = [_node_features(Path(cache), house) for house, _ in refs]
    obj, rec = (torch.stack([row[key][t] for row, (_, t) in zip(rows, refs)]).to(device)
                for key in ('objects', 'furniture'))
    latent = model.encode(obj, rec, batch['seq_events'].to(device), batch['seq_valid'].to(device),
                          batch['support'].to(device))
    return model.condition(latent, batch['query'].to(device))


def _training_refs(files, cfg, seed, step):
    # Families cycle in manifest order. Select a balanced six-house panel with
    # no dependence on whether the latent transition at the sampled time is a reset.
    panels = random.Random(f'{seed}/homes/{(step - 1) // 16}')
    panel = []
    for family in range(3):
        group = files[family::3]
        panel.extend(panels.sample(group, min(2, len(group))))
    choices = random.Random(f'{seed}/examples/{step}')
    return [(choices.choice(panel), choices.randrange(cfg['steps'])) for _ in range(cfg['batch_size'])]


@torch.no_grad()
def neural_predictions(model, method, refs, cfg, seed, count, device, *, node_cache):
    """Yield (ref, [N,Q] slot draws, score matrices) using one generator per query."""
    if method not in MODEL_NAMES or count < 2:
        raise ValueError('Unknown neural method or fewer than two samples')
    model.eval()
    clean = method.startswith('clean_')
    sample = sample_pairs_k if clean else sample_k
    alg = method.split('_')[-1]
    # Single-query conditioning and a keyed generator make draws invariant to
    # the order and chunk boundaries of resumed household shards.
    for prefix, t in refs:
        ref = (prefix, t)
        cond = _condition(model, [ref], cfg, node_cache, device)
        draw_seed = int(_stream(seed, ref, 910).integers(2**63 - 1))
        generator = torch.Generator(device=device).manual_seed(draw_seed)
        draws = sample(model, cond, count, alg, generator=generator)[0]
        if clean:
            edges = {'g_ij': cond[4][0], '|g*R|': cond[3][0].abs().mean(dim=(-1, -2))}
        else:
            keys = cond[1][0]
            score = torch.einsum('iad,jcd->ijac', keys, keys).abs().mean(dim=(-1, -2))
            edges = {'|K*K|': score / keys.shape[-1]**.5}
        yield ref, draws, {k: v.cpu().numpy() for k, v in edges.items()}


def _validation_brier(model, method, refs, cfg, seed, device, cache):
    forecasts = neural_predictions(model, method, refs, cfg, seed, cfg['selection_samples'], device,
                                   node_cache=cache)
    return float(np.mean([_brier(draws, _answer(ref), model.k) for ref, draws, _ in forecasts]))


def _save_checkpoint(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    os.close(fd)
    try:
        torch.save(record, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def train_model(method, seed, cfg, train_files, val_refs, run, device, *, node_cache):
    """Train or resume this run's checkpoint and return its best validation model + metadata."""
    _check_split(train_files, 'train')
    _check_split([f for f, _ in val_refs], 'val')
    if (method not in MODEL_NAMES or min(cfg[k] for k in ('steps', 'width', 'updates', 'batch_size',
                                                          'validate_every')) < 1 or cfg['selection_samples'] < 2):
        raise ValueError('Invalid training configuration')
    device = torch.device(device)
    spec = dict(schema='b2_blind_interactive_v1', method=method, seed=int(seed),
                config={k: cfg[k] for k in ('steps', 'candidates_per_object', 'width', 'lr', 'updates',
                                             'batch_size', 'validate_every', 'selection_samples')},
                train=[str(f.resolve()) for f in train_files],
                validation=[(str(f.resolve()), int(t)) for f, t in val_refs],
                cache=str(Path(node_cache).resolve()))
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    path = Path(run) / 'checkpoints' / method / str(seed) / 'last.pt'
    clean = method.startswith('clean_')
    torch.manual_seed(seed)
    cls = CleanSelectiveForecaster if clean else BlindVanillaForecaster
    model = cls(cfg['width'], cfg['steps'], k=cfg['candidates_per_object']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    start, history, best = 0, [], None
    if path.exists():
        record = torch.load(path, map_location='cpu', weights_only=True)
        if record.get('protocol') != digest:
            raise ValueError(f'Incompatible training checkpoint at {path}')
        history, start, best = record['validation'], record['step'], record['best_model']
        model.load_state_dict(record['model'])
        optimizer.load_state_dict(record['optimizer'])
        torch.set_rng_state(record['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(record['cuda_rng'], device)
    loss_fn = clean_pair_objective if clean else blind_vanilla_objective
    for step in range(start + 1, cfg['updates'] + 1):
        model.train()
        refs = _training_refs(train_files, cfg, seed, step)
        cond = _condition(model, refs, cfg, node_cache, device)
        truth = torch.from_numpy(np.stack([_answer(ref) for ref in refs])).to(device)
        loss = loss_fn(model, cond, truth, method.split('_')[-1])
        if not loss.isfinite():
            raise FloatingPointError(f'Nonfinite loss for {method} at update {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % cfg['validate_every'] and step != cfg['updates']:
            continue
        brier = _validation_brier(model, method, val_refs, cfg, seed, device, node_cache)
        if not np.isfinite(brier):
            raise FloatingPointError('Nonfinite validation Brier score')
        if not history or brier < min(row['val_joint_brier'] for row in history):
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        hazard = float(model.logit_hazard.detach().sigmoid().clamp(.01, .95)) if clean else None
        history.append(dict(step=step, val_joint_brier=brier, hazard=hazard))
        _save_checkpoint(path, dict(protocol=digest, model=model.state_dict(), best_model=best,
                                    optimizer=optimizer.state_dict(), step=step, validation=history,
                                    torch_rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
        print(f'{method} seed={seed} update={step} val joint Brier={brier:.6f}', flush=True)
    model.load_state_dict(best)
    selected = min(history, key=lambda row: row['val_joint_brier'])
    return model.eval(), dict(method=method, seed=seed, selected=selected['step'], hazard=selected['hazard'],
                              val_joint_brier=selected['val_joint_brier'], validation=history)


def lock_baselines(val_refs, cfg):
    """Select blind classical settings on validation. Both models use prefix observations only."""
    _check_split([f for f, _ in val_refs], 'val')
    bayes_grid = (.08, .15, .22, .28, .35, .45)
    redraw_grid, alpha_grid, mi_grid, beta_grid = (.15, .22, .28, .35), (.05, .15), (.02, .05, .15), (1., 1.5, 2.)
    if cfg.get('smoke'):
        bayes_grid = (.15, .28)
        redraw_grid, alpha_grid, mi_grid, beta_grid = (.15,), (.05,), (.02,), (1., 1.5)
    bayes = dict.fromkeys(bayes_grid, 0.)
    trees = dict.fromkeys(product(redraw_grid, alpha_grid, mi_grid, beta_grid), 0.)
    for ref in val_refs:
        f, t = ref
        pub, truth = public_house(f), _answer(ref)
        hist, q = pub['history'][:t+1], pub['queries'][t]
        for redraw in bayes:
            p = BlindBayesianFilter(redraw).probabilities(hist, q, t).astype(np.float64)
            p /= p.sum(axis=1, keepdims=True)
            bayes[redraw] += 1 + (p*p).sum(1).prod() - 2*p[np.arange(len(q)), truth].prod()
        for redraw, alpha in product(redraw_grid, alpha_grid):
            model = BlindChowLiuForest(redraw_eff=redraw, alpha=alpha, use_partial=False)
            state = model.fit_query(hist, q, t)
            for threshold in mi_grid:
                edges = _kruskal_forest(np.where(state['n_eff'] >= model.forest.min_n_eff,
                                                 state['mi'] - threshold, -1))
                for beta in beta_grid:
                    draws = exact_forest_posterior_and_sample(
                        state['unary'], edges, state['affinity'], beta=beta, samples=cfg['selection_samples'],
                        rng=_stream(41, ref, 61001))
                    trees[redraw, alpha, threshold, beta] += _brier(draws, truth, cfg['candidates_per_object'])
    keys = ('redraw_eff', 'alpha', 'mi_thresh', 'beta')
    return dict(blind_bayesian=dict(redraw_eff=min(bayes, key=bayes.get)),
                blind_chow_liu=dict(zip(keys, min(trees, key=trees.get)), use_partial=False),
                bayesian_trials=[dict(redraw_eff=r, val_joint_brier=x/len(val_refs)) for r, x in bayes.items()],
                forest_trials=[dict(zip(keys, key), use_partial=False, val_joint_brier=x/len(val_refs))
                               for key, x in trees.items()],
                selection_samples=cfg['selection_samples'], val_queries=len(val_refs))


def classical_prediction(method, ref, lock, seed, count):
    f, t = ref
    pub = public_house(f)
    hist, q = pub['history'][:t+1], pub['queries'][t]
    if method == 'blind_chow_liu':
        tree = BlindChowLiuForest(**lock[method])
        draws, state = tree.sample(hist, q, t, samples=count, rng=_stream(seed, ref, 61001))
        return draws, {'MI': state['mi']}
    if method == 'blind_bayesian':
        bayes = BlindBayesianFilter(**lock[method])
        return bayes.sample(hist, q, t, samples=count, rng=_stream(seed, ref, 104)), {}
    raise ValueError(f'Unknown classical method {method}')


def b2_belief(draws_slot, support_q, num_sites, *, epsilon, beta):
    """Lift a slot forecast to the 24-site map, restricting fallback to each object's legal sites."""
    support = np.asarray(support_q)
    q = len(support)
    legal = np.zeros((q, num_sites), dtype=bool)
    if support.ndim != 2 or np.any((support < 0) | (support >= num_sites)):
        raise ValueError('Invalid legal physical support')
    legal[np.arange(q)[:, None], support] = True
    if not np.all(legal.sum(1) == support.shape[1]):
        raise ValueError('Each legal slot must identify a distinct site for that object')
    return init_belief(draws_slot, support, np.ones_like(support, dtype=bool), num_sites,
                       epsilon=epsilon, beta=beta, legal_sites=legal)


def lock_smoothing(predictions, cfg):
    """Score the planning mixture by exact validation joint log loss for this model/seed.

    The slot-to-site map is injective per object, so the probability of the
    true physical configuration equals that of its unique legal slot tuple.
    """
    nll = np.zeros((len(EPSILONS), len(BETAS)), dtype=np.float64)
    queries = 0
    k = cfg['candidates_per_object']
    eps = np.asarray(EPSILONS)[:, None]
    beta = np.asarray(BETAS)[None, :]
    for ref, draws, _ in predictions:
        _check_split([ref[0]], 'val')
        truth = _answer(ref)
        matches = np.asarray(draws) == truth[None, :]
        if len(matches) < 2 or draws.shape[1] != len(truth):
            raise ValueError('Expected multiple legal slot draws per query')
        empirical = matches.all(1).mean()
        marginal = (matches.sum(0)[:, None] + beta/k) / (len(matches) + beta)
        nll -= np.log((1 - eps)*empirical + eps*marginal.prod(0))
        queries += 1
    if not queries:
        raise ValueError('Smoothing selection requires nonempty validation predictions')
    nll /= queries
    i, j = np.unravel_index(nll.argmin(), nll.shape)
    return dict(epsilon=EPSILONS[i], beta=BETAS[j], validation_queries=queries,
                trials=[dict(epsilon=e, beta=b, val_joint_nll=float(nll[a, c]))
                        for a, e in enumerate(EPSILONS) for c, b in enumerate(BETAS)])
