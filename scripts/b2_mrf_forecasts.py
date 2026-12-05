"""Public query composition and blind forecasts for the paired Q6/Q12 experiment."""
from pathlib import Path

import numpy as np
import torch

import b2_blind_training as training
from b2_mrf_training import sample_forecast
from latentworld.active_search import permute_marginals_exact
from latentworld.b2_blind_interactive import cost_maps
from latentworld.blind_routine_flow import BlindBayesianFilter, BlindChowLiuForest, public_batch_blind, public_house
from latentworld.common import read_json
from latentworld.complex_data import evaluations, private_house
from latentworld.complex_flow import sample_k, sample_pairs_k
from latentworld.complex_routines import complex_search_tasks
from latentworld.extended_metrics import encode_digits
from latentworld.voi_query_planner import independent_belief
from run_b2_blind_voi_confirmatory import smooth_params


def compose_queries(cfg, house, step, public_query):
    """Recover the public catalogue without future queries. 'step' is one-based."""
    groups, _ = complex_search_tasks(cfg, house, 0)
    a = np.asarray(public_query, dtype=np.int64)
    catalogue = sorted(tuple(sorted(g.tolist())) for g in groups)
    if groups.shape != (8, 6) or tuple(sorted(a.tolist())) not in catalogue or step < 1:
        raise ValueError('Expected a public six-object query in the eight-group catalogue')
    others = [g for g in catalogue if g != tuple(sorted(a.tolist()))]
    partner = np.random.default_rng([84171, house, step]).integers(len(others))
    b = np.asarray(others[partner], dtype=np.int64)
    combined = np.random.default_rng([84172, house, step]).permutation(np.sort(np.r_[a, b]))
    return {'a': a, 'b': b, 'q12': combined}


@torch.inference_mode()
def _forecast_panels(prefix, t, queries, cache, models, mrfs, source, seed, device):
    """The prediction boundary accepts no family, coupling, group labels or target locations."""
    cfg = source.cfg
    ref = (prefix, t)
    n = cfg['evaluation_samples']
    public = public_house(prefix)
    history = public['history'][:t+1]
    batch = public_batch_blind([ref], cfg['steps'])
    nodes = training._node_features(Path(cache), prefix)
    obj, rec = (nodes[k][t:t+1].to(device) for k in ('objects', 'furniture'))
    encoder_args = [obj, rec, *(batch[k].to(device) for k in ('seq_events', 'seq_valid', 'support'))]
    # Only the pre-query inventory is shared. Each conditional sees its own ordered ID vector.
    encoded = {name: model.encode(*encoder_args) for name, model in models.items()}
    tree = BlindChowLiuForest(**source.classical['blind_chow_liu'])
    bayes = BlindBayesianFilter(**source.classical['blind_bayesian'])
    panels = {}
    for name, ids in queries.items():
        stream_offset = {'a': 0, 'b': 100000, 'q12': 200000}[name]
        query = torch.as_tensor(ids, device=device)[None, :]
        support = public['support'][ids]
        if not np.all(np.bincount(support.ravel(), minlength=24) == len(ids)//6):
            raise ValueError('Public query blocks must each partition the 24 furniture sites')
        panel = dict(query=ids, support=support, draws={}, edge_scores={}, exact={},
                     bayes=bayes.probabilities(history, ids, t))
        for method, model in models.items():
            cond = model.condition(encoded[method], query)
            entropy = int(training._stream(seed, ref, 910+stream_offset).integers(2**63-1))
            generator = torch.Generator(device=device).manual_seed(entropy)
            if method.startswith('clean_'):
                sample = sample_pairs_k
                score = cond[3][0].abs().mean((-1, -2))
            else:
                sample = sample_k
                keys = cond[1][0]
                score = torch.einsum('iad,jcd->ijac', keys, keys).abs().mean((-1, -2)) / keys.shape[-1]**.5
            slots = sample(model, cond, n, method.split('_')[-1], generator=generator)[0]
            panel['draws'][method] = slots.astype(np.uint8)
            panel['edge_scores'][method] = score.cpu().numpy()
        slots, fitted = tree.sample(history, ids, t, samples=n, rng=training._stream(seed, ref, 61001+stream_offset))
        panel['draws']['blind_chow_liu'] = slots.astype(np.uint8)
        panel['edge_scores']['blind_chow_liu'] = fitted['mi']
        if name == 'a':
            for method, model in mrfs.items():
                forecast = sample_forecast(model, ref, ids, cfg, cache, device, seed, count=n)
                panel['draws'][method] = forecast['slots'].astype(np.uint8)
                panel['exact'][method] = forecast['logp']
                panel['edge_scores'][method] = np.abs(forecast['pair']).mean((-1, -2))
        panels[name] = panel
    return panels


def predict_house(prefix, cache, models, mrfs, source, seed, device):
    cfg = source.cfg
    house = int(prefix.parent.name)
    public = public_house(prefix)
    maps = cost_maps(read_json(prefix.with_suffix('.public.json.gz')))
    episodes = []
    for _, t in evaluations([prefix], cfg):
        queries = compose_queries(cfg, house, t+1, public['queries'][t])
        panels = _forecast_panels(prefix, t, queries, cache, models, mrfs, source, seed, device)
        # Attach supervision only after every forecast for this step is fixed.
        private = private_house(prefix)
        for panel in panels.values():
            ids = panel['query']
            panel['coupled'] = np.asarray(private['coupled'], dtype=bool)[ids]
            panel['truth'] = np.asarray(private['target'][t], dtype=np.int64)[ids]
            hit = panel['support'] == panel['truth'][:, None]
            if not np.all(hit.sum(1) == 1):
                raise ValueError('Simulator target outside legal support')
            for method, logp in panel['exact'].items():
                logp = np.asarray(logp, dtype=np.float64)
                index = int(encode_digits(hit.argmax(1), cfg['candidates_per_object']))
                panel['exact'][method] = dict(joint_nll=float(-logp[index]),
                    joint_brier=float(1 + np.exp(2*logp).sum() - 2*np.exp(logp[index])))
        episodes.append(dict(house=house, seed=seed, step=t+1, family=private['family'],
                             redraw=t+1 in cfg['times'], panels=panels))
    return maps, episodes


def deploy(panel, smoothing, seed, house, step):
    support = panel['support']
    legal = np.zeros((len(support), 24), dtype=bool)
    legal[np.arange(len(support))[:, None], support] = True
    panel['beliefs'] = {'blind_bayesian': independent_belief(panel.pop('bayes'), support,
        np.ones_like(support, bool), 24, floor=0., legal_sites=legal)}
    draws = panel.pop('draws')
    rng = np.random.default_rng([seed, house, step-1, 88001])
    draws['clean_flow_shuffled'] = permute_marginals_exact(draws['clean_flow'], rng)
    for name, slots in draws.items():
        key = 'clean_flow' if name == 'clean_flow_shuffled' else name
        panel['beliefs'][name] = training.b2_belief(slots, support, 24, **smooth_params(smoothing[key]))
    # These two controls have no learned edge parameter. Measure dependence of
    # their deployed distribution; a finite shuffled table is not exactly a product.
    panel['edge_scores']['blind_bayesian'] = np.zeros((len(support), len(support)))
    panel['edge_scores']['clean_flow_shuffled'] = shuffled_pair_mi(
        panel['beliefs']['clean_flow_shuffled'], draws['clean_flow_shuffled'], support)


def shuffled_pair_mi(belief, slots, support):
    """Pairwise MI in nats of the empirical / analytic-product deployment mixture."""
    q, k = support.shape
    prior = belief.product[np.arange(q)[:, None], support]
    scores = np.zeros((q, q))
    for i in range(q):
        for j in range(i+1, q):
            counts = np.bincount(slots[:, i]*k + slots[:, j], minlength=k*k).reshape(k, k)
            pair = belief.empirical_weight * counts / len(slots) + belief.fallback_weight * np.outer(prior[i], prior[j])
            independent = np.outer(pair.sum(1), pair.sum(0))
            positive = pair > 0
            scores[i,j] = scores[j,i] = max(0., np.sum(pair[positive]*np.log(pair[positive]/independent[positive])))
    return scores
