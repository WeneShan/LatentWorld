"""Score every forecast as one distribution on 8**4 configurations."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from compare_joint_baselines import checked_json
from run_joint_benchmark import condition_batch
from latentworld.joint_baselines import ObservationBaselines, memory_vector, neighbor_targets, joint_histogram
from latentworld.joint_benchmark import configurations, marginalize, product_joint
from latentworld.joint_task_flow import draw

STATES = configurations()
COVERS = {b: np.stack([np.isin(STATES, s).all(1) for s in combinations(range(8), b)]).astype(float)
          for b in (2, 3, 4)}
PRIMARY = ('accuracy', 'joint_brier', 'expected4')
METRICS = PRIMARY + ('expected2', 'expected3', 'actual2', 'actual3', 'actual4')


def score(row, prob, variance=0.):
    p = np.asarray(prob, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError('Invalid distribution')
    truth = row['label']['target_locations']
    index = int(np.ravel_multi_index(truth, (8,)*4))
    oracle = np.asarray(row['label']['oracle_joint'])
    result = dict(scene=row['scene'], step=row['step'], family=row['family'],
                  accuracy=float((marginalize(p, STATES, 8).argmax(1) == truth).mean()),
                  joint_brier=float(1 + p @ p - 2*p[index] - variance))
    for b, covers in COVERS.items():
        choice = int((covers @ p).argmax())
        result[f'actual{b}'] = float(covers[choice,index])
        result[f'expected{b}'] = float(covers[choice] @ oracle)
    return result


def public_forecasts(dataset, entries, redraw, times=None):
    forecasts = {}
    for entry in entries:
        tape = checked_json(dataset, entry, 'public')
        rule = ObservationBaselines(tape['objects'], tape['candidates'], redraw)
        for t, window in enumerate(tape['windows'], 1):
            rule.observe([tape['steps'][i]['observation'] for i in window])
            if times is None:
                forecasts[tape['seed'],t] = rule.forecast.astype(np.float32)
            elif t in times:
                forecasts[tape['seed'],t] = {name: product_joint(m, STATES) for name,m in rule.marginals().items()}
    return forecasts


@torch.no_grad()
def distributions(model, rows, device, method, n, steps, seed):
    model.eval()
    # Isolate evaluation draws from optimizer RNG and keep them fixed across checkpoints.
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(17000 + seed)
        for row in rows:
            condition = condition_batch([row], device, include_targets=False)
            hist = torch.zeros(4096, device=device, dtype=torch.long)
            for first in range(0, n, 256):
                size = min(256, n-first)
                inputs = {k:v.expand(size,*v.shape[1:]) for k,v in condition.items()}
                x = draw(model, inputs, method, steps)
                index = ((x[:,0]*8+x[:,1])*8+x[:,2])*8+x[:,3]
                hist += torch.bincount(index, minlength=len(hist))
            p = hist.cpu().numpy()/n
            yield p, (1 - p@p)/(n-1)


def baseline_records(rows, public, old_rows, knn, models, nep, cfg, device, samples):
    """old_rows and rows share registry order; only their evidence encodings differ."""
    train, y, k = knn
    assert [(r['scene'],r['step']) for r in old_rows] == [(r['scene'],r['step']) for r in rows]
    vectors = torch.stack([memory_vector(r['z'], r['object_indices'], r['candidate_indices']) for r in old_rows])
    neighbors = neighbor_targets(train, y, vectors.to(device), k)
    result = defaultdict(list)
    for row, near in zip(rows, neighbors):
        key = row['scene'], row['step']
        for name,p in dict(public[key], joint_knn=joint_histogram(near, len(STATES))).items():
            result[name].append(score(row,p))
        result['oracle_reference'].append(score(row,row['label']['oracle_joint']))
    for seed in cfg['seeds']:
        by_key = {(r['scene'],r['step']): r['marginals'] for r in nep[seed]['records']}
        for row in rows:
            key = row['scene'], row['step']
            result['nep_product'].append(dict(score(row,product_joint(np.asarray(by_key[key]), STATES)),seed=seed))
        for tag, conditions in [('legacy_flow',old_rows), ('full_inspection_flow',rows)]:
            model = models[tag,seed]
            draws = distributions(model, conditions, device, 'legacy', samples, cfg['sampling_steps'], seed)
            for row,(p,variance) in zip(conditions,draws):
                result[tag].append(dict(score(row,p,variance), seed=seed))
                if tag == 'legacy_flow':
                    bayes = public[row['scene'],row['step']]['dynamic_bayes_product']
                    result['flow_bayes_half'].append(dict(score(row,.5*(p+bayes),.25*variance),seed=seed))
    return result


def means(records):
    return {name: float(np.mean([r[name] for r in records])) for name in METRICS}


def envelope(records):
    values = [means(rs) for name,rs in records.items() if name != 'oracle_reference']
    return {m: (min if m == 'joint_brier' else max)(v[m] for v in values) for m in PRIMARY}


def gain(metrics, baseline):
    return min(metrics['accuracy']-baseline['accuracy'], (baseline['joint_brier']-metrics['joint_brier'])/2,
               metrics['expected4']-baseline['expected4'])


def report(records, seeds, scenes, times):
    """Paired family-stratified household bootstrap; all times/seeds stay together."""
    cube = {}
    families = {}
    groups = {}
    context_reference = None
    for method, rs in records.items():
        clustered = defaultdict(dict)
        for r in rs:
            key = (r['scene'],r['step'],r.get('seed'))
            if key in clustered[r['scene']]:
                raise ValueError(f'Duplicate context for {method}')
            clustered[r['scene']][key] = [r[m] for m in METRICS]
            families[r['scene']] = r['family']
        keys = sorted(clustered)
        contexts = {(s,t) for block in clustered.values() for s,t,_ in block}
        if len(keys) != scenes or contexts != {(s,t) for s in keys for t in times}:
            raise ValueError(f'Missing households or times for {method}')
        if context_reference is not None and context_reference != contexts:
            raise ValueError('Unpaired evaluation')
        context_reference = contexts
        expected_seeds = {None} if 'seed' not in rs[0] else set(seeds)
        for s,block in clustered.items():
            if set(block) != {(s,t,seed) for seed in expected_seeds for t in times}:
                raise ValueError(f'Incomplete seeds for {method}')
        matrix = np.array([np.mean(list(clustered[s].values()),axis=0) for s in keys])
        cube[method] = matrix
        groups[method] = {'mean':dict(zip(METRICS,matrix.mean(0).tolist())),
                          'families':{f:dict(zip(METRICS,matrix[[families[s]==f for s in keys]].mean(0).tolist()))
                                      for f in set(families.values())}}
    names = sorted(set(cube) - {'flow','oracle_reference'})
    rng = np.random.default_rng(341)
    draws = []
    for family in sorted(set(families.values())):
        idx = np.flatnonzero([families[s]==family for s in keys])
        draws.append(rng.choice(idx,(5000,len(idx))))
    draws = np.concatenate(draws,axis=1)
    sign = np.array([1,-1,1])
    deltas = np.stack([(cube['flow'][:,:3]-cube[n][:,:3])*sign for n in names])
    point = deltas.mean(1)
    boot = np.stack([delta[draws].mean(1) for delta in deltas])
    # Simultaneous one-sided lower bound across all competitors and endpoints.
    radius = np.quantile((boot-point[:,None,:]).max(axis=(0,2)),.95)
    bounds = point-radius
    comparisons = {name:{m:{'advantage':float(point[i,j]),
                              'paired_ci95':np.quantile(boot[i,:,j],[.025,.975]).tolist(),
                              'simultaneous_lower95':float(bounds[i,j])}
                         for j,m in enumerate(PRIMARY)} for i,name in enumerate(names)}
    return {'methods':groups, 'comparisons':comparisons, 'point_win_all':bool((point>0).all()),
            'supported_win_all':bool((bounds>0).all()), 'households':scenes,
            'primary':PRIMARY, 'bootstrap':'5000 family-stratified household draws; positive advantage favors Flow'}
