"""Sample-based joint forecasts; a search decision sees predictions only."""
from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(maxsize=None)
def budget_masks(sites, budget):
    return np.asarray([sum(1 << i for i in idx) for idx in combinations(range(sites),budget)])


def choose_search(samples, sites, budgets):
    if not 0 < sites <= 16 or samples.min()<0 or samples.max()>=sites:
        raise ValueError('Invalid location vocabulary')
    masks = np.bitwise_or.reduce(1 << samples.astype(np.int64),axis=1)
    counts = np.bincount(masks,minlength=1<<sites)
    # Subset zeta transform. scores[S] counts configurations fully covered by S.
    for j in range(sites):
        half = 1 << j
        blocks = counts.reshape(-1,2*half)
        blocks[:,half:] += blocks[:,:half]
    result = {}
    for b in budgets:
        options = budget_masks(sites,b)
        result[b] = int(options[counts[options].argmax()])
    return result


def score_samples(samples, truth, sites, budgets):
    x = np.asarray(samples,dtype=np.int64)
    truth = np.asarray(truth,dtype=np.int64)
    n,q = x.shape
    if q != len(truth) or n < 2 or (truth<0).any() or (truth>=sites).any():
        raise ValueError('Invalid sample or label geometry')
    choices = choose_search(x,sites,budgets)
    marg = np.stack([np.bincount(col,minlength=sites) for col in x.T])
    scores = []
    for a,b in combinations(range(q),2):
        cnt = np.bincount(sites*x[:,a]+x[:,b],minlength=sites*sites)
        scores.append(1+(cnt@(cnt-1))/(n*(n-1))-2*cnt[sites*truth[a]+truth[b]]/n)
    # An iid-pair U-statistic subsample avoids a quadratic cost per forecast.
    even = 2*(n//2)
    self_kernel = np.exp2(-(x[:even:2]!=x[1:even:2]).sum(1)).mean()
    truth_kernel = np.exp2(-(x!=truth).sum(1)).mean()
    result = dict(accuracy=float((marg.argmax(1)==truth).mean()),pair_brier=float(np.mean(scores)),
                  kernel_score=float(1+self_kernel-2*truth_kernel),
                  exact_sample_hit=float(np.all(x==truth,axis=1).mean()))
    for b,mask in choices.items():
        hit = (mask & (1 << truth)) != 0
        result['search%d'%b] = float(hit.all())
        result['fraction%d'%b] = float(hit.mean())
    return result


def product_samples(prob, n, rng):
    prob = np.asarray(prob,dtype=float)
    if not np.all(np.isfinite(prob)) or prob.min()<0 or not np.allclose(prob.sum(1),1,atol=1e-5):
        raise ValueError('Invalid categorical forecast')
    return np.stack([rng.choice(len(p),size=n,p=p/p.sum()) for p in prob],axis=1)


def selection_value(records):
    cells = {(r['arm'],r['q']) for r in records}
    return float(np.mean([np.mean([.5*(r['pair_brier']/2+1-r['search8']) for r in records
                                      if (r['arm'],r['q'])==cell]) for cell in cells]))
