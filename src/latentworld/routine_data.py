"""Read public model inputs separately from training and scoring targets."""
from functools import lru_cache
import random

import numpy as np
import torch
from .common import read_json
from .household_routines import public_inspections, training_marginals


def households(dataset, split, cfg):
    m = read_json(dataset/split/'manifest.json')
    if (m['schema'] != cfg['schema'] or m['offset'] != cfg['offsets'][split]
            or (m['layouts'], m['steps']) != (cfg[split], cfg['steps'])):
        raise ValueError('Incomplete or incompatible household split')
    return [dataset/split/str(m['offset'] + i)/'controlled' for i in range(m['layouts'])]


@lru_cache(maxsize=64)
def public_house(prefix):
    tape = read_json(prefix.with_suffix('.public.json.gz'))
    return dict(support=np.asarray(tape['support']), history=public_inspections(tape),
                queries=np.asarray(tape['queries'])[:, :4], reset=np.asarray(tape['reset']))


def public_batch(refs, window, *, with_periods=False):
    histories, supports, queries, resets = [], [], [], []
    periods = []
    for prefix, t in refs:
        house = public_house(prefix)
        past = house['history'][max(0, t-window+1):t+1][::-1]
        n, nobj, options, channels = past.shape
        h = np.zeros((nobj, options, window, channels), dtype=np.float32)
        h[:, :, :n] = past.transpose(1, 2, 0, 3)
        histories.append(h.reshape(nobj, options, -1))
        supports.append(house['support'])
        queries.append(house['queries'][t])
        resets.append(house['reset'][t])
        if with_periods:
            # Observations precede the public redraw at a step. Only boundaries strictly before
            # the observation contribute to its period. Equality of period IDs is all that is used.
            flags = house['reset'][max(0, t-window+1):t+1].astype(np.int64)
            period = np.full(window, -1, dtype=np.int64)
            period[:n] = (np.cumsum(flags) - flags)[::-1]
            periods.append(period)
    batch = dict(history=torch.from_numpy(np.stack(histories)), support=torch.from_numpy(np.stack(supports)),
                 query=torch.from_numpy(np.stack(queries)), reset=torch.tensor(resets, dtype=torch.float32))
    if with_periods:
        batch['periods'] = torch.from_numpy(np.stack(periods))
    return batch


@lru_cache(maxsize=64)
def private_house(prefix):
    return read_json(prefix.with_suffix('.labels.json.gz'))


def answer(prefix, t):
    pub = public_house(prefix)
    ids = pub['queries'][t]
    loc = np.asarray(private_house(prefix)['target'][t])[ids]
    hit = pub['support'][ids] == loc[:, None]
    if not (hit.sum(-1) == 1).all():
        raise ValueError('Target must map to one legal alternative')
    return hit.argmax(-1)


@lru_cache(maxsize=64)
def teacher(prefix, redraw):
    if prefix.parent.parent.name != 'train':
        raise ValueError('Soft teacher targets are restricted to training households')
    h = public_house(prefix)
    return training_marginals(h['history'], h['reset'], redraw)


def targets(refs, redraw, device):
    y = np.stack([answer(f, t) for f, t in refs])
    soft = np.stack([teacher(f, redraw)[t, public_house(f)['queries'][t]] for f, t in refs])
    return torch.from_numpy(y).to(device), torch.from_numpy(soft).to(device)


def training_refs(files, cfg, seed, step):
    # Reuse a small panel per block for disk locality, balanced by family.
    block_rng = random.Random(f'{seed}/homes/{(step-1)//16}')
    panel = block_rng.sample(files[::2], 3) + block_rng.sample(files[1::2], 3)
    rng = random.Random(f'{seed}/examples/{step}')
    reset = [t-1 for t in cfg['times']]
    ordinary = [t for t in range(cfg['steps']) if t not in reset]
    return [(rng.choice(panel), rng.choice(reset if i % 2 == 0 else ordinary))
            for i in range(cfg['batch_size'])]


def evaluations(files, cfg):
    return [(f, t-1) for f in files for t in sorted(cfg['times'] + cfg['ordinary_eval'])]


def role_history(history):
    # Each alternative has the same feature semantics, regardless of its name.
    return torch.cat((history, history.flip([2])), -1)


def pair_inspection_counts(history, query):
    """For each unordered query pair, count windows that checked a legal site of both items."""
    rows = torch.arange(len(query), device=query.device)[:, None]
    events = history[rows, query].unflatten(-1, (-1, 2))
    checked = events[..., 0].bool().any(dim=2)
    left, right = torch.triu_indices(query.shape[1], query.shape[1], offset=1, device=query.device)
    return (checked[:, left] & checked[:, right]).sum(-1)
