"""Public-input and supervision data loaders for Benchmark 2 (Q=6, K=4, 3 dynamics families)."""
from functools import lru_cache
import random

import numpy as np
import torch

from .common import read_json
from .complex_routines import complex_public_inspections, complex_training_marginals


def households(dataset, split, cfg):
    m = read_json(dataset / split / 'manifest.json')
    if (
        m['schema'] != cfg['schema']
        or m['offset'] != cfg['offsets'][split]
        or (m['layouts'], m['steps']) != (cfg[split], cfg['steps'])
    ):
        raise ValueError('Incomplete or incompatible complex household split')
    return [dataset / split / str(m['offset'] + i) / 'controlled' for i in range(m['layouts'])]


@lru_cache(maxsize=256)
def public_house(prefix, *, include_reset=True):
    tape = read_json(prefix.with_suffix('.public.json.gz'))
    house = dict(
        support=np.asarray(tape['support'], dtype=np.int64),
        history=complex_public_inspections(tape),
        queries=np.asarray(tape['queries'], dtype=np.int64),
    )
    if include_reset:
        house['reset'] = np.asarray(tape['reset'], dtype=bool)
    return house


@lru_cache(maxsize=256)
def private_house(prefix):
    return read_json(prefix.with_suffix('.labels.json.gz'))


def public_batch(refs, window):
    histories, supports, queries, resets = [], [], [], []
    for prefix, t in refs:
        house = public_house(prefix)
        past = house['history'][max(0, t - window + 1):t + 1][::-1]
        n, nobj, k, channels = past.shape
        h = np.zeros((nobj, k, window, channels), dtype=np.float32)
        h[:, :, :n] = past.transpose(1, 2, 0, 3)
        histories.append(h.reshape(nobj, k, -1))
        supports.append(house['support'])
        queries.append(house['queries'][t])
        resets.append(house['reset'][t])
    return dict(
        history=torch.from_numpy(np.stack(histories)),
        support=torch.from_numpy(np.stack(supports)),
        query=torch.from_numpy(np.stack(queries)),
        reset=torch.tensor(resets, dtype=torch.float32),
    )


def answer(prefix, t, *, public=None):
    pub = public_house(prefix) if public is None else public
    ids = pub['queries'][t]
    loc = np.asarray(private_house(prefix)['target'][t])[ids]
    hit = pub['support'][ids] == loc[:, None]
    if not (hit.sum(-1) == 1).all():
        raise ValueError('Target must map to exactly one legal alternative')
    return hit.argmax(-1)


@lru_cache(maxsize=256)
def teacher(prefix, redraw):
    if prefix.parent.parent.name != 'train':
        raise ValueError('Soft teacher targets are restricted to training households')
    h = public_house(prefix)
    return complex_training_marginals(h['history'], h['reset'], redraw)


def targets(refs, redraw, device):
    y = np.stack([answer(f, t) for f, t in refs])
    soft = np.stack([teacher(f, redraw)[t, public_house(f)['queries'][t]] for f, t in refs])
    return torch.from_numpy(y).to(device), torch.from_numpy(soft).to(device)


def training_refs(files, cfg, seed, step):
    """Balanced panel sampling across all 3 dynamics families (linked, mixed, independent)."""
    block_rng = random.Random(f'{seed}/homes/{(step - 1) // 16}')
    panel = (
        block_rng.sample(files[0::3], 2)
        + block_rng.sample(files[1::3], 2)
        + block_rng.sample(files[2::3], 2)
    )
    rng = random.Random(f'{seed}/examples/{step}')
    reset = [t - 1 for t in cfg['times']]
    ordinary = [t for t in range(cfg['steps']) if t not in reset]
    return [
        (rng.choice(panel), rng.choice(reset if i % 2 == 0 else ordinary))
        for i in range(cfg['batch_size'])
    ]


def evaluations(files, cfg):
    return [(f, t - 1) for f in files for t in sorted(cfg['times'] + cfg['ordinary_eval'])]


def role_history_k(history):
    """S_K-equivariant alternative history: concatenate own history with sum of other alternatives."""
    other_sum = history.sum(dim=2, keepdim=True) - history
    return torch.cat((history, other_sum), dim=-1)
