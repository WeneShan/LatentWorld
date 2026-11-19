"""Lazy per-household data access and public-only conditioning."""
from functools import lru_cache
from pathlib import Path
import random
import numpy as np
import torch
from .common import read_json


def load_pt(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def save_pt(path,obj):
    tmp = path.with_name(path.name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def dynamics_arms(protocol):
    # Manifests from the first medium run contained both trajectories.
    arms = tuple(protocol.get('arms', ('native', 'controlled')))
    if not arms or len(arms) != len(set(arms)) or set(arms) - {'native', 'controlled'}:
        raise ValueError('Invalid dynamics arms: %r' % (arms,))
    return arms


def search_tasks(cfg, scene, steps):
    """Build the public query schedule before sampling any dynamics or observations."""
    n = cfg['objects']
    rng = np.random.default_rng([cfg['query_seed'], scene])
    policy = cfg.get('query_policy', 'uniform')
    if policy == 'uniform':
        return None, [rng.choice(n, 8, replace=False).tolist() for _ in range(steps)]
    if policy != 'public_groups' or n < 8 or n % 4:
        raise ValueError('Public search tasks require groups of four and at least eight objects')
    groups = rng.permutation(n).reshape(-1, 4)
    queries = []
    for _ in range(steps):
        left, right = rng.choice(len(groups), 2, replace=False)
        queries.append(np.concatenate((rng.permutation(groups[left]), rng.permutation(groups[right]))).tolist())
    return groups, queries


def shards(root,split,cfg=None):
    manifest = read_json(root/split/'manifest.json')
    arms = dynamics_arms(manifest)
    if cfg is not None and (arms != dynamics_arms(cfg) or manifest['schema'] != cfg['schema']):
        raise ValueError('Dataset and training protocol differ for '+split)
    return [root/split/str(i)/arm for i in range(manifest['offset'],manifest['offset']+manifest['layouts'])
            for arm in arms]


def selection_panel(files):
    layouts = set(list(dict.fromkeys(f.parent for f in files))[:8])
    return [f for f in files if f.parent in layouts]


@lru_cache(maxsize=12)
def public_graphs(prefix):
    return load_pt(prefix.with_suffix('.graphs.pt'))


@lru_cache(maxsize=16)
def supervision(prefix):
    return read_json(prefix.with_suffix('.labels.json.gz'))


@lru_cache(maxsize=12)
def priors(prefix):
    with np.load(prefix.with_suffix('.baselines.npz')) as bundle:
        return dict(bundle)


def balanced_batches(files, batch_size, max_steps, seed, world_steps, start=0, chunk_steps=16):
    # Equal weighting of the dynamics arms. Locality avoids rereading disk per query.
    by_arm = [[f for f in files if f.name==arm] for arm in dict.fromkeys(f.name for f in files)]
    if not by_arm:
        raise ValueError('No training trajectories')
    for step in range(start,max_steps):
        block = step//chunk_steps
        rng = random.Random('%d/block/%d'%(seed,block))
        active = [rng.sample(group,min(4,len(group))) for group in by_arm]
        rng = random.Random('%d/step/%d'%(seed,step))
        refs = [(rng.choice(active[i%len(active)]),rng.randrange(world_steps)) for i in range(batch_size)]
        yield step+1,refs


def pack(rows, q, device, *, supervised=False, teacher=False, augment=False):
    # All 32 registry entries are embedded before selecting the query subset.
    # Q4 uses the first four IDs from the same public Q8 task.
    sites = len(rows[0]['candidate_indices'])
    nobj = len(rows[0]['object_indices'])
    width = rows[0]['z'].shape[-1]
    n = max(len(r['z']) for r in rows)
    memory = torch.zeros(len(rows),n,width+sites+nobj,device=device)
    mask = torch.zeros(len(rows),n,dtype=torch.bool,device=device)
    queries, candidates,ys,teach,site_priors = [],[],[],[],[]
    for i,r in enumerate(rows):
        z = r['z'].to(device)
        memory[i,:len(z),:width] = z
        mask[i,:len(z)] = True
        obj = np.asarray(r['object_indices'])
        loc = np.asarray(r['candidate_indices'])
        memory[i,loc,np.arange(sites)+width] = 1
        memory[i,obj,np.arange(nobj)+width+sites] = 1
        perm = torch.randperm(sites).tolist() if augment else list(range(sites))
        chosen = np.asarray(r['public_query'][:q])
        if augment:
            chosen = chosen[torch.randperm(q).tolist()]
        queries.append(obj[chosen])
        candidates.append(loc[perm])
        if 'site_prior' in r:
            site_priors.append(r['site_prior'][chosen][:,perm])
        if supervised:
            ys.append(np.argsort(perm)[np.asarray(r['y'])[chosen]])
        if teacher:
            teach.append(r['teacher'][chosen][:,perm])
    result = dict(memory=memory,mask=mask,objects=torch.as_tensor(np.stack(queries),device=device),
                  candidates=torch.as_tensor(np.stack(candidates),device=device))
    if site_priors:
        if len(site_priors)!=len(rows):
            raise ValueError('Mixed native and unanchored training rows')
        result['site_prior'] = torch.as_tensor(np.stack(site_priors),dtype=memory.dtype,device=device)
    if supervised:
        result['y'] = torch.as_tensor(np.stack(ys),device=device)
    if teacher:
        result['teacher'] = torch.as_tensor(np.stack(teach),device=device,dtype=memory.dtype)
    return result


def build_graphs(prefix, protocol):
    from .joint_pair_codec import tensorize_window
    path = prefix.with_suffix('.graphs.pt')
    if path.exists():
        return
    rows = load_pt(prefix.with_suffix('.records.pt'))
    cache,out = {},[]
    for raw in rows:
        is_test = prefix.parent.parent.name == 'test'
        if raw['test_accessed'] != is_test:
            raise ValueError('Incorrect split provenance')
        row = tensorize_window(raw,protocol['relations'],protocol['base_config'],cache,public_evaluation=is_test)
        out.append({k:row[k] for k in ('data','keys','object_indices','candidate_indices','step','scene')}
                   | {'public_query':raw['public_query']})
    save_pt(path,out)
