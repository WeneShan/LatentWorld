"""Encode public LG-VAE memories, then train or evaluate a table-free location forecaster."""
import argparse
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import torch
from torch_geometric.data import Batch
from latentworld.common import read_json, write_json
from latentworld.joint_pair_codec import tensorize_window
from latentworld.medium_data import load_pt, save_pt
from latentworld.routine_data import households, evaluations, public_batch, training_refs, targets
from latentworld.routine_flow import RoutineForecaster, objective, sample
from latentworld.routine_metrics import record, shuffle_objects
from train_joint_medium import setup, update


def cache_location(run, prefix):
    return run/'cache'/prefix.parent.parent.name/(prefix.parent.name+'.pt')


def encode(files, cfg, run, device):
    model, _, stats, proto = setup(cfg, device)
    for f in files:
        dest = cache_location(run, f)
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows = load_pt(f.with_suffix('.records.pt'))
        objects, furniture, cache = [], [], {}
        for i in range(0, len(rows), 4):
            chunk = [tensorize_window(r, proto['relations'], proto['base_config'], cache,
                                      public_evaluation=f.parent.parent.name == 'test') for r in rows[i:i+4]]
            with torch.no_grad():
                z, _ = model.encode(Batch.from_data_list([item['data'] for item in chunk]).to(device))
                z = (z - stats['mean'])/stats['std']
            for item, nodes in zip(chunk, z.split([len(item['keys']) for item in chunk])):
                objects.append(nodes[item['object_indices']].cpu())
                furniture.append(nodes[item['candidate_indices']].cpu())
        if not torch.isfinite(torch.stack(objects)).all() or not torch.isfinite(torch.stack(furniture)).all():
            raise ValueError('Nonfinite public graph encoding')
        save_pt(dest, dict(objects=torch.stack(objects), furniture=torch.stack(furniture)))
    print('Encoded', len(files), 'public households', flush=True)


@lru_cache(maxsize=64)
def load_cache(run, f):
    return load_pt(cache_location(run, f))


def condition(model, refs, cfg, run, device):
    public = public_batch(refs, cfg['history'])
    nodes = [load_cache(run, f) for f, _ in refs]
    objects, furniture = (torch.stack([row[key][t] for row, (_, t) in zip(nodes, refs)]).to(device)
                          for key in ('objects', 'furniture'))
    latent = model.encode(objects, furniture, public['history'].to(device), public['support'].to(device))
    return model.condition(latent, public['query'].to(device), public['reset'].to(device))


@torch.no_grad()
def evaluate(model, refs, cfg, run, device, seed, method, count, controls):
    model.eval()
    records = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + 90001)
        for i in range(0, len(refs), 8):
            chunk = refs[i:i+8]
            cond = condition(model, chunk, cfg, run, device)
            draws = sample(model, cond, count, method)
            for (f, t), x in zip(chunk, draws):
                records.append(record(f, t, seed, method, x))
                if controls and method == 'flow':
                    rng = np.random.default_rng([831, int(f.parent.name), t, seed])
                    shuffled = shuffle_objects(x, rng)
                    if not np.array_equal(x.sum(0), shuffled.sum(0)):
                        raise ValueError('The shuffle changed single-object marginals')
                    records.append(record(f, t, seed, 'flow_shuffled', shuffled))
    return records


def fit_or_evaluate(a, cfg, device):
    folder = a.run/str(a.seed)
    folder.mkdir(exist_ok=True)
    dest = folder/(a.method+'.pt')
    model = RoutineForecaster(cfg['width'], cfg['history']).to(device)
    files = households(a.dataset, a.split, cfg)
    refs = evaluations(files, cfg)
    if a.phase == 'fit' and not (folder/(a.method+'_fit.json')).exists():
        train = households(a.dataset, 'train', cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        resume = folder/(a.method+'_last.pt')
        start, best = 0, float('inf')
        if resume.exists():
            ck = load_pt(resume)
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['cpu'])
            torch.cuda.set_rng_state(ck['gpu'])
            start, best = ck['step'], ck['best']
        for step in range(start+1, cfg['updates']+1):
            model.train()
            batch = training_refs(train, cfg, a.seed, step)
            cond = condition(model, batch, cfg, a.run, device)
            y, soft = targets(batch, cfg['redraw'], device)
            loss = objective(model, cond, y, soft, a.method, cfg['distill_weight'])
            update(opt, loss)
            if step == 1 or step % 250 == 0:
                print(a.method, step, 'loss', float(loss.detach()), flush=True)
            if step % cfg['validate_every'] and step != cfg['updates']:
                continue
            scores = evaluate(model, refs, cfg, a.run, device, a.seed, a.method, cfg['selection_samples'], False)
            metric = float(np.mean([r['joint_brier'] for r in scores]))
            if metric < best:
                best = metric
                save_pt(dest, dict(model=model.state_dict(), step=step, val_joint_brier=best))
            save_pt(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step, best=best,
                                 cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()))
            print(a.method, 'validation', step, metric, flush=True)
    ck = load_pt(dest)
    model.load_state_dict(ck['model'])
    results = evaluate(model, refs, cfg, a.run, device, a.seed, a.method, cfg['evaluation_samples'], True)
    write_json(folder/(a.method+'_'+a.split+'.json.gz'), results)
    if a.phase == 'fit':
        write_json(folder/(a.method+'_fit.json'), dict(selected=ck['step'], val_joint_brier=ck['val_joint_brier']))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('encode', 'fit', 'evaluate'))
    for name in ('config','dataset','run'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--split', choices=('train','val','test'), default='val')
    p.add_argument('--method', choices=('flow','ar'), default='flow')
    p.add_argument('--seed', type=int, default=41)
    return p.parse_args()


if __name__ == '__main__':
    a = arguments()
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Expected an allocated GPU')
    if (a.phase == 'fit' and a.split != 'val') or (a.split == 'test' and not (a.run/'selection_locked.json').exists()):
        raise ValueError('Invalid training or held-out access')
    cfg = read_json(a.config)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    device = torch.device('cuda:0')
    if a.phase == 'encode':
        encode(households(a.dataset, a.split, cfg), cfg, a.run, device)
    else:
        fit_or_evaluate(a, cfg, device)
