"""Encode public LG-VAE memories, then train or evaluate a table-free location forecaster."""
import argparse
from functools import lru_cache, partial
from pathlib import Path
import os

import numpy as np
import torch
from torch_geometric.data import Batch
from latentworld.common import read_json, write_json
from latentworld.joint_pair_codec import tensorize_window
from latentworld.medium_data import load_pt, save_pt
from latentworld.routine_data import households, evaluations, pair_inspection_counts, public_batch, training_refs, targets
from latentworld.routine_flow import RoutineForecaster, objective, sample
from latentworld.routine_pair_flow import PairRoutineForecaster, pair_objective, sample_pairs
from latentworld.routine_gated_pair_flow import GatedPairRoutineForecaster
from latentworld.routine_jump_flow import coupled_event_loss, event_loss, sample_coupled
from latentworld.routine_metrics import record, shuffle_objects
from train_joint_medium import setup, update


METHODS = {
    'flow': (RoutineForecaster, objective, sample, 'flow'),
    'ar': (RoutineForecaster, objective, sample, 'ar'),
    'pair_flow': (PairRoutineForecaster, pair_objective, sample_pairs, 'flow'),
    'pair_ar': (PairRoutineForecaster, pair_objective, sample_pairs, 'ar'),
    'gated_pair_flow': (GatedPairRoutineForecaster, pair_objective, sample_pairs, 'flow'),
    'gated_pair_ar': (GatedPairRoutineForecaster, pair_objective, sample_pairs, 'ar'),
    'pair_flow_events': (PairRoutineForecaster, partial(pair_objective, jump_loss=event_loss), sample_pairs, 'flow'),
    'pair_flow_coupled': (PairRoutineForecaster, partial(pair_objective, jump_loss=coupled_event_loss), sample_coupled, 'flow'),
}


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


def condition(model, refs, cfg, run, device, *, with_pair_counts=False):
    public = public_batch(refs, cfg['history'], with_periods=getattr(model, 'uses_inspection_periods', False))
    nodes = [load_cache(run, f) for f, _ in refs]
    objects, furniture = (torch.stack([row[key][t] for row, (_, t) in zip(nodes, refs)]).to(device)
                          for key in ('objects', 'furniture'))
    history, query = public['history'].to(device), public['query'].to(device)
    latent = model.encode(objects, furniture, history, public['support'].to(device))
    extra = {'periods': public['periods'].to(device)} if 'periods' in public else {}
    cond = model.condition(latent, query, public['reset'].to(device), **extra)
    if with_pair_counts:
        return cond, pair_inspection_counts(history, query)
    return cond


@torch.no_grad()
def evaluate(model, refs, cfg, run, device, seed, method, count, controls, include_counts=False, seed_offset=90001,
             *, sampler_override=None):
    model.eval()
    _, _, sampler, algorithm = METHODS[method]
    if sampler_override is not None:
        sampler = sampler_override
    records = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + seed_offset)
        for i in range(0, len(refs), 8):
            chunk = refs[i:i+8]
            cond = condition(model, chunk, cfg, run, device)
            separate_counts = None
            if sampler is sample_coupled and include_counts:
                draws, separate_counts = sampler(model, cond, count, algorithm, return_separate_counts=True)
            else:
                draws = sampler(model, cond, count, algorithm)
            for j, ((f, t), x) in enumerate(zip(chunk, draws)):
                row = record(f, t, seed, method, x, include_counts)
                if separate_counts is not None:
                    row.update(separate_draws=separate_counts[j], common_draws=count-separate_counts[j])
                records.append(row)
                if controls and algorithm == 'flow':
                    rng = np.random.default_rng([831, int(f.parent.name), t, seed])
                    shuffled = shuffle_objects(x, rng)
                    if not np.array_equal(x.sum(0), shuffled.sum(0)):
                        raise ValueError('The shuffle changed single-object marginals')
                    records.append(record(f, t, seed, method+'_shuffled', shuffled, include_counts))
    return records


def fit_or_evaluate(a, cfg, device):
    folder = a.run/str(a.seed)
    folder.mkdir(exist_ok=True)
    dest = folder/(a.method+'.pt')
    model_cls, loss_function, _, algorithm = METHODS[a.method]
    model = model_cls(cfg['width'], cfg['history']).to(device)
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
            loss = loss_function(model, cond, y, soft, algorithm, cfg['distill_weight'])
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
    results = evaluate(model, refs, cfg, a.run, device, a.seed, a.method, cfg['evaluation_samples'],
                       True, a.save_counts)
    write_json(folder/(a.method+'_'+a.split+'.json.gz'), results)
    if a.phase == 'fit':
        write_json(folder/(a.method+'_fit.json'), dict(selected=ck['step'], val_joint_brier=ck['val_joint_brier']))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('encode', 'fit', 'evaluate'))
    for name in ('config','dataset','run'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--split', choices=('train','val','test'), default='val')
    p.add_argument('--method', choices=METHODS, default='flow')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--save-counts', action='store_true', help='Retain the 16 configuration counts after sampling')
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
