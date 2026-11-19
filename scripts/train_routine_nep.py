"""SGM edge predictors on the same public alternatives and inspections."""
import argparse
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from train_joint_nep import calibrate, probabilities
from memsearch.models import make_model
from omegaconf import OmegaConf
from types import SimpleNamespace
from latentworld.common import SGM
from latentworld.common import read_json, write_json
from latentworld.medium_data import save_pt
from latentworld.routine_data import (answer, evaluations, households, public_batch, role_history,
                                      targets, training_refs)
from latentworld.routine_metrics import record


@lru_cache(maxsize=16)
def graph_tape(prefix):
    return torch.load(prefix.with_suffix('.nep.pt'), map_location='cpu')


def batch(refs, cfg):
    pub = public_batch(refs, cfg['history'])
    evidence = role_history(pub['history'])
    graphs, indices, features = [], [], []
    offset = 0
    for i, (f, t) in enumerate(refs):
        item = graph_tape(f)[t]
        graph_edges = item['edge_attr']
        rows = item['query_rows'].long().gather(1, pub['support'][i])
        # Candidate pair, reset signal and inspection history are public to both
        # methods. Preserve the last five type coordinates expected by HEAT.
        extra = graph_edges.new_zeros((len(graph_edges), evidence.shape[-1] + 1))
        extra[rows, :-1] = evidence[i]
        extra[rows, -1] = pub['reset'][i]
        attr = torch.cat((graph_edges[:, :-5], extra, graph_edges[:, -5:]), -1)
        selected = rows[pub['query'][i]]
        indices.append(item['edge_index'].T[selected] + offset)
        features.append(attr[selected])
        graphs.append(Data(x=item['x'], edge_index=item['edge_index'], edge_attr=attr))
        offset += len(item['x'])
    return Batch.from_data_list(graphs).cuda(), torch.cat(indices).cuda(), torch.cat(features).cuda()


@torch.no_grad()
def forecast(model, refs, cfg, prepare=batch):
    model.eval()
    output = []
    for i in range(0, len(refs), 12):
        chunk = refs[i:i+12]
        output.append(model(*prepare(chunk, cfg)).reshape(len(chunk), 4, 2).cpu())
    return torch.cat(output)


def score(raw, refs, cal, cfg, seed, samples, method='nep'):
    results = []
    prob = probabilities(raw, cal).numpy()
    for (f, t), marginal in zip(refs, prob):
        rng = np.random.default_rng([seed, int(f.parent.name), t, 191])
        draws = (rng.random((samples, 4)) < marginal[:, 1]).astype(np.int64)
        results.append(record(f, t, seed, method, draws))
    return results


def run(a):
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Expected an allocated GPU')
    cfg = read_json(a.config)
    if (a.phase == 'fit' and a.split != 'val') or (a.split == 'test' and not (a.run/'selection_locked.json').exists()):
        raise ValueError('Invalid training or held-out access')
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    folder = a.run/str(a.seed)
    folder.mkdir(exist_ok=True)
    refs = evaluations(households(a.dataset, a.split, cfg), cfg)
    name = a.method
    prepare = batch
    if name == 'hms_static':
        from routine_hms import StaticHMS, batch as prepare
        model = StaticHMS(a.run/'HMS').cuda()
    else:
        example = graph_tape(refs[0][0])[0]
        edge_width = example['edge_attr'].shape[-1] + 4*cfg['history'] + 1
        if name == 'nep':
            from train_joint_nep import model_for
            model = model_for(dict(x=example['x'], edge_attr=torch.empty(1, edge_width)))
        else:
            architecture = {'nep_mlp': 'mlp', 'nep_gcn': 'gcn'}[name]
            model_cfg = OmegaConf.load(SGM/'configs/model'/f'{architecture}.yaml').model
            model = make_model(model_cfg, SimpleNamespace(get_feature_size=lambda: example['x'].shape[1]),
                               SimpleNamespace(get_feature_size=lambda: edge_width))
    dest, resume = folder/(name+'.pt'), folder/(name+'_last.pt')
    if a.phase == 'fit' and not (folder/(name+'_fit.json')).exists():
        train = households(a.dataset, 'train', cfg)
        opt = torch.optim.Adam(model.parameters(), lr=cfg['nep_lr'])
        start, best = 0, float('inf')
        if resume.exists():
            ck = torch.load(resume, map_location='cpu')
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['opt'])
            torch.set_rng_state(ck['cpu'])
            torch.cuda.set_rng_state(ck['gpu'])
            start, best = ck['step'], ck['best']
        for step in range(start+1, cfg['updates']+1):
            model.train()
            chunk = training_refs(train, cfg, a.seed, step)
            prob = model(*prepare(chunk, cfg)).reshape(len(chunk), 4, 2)
            y, soft = targets(chunk, cfg['redraw'], 'cuda')
            logits = torch.logit(prob.clamp(1e-6, 1-1e-6))
            kl = F.kl_div(logits.log_softmax(-1), soft, reduction='none').sum(-1).mean()
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) + cfg['distill_weight'] * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)):
                raise ValueError('Invalid NEP gradient')
            opt.step()
            if step == 1 or step % 250 == 0:
                print(name, step, 'loss', float(loss.detach()), flush=True)
            if step % cfg['validate_every'] and step != cfg['updates']:
                continue
            raw = forecast(model, refs, cfg, prepare)
            cal = calibrate(raw, [{'y': torch.tensor(answer(f, t))} for f, t in refs])
            scores = score(raw, refs, cal, cfg, a.seed, cfg['selection_samples'], name)
            metric = float(np.mean([r['joint_brier'] for r in scores]))
            if metric < best:
                best = metric
                save_pt(dest, dict(model=model.state_dict(), step=step, val_joint_brier=best, calibration=cal))
            save_pt(resume, dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best,
                                 cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()))
            print(name, 'validation', step, metric, flush=True)
    ck = torch.load(dest, map_location='cpu')
    model.load_state_dict(ck['model'])
    records = score(forecast(model, refs, cfg, prepare), refs, ck['calibration'], cfg, a.seed, cfg['evaluation_samples'], name)
    write_json(folder/(name+'_'+a.split+'.json.gz'), records)
    if a.phase == 'fit':
        write_json(folder/(name+'_fit.json'), dict(selected=ck['step'], val_joint_brier=ck['val_joint_brier'],
                                               calibration=ck['calibration']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('fit','evaluate'))
    for name in ('config','dataset','run'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--split', choices=('val','test'), default='val')
    p.add_argument('--method', choices=('nep','nep_mlp','nep_gcn','hms_static'), default='nep')
    p.add_argument('--seed', type=int, required=True)
    run(p.parse_args())
