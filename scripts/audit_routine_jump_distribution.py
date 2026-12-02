"""Sum over the 16 placements to measure finite-draw effects on the four-check planner."""
import argparse
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.medium_data import load_pt
from latentworld.routine_data import households
from latentworld.routine_jump_flow import COMMON_JUMP_PROBABILITY, quartet_logits
from latentworld.routine_pair_flow import PairRoutineForecaster, pair_objects
from run_routine_jump_validation import COMMON_ONLY, SEPARATE_ONLY, TRAIN_METHODS
from train_routine_flow import condition


@torch.inference_mode()
def endpoint_probabilities(model, cond, algorithm, quadrature):
    """Enumerate pairings, reveal orders and marks; integrate the second reveal's clock."""
    device = cond[0].device
    n = len(cond[0])
    orders = torch.tensor(list(permutations(range(4))), device=device).repeat(n,1)
    paired = pair_objects(tuple(v.repeat_interleave(24,dim=0) for v in cond), orders)
    k = len(orders)
    empty = torch.full((k,2),4,dtype=torch.long,device=device)
    first_prob = model(paired, empty, torch.zeros(k,device=device)).softmax(-1).double()
    expanded = tuple(v.repeat_interleave(4,dim=0) for v in paired)
    if algorithm == 'ar':
        clock = [(0.5, 1.0)]
    elif algorithm == 'flow':
        nodes, weights = np.polynomial.legendre.leggauss(quadrature)
        times = (1 + nodes) / 2
        clock = list(zip(times, weights * times))  # density of max(U1,U2) equals 2t.
    else:
        raise ValueError(algorithm)
    table = torch.zeros(k,4,4,dtype=torch.double,device=device)
    for first in (0,1):
        x = empty.repeat_interleave(4,dim=0)
        x[:,first] = torch.arange(4,device=device).repeat(k)
        second = torch.zeros_like(table)
        for t, weight in clock:
            logits = model(expanded, x, torch.full((4*k,),float(t),device=device))
            second += weight * logits[:,1-first].softmax(-1).double().reshape(k,4,4)
        joint = first_prob[:,first,:,None] * second
        table += 0.5 * (joint if first == 0 else joint.transpose(1,2))
    # The planner's histogram assigns the least significant bit to the first query object.
    bits = (torch.arange(16,device=device)[:,None] >> torch.arange(4,device=device)) & 1
    factors = torch.tensor([8,4,2,1],device=device)
    permuted_ids = (bits[:,orders] * factors).sum(-1).T
    separate = table.flatten(1).gather(1,permuted_ids).reshape(n,24,16).mean(1)
    common = quartet_logits(cond).softmax(-1).double()[:,(bits*factors).sum(-1)]
    for p in (separate, common):
        if not torch.isfinite(p).all() or (p < 0).any() or (p.sum(1)-1).abs().max() > 1e-6:
            raise ValueError('Endpoint probabilities failed normalization')
    return separate.cpu().numpy(), common.cpu().numpy()


def audit(run, parent, baseline, dataset):
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Expected an allocated GPU')
    protocol = read_json(run/'jump_protocol.json')
    if (str(parent),str(baseline),str(dataset)) != tuple(protocol[k] for k in ('parent','baseline','dataset')):
        raise ValueError('Audit panel differs from the training protocol')
    cfg = read_json(parent/'protocol.json')
    files = households(dataset, 'val', cfg)
    refs = [(f,t-1) for f in files for t in cfg['times']]
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    max_error, records = 0.0, []
    for seed in cfg['seeds']:
        archive = read_json(baseline/str(seed)/'flow_val.json.gz')
        metadata = {(r['house'],r['step']):r for r in archive if r['method'] == 'flow_base'}
        for name, source, algo in [('pair_ar',parent,'ar'), ('pair_flow',parent,'flow'),
                                   *((m,run,'flow') for m in TRAIN_METHODS)]:
            model = PairRoutineForecaster(cfg['width'],cfg['history']).to(device).eval()
            model.load_state_dict(load_pt(source/str(seed)/(name+'.pt'))['model'])
            for i in range(0,len(refs),4):
                chunk = refs[i:i+4]
                with torch.inference_mode():
                    cond = condition(model,chunk,cfg,run,device)
                    p, joint = endpoint_probabilities(model,cond,algo,16)
                    if algo == 'flow':
                        coarse, _ = endpoint_probabilities(model,cond,algo,8)
                        max_error = max(max_error,float(np.abs(coarse-p).max()))
                laws = {name:p}
                if name == 'pair_flow_coupled':
                    a = COMMON_JUMP_PROBABILITY
                    laws = {name:(1-a)*p + a*joint, SEPARATE_ONLY:p, COMMON_ONLY:joint}
                for method, probs in laws.items():
                    for (prefix,t), law in zip(chunk,probs):
                        meta = metadata[int(prefix.parent.name),t+1]
                        truth = meta['true_configuration']
                        # Tie-average as in the planner, with a tolerance for quadrature and fp32.
                        best = (law.max() - law) <= 1e-7
                        row = dict(method=method,seed=seed,house=meta['house'],step=t+1,family=meta['family'],
                                   sparse=meta['sparse'],probabilities=law.tolist(),true_configuration=truth,
                                   found4=float(best[truth]/best.sum()),joint_brier=float(1+law@law-2*law[truth]))
                        if meta['family'] == 'linked':
                            modes = [truth,15-truth]
                            row.update(valid_plan=float(best[modes].sum()/best.sum()),mode_mass=float(law[modes].sum()))
                        records.append(row)
    cells = {}
    for label, family, sparse_only in [('linked_redraw_sparse','linked',True),('linked_redraw_all','linked',False),
                                       ('independent_redraw_sparse','independent',True)]:
        cell = {}
        for method in sorted({r['method'] for r in records}):
            rows = [r for r in records if r['method'] == method and r['family'] == family and (r['sparse'] or not sparse_only)]
            houses = sorted({r['house'] for r in rows})
            fields = ('found4','joint_brier','valid_plan','mode_mass') if family == 'linked' else ('found4','joint_brier')
            cell[method] = {k:float(np.mean([np.mean([r[k] for r in rows if r['house']==h]) for h in houses])) for k in fields}
        cells[label] = cell
    write_json(run/'endpoint_laws.json.gz',records)
    write_json(run/'endpoint_audit.json',dict(cells=cells,clock_quadrature_orders=[8,16],
               max_integration_difference=max_error,decision_tie_atol=1e-7))
    print('Completed endpoint audit. Maximum difference between quadrature orders',max_error,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','parent','baseline','dataset'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    audit(args.run.resolve(),args.parent.resolve(),args.baseline.resolve(),args.dataset.resolve())
