#!/usr/bin/env python
"""Official SGM NEP-HEAT, isolated interpreter, fresh training on v2 evidence.

Architecture/featurizers are imported from the pinned SGM repository. Changes:
complete public candidate inventory, 12 public reference coordinates, and
minibatched multi-query BCE. Output sigmoid marginals are validation calibrated
for categorical location prediction; product extension is explicitly labelled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/sgm')]
import numpy as np
import torch
from torch_geometric.data import Batch,Data
from memsearch.models import HEAT,NodeFuseMethod
from latentworld.common import read_json,write_json,digest


def load_split(dataset,manifest,split):
    rows=[]
    for entry in manifest['splits'][split]:
        path=dataset/(entry['prefix']+'.nep.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['nep_hash']: raise ValueError('NEP features changed')
        labels=read_json(dataset/(entry['prefix']+'.labels.json.gz'))
        if digest(labels)!=entry['labels_hash']: raise ValueError('Label file changed')
        for r,y in zip(torch.load(path,map_location='cpu'),labels['steps']):
            assert r['step']==y['time'];r['y']=torch.tensor(y['target_locations']);rows.append(r)
    return rows


def make_batch(rows,shuffle=False):
    graphs=[];indices=[];features=[];labels=[];offset=0
    for row in rows:
        graphs.append(Data(x=row['x'],edge_index=row['edge_index'],edge_attr=row['edge_attr']))
        perm=torch.randperm(8) if shuffle else torch.arange(8)
        indices.append(row['query_index'][:,perm]+offset);features.append(row['query_features'][:,perm])
        labels.append(torch.nn.functional.one_hot(row['y'],8).float()[:,perm]);offset+=len(row['x'])
    return Batch.from_data_list(graphs).cuda(),torch.cat(indices).cuda(),torch.cat(features).cuda(),torch.cat(labels).cuda()


def model_for(row):
    return HEAT(node_features_dim=row['x'].shape[1]-5,edge_features_dim=row['edge_attr'].shape[1]-5,
      node_embedding_dim=64,edge_embedding_dim=32,node_mlp_hidden_layers=[64,64],edge_mlp_hidden_layers=[64,64],
      gnn_hidden_layers=[],output_mlp_hidden_layers=[64,64],node_fuse_method=NodeFuseMethod.AVERAGE,
      # Upstream make_model does not forward cfg.add_self_loops to HEAT;
      # its effective default is False. Match that actual published-code path.
      include_transformer=True,add_self_loops=False,reversed_edges=True).cuda()


@torch.no_grad()
def predict(model,rows):
    model.eval();values=[]
    for i in range(0,len(rows),16):
        d,q,e,y=make_batch(rows[i:i+16]);values.append(model(d,q,e).reshape(-1,4,8).cpu())
    return torch.cat(values)


def calibrate(raw,rows):
    y=torch.stack([r['y'] for r in rows]);logit=torch.logit(raw.clamp(1e-6,1-1e-6))
    best=None
    for kind,base in [('normalized_sigmoid',raw.clamp_min(1e-8).log()),('softmax_logit',logit)]:
        for temperature in (.25,.5,.75,1.,1.5,2.,3.,4.):
            p=(base/temperature).softmax(-1)
            nll=float(-p.gather(-1,y[...,None]).clamp_min(1e-8).log().mean())
            if best is None or nll<best['nll']:
                best={'kind':kind,'temperature':temperature,'nll':nll}
    return best


def probabilities(raw,calibration):
    base=raw.clamp_min(1e-8).log() if calibration['kind']=='normalized_sigmoid' else torch.logit(raw.clamp(1e-6,1-1e-6))
    return (base/calibration['temperature']).softmax(-1)


def main(a):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    cfg=read_json(a.config);manifest=read_json(a.dataset/'manifest.json');a.output.mkdir(parents=True,exist_ok=True)
    def log(x):
        print(json.dumps(x),flush=True)
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
    val=load_split(a.dataset,manifest,'val');model=model_for(val[0])
    if a.mode=='fit':
        if (a.output/'best.pt').exists():raise FileExistsError(a.output/'best.pt')
        train=load_split(a.dataset,manifest,'train');rng=random.Random(a.seed)
        opt=torch.optim.Adam(model.parameters(),lr=cfg['nep_lr']);best=float('inf');stale=0;start=time.monotonic()
        for step in range(1,cfg['prediction_updates']+1):
            model.train();d,q,e,y=make_batch(rng.choices(train,k=cfg['prediction_batch']),shuffle=True)
            p=model(d,q,e).reshape_as(y);loss=torch.nn.functional.binary_cross_entropy(p,y)
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(grad):raise RuntimeError('Nonfinite NEP update')
            opt.step()
            if step==1:log({'stage':'nep_started','seed':a.seed,'loss':float(loss),'parameters':sum(x.numel() for x in model.parameters())})
            if step%cfg['evaluate_every']==0 or step==cfg['prediction_updates']:
                raw=predict(model,val);calibration=calibrate(raw,val);score=calibration['nll']
                log({'update':step,'val_nll':score,'calibration':calibration,'elapsed':time.monotonic()-start})
                torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'update':step,'seed':a.seed},a.output/'last.pt')
                if score<best:
                    best=score;stale=0;torch.save({'model':model.state_dict(),'update':step,'calibration':calibration,'seed':a.seed},a.output/'best.pt')
                else:stale+=1
                if stale>=cfg['early_stop_evaluations']:break
        write_json(a.output/'fit_complete.json',{'test_accessed':False,'seed':a.seed,'steps':step,
          'parameters':sum(x.numel() for x in model.parameters()),'train_scenes':len(manifest['splits']['train']),
          'model':'pinned official memsearch.models.HEAT + public reference features',
          'model_sha256':hashlib.sha256((ROOT/'vendor/sgm/memsearch/models.py').read_bytes()).hexdigest()})
    checkpoint=torch.load(a.output/'best.pt',map_location='cuda');model.load_state_dict(checkpoint['model'])
    split='test' if a.mode=='test' else 'val'
    rows=load_split(a.dataset,manifest,split) if split=='test' else val
    rows=[r for r in rows if r['step'] in cfg['evaluation_times']]
    raw=predict(model,rows);p=probabilities(raw,checkpoint['calibration'])
    write_json(a.output/(split+'_predictions.json.gz'),{'selected_update':checkpoint['update'],
      'calibration':checkpoint['calibration'],'records':[{'scene':r['scene'],'step':r['step'],
        'marginals':v.tolist(),'raw_sigmoid':s.tolist()} for r,v,s in zip(rows,p,raw)]})
    log({'stage':split+'_predictions_complete','contexts':len(rows),'test_accessed':split=='test'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['fit','test'],default='fit')
    main(p.parse_args())
