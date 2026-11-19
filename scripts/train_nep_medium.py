"""Official SGM HEAT trained on the same paired contexts and public query sets."""
import argparse
from functools import lru_cache
from pathlib import Path
import os
import time
import numpy as np
import torch
from torch_geometric.data import Data,Batch
from train_joint_nep import model_for, calibrate, probabilities
from latentworld.common import read_json,write_json
from latentworld.medium_data import balanced_batches,shards,supervision,save_pt,selection_panel
from latentworld.medium_scoring import score_samples,product_samples,selection_value


@lru_cache(maxsize=12)
def features(f):
    rows=torch.load(f.with_suffix('.nep.pt'),map_location='cpu')
    queries=read_json(f.with_suffix('.public.json.gz'))['queries']
    for r,q in zip(rows,queries):
        r['q8']=q
    return rows


def batch(refs,q,augment=False):
    graphs,idx,attr,meta=[],[],[],[]
    offset=0
    for f,t in refs:
        r=features(f)[t]
        count=r['query_rows'].shape[1]
        order=torch.randperm(count) if augment else torch.arange(count)
        query=torch.tensor(r['q8'][:q])
        if augment:
            query=query[torch.randperm(q)]
        keys=r['query_rows'].long()[query][:,order]
        idx.append(r['edge_index'].T[keys]+offset)
        attr.append(r['edge_attr'][keys])
        graphs.append(Data(x=r['x'],edge_index=r['edge_index'],edge_attr=r['edge_attr']))
        offset+=len(r['x'])
        meta.append((query,order))
    return (Batch.from_data_list(graphs).cuda(),torch.cat(idx).cuda(),torch.cat(attr).cuda()),meta


def labels(refs,meta):
    return torch.stack([torch.argsort(order)[torch.tensor(supervision(f)['target'][t])[q]] for (f,t),(q,order) in zip(refs,meta)])


@torch.no_grad()
def raw_predictions(model,files,cfg):
    refs=[(f,t-1) for f in files for t in cfg['times']]
    batches=[]
    model.eval()
    # NEP scores one object independently. Q4 is exactly the first half of Q8.
    for i in range(0,len(refs),16):
        chunk=refs[i:i+16]
        args,_=batch(chunk,8)
        batches.append(model(*args).reshape(len(chunk),8,cfg['sites']).cpu())
    return refs,torch.cat(batches)


def score(raw,refs,cal,cfg,seed,n):
    p=probabilities(raw,cal).numpy()
    records=[]
    for i,(f,t) in enumerate(refs):
        for q in cfg['query_sizes']:
            rng=np.random.default_rng([seed,int(f.parent.name),t,q])
            predicted=product_samples(p[i,:q],n,rng)
            label=supervision(f)
            truth=np.asarray(label['target'][t])[features(f)[t]['q8'][:q]]
            records.append(dict(scene=int(f.parent.name),step=t+1,arm=f.name,family=label['family'],seed=seed,q=q,
                                **score_samples(predicted,truth,cfg['sites'],cfg['budgets'])))
    return records


def run(a):
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    cfg=read_json(a.config)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    out=a.output/str(a.seed)
    out.mkdir(parents=True,exist_ok=True)
    if a.test and not (a.output/'selection_locked.json').exists():
        raise ValueError('Unsealed test')
    split='test' if a.test else ('pilot_val' if a.pilot else 'val')
    val=shards(a.dataset,split,cfg)
    dest=out/'nep.pt'
    marker=out/'nep_trained.json'
    model=model_for(features(val[0])[0])
    local_updates,train_seconds=0,0.
    if not a.test and not marker.exists():
        train=shards(a.dataset,'pilot_train' if a.pilot else 'train',cfg)
        opt=torch.optim.Adam(model.parameters(),lr=cfg['nep_lr'])
        best,stale,start=float('inf'),0,0
        resume=out/'nep_last.pt'
        if resume.exists():
            ck=torch.load(resume,map_location='cpu')
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['opt'])
            torch.set_rng_state(ck['cpu'])
            torch.cuda.set_rng_state(ck['gpu'])
            start,stale,best=ck['step'],ck['stale'],ck['best']
        total=cfg['pilot_prediction_updates' if a.pilot else 'prediction_updates']
        every=min(cfg['joint_validate_every'],max(1,total//2)) if a.pilot else cfg['joint_validate_every']
        for step,refs in balanced_batches(train,cfg['prediction_batch'],total,a.seed,cfg['steps'],start=start):
            if stale>=cfg['patience']:
                break
            tick=time.monotonic()
            model.train()
            q=8 if step%2 else 4
            args,meta=batch(refs,q,True)
            y=labels(refs,meta).cuda()
            prob=model(*args).reshape(len(refs),q,cfg['sites'])
            loss=torch.nn.functional.binary_cross_entropy(prob,torch.nn.functional.one_hot(y,cfg['sites']).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1.)):
                raise RuntimeError('Invalid NEP update')
            opt.step()
            local_updates+=1
            train_seconds+=time.monotonic()-tick
            if step==1 or step%1000==0:
                print('NEP',step,float(loss.detach()),flush=True)
            if step%every and step!=total:
                continue
            ref,raw=raw_predictions(model,selection_panel(val),cfg)
            truth=[{'y':torch.tensor(supervision(f)['target'][t])[features(f)[t]['q8']]} for f,t in ref]
            cal=calibrate(raw,truth)
            metric=selection_value(score(raw,ref,cal,cfg,a.seed,cfg['selection_samples']))
            if metric<best:
                best,stale=metric,0
                save_pt(dest,dict(model=model.state_dict(),calibration=cal,score=best,step=step))
            else:
                stale+=1
            save_pt(resume,dict(model=model.state_dict(),opt=opt.state_dict(),gpu=torch.cuda.get_rng_state(),
                                cpu=torch.get_rng_state(),step=step,stale=stale,best=best))
            print('NEP validation',step,metric,cal,flush=True)
    ck=torch.load(dest,map_location='cpu')
    model.load_state_dict(ck['model'])
    refs,raw=raw_predictions(model,val,cfg)
    write_json(out/('nep_%s.json.gz'%('test' if a.test else 'val')),
               score(raw,refs,ck['calibration'],cfg,a.seed,cfg['evaluation_samples']))
    if not a.test:
        write_json(marker,dict(selected=ck['step'],score=ck['score'],calibration=ck['calibration'],measured_updates=local_updates,train_seconds_per_1000=1000*train_seconds/max(1,local_updates),peak_gpu_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','dataset','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--test',action='store_true')
    p.add_argument('--pilot',action='store_true')
    run(p.parse_args())
