"""Train the medium-scale LG-VAE readout, then conditional discrete Flow and AR."""
import argparse
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.joint_pair_codec import WindowCodec
from latentworld.joint_task_flow import (MarginalHead, JointCorrection, NativeMarginalHead,
                                         NativeTransitionFlow, joint_objective, public_condition)
from latentworld.native_motion import fit_motion, forecasts
from latentworld.medium_data import (load_pt,save_pt,shards,supervision,priors,public_graphs,
                                    pack,balanced_batches,build_graphs,selection_panel)
from latentworld.medium_scoring import score_samples,selection_value


def log(event, **kw):
    print(json.dumps({'event':event,**kw},allow_nan=False),flush=True)


def checksum(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def setup(cfg,device,checkpoint=None):
    proto = read_json(ROOT/cfg['protocol'])
    model = WindowCodec(proto['base_config'],proto['relations']).to(device)
    state = load_pt(checkpoint or ROOT/cfg['codec'])
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    model.train_topology = False
    cls = NativeMarginalHead if cfg.get('native_transition') else MarginalHead
    head = cls(dim=model.latent_dim+cfg['objects']+cfg['sites']).to(device)
    if checkpoint:
        head.load_state_dict(state['marginal'])
    stats = {k:v.to(device) for k,v in load_pt(ROOT/cfg['normalizer']).items() if torch.is_tensor(v)}
    return model,head,stats,proto


def refs_for(files,cfg):
    return [(f,t-1) for f in files for t in cfg['times']]


def encode_rows(model,rows,stats,device):
    graph = Batch.from_data_list([r['data'] for r in rows]).to(device)
    z,_ = model.encode(graph)
    norm = (z-stats['mean'])/stats['std']
    split = norm.split([len(r['keys']) for r in rows])
    return graph,z,[{k:r[k] for k in ('object_indices','candidate_indices','public_query','site_prior') if k in r} | {'z':v}
                    for r,v in zip(rows,split)]


def supervised_batch(items,refs,q,device,train=False,with_teacher=False):
    rows = []
    for item,(f,t) in zip(items,refs):
        x = dict(item,y=supervision(f)['target'][t])
        if with_teacher:
            x['teacher'] = item['site_prior'] if 'site_prior' in item else priors(f)['dynamic_bayes_product'][t]
        rows.append(x)
    return pack(rows,q,device,supervised=True,teacher=with_teacher,augment=train)


def update(opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in opt.param_groups for p in group['params'] if p.grad is not None]
    if not params or not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(params,1.)):
        raise RuntimeError('Nonfinite update')
    opt.step()


def checkpoint(path,step,best,stale,opt,**state):
    save_pt(path,dict(step=step,best=best,stale=stale,optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                      gpu_rng=torch.cuda.get_rng_state(),**state))


def restore_progress(path,opt,modules):
    if not path.exists():
        return 0,float('inf'),0
    s = load_pt(path)
    for name,module in modules.items():
        module.load_state_dict(s[name])
    opt.load_state_dict(s['optimizer'])
    torch.set_rng_state(s['cpu_rng'])
    torch.cuda.set_rng_state(s['gpu_rng'])
    return s['step'],s['best'],s['stale']


def freeze_cache(model,files,stats,device,out):
    folder = out/'latent'
    stamp = folder/'encoded_with.json'
    frozen = {'memory_sha256':checksum(out/'memory.pt')}
    if stamp.exists() and read_json(stamp)!=frozen:
        raise ValueError('Latent cache and selected memory weights differ')
    if not stamp.exists():
        write_json(stamp,frozen)
    for f in files:
        dest = folder/f.parent.parent.name/f.parent.name/(f.name+'.pt')
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        rows = public_graphs(f)
        items = []
        with torch.no_grad():
            for i in range(0,len(rows),4):
                _,_,chunk = encode_rows(model,rows[i:i+4],stats,device)
                items.extend(dict(item,z=item['z'].cpu()) for item in chunk)
        save_pt(dest,items)


def prepare(files,cfg,device,motion=None):
    model,_,_,proto = setup(cfg,device)
    fingerprint = digest(motion) if motion is not None else None
    for f in files:
        build_graphs(f,proto)
        rows = public_graphs(f)
        dirty = False
        if motion is not None and rows[0].get('motion_fit')!=fingerprint:
            beliefs = forecasts(read_json(f.with_suffix('.public.json.gz')),motion)
            if len(beliefs)!=len(rows) or f.name!='native':
                raise ValueError('Native mobility and graph tape differ')
            for row,belief in zip(rows,beliefs):
                row['site_prior']=belief
            rows[0]['motion_fit']=fingerprint
            dirty=True
        if not hasattr(rows[0]['data'],'base_z'):
            # The topology encoder stays frozen throughout this benchmark.
            with torch.no_grad():
                for i in range(0,len(rows),4):
                    chunk = rows[i:i+4]
                    batch = Batch.from_data_list([r['data'] for r in chunk]).to(device)
                    topo = model.topology_code(batch)
                    for r,v in zip(chunk,topo.split([len(x['keys']) for x in chunk])):
                        r['data'].base_z = v.cpu().clone()
            dirty=True
        if dirty:
            save_pt(f.with_suffix('.graphs.pt'),rows)
    public_graphs.cache_clear()


def fit_memory(cfg,train,val,out,pilot,device):
    dest = out/'memory.pt'
    model,head,stats,_ = setup(cfg,device)
    warm = cfg['pilot_head_updates' if pilot else 'head_updates']
    total = warm+cfg['pilot_encoder_updates' if pilot else 'encoder_updates']
    every = min(cfg['memory_validate_every'],max(1,total//4)) if pilot else cfg['memory_validate_every']
    optimizer = torch.optim.AdamW([{'params':head.parameters(),'lr':cfg['lr']},
        {'params':[ *model.evidence_encoder.parameters(), *model.co_network.parameters() ],'lr':cfg['encoder_lr']}])
    resume = out/'memory_last.pt'
    step,best,stale = restore_progress(resume,optimizer,dict(model=model,marginal=head))
    valrefs = refs_for(val,cfg)
    train_seconds = 0.
    local_updates = 0
    if not (out/'memory_trained.json').exists():
        for step,refs in balanced_batches(train,cfg['memory_batch'],total,cfg['seeds'][0],cfg['steps'],start=step):
            tick = time.monotonic()
            tune = step>warm
            model.evidence_encoder.requires_grad_(tune)
            model.co_network.requires_grad_(tune)
            graph,z,items = encode_rows(model,[public_graphs(f)[t] for f,t in refs],stats,device)
            b = supervised_batch(items,refs,8 if step%2 else 4,device,True,True)
            logits = head(**public_condition(b))
            ce = F.cross_entropy(logits.flatten(0,1),b['y'].flatten())
            kl = F.kl_div(logits.log_softmax(-1).flatten(0,1),b['teacher'].flatten(0,1),reduction='batchmean')
            loss = ce+.5*kl
            if tune:
                loss = loss+model.joint_loss(graph,z)
            update(optimizer,loss)
            train_seconds += time.monotonic()-tick
            local_updates += 1
            if step==1 or step%250==0:
                log('memory_update',step=step,loss=float(loss.detach()))
            if step%every!=0 and step!=total:
                continue
            errors = []
            with torch.no_grad():
                for i in range(0,len(valrefs),4):
                    refs_v = valrefs[i:i+4]
                    _,_,items = encode_rows(model,[public_graphs(f)[t] for f,t in refs_v],stats,device)
                    for q in cfg['query_sizes']:
                        b = supervised_batch(items,refs_v,q,device)
                        errors.append(float(F.cross_entropy(head(**public_condition(b)).flatten(0,1),b['y'].flatten())))
            metric = float(np.mean(errors))
            if metric<best:
                best=metric
                save_pt(dest,dict(model=model.state_dict(),marginal=head.state_dict(),step=step,validation_ce=best))
            checkpoint(resume,step,best,0,optimizer,model=model.state_dict(),marginal=head.state_dict())
            log('memory_validation',step=step,ce=metric)
        write_json(out/'memory_trained.json',dict(step=step,val_ce=best,measured_updates=local_updates,train_seconds_per_1000=1000*train_seconds/max(1,local_updates),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    model,_,stats,_ = setup(cfg,device,dest)
    freeze_cache(model,train+val,stats,device,out)
    from run_joint_location import evaluate
    ref = [public_graphs(f)[t-1] for f in selection_panel(val) for t in cfg['times']]
    metrics = evaluate(model,ref,device)
    write_json(out/'memory_validation.json',dict(sampled_key_diagnostic=metrics,
               contexts=len(ref),checkpoint=checksum(dest),selection='validation next-step CE'))


@lru_cache(maxsize=16)
def latent(out,f):
    return load_pt(out/'latent'/f.parent.parent.name/f.parent.name/(f.name+'.pt'))


@torch.no_grad()
def draws(model,cond,method,n,steps):
    # For a linear MASK path a still-masked coordinate jumps independently with
    # hazard 1-exp(-dt/(1-t)). A revealed coordinate is absorbing. Draw the
    # jump times first, then evaluate only occupied times, grouping ties.
    base0 = model.marginal(**cond)
    outputs = []
    for i in range(0,n,128):
        count = min(128,n-i)
        public = {k:v.expand(count,*v.shape[1:]) for k,v in cond.items()}
        base = base0.expand(count,-1,-1)
        k = base.shape[-1]
        q = base.shape[1]
        x = torch.full_like(public['objects'],k)
        if method=='flow':
            grid = torch.arange(steps,device=x.device)
            cdf = -torch.expm1(-(1/(steps-grid).float()).cumsum(0))
            cdf[-1]=1
            jump = torch.searchsorted(cdf,torch.rand(x.shape,device=x.device))
        elif method=='ar':
            jump = torch.rand(x.shape,device=x.device).argsort(-1)
        else:
            raise ValueError(method)
        for _ in range(q):
            pending = (x==k)
            nxt = jump.masked_fill(~pending,steps+q).min(1).values
            reveal = pending & (jump==nxt[:,None])
            if not reveal.any():
                break
            t = (nxt/(steps if method=='flow' else q)).clamp(max=1)
            logits = model.correct(base,public,x,t)
            x[reveal] = torch.multinomial(logits[reveal].softmax(-1),1).flatten()
        if (x==k).any():
            raise RuntimeError('Incomplete sample')
        outputs.append(x.cpu().numpy())
    return np.concatenate(outputs)


def joint_model(head,cfg,device):
    cls=NativeTransitionFlow if cfg.get('native_transition') else JointCorrection
    return cls(head,dim=48+cfg['objects']+cfg['sites'],sites=cfg['sites'],budget=8).to(device)


@torch.no_grad()
def assess(model,method,refs,cfg,seed,device,out,n):
    results = []
    model.eval()
    with torch.random.fork_rng(devices=[device]):
        for f,t in refs:
            item = latent(out,f)[t]
            for q in cfg['query_sizes']:
                torch.manual_seed(seed+int(f.parent.name)*71+t*137+q)
                cond = pack([item],q,device)
                samples = draws(model,cond,method,n,cfg['sampling_steps'])
                # Open labels only after the public-only samples have been generated.
                truth = np.asarray(supervision(f)['target'][t])[item['public_query'][:q]]
                results.append(dict(scene=int(f.parent.name),family=supervision(f)['family'],arm=f.name,step=t+1,
                                    seed=seed,q=q,**score_samples(samples,truth,cfg['sites'],cfg['budgets'])))
    return results


def fit_joint(method,cfg,train,val,out,seed,pilot,device):
    folder=out/str(seed)
    folder.mkdir(exist_ok=True)
    marker = folder/(method+'_trained.json')
    if marker.exists():
        return
    _,head,_,_ = setup(cfg,device,out/'memory.pt')
    model = joint_model(head,cfg,device)
    opt = torch.optim.AdamW(model.net.parameters(),lr=cfg['lr'])
    resume=folder/(method+'_last.pt')
    start,best,stale=restore_progress(resume,opt,dict(model=model))
    total=cfg['pilot_prediction_updates' if pilot else 'prediction_updates']
    every=min(cfg['joint_validate_every'],max(1,total//2)) if pilot else cfg['joint_validate_every']
    # Fixed family-balanced selection panel. The complete validation split is scored once
    # after selection; test layouts do not exist during checkpoint selection.
    valrefs=refs_for(selection_panel(val),cfg)
    train_seconds=0.
    local_updates=0
    for step,refs in balanced_batches(train,cfg['prediction_batch'],total,seed,cfg['steps'],start=start):
        if stale>=cfg['patience']:
            break
        tick=time.monotonic()
        model.train()
        b=supervised_batch([latent(out,f)[t] for f,t in refs],refs,8 if step%2 else 4,device,True)
        loss=joint_objective(model,b,method)
        update(opt,loss)
        train_seconds+=time.monotonic()-tick
        local_updates+=1
        if step==1 or step%1000==0:
            log('joint_update',method=method,step=step,seed=seed,loss=float(loss.detach()))
        if step%every and step!=total:
            continue
        rec=assess(model,method,valrefs,cfg,seed,device,out,cfg['selection_samples'])
        metric=selection_value(rec)
        if metric<best:
            best=metric
            stale=0
            save_pt(folder/(method+'.pt'),dict(model=model.state_dict(),step=step,score=metric))
        else:
            stale+=1
        checkpoint(resume,step,best,stale,opt,model=model.state_dict())
        log('joint_validation',method=method,step=step,seed=seed,score=metric)
    ck=load_pt(folder/(method+'.pt'))
    model.load_state_dict(ck['model'])
    results=assess(model,method,refs_for(val,cfg),cfg,seed,device,out,cfg['evaluation_samples'])
    write_json(folder/(method+'_val.json.gz'),results)
    write_json(marker,dict(selected=ck['step'],score=best,measured_updates=local_updates,train_seconds_per_1000=1000*train_seconds/max(1,local_updates),peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def main(a):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('GPU Slurm allocation required')
    device=torch.device('cuda:0')
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    cfg=read_json(a.config)
    train_split,val_split=('pilot_train','pilot_val') if a.pilot else ('train','val')
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare':
        train=shards(a.dataset,train_split,cfg)
        motion=None
        if cfg.get('native_transition'):
            motion_path=a.output/'native_motion.json'
            if not motion_path.exists():
                write_json(motion_path,fit_motion(train))
            motion=read_json(motion_path)
        prepare(train+shards(a.dataset,val_split,cfg),cfg,device,motion)
    elif a.stage=='memory':
        fit_memory(cfg,shards(a.dataset,train_split,cfg),shards(a.dataset,val_split,cfg),a.output,a.pilot,device)
    elif a.stage in ('ar','flow'):
        fit_joint(a.stage,cfg,shards(a.dataset,train_split,cfg),shards(a.dataset,val_split,cfg),a.output,a.seed,a.pilot,device)
    else:
        if not (a.output/'selection_locked.json').is_file():
            raise ValueError('Unsealed selection')
        files=shards(a.dataset,'test',cfg)
        if a.stage=='test-cache':
            motion=read_json(a.output/'native_motion.json') if cfg.get('native_transition') else None
            prepare(files,cfg,device,motion)
            model,_,stats,_=setup(cfg,device,a.output/'memory.pt')
            freeze_cache(model,files,stats,device,a.output)
        else:
            method=a.stage.split('-')[1]
            _,head,_,_=setup(cfg,device,a.output/'memory.pt')
            model=joint_model(head,cfg,device)
            model.load_state_dict(load_pt(a.output/str(a.seed)/(method+'.pt'))['model'])
            records=assess(model,method,refs_for(files,cfg),cfg,a.seed,device,a.output,cfg['evaluation_samples'])
            write_json(a.output/str(a.seed)/(method+'_test.json.gz'),records)
    log('complete',stage=a.stage,seed=a.seed,peak_gpu_bytes=torch.cuda.max_memory_allocated())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','memory','flow','ar','test-cache','test-flow','test-ar'))
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=41)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args())
