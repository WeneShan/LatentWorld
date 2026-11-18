#!/usr/bin/env python
"""Versioned, fail-closed SGM data -> memory fidelity -> discrete location Flow."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'.deps/lg_vae'),str(ROOT/'.deps/discrete_flow')]
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from latentworld.common import read_json,write_json,SGM_PYTHON,worker_environment,digest
from latentworld.joint_evidence import gate
from latentworld.joint_codec import JointEvidenceCodec,tensorize_joint
from latentworld.lg_vae_sgm import GraphMetrics,targets
from latentworld.joint_discrete_flow import LocationModel,loss as flow_loss,sample as flow_sample


def align_foreign(z, foreign_types, target_types):
    # One-to-one within each public node type where possible; do not replace
    # every furniture/object by the same node (that would be collapse, not swap).
    used={}; indices=[]
    for kind in target_types.tolist():
        pool=(foreign_types==kind).nonzero().flatten()
        if not len(pool): raise ValueError('Foreign scene lacks a required node role')
        offset=used.get(kind,0); indices.append(pool[offset%len(pool)])
        used[kind]=offset+1
    return z[torch.stack(indices)]


def batch(rows,device): return Batch.from_data_list([x['data'] for x in rows]).to(device)
def save(path,value):
    tmp=path.with_suffix('.tmp'); torch.save(value,tmp); tmp.replace(path)


@torch.no_grad()
def evaluate(codec,rows,device,intervention=None):
    codec.eval(); gm=GraphMetrics(); errors=[]; ces=[]; last=[]; coerr=[]; known=[]; ages=[]; whole=[]
    foreign={}; count_targets=[]; co_targets=[]
    for row in rows:
        d=batch([row],device); z,_=codec.encode(d)
        if intervention=='zero': z=torch.zeros_like(z)
        elif intervention=='foreign':
            # Match public node roles; hold queries and labels fixed.
            if row['scene'] not in foreign:
                other=next(x for x in reversed(rows) if x['scene']!=row['scene'])
                od=batch([other],device); oz,_=codec.encode(od)
                foreign[row['scene']]=(oz,od.x[:,0])
            oz,types=foreign[row['scene']]
            z=align_foreign(oz,types,d.x[:,0])
        logits,node_logits,_,_=codec.decode(z,d.batch,d.q)
        before=gm.exact; gm.add(logits[0].argmax(-1),targets(d)[0],node_logits.argmax(-1),d.x[:,0].long())
        keep=d.history_valid; src,tgt=d.edge_index[:,keep]
        pred=codec.attributes(z,d.batch,src,tgt,d.edge_labels[keep]); y=d.history[keep]
        er=(pred[:,:3].expm1()-y[:,:3].expm1()).abs(); la=(pred[:,3]>=0)==(y[:,3]>.5)
        count_targets.append(y[:,:3].expm1().cpu()); errors.append(er.cpu()); last.append(la.cpu()); ces.append((pred[:,:3]-y[:,:3]).abs().cpu())
        cp=codec.co_head(z,d.batch,d.co_index); cy=d.co_values
        ce=(cp[:,:5].expm1()-cy[:,:5].expm1()).abs(); ck=(cp[:,5]>=0)==(cy[:,5]>.5)
        co_targets.append(cy[:,:4].expm1().cpu()); coerr.append(ce[:,:4].cpu()); known.append(ck.cpu()); ages.append(ce[cy[:,5]>.5,4].cpu())
        whole.append(gm.exact>before and bool((er<=1).all() and la.all() and (ce[:,:4]<=1).all() and ck.all() and (ce[cy[:,5]>.5,4]<=1).all()))
    e=torch.cat(errors); c=torch.cat(coerr); a=torch.cat(ages); k=torch.cat(known)
    metric={'structure':gm.result(),'edge_tolerance':(e<=1).float().mean(0).tolist(),
       'edge_mae':e.mean(0).tolist(),'last_accuracy':torch.cat(last).float().mean().item(),
       'co_tolerance':(c<=1).float().mean(0).tolist(),'co_mae':c.mean(0).tolist(),
       'co_age_tolerance':(a<=1).float().mean().item(),'co_age_mae':a.mean().item(),
       'co_known_accuracy':k.float().mean().item(),'whole_memory_accuracy':sum(whole)/len(whole)}
    metric['score']=sum(metric['edge_mae'])/3+sum(metric['co_mae'])/4+metric['co_age_mae']+1-metric['structure']['whole_graph_accuracy']+1-metric['last_accuracy']
    metric['positive_count_tolerance']={}
    for name,truth,err in [('edge',torch.cat(count_targets)[:,:2],e[:,:2]),('co',torch.cat(co_targets),c)]:
        present=truth>.5
        metric['positive_count_tolerance'][name]=float((err[present]<=1).float().mean()) if present.any() else None
    metric['count_bins']={} 
    for name,truth,err in [('edge',torch.cat(count_targets)[:,:2],e[:,:2]),('co',torch.cat(co_targets),c)]:
        metric['count_bins'][name]={}
        for lo,hi in [(0,0),(1,1),(2,5),(6,10),(11,1000000)]:
            pick=(truth>=lo-.001)&(truth<=hi+.001)
            metric['count_bins'][name][f'{lo}-{hi}']={'n':int(pick.sum()),
                'mae':float(err[pick].mean()) if pick.any() else None,
                'within_one':float((err[pick]<=1).float().mean()) if pick.any() else None}
    # Values above are per-field; no absent-edge majority can inflate F1.
    return metric


@torch.no_grad()
def probes(codec,groups,device):
    co_ok=[]; count_ok=[]; collisions=[]; perm=True; roundtrip=True; examples=[]
    for group in groups:
        results={}
        for name,row in group.items():
            d=batch([row],device); z,_=codec.encode(d)
            buffer=io.BytesIO(); torch.save((z.cpu(),d.q.cpu()),buffer); buffer.seek(0)
            zz,qq=torch.load(buffer,weights_only=False); roundtrip &= torch.equal(zz,z.cpu())
            z=zz.to(device); q=qq.to(device)
            cp=codec.co_head(z,d.batch,d.co_index)
            ids=d.co_index; loc0=0
            # First public candidate is the inspected location in paired probes.
            co_correct=bool(((cp[:,:4].expm1()-d.co_values[:,:4].expm1()).abs()<=1).all())
            src,tgt=d.edge_index[:,d.history_valid]
            ep=codec.attributes(z,d.batch,src,tgt,d.edge_labels[d.history_valid])
            ey=d.history[d.history_valid]
            count_correct=bool(((ep[:,:2].expm1()-ey[:,:2].expm1()).abs()<=1).all())
            results[name]=(co_correct,count_correct,z,cp[:,:4].expm1())
            # Decoder row permutation, not spectrum re-encoding.
            p=torch.randperm(len(z),device=device); inv=torch.argsort(p)
            zp=z[p]; b=d.batch[p]
            alt=codec.co_head(zp,b,inv[d.co_index])
            perm &= torch.allclose(alt,cp,atol=2e-5,rtol=2e-5)
            scores,nt,_,_=codec.decode(z,d.batch,q)
            ps,pn,_,_=codec.decode(zp,b,q)
            perm &= torch.allclose(ps[0][inv][:,inv],scores[0],atol=2e-4,rtol=2e-4)
            examples.append({'scene':row['scene'],'case':name,'co_prediction':cp[:,:4].expm1().cpu().tolist(),
                             'co_target':d.co_values[:,:4].expm1().cpu().tolist(),
                             'edge_prediction':ep[:,:2].expm1().cpu().tolist(),
                             'edge_target':ey[:,:2].expm1().cpu().tolist()})
        co_ok.append(results['co_a'][0] and results['co_b'][0] and float((results['co_a'][3]-results['co_b'][3]).abs().max())>2.)
        count_ok.append(results['one'][1] and results['ten'][1])
        collisions.append(float((results['co_a'][2]-results['co_b'][2]).abs().max()))
    return {'co_pairs_both_correct':sum(co_ok)/len(co_ok),'count_pairs_both_correct':sum(count_ok)/len(count_ok),
            'paired_latent_max_difference':collisions,'permutation_pass':bool(perm),
            'roundtrip_pass':bool(roundtrip),'examples':examples}


def flow_batch(rows,device):
    n=max(len(r['z']) for r in rows); m=torch.zeros(len(rows),n,48,device=device)
    mask=torch.zeros(len(rows),n,device=device,dtype=torch.bool)
    for i,r in enumerate(rows): m[i,:len(r['z'])]=r['z'].to(device); mask[i,:len(r['z'])]=True
    return {'memory':m,'mask':mask,'objects':torch.tensor([r['object_indices'] for r in rows],device=device),
       'candidates':torch.tensor([r['candidate_indices'] for r in rows],device=device),
       'y':torch.tensor([r['label']['target_locations'] for r in rows],device=device)}


@torch.no_grad()
def joint_report(model,rows,cfg,device):
    model.eval(); records=[]
    # Fixed stratified time/scene subset for expensive 2048 x 64-step estimation.
    selected=[r for r in rows if r['step'] in (1,10,20,40)]
    if not selected: selected=rows
    for row in selected:
        hist=torch.zeros(16,device=device)
        for start in range(0,cfg['evaluation_samples'],128):
            b=flow_batch([row]*min(128,cfg['evaluation_samples']-start),device)
            x=flow_sample(model,b,cfg['sampling_steps']); hist+=torch.bincount(x[:,0]*4+x[:,1],minlength=16)
        p=hist/hist.sum(); oracle=torch.tensor(row['label']['oracle_joint'],device=device)
        marg=torch.stack([p.reshape(4,4).sum(1),p.reshape(4,4).sum(0)])
        y=torch.tensor(row['label']['target_locations'],device=device)
        records.append({'scene':row['scene'],'step':row['step'],'joint':p.cpu().tolist(),
                        'oracle':oracle.cpu().tolist(),'tv':float((p-oracle).abs().sum()/2),
                        'invalid_mass':float(p[oracle==0].sum()),
                        'marginal_accuracy':float((marg.argmax(-1)==y).float().mean()),
                        'brier':float((marg-F.one_hot(y,4)).square().sum(-1).mean()),
                        'marginal_nll':float(-marg[torch.arange(2),y].clamp_min(1e-8).log().mean()),
                        'mode_coverage':float(((p>0)&(oracle>0)).sum()/(oracle>0).sum())})
    return {'contexts':len(records),'samples_per_context':cfg['evaluation_samples'],
            'mean':{k:sum(r[k] for r in records)/len(records) for k in ('tv','invalid_mass','marginal_accuracy','brier','marginal_nll','mode_coverage')},'records':records,
            'oracle_scope':'full observed-history posterior; compression may discard information',
            'monte_carlo_max_bin_se':.5/cfg['evaluation_samples']**.5}


def main(a):
    cfg=read_json(a.config)
    if a.smoke: cfg.update(codec_updates=2,probe_updates=2,flow_updates=2,evaluate_every=1,evaluation_samples=8)
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.mkdir(parents=True); a.owns_output=True; start=time.monotonic()
    def log(v):
        v=dict(v,elapsed=round(time.monotonic()-start,2)); print(json.dumps(v),flush=True)
        with (a.output/'progress.jsonl').open('a') as f: f.write(json.dumps(v)+'\n')
    def status(stage,**kw): write_json(a.output/'status.json',dict(stage=stage,flow_started=stage.startswith('dfm'),**kw))
    def deadline():
        if time.monotonic()-start>a.max_seconds: raise TimeoutError('Bounded experiment time exhausted')
    status('collecting')
    if not a.dataset.exists():
        cmd=[SGM_PYTHON,str(ROOT/'scripts/collect_joint_location.py'),'--config',str(a.config),'--output',str(a.dataset)]
        if a.smoke: cmd+=['--smoke']
        subprocess.run(cmd,env=worker_environment(),check=True)
    manifest=read_json(a.dataset/'manifest.json')
    if manifest.get('test_accessed') is not False or not read_json(a.dataset/'audit.json')['passed']:
        raise ValueError('Unverified data')
    device=torch.device(a.device); torch.set_num_threads(1); torch.manual_seed(cfg['seed']); rng=random.Random(cfg['seed'])
    if device.type=='cuda' and not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('GPU allocation required')
    original=ROOT/cfg['checkpoint']; ck=torch.load(original,map_location='cpu',weights_only=False)
    protocol=ck['protocol']; base_cfg=protocol['base_config']; relations=protocol['relations']
    codec=JointEvidenceCodec(base_cfg,relations).to(device)
    missing,extra=codec.load_state_dict(ck['model'],strict=False)
    if extra or any(not x.startswith(('co_network.','co_head.')) for x in missing): raise ValueError((missing,extra))
    write_json(a.output/'protocol.json',{'config':cfg,'source_checkpoint':str(original),
        'source_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'test_accessed':False,
        'base_config':base_cfg,'relations':relations,'slurm_job_id':os.getenv('SLURM_JOB_ID'),
        'slurm_step_id':os.getenv('SLURM_STEP_ID'),'memory':'N x 48 plus public registry and q',
        'co_outcome_order':['neither','only_B','only_A','both'],
        'checkpoint_policy':'val-selected; probe cases are gates, not optimization samples',
        'training_budget':'gradient-bearing optimizer updates',
        'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'src/latentworld/joint_codec.py',ROOT/'src/latentworld/joint_evidence.py',ROOT/'src/latentworld/joint_discrete_flow.py']}})
    rows={}; cache={}
    for split in ('train','val'):
        rows[split]=[]
        for ent in manifest['splits'][split]:
            pub=read_json(a.dataset/(ent['prefix']+'.public.json.gz')); labels=read_json(a.dataset/(ent['prefix']+'.labels.json.gz'))
            if digest(pub)!=ent['public_hash'] or digest(labels)!=ent['labels_hash']: raise ValueError('Data changed')
            memory_file=a.dataset/(ent['prefix']+'.memory.pt')
            if 'memory_hash' in ent and hashlib.sha256(memory_file.read_bytes()).hexdigest()!=ent['memory_hash']:
                raise ValueError('Memory artifact changed')
            memory=torch.load(memory_file,weights_only=False)
            if len(memory)!=len(labels['steps']): raise ValueError('Unequal memory/label sequence lengths')
            for row,label in zip(memory,labels['steps']):
                if row['step']!=label['time']: raise ValueError('Label time mismatch')
                r=tensorize_joint(row,relations,base_cfg,cache); r['label']=label; rows[split].append(r)
    groups=[]
    for name in manifest['probes']:
        raw=torch.load(a.dataset/name,weights_only=False)
        groups.append({k:tensorize_joint(v['row'],relations,base_cfg,cache) for k,v in raw.items()})
    for r in rows['train']+rows['val']+[x for g in groups for x in g.values()]:
        with torch.no_grad(): r['data'].base_z=codec.topology_code(batch([r],device)).cpu()
    log({'stage':'prepared','train':len(rows['train']),'val':len(rows['val'])})
    status('frozen_retest')
    codec.requires_grad_(False); codec.co_head.requires_grad_(True)
    opt=torch.optim.AdamW(codec.co_head.parameters(),lr=cfg['lr'])
    # Freeze existing encoder: a trained probe, not a random-head failure claim.
    for step in range(cfg['probe_updates']):
        d=batch(rng.sample(rows['train'],min(8,len(rows['train']))),device)
        with torch.no_grad(): z,_=codec.encode(d)
        loss=codec.co_loss(z,d); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); deadline()
    base=evaluate(codec,rows['val'],device); bp=probes(codec,groups,device)
    write_json(a.output/'baseline.json',{'metrics':base,'probes':bp,'gate':gate(base,bp),
             'interpretation':'No co-observation input in old encoder; equal-input pair collisions test identifiability'})
    log({'stage':'frozen_retest','metrics':base,'gate':gate(base,bp)})
    status('codec_repair')
    codec.co_enabled=True; codec.requires_grad_(True); codec.base.requires_grad_(False)
    codec.train_topology=base['structure']['whole_graph_accuracy']<.95 or base['structure']['dynamic']['f1']<.99
    codec.base.requires_grad_(codec.train_topology)
    opt=torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad],lr=cfg['lr'])
    best=float('inf')
    for step in range(1,cfg['codec_updates']+1):
        codec.train(); d=batch(rng.sample(rows['train'],min(cfg['batch_graphs'],len(rows['train']))),device)
        loss=codec.joint_loss(d); opt.zero_grad(set_to_none=True); loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(codec.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(grad): raise RuntimeError('Nonfinite codec optimization')
        opt.step(); deadline()
        if step==1 or step%100==0: log({'stage':'codec_train','update':step,'loss':float(loss.detach())})
        if step%cfg['evaluate_every']==0 or step==cfg['codec_updates']:
            metrics=evaluate(codec,rows['val'],device); log({'stage':'codec_val','update':step,'metrics':metrics})
            payload={'model':codec.state_dict(),'update':step,'metrics':metrics,'optimizer':opt.state_dict(),
                     'co_enabled':True,'train_topology':codec.train_topology,'torch_rng':torch.get_rng_state(),'sampler_rng':rng.getstate()}
            save(a.output/'codec_last.pt',payload)
            if metrics['score']<best:
                best=metrics['score']; save(a.output/'codec_best.pt',payload)
    selected=torch.load(a.output/'codec_best.pt',map_location=device,weights_only=False)
    codec.load_state_dict(selected['model']); codec.eval().requires_grad_(False)
    final=evaluate(codec,rows['val'],device); pp=probes(codec,groups,device); decision=gate(final,pp)
    write_json(a.output/'preservation.json',{'selected_update':selected['update'],'val':final,
         'train':evaluate(codec,rows['train'],device),'probes':pp,'gate':decision,
         'zero':evaluate(codec,rows['val'],device,'zero'),'foreign':evaluate(codec,rows['val'],device,'foreign')})
    status('codec_complete',gate=decision); log({'stage':'codec_complete','gate':decision})
    if not decision['passed']:
        status('stopped_at_preservation_gate',gate=decision); return
    # The serialized interface contains no graph, attributes, event tape or label.
    archive={}
    for split in ('train','val'):
        archive[split]=[]
        for r in rows[split]:
            with torch.no_grad(): z,_=codec.encode(batch([r],device))
            archive[split].append({k:r[k] for k in ('scene','step','keys','object_indices','candidate_indices')}|{'z':z.cpu(),'q':batch([r],device).q.cpu()})
    save(a.output/'latents_only.pt',archive); archive=torch.load(a.output/'latents_only.pt',weights_only=False)
    for split in archive:
        for r,latent in zip(rows[split],archive[split]): r['z']=latent['z']
    write_json(a.output/'latent_storage.json',{'float_bytes':sum(r['z'].numel()*r['z'].element_size() for split in archive.values() for r in split),
         'file_bytes':(a.output/'latents_only.pt').stat().st_size,'registry_and_serialization_included':True,'q_included':True})
    # This branch is unreachable without every memory gate passing.
    for joint in (False,True):
        name='dfm' if joint else 'independent'; status(name+'_training',gate=decision)
        torch.manual_seed(cfg['seed']); model=LocationModel(width=cfg['flow_width'],layers=cfg['flow_layers'],heads=cfg['flow_heads'],joint=joint).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr']); best=float('inf')
        for step in range(1,cfg['flow_updates']+1):
            model.train(); b=flow_batch(rng.choices(rows['train'],k=cfg['flow_batch']),device)
            loss=flow_loss(model,b)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite Flow loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); deadline()
            if step%cfg['evaluate_every']==0 or step==cfg['flow_updates']:
                model.eval()
                with torch.no_grad(),torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
                    torch.manual_seed(917); v=sum(float(flow_loss(model,flow_batch(rows['val'][i:i+32],device))) for i in range(0,len(rows['val']),32)) / ((len(rows['val'])+31)//32)
                log({'stage':name,'update':step,'val_loss':v})
                if v<best: best=v; save(a.output/(name+'_best.pt'),{'model':model.state_dict(),'update':step,'config':cfg})
        model.load_state_dict(torch.load(a.output/(name+'_best.pt'),map_location=device,weights_only=False)['model'])
        report=joint_report(model,rows['val'],cfg,device)
        quick=dict(cfg,evaluation_samples=min(512,cfg['evaluation_samples']))
        subset=[r for r in rows['val'] if r['step'] in (10,40)][:8] or rows['val'][:2]
        intervention={}
        for mode in ('normal','zero','foreign'):
            altered=[]
            for r in subset:
                rr=dict(r)
                if mode=='zero': rr['z']=torch.zeros_like(r['z'])
                elif mode=='foreign':
                    other=next(x for x in rows['val'] if x['scene']!=r['scene'])
                    oz=other['z']; rr['z']=align_foreign(oz,other['data'].x[:,0],r['data'].x[:,0])
                altered.append(rr)
            intervention[mode]=joint_report(model,altered,quick,device)
        report['interventions']=intervention
        report['parameters']=sum(p.numel() for p in model.parameters())
        write_json(a.output/(name+'_report.json'),report)
    write_json(a.output/'status.json',{'stage':'complete','flow_started':True,'gate':decision,'test_accessed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,default=ROOT/'configs/joint_location_v1.json')
    p.add_argument('--dataset',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--smoke',action='store_true'); p.add_argument('--max-seconds',type=int,default=36000)
    args=p.parse_args()
    try: main(args)
    except Exception as exc:
        if getattr(args,'owns_output',False): write_json(args.output/'failure.json',{'type':type(exc).__name__,'error':str(exc)})
        raise
