#!/usr/bin/env python
"""Gated node-memory Teacher -> one-step CFM -> recursive CFM pipeline."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import torch
from latentworld.node_graph_memory import *
from latentworld.node_graph_evaluation import Metrics, evaluate, gate
from latentworld.sgm_graph_snapshot_v21 import make_swap

STOP=False

def request_stop(*_):
    global STOP
    STOP=True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); os.replace(temp,path)


def save(path,obj):
    temp=path.with_suffix('.tmp'); torch.save(obj,temp); os.replace(temp,path)


def seed(value):
    random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)


def rng_state():
    return {'python':random.getstate(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(r):
    random.setstate(r['python']); torch.set_rng_state(r['torch'])
    if r['cuda'] and torch.cuda.is_available(): torch.cuda.set_rng_state_all(r['cuda'])


def log(path,record):
    with path.open('a') as f: f.write(json.dumps(record,allow_nan=False)+'\n')
    print(json.dumps(record,allow_nan=False),flush=True)


def load_data(root):
    traces={}; digests={}; templates=set(); audit={'test_accessed':False,'snapshots':{},'history_fields':{}}
    for split,required in (('train',100),('val',20)):
        paths=sorted((root/split).glob('scene_*.pt'))
        if len(paths)!=required: raise ValueError(f'{split}: expected {required} scenes')
        traces[split]=[]
        for path in paths:
            rows=torch.load(path,map_location='cpu',weights_only=False)
            digests[str(path)]=sha(path)
            if len(rows)!=100 or any(r.get('test_accessed',True) for r in rows): raise ValueError('invalid trace')
            registry=[public_node(n) for n in initial_graph(rows[0]['static_context'])['nodes']]
            previous_step=0
            for row in rows:
                if row['step']!=previous_step+1: raise ValueError('SGM tick alignment requires consecutive steps')
                previous_step=row['step']; registry=extend_registry(registry,row['observation'])
                nodes={n['key']:n for n in row['graph']['nodes']}
                if {n['key'] for n in registry}!=set(nodes): raise ValueError('prefix registry differs from Agent node set')
                for n in registry:
                    if public_node(nodes[n['key']])!=n: raise ValueError('public identity merge mismatch')
                if row.get('augmentation'): raise ValueError('synthetic graph is not a transition target')
                for e in row['graph']['edges']:
                    signature=(nodes[e['source']]['type'],nodes[e['target']]['type'],e['relation'])
                    if split=='train': templates.add(signature)
                    elif signature not in templates: raise ValueError('val relation template absent from train')
                for kind,records,fields in (('node',row['graph']['nodes'],NODE_FIELDS),('edge',row['graph']['edges'],EDGE_FIELDS)):
                    for f in fields:
                        key=kind+'.'+f; vals=[float(n[f]) for n in records if n.get(f) is not None]
                        if vals:
                            v=audit['history_fields'].setdefault(key,{'min':min(vals),'max':max(vals),'support':0})
                            v['min']=min(v['min'],min(vals)); v['max']=max(v['max'],max(vals)); v['support']+=len(vals)
            traces[split].append(rows)
        audit['snapshots'][split]=sum(map(len,traces[split]))
    audit['constant_fields']=[k for k,v in audit['history_fields'].items() if v['min']==v['max']]
    audit['identity_membership_is_side_information']=True
    return traces, sorted({t[2] for t in templates}),sorted(templates),digests,audit


def new_teacher(cfg,relations,templates,device):
    return NodeGraphTeacher(relations,templates,cfg['latent_dim'],cfg['width'],cfg['depth']).to(device)


def train_teacher(model,rows,val_rows,folder,budget,cfg,device,fingerprint,preflight=False):
    folder.mkdir(exist_ok=True); seed(cfg['seed']+(0 if preflight else 1))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    cp=folder/'checkpoint.pt'; start=0; best=-float('inf')
    if cp.exists():
        p=torch.load(cp,map_location='cpu',weights_only=False)
        if p['fingerprint']!=fingerprint: raise ValueError('checkpoint protocol mismatch')
        model.load_state_dict(p['model']); opt.load_state_dict(p['optimizer']); start=p['update']; best=p['best']; restore_rng(p['rng'])
    order=list(range(len(rows))); random.Random(cfg['seed']).shuffle(order)
    for update in range(start,budget):
        model.train(); opt.zero_grad(set_to_none=True); total=0.
        for micro in range(cfg['batch_graphs']):
            row=rows[order[(update*cfg['batch_graphs']+micro)%len(order)]]
            b=GraphBatch(row['graph'],model.relations,model.templates,device)
            loss,_=reconstruction_loss(model,b)
            sw=make_swap(row,seed=cfg['seed']+update*cfg['batch_graphs']+micro)
            if sw:
                sb=GraphBatch(sw['graph'],model.relations,model.templates,device)
                sl,_=reconstruction_loss(model,sb,with_attributes=False)
                loss=loss+.5*(sl+binding_loss(model,b,sb))
            (loss/cfg['batch_graphs']).backward(); total+=float(loss.detach())/cfg['batch_graphs']
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad) or float(grad)==0: raise RuntimeError('non-finite or zero teacher gradient')
        opt.step()
        if update==start or (update+1)%25==0:
            log(folder/'training.jsonl',{'gradient_bearing_updates':update+1,'graphs':(update+1)*cfg['batch_graphs'],'loss':total,'grad_norm':float(grad)})
        interval=250 if preflight else 1000
        if (update+1)%interval==0 or update+1==budget or STOP:
            metrics=evaluate(model,val_rows,device,diagnostics=preflight)
            score=(metrics['normal']['dynamic']['f1']+metrics['normal']['static']['f1'])/2
            varying=[min(v['mae'],10.) for v in metrics['normal']['attributes'].values() if not v['constant']]
            score-=.001*sum(varying)/max(1,len(varying))
            preflight_pass=preflight and gate(metrics,preflight=True)['passed']
            if score>best or preflight_pass:
                best=score; save(folder/'best.pt',{'model':model.state_dict(),'update':update+1,'fingerprint':fingerprint})
            save(cp,{'model':model.state_dict(),'optimizer':opt.state_dict(),'update':update+1,'best':best,'rng':rng_state(),'fingerprint':fingerprint})
            write_json(folder/'progress_validation.json',metrics)
            if STOP: raise SystemExit(75)
            if preflight_pass: break
    p=torch.load(folder/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(p['model']); model.eval()
    return model


def authorize(gate_data,teacher_path,fingerprint):
    if gate_data.get('schema')!=SCHEMA or not gate_data.get('passed') or not gate_data.get('flow_authorized'):
        raise ValueError('Teacher did not pass graph/history gate')
    if gate_data.get('teacher_sha256')!=sha(teacher_path) or gate_data.get('fingerprint')!=fingerprint:
        raise ValueError('Teacher/gate identity mismatch')


@torch.no_grad()
def cache_targets(teacher,traces,folder,device,fingerprint,teacher_path):
    folder.mkdir(exist_ok=True); manifest=folder/'manifest.json'
    signature={'fingerprint':fingerprint,'teacher_sha256':sha(teacher_path),'schema':SCHEMA}
    if manifest.exists() and json.loads(manifest.read_text())!=signature: raise ValueError('latent cache mismatch')
    write_json(manifest,signature)
    caches={}
    for split,scenes in traces.items():
        caches[split]=[]
        for si,rows in enumerate(scenes):
            path=folder/f'{split}_{si:03}.pt'
            if path.exists():
                payload=torch.load(path,map_location='cpu',weights_only=False)
                if payload['signature']!=signature: raise ValueError('cache file provenance mismatch')
                states=payload['states']
            else:
                graphs=[initial_graph(rows[0]['static_context'])]+[r['graph'] for r in rows]
                states=[]
                for g in graphs:
                    state=teacher.encode_graph(GraphBatch(g,teacher.relations,teacher.templates,device))
                    states.append({'registry':state.registry,'z':state.z.cpu()})
                save(path,{'signature':signature,'states':states})
            caches[split].append(states)
    train_z=torch.cat([s['z'] for states in caches['train'] for s in states])
    mean=train_z.mean(0); std=train_z.std(0).clamp_min(1e-3)
    return caches,mean.to(device),std.to(device)


def cached_state(payload,device,mean,std):
    return GraphLatentState(payload['registry'],(payload['z'].to(device)-mean)/std)


def unnormalize(state,mean,std):
    return GraphLatentState(state.registry,state.z*std+mean)


@torch.no_grad()
def evaluate_flow(flow,teacher,traces,caches,mean,std,device,horizon=1):
    acc=Metrics(); changes=[0,0,0]; previous_predictions=None
    for si,rows in enumerate(traces):
        for start in range(0,len(rows),horizon):
            state=cached_state(caches[si][start],device,mean,std)
            # Whole-scene horizon=100 starts only at public initial layout.
            previous_predictions=None
            for index in range(start,min(start+horizon,len(rows))):
                row=rows[index]; state=flow.update(state,row['observation'],1,16)
                b=GraphBatch(row['graph'],teacher.relations,teacher.templates,device)
                if [n['key'] for n in state.registry]!=b.keys: raise ValueError('Flow registry alignment mismatch')
                logits=acc.add(teacher,b,unnormalize(state,mean,std))
                pred={(b.keys[i],b.keys[j],teacher.relations[r]) for i,j,r in torch.nonzero((logits>0)&b.legal).tolist()}
                truth={(e['source'],e['target'],e['relation']) for e in row['graph']['edges']}
                if previous_predictions is not None:
                    pp,pt=previous_predictions; pc=pred^pp; tc=truth^pt
                    for k,v in enumerate((len(pc&tc),len(pc-tc),len(tc-pc))): changes[k]+=v
                previous_predictions=pred,truth
    result=acc.result(); tp,fp,fn=changes
    result['changed_edge_f1']=2*tp/max(1,2*tp+fp+fn); result['changed_edge_support']=tp+fn
    result['horizon']=horizon; result['initialization']='public_layout' if horizon>=100 else 'teacher_at_chunk_start'
    return result


def flow_gate(metrics,teacher_metrics):
    checks={'dynamic_f1':metrics['dynamic']['f1']>=.9,
            'teacher_gap':teacher_metrics['normal']['dynamic']['f1']-metrics['dynamic']['f1']<=.05}
    for key,value in metrics['attributes'].items():
        if value['constant']: continue
        f=key.split('.')[1]
        checks[key]=value['accuracy']>=.95 if f in BOOLS else value['mae']<=(.04 if f=='prob' else 2.)
        checks[key+'.validity']=value['validity_accuracy']>=.99
    return {'passed':all(checks.values()),'checks':checks}


def train_flow(flow,teacher,traces,caches,mean,std,folder,budget,cfg,device,fingerprint,rollout=False):
    folder.mkdir(exist_ok=True); opt=torch.optim.AdamW(flow.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    start=0; cp=folder/'checkpoint.pt'
    if cp.exists():
        p=torch.load(cp,map_location='cpu',weights_only=False)
        if p['fingerprint']!=fingerprint: raise ValueError('Flow checkpoint mismatch')
        flow.load_state_dict(p['model']); opt.load_state_dict(p['optimizer']); start=p['update']; restore_rng(p['rng'])
    pool=[(i,j) for i,rows in enumerate(traces) for j in range(len(rows))]
    random.Random(cfg['seed']).shuffle(pool)
    for update in range(start,budget):
        flow.train(); opt.zero_grad(set_to_none=True); total=0.
        for micro in range(cfg['batch_graphs']):
            si,t=pool[(update*cfg['batch_graphs']+micro)%len(pool)]
            length=(4 if update<budget//2 else 8) if rollout else 1
            end=min(t+length,len(traces[si])); count=end-t
            old=cached_state(caches[si][t],device,mean,std)
            for j in range(t,end):
                row=traces[si][j]; cond=flow.condition(old,row['observation'],1)
                target=cached_state(caches[si][j+1],device,mean,std)
                if cond[0]!=target.registry: raise ValueError('Flow target identity mismatch')
                loss,clean,tau=flow.flow_loss(target.z,cond)
                b=GraphBatch(row['graph'],teacher.relations,teacher.templates,device)
                aux,_=reconstruction_loss(teacher,b,unnormalize(GraphLatentState(cond[0],clean),mean,std))
                loss=loss+.1*tau*tau*aux
                (loss/(count*cfg['batch_graphs'])).backward(); total+=float(loss.detach())/(count*cfg['batch_graphs'])
                if rollout:
                    with torch.no_grad(): old=flow.sample(cond,16)
        grad=torch.nn.utils.clip_grad_norm_(flow.parameters(),1.)
        if not torch.isfinite(grad) or float(grad)==0: raise RuntimeError('invalid Flow gradient')
        opt.step()
        if update==start or (update+1)%25==0: log(folder/'training.jsonl',{'update':update+1,'loss':total,'grad_norm':float(grad),'rollout_training':rollout})
        if (update+1)%250==0 or update+1==budget or STOP:
            save(cp,{'model':flow.state_dict(),'optimizer':opt.state_dict(),'update':update+1,'rng':rng_state(),'fingerprint':fingerprint})
            if STOP: raise SystemExit(75)
    flow.eval(); return flow


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',action='store_true'); args=parser.parse_args()
    signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGUSR1,request_stop)
    cfg=json.loads(args.config.read_text()); torch.set_num_threads(cfg['cpu_threads'])
    if not torch.cuda.is_available(): raise RuntimeError('Production pipeline requires an allocated GPU')
    device='cuda'; seed(cfg['seed']); out=args.output
    if out.exists() and any(out.iterdir()) and not args.resume: raise FileExistsError('refusing to overwrite run')
    out.mkdir(parents=True,exist_ok=True)
    print(json.dumps({'status':'auditing','device':torch.cuda.get_device_name(),'output':str(out)}),flush=True)
    traces,relations,templates,digests,audit=load_data(args.artifacts)
    files=[Path(__file__),Path(__file__).parents[1]/'src/latentworld/node_graph_memory.py',Path(__file__).parents[1]/'src/latentworld/node_graph_evaluation.py',Path(__file__).parents[1]/'src/latentworld/sgm_graph_snapshot_v21.py']
    protocol={'schema':SCHEMA,'config':cfg,'data':digests,'code':{str(f):sha(f) for f in files},'relations':relations,'templates':templates,'test_accessed':False}
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    protocol['fingerprint']=fingerprint
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol: raise ValueError('resume provenance differs')
    write_json(out/'protocol.json',protocol); write_json(out/'dataset_audit.json',audit)
    all_train=[r for rows in traces['train'] for r in rows]; all_val=[r for rows in traces['val'] for r in rows]
    small=[]
    for rows in traces['train'][:8]:
        row=next((r for r in rows[len(rows)//2:] if make_swap(r,seed=41)),None)
        if row is None: raise ValueError('missing preflight pair support')
        small.append(row)
    if not (out/'preflight_gate.json').exists():
        teacher=train_teacher(new_teacher(cfg,relations,templates,device),small,small,out/'preflight',cfg['preflight_updates'],cfg,device,fingerprint,True)
        metrics=evaluate(teacher,small,device); result=gate(metrics,preflight=True)
        write_json(out/'preflight_validation.json',metrics); write_json(out/'preflight_gate.json',result)
    if not json.loads((out/'preflight_gate.json').read_text())['passed']:
        write_json(out/'status.json',{'stage':'preflight_failed','flow_started':False}); raise SystemExit(2)
    teacher_path=out/'teacher.pt'
    if not (out/'teacher_gate.json').exists():
        seed(cfg['seed']+1)
        teacher=train_teacher(new_teacher(cfg,relations,templates,device),all_train,[r for rows in traces['val'] for r in rows[::5]],out/'teacher',cfg['teacher_updates'],cfg,device,fingerprint)
        metrics=evaluate(teacher,all_val,device); result=gate(metrics)
        save(teacher_path,{'schema':SCHEMA,'model':teacher.state_dict(),'config':cfg,'relations':relations,'templates':templates,'fingerprint':fingerprint})
        result.update(schema=SCHEMA,fingerprint=fingerprint,teacher_sha256=sha(teacher_path))
        write_json(out/'teacher_validation.json',metrics); write_json(out/'teacher_gate.json',result)
    result=json.loads((out/'teacher_gate.json').read_text())
    if not result['passed']:
        write_json(out/'status.json',{'stage':'teacher_gate_failed','flow_started':False}); raise SystemExit(2)
    authorize(result,teacher_path,fingerprint)
    p=torch.load(teacher_path,map_location='cpu',weights_only=False)
    teacher=new_teacher(cfg,relations,templates,device); teacher.load_state_dict(p['model']); teacher.eval(); teacher.requires_grad_(False)
    caches,mean,std=cache_targets(teacher,traces,out/'latent_cache',device,fingerprint,teacher_path)
    seed(cfg['seed']+2)
    flow=NodeGraphFlow(relations,cfg['latent_dim'],cfg['width'],cfg['depth'],8).to(device)
    write_json(out/'status.json',{'stage':'flow_training','flow_started':True,'teacher_sha256':sha(teacher_path)})
    flow=train_flow(flow,teacher,traces['train'],caches['train'],mean,std,out/'flow',cfg['flow_updates'],cfg,device,fingerprint)
    one=evaluate_flow(flow,teacher,traces['val'],caches['val'],mean,std,device,1)
    fg=flow_gate(one,json.loads((out/'teacher_validation.json').read_text()))
    write_json(out/'flow_validation.json',one); write_json(out/'flow_gate.json',fg)
    payload={'schema':SCHEMA,'flow':flow.state_dict(),'teacher_sha256':sha(teacher_path),'config':cfg,'relations':relations,'mean':mean.cpu(),'std':std.cpu(),'fingerprint':fingerprint}
    save(out/'flow.pt',payload)
    if not fg['passed']:
        write_json(out/'status.json',{'stage':'flow_gate_failed','flow_started':True,'rollout_started':False}); raise SystemExit(3)
    flow=train_flow(flow,teacher,traces['train'],caches['train'],mean,std,out/'rollout',cfg['rollout_updates'],cfg,device,fingerprint,True)
    report={str(h):evaluate_flow(flow,teacher,traces['val'],caches['val'],mean,std,device,h) for h in (1,4,16,100)}
    payload['flow']=flow.state_dict(); save(out/'rollout.pt',payload); write_json(out/'rollout_validation.json',report)
    write_json(out/'status.json',{'stage':'complete','flow_started':True,'rollout_started':True,'test_accessed':False})

if __name__=='__main__': main()
