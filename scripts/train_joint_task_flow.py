#!/usr/bin/env python
"""Train a task-aware memory, compare joint generators, then open a fresh confirmation cohort."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import torch
from torch.nn import functional as F

from run_joint_benchmark import (ROOT, WindowCodec, LocationModel, condition_batch, codec_checks,
                                 load_rows, preservation_gate)
from run_joint_location import batch, evaluate, save
from compare_joint_baselines import fit_knn
from joint_task_evaluation import (baseline_records, distributions, envelope, gain, means,
                                   public_forecasts, report, score)
from latentworld.common import digest, read_json, write_json, SGM_PYTHON, worker_environment
from latentworld.joint_task_flow import JointCorrection, MarginalHead, joint_objective, public_condition


def file_hash(p):
    with p.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda:stream.read(2**20),b''):
            h.update(chunk)
        return h.hexdigest()


def restore(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def update(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
    if not params or not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.)) or not torch.isfinite(loss):
        raise RuntimeError('Invalid gradient or loss')
    optimizer.step()


def encode(codec, rows, stats, device):
    graph = batch(rows,device)
    z,_ = codec.encode(graph)
    norm = (z-stats['mean'])/stats['std']
    return graph, z, [dict(r,z=x) for r,x in zip(rows,norm.split([len(r['keys']) for r in rows]))]


@torch.no_grad()
def cache(codec, rows, stats, device):
    result = []
    for i in range(0,len(rows),4):
        _,_,chunk = encode(codec, rows[i:i+4], stats, device)
        for r in chunk:
            result.append({k:r[k] for k in ('object_indices','candidate_indices','scene','step','family','label')}
                          | {'z':r['z'].cpu()})
    return result


def fit_memory(codec, marginal, train, val, stats, cfg, device, out, log):
    rng = random.Random(cfg['seed'])
    codec.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW([{'params':marginal.parameters(),'lr':cfg['lr']},
                                  {'params':list(codec.evidence_encoder.parameters())+list(codec.co_network.parameters()),
                                   'lr':cfg['encoder_lr']}])
    best = float('inf')
    total = cfg['head_updates'] + cfg['encoder_updates']
    for step in range(1,total+1):
        tune = step > cfg['head_updates']
        if step == cfg['head_updates']+1:
            codec.evidence_encoder.requires_grad_(True)
            codec.co_network.requires_grad_(True)
        rows = rng.choices(train,k=cfg['codec_batch'])
        graph,z,items = encode(codec, rows, stats, device)
        b = condition_batch(items,device,augment=True,include_teacher=True)
        logits = marginal(**public_condition(b))
        ce = F.cross_entropy(logits.flatten(0,1),b['y'].flatten())
        kl = F.kl_div(logits.log_softmax(-1).flatten(0,1), b['teacher'].flatten(0,1), reduction='batchmean')
        loss = ce + .5*kl
        if tune:
            loss = loss + codec.joint_loss(graph,z)
        update(optimizer,loss)
        if step==1 or step%250==0:
            log('memory_train',update=step,loss=float(loss.detach()),ce=float(ce.detach()),teacher_kl=float(kl.detach()))
        if step%cfg['memory_validate_every']==0 or step==total:
            total_ce = 0.
            with torch.no_grad():
                for i in range(0,len(val),4):
                    _,_,chunk = encode(codec,val[i:i+4],stats,device)
                    b = condition_batch(chunk,device)
                    logits = marginal(**public_condition(b))
                    total_ce += len(chunk)*F.cross_entropy(logits.flatten(0,1),b['y'].flatten()).item()
            metric = total_ce/len(val)
            log('memory_validation', update=step, true_ce=metric)
            if metric < best:
                best = metric
                save(out/'memory_best.pt',dict(model=codec.state_dict(),marginal=marginal.state_dict(),
                                               true_val_ce=metric,update=step))
    chosen = restore(out/'memory_best.pt',device)
    codec.load_state_dict(chosen['model'])
    marginal.load_state_dict(chosen['marginal'])
    codec.eval().requires_grad_(False)
    marginal.eval().requires_grad_(False)


def train_generator(method, seed, marginal, train, val, reference, cfg, device, out, log):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = JointCorrection(copy.deepcopy(marginal)).to(device)
    opt = torch.optim.AdamW(model.net.parameters(),lr=cfg['lr'])
    top = -float('inf')
    for step in range(1,cfg['prediction_updates']+1):
        model.train()
        rows = rng.choices(train,k=cfg['prediction_batch'])
        b = condition_batch(rows,device,augment=True)
        loss = joint_objective(model,b,method)
        update(opt,loss)
        if step==1 or step%500==0:
            log(method+'_train',seed=seed,update=step,loss=float(loss.detach()))
        if step%cfg['joint_validate_every']==0 or step==cfg['prediction_updates']:
            draws = distributions(model,val,device,method,cfg['selection_samples'],cfg['sampling_steps'],seed)
            metrics = means([score(r,p,v) for r,(p,v) in zip(val,draws)])
            metric = gain(metrics,reference)
            log(method+'_validation',seed=seed,update=step,metrics=metrics,worst_gain=metric)
            if metric>top:
                top=metric
                save(out/f'{method}_{seed}.pt',dict(model=model.state_dict(),update=step,score=metric,metrics=metrics))


def run(args):
    out, data = args.output.resolve(),args.dataset.resolve()
    confirmation = args.confirmation.resolve()
    prior = args.legacy.resolve()
    full = args.full_inspection.resolve()
    if out.exists() or confirmation.exists():
        raise FileExistsError('Output and confirmation directories must be new')
    out.mkdir(parents=True)
    cfg=read_json(args.config)
    original=read_json(prior/'locked_config.json')
    manifest=read_json(data/'manifest.json')
    if manifest['config']!=original or read_json(full/'locked_config.json')!=original or not read_json(data/'audit.json')['passed']:
        raise ValueError('Incompatible benchmark')
    if read_json(full/'dataset_identity.json')['manifest_digest']!=digest(manifest):
        raise ValueError('Wrong full-inspection training cohort')
    cfg={**original,**cfg}
    if [len(manifest['splits'][s]) for s in ('train','val')]!=[cfg['train_scenes'],cfg['val_scenes']]:
        raise ValueError('Invalid training or validation scenes')
    old_seeds = {int(e['prefix'].split('/')[-1]) for entries in manifest['splits'].values() for e in entries}
    if old_seeds & set(range(2300000,2300000+cfg['confirmation_scenes'])):
        raise ValueError('Reused confirmation household')
    write_json(out/'config.json',cfg)
    deps = [Path(__file__),ROOT/'scripts/joint_task_evaluation.py',ROOT/'scripts/compare_joint_baselines.py',
            ROOT/'scripts/run_joint_location.py',ROOT/'scripts/run_joint_benchmark.py',ROOT/'scripts/collect_joint_benchmark.py',
            ROOT/'scripts/train_joint_nep.py',ROOT/'scripts/run_joint_task_flow.slurm',
            *sorted((ROOT/'src/latentworld').glob('*.py'))]
    for src in deps:
        dst=out/'source'/src.relative_to(ROOT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
    sources = {str(p.relative_to(ROOT)):file_hash(p) for p in deps}
    historical = {}
    for directory in (prior,full):
        locked=read_json(directory/'selection_locked.json')['checkpoint_sha256']
        for name,h in locked.items():
            if file_hash(directory/name)!=h:
                raise ValueError(f'Historical checkpoint changed: {directory/name}')
        historical[str(directory)]={**locked,'normalizer.pt':file_hash(directory/'normalizer.pt')}
    def log(stage,**fields):
        entry=dict(stage=stage,**fields)
        print(json.dumps(entry),flush=True)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps(entry)+'\n')
        write_json(out/'status.json',entry)
    device=torch.device('cuda')
    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Single-GPU Slurm allocation required')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    protocol=read_json(ROOT/cfg['codec_protocol'])
    def load_codec(directory):
        m=WindowCodec(protocol['base_config'],protocol['relations']).to(device)
        m.load_state_dict(restore(directory/'codec_best.pt',device)['model'])
        return m.eval().requires_grad_(False)
    original_codec=load_codec(prior)
    full_codec=load_codec(full)
    codec=copy.deepcopy(full_codec)
    stats=restore(full/'normalizer.pt',device)
    legacy_stats=restore(prior/'normalizer.pt',device)
    log('load_train_val',households=[cfg['train_scenes'],cfg['val_scenes']])
    train,val=[load_rows(data,manifest,s,protocol,full_inspection=True) for s in ('train','val')]
    teachers=public_forecasts(data,manifest['splits']['train'],cfg['redraw_probability'])
    for r in train:
        r['teacher']=teachers[r['scene'],r['step']]
    marginal=MarginalHead().to(device)
    log('fit_task_memory')
    fit_memory(codec,marginal,train,val,stats,cfg,device,out,log)
    memory_metrics=evaluate(codec,val,device)
    write_json(out/'memory_validation.json',{'val':memory_metrics,
               'gate':preservation_gate(memory_metrics,codec_checks(codec,val,device)),
               'selection':'true next-step marginal cross entropy'})
    times=cfg['evaluation_times']
    train=cache(codec,train,stats,device)
    val=[r for r in val if r['step'] in times]
    encoded_val=cache(codec,val,stats,device)
    models={}
    for tag,directory in [('legacy_flow',prior),('full_inspection_flow',full)]:
        for seed in cfg['seeds']:
            m=LocationModel(dim=60,width=cfg['flow_width'],layers=cfg['flow_layers'],heads=cfg['flow_heads']).to(device)
            m.load_state_dict(restore(directory/f'dfm_seed{seed}_best.pt',device)['model'])
            models[tag,seed]=m.eval().requires_grad_(False)
    log('validation_baselines')
    x,y,k,knn_scores=fit_knn(data,manifest,prior,restore(prior/'normalizer.pt','cpu'),device,cfg)
    def competitors(directory,man,split,rows,nep,samples):
        old=load_rows(directory,man,split,protocol,times=times)
        public=public_forecasts(directory,man['splits'][split],cfg['redraw_probability'],times)
        return baseline_records(cache(full_codec,rows,stats,device),public,cache(original_codec,old,legacy_stats,device),
                                (x,y,k),models,nep,cfg,device,samples)
    val_nep={s:read_json(prior/f'nep_seed{s}/val_predictions.json.gz') for s in cfg['seeds']}
    base=competitors(data,manifest,'val',val,val_nep,cfg['selection_samples'])
    reference=envelope(base)
    write_json(out/'validation_baselines.json',dict(metrics={n:means(v) for n,v in base.items()},envelope=reference,
                                                     k=k,knn_validation=knn_scores))
    for seed in cfg['seeds']:
        for method in ('flow','ar'):
            train_generator(method,seed,marginal,train,encoded_val,reference,cfg,device,out,log)
    del train,val,encoded_val
    confirm_cfg={**original,'test_scenes':cfg['confirmation_scenes']}
    write_json(out/'confirmation_config.json',confirm_cfg)
    weights=[out/'memory_best.pt']+[out/f'{tag}_{s}.pt' for tag in ('flow','ar') for s in cfg['seeds']]
    write_json(out/'selection_locked.json',dict(checkpoints={p.name:file_hash(p) for p in weights},
         historical=historical,config=digest(cfg),confirmation_config=digest(confirm_cfg),manifest=digest(manifest),
         sources=sources,knn_k=k,knn_archive=file_hash(prior/'latents_train_val.pt'),opened_confirmation=False,
         seeds=cfg['seeds'],confirmation_start=2300000,confirmation_scenes=cfg['confirmation_scenes']))
    log('generate_locked_confirmation',households=cfg['confirmation_scenes'])
    def worker(script,*arguments):
        subprocess.run([SGM_PYTHON,str(ROOT/'scripts'/script),*map(str,arguments)],env=worker_environment(),check=True)
    worker('collect_joint_benchmark.py','--config',out/'confirmation_config.json','--output',confirmation,'--confirmation-only')
    test_manifest=read_json(confirmation/'manifest.json')
    expected=[f'test/{i}' for i in range(2300000,2300000+cfg['confirmation_scenes'])]
    if ([e['prefix'] for e in test_manifest['splits']['test']]!=expected or not read_json(confirmation/'audit.json')['passed']):
        raise ValueError('Invalid confirmation registry')
    nep={}
    for seed in cfg['seeds']:
        dest=out/f'nep_seed{seed}'
        dest.mkdir()
        shutil.copy2(prior/f'nep_seed{seed}/best.pt',dest/'best.pt')
        worker('train_joint_nep.py','--dataset',confirmation,'--output',dest,'--config',out/'confirmation_config.json',
               '--mode','test','--seed',seed)
        nep[seed]=read_json(dest/'test_predictions.json.gz')
    log('confirmation_forecasts')
    test=load_rows(confirmation,test_manifest,'test',protocol,full_inspection=True,times=times)
    rec=competitors(confirmation,test_manifest,'test',test,nep,cfg['evaluation_samples'])
    encoded=cache(codec,test,stats,device)
    for method in ('ar','flow'):
        for seed in cfg['seeds']:
            model=JointCorrection(copy.deepcopy(marginal)).to(device)
            model.load_state_dict(restore(out/f'{method}_{seed}.pt',device)['model'])
            draws=distributions(model,encoded,device,method,cfg['evaluation_samples'],cfg['sampling_steps'],seed)
            rec[method].extend(dict(score(r,p,v),seed=seed) for r,(p,v) in zip(encoded,draws))
    write_json(out/'confirmation_records.json.gz',rec)
    result=report(rec,cfg['seeds'],cfg['confirmation_scenes'],times)
    write_json(out/'comparison_summary.json',result)
    lines=['# Joint location forecasting on 200 fresh households','',
           '| Method | Object accuracy | Joint Brier ↓ | Expected B=4 coverage | Realized B=4 |',
           '|---|---:|---:|---:|---:|']
    for name,group in result['methods'].items():
        m=group['mean']
        lines.append(f"| {name} | {m['accuracy']:.2%} | {m['joint_brier']:.5f} | {m['expected4']:.2%} | {m['actual4']:.2%} |")
    lines+=['',f"Leads every competitor on all primary point estimates: {result['point_win_all']}.",
            f"All advantages supported by simultaneous 95% lower bounds: {result['supported_win_all']}.",
            'The oracle uses simulator dynamics as an evaluation reference.']
    (out/'comparison_report.md').write_text('\n'.join(lines)+'\n')
    log('complete',point_win_all=result['point_win_all'],supported_win_all=result['supported_win_all'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/joint_task_flow.json')
    parser.add_argument('--dataset',type=Path,default=ROOT.parent/'dataset/joint_nep_300_3204536')
    parser.add_argument('--legacy',type=Path,default=ROOT/'runs/joint_nep_300_3204536')
    parser.add_argument('--full-inspection',type=Path,default=ROOT/'runs/full_inspection_3204536')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--confirmation',type=Path,required=True)
    run(parser.parse_args())
