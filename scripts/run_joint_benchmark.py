#!/usr/bin/env python
"""Version-locked SGM-derived joint-location comparison, three seeds, sealed test."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'.deps/lg_vae'),str(ROOT/'.deps/discrete_flow')]
import numpy as np
import torch
from latentworld.common import read_json,write_json,digest,SGM_PYTHON,worker_environment
from latentworld.joint_pair_codec import WindowCodec,tensorize_window
from latentworld.joint_discrete_flow import LocationModel,loss as flow_loss,sample as flow_sample
from latentworld.joint_benchmark import WindowEvidence,configurations,report_distribution,product_joint,unbiased_sample_brier
from run_joint_location import batch,evaluate,save


def load_rows(dataset,manifest,split,protocol, *, full_inspection=False, times=None):
    cache={};rows=[]
    for ent in manifest['splits'][split]:
        path=dataset/(ent['prefix']+'.memory.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=ent['memory_hash']:raise ValueError('Memory changed')
        labels=read_json(dataset/(ent['prefix']+'.labels.json.gz'))
        if digest(labels)!=ent['labels_hash']:raise ValueError('Labels changed')
        snapshots = torch.load(path,weights_only=False)
        if len(snapshots) != len(labels['steps']):
            raise ValueError('Incomplete memory trajectory')
        if full_inspection:
            public = read_json(dataset/(ent['prefix']+'.public.json.gz'))
            if digest(public) != ent['public_hash'] or len(public['windows']) != len(snapshots):
                raise ValueError('Public inspection tape mismatch')
            memory = WindowEvidence(public['context'], public['objects'], public['candidates'], full_inspection=True)
        for offset, (raw,label) in enumerate(zip(snapshots,labels['steps'])):
            assert raw['step']==label['time'] and label['target_time']==raw['step']+1
            if full_inspection:
                if raw['scene'] != public['seed'] or raw['step'] != offset + 1:
                    raise ValueError('Inspection tape and snapshot are not aligned')
                events = [public['steps'][i]['observation'] for i in public['windows'][offset]]
                if not memory.window(events):
                    raise ValueError('Duplicate world step')
                if times is not None and raw["step"] not in times:
                    continue
                raw = dict(raw, evidence=memory.snapshot(), co_observation=memory.co_snapshot(),
                           absence_only=memory.absence_only())
            if times is not None and raw["step"] not in times:
                continue
            row=tensorize_window(raw,protocol['relations'],protocol['base_config'],cache)
            # No hidden family/regime/oracle is used by encode or forward.
            # The training objective only needs target positions, not 4096 oracle probabilities per row.
            prediction_label = {'target_locations': label['target_locations']} if split == 'train' else label
            row.update(label=prediction_label,family=labels['family']);rows.append(row)
    return rows


def condition_batch(rows,device,augment=False,include_targets=True,include_teacher=False):
    n=max(len(r['z']) for r in rows);memory=torch.zeros(len(rows),n,60,device=device)
    mask=torch.zeros(len(rows),n,device=device,dtype=torch.bool);objects=[];candidates=[];ys=[];teachers=[]
    for i,r in enumerate(rows):
        z=r['z'].to(device);memory[i,:len(z),:48]=z;mask[i,:len(z)]=True
        # Public registry coordinates, identical to NEP's 12 input channels.
        for j,index in enumerate(r['candidate_indices']):memory[i,index,48+j]=1
        for j,index in enumerate(r['object_indices']):memory[i,index,56+j]=1
        perm=torch.randperm(8).tolist() if augment else list(range(8));inv=np.argsort(perm)
        op=torch.randperm(4).tolist() if augment else list(range(4))
        candidates.append([r['candidate_indices'][j] for j in perm]);objects.append([r['object_indices'][j] for j in op])
        if include_teacher:teachers.append(torch.as_tensor(r["teacher"])[op][:,perm])
        if include_targets:ys.append([int(inv[r['label']['target_locations'][j]]) for j in op])
    result={'memory':memory,'mask':mask,'objects':torch.tensor(objects,device=device),
       'candidates':torch.tensor(candidates,device=device)}
    if include_teacher:result['teacher']=torch.stack(teachers).to(device=device,dtype=memory.dtype)
    if include_targets:result['y']=torch.tensor(ys,device=device)
    return result


@torch.no_grad()
def codec_checks(codec,rows,device):
    codec.eval();permutation=True;roundtrip=True
    for row in rows[:16]:
        d=batch([row],device);z,_=codec.encode(d)
        # Row permutation must not change the decoded evidence.
        order=torch.randperm(len(z),device=device);inv=torch.argsort(order)
        actual=codec.co_head(z,d.batch,d.co_index)
        permuted=codec.co_head(z[order],d.batch[order],inv[d.co_index])
        permutation &= torch.allclose(actual,permuted,atol=2e-4,rtol=2e-4)
        import io
        stream=io.BytesIO();torch.save(z.cpu(),stream);stream.seek(0)
        roundtrip &= torch.equal(z.cpu(),torch.load(stream,weights_only=False))
    return {'permutation':bool(permutation),'serialization':bool(roundtrip)}


def preservation_gate(m,p):
    checks={'whole_graph':m['structure']['whole_graph_accuracy']>=.95,
       'dynamic_f1':m['structure']['dynamic']['f1']>=.99,'edge_counts_age':min(m['edge_tolerance'])>=.95,
       'co_counts':min(m['co_tolerance'])>=.95,'co_age':m['co_age_tolerance']>=.95,
       'edge_last_status':m['last_accuracy']>=.99,'co_known':m['co_known_accuracy']>=.99,
       'positive_counts':all(x is not None and x>=.95 for x in m['positive_count_tolerance'].values()),**p}
    return {'passed':all(checks.values()),'checks':checks}


def summary(records):
    def group(rs):
        keys=['tv','tv_equal_sample_budget','oracle_sample_tv_floor','marginal_accuracy','brier',
              'marginal_nll','joint_exact_top1','joint_brier','joint_brier_unbiased']
        return {'contexts':len(rs),'mean':{k:float(np.mean([r[k] for r in rs])) for k in keys},
          'search':{b:{k:float(np.mean([r['search'][b][k] for r in rs])) for k in
          ('success','expected_success','regret','oracle_optimum')} for b in rs[0]['search']}}
    return {'overall':group(records),'by_family':{f:group([r for r in records if r['family']==f]) for f in sorted({r['family'] for r in records})}}


@torch.no_grad()
def compare_predictions(model,rows,nep,cfg,device):
    model.eval();states=configurations();records={'nep_product':[],'latent_dfm':[]}
    lookup={(r['scene'],r['step']):r for r in nep['records']}
    torch.manual_seed(17301);evaluation_rng=np.random.default_rng(17301)
    for row in rows:
        if row['step'] not in cfg['evaluation_times']:continue
        key=(row['scene'],row['step']);pnep=product_joint(np.asarray(lookup[key]['marginals']),states)
        hist=torch.zeros(len(states),device=device)
        condition=condition_batch([row],device,include_targets=False)
        for first in range(0,cfg['evaluation_samples'],64):
            size=min(64,cfg['evaluation_samples']-first)
            draws={key:value.expand(size,*value.shape[1:]) for key,value in condition.items()}
            x=flow_sample(model,draws,cfg['sampling_steps'])
            index=((x[:,0]*8+x[:,1])*8+x[:,2])*8+x[:,3]
            hist+=torch.bincount(index,minlength=len(states))
        pflow=(hist/hist.sum()).cpu().numpy()
        oracle=np.asarray(row['label']['oracle_joint']);oracle=oracle/oracle.sum()
        oracle_mc=evaluation_rng.multinomial(cfg['evaluation_samples'],oracle)/cfg['evaluation_samples']
        nep_mc=evaluation_rng.multinomial(cfg['evaluation_samples'],pnep)/cfg['evaluation_samples']
        for name,distribution in [('nep_product',pnep),('latent_dfm',pflow)]:
            result=report_distribution(distribution,row['label']['oracle_joint'],row['label']['target_locations'],states,8,cfg['search_budgets'])
            truth_index=int(np.flatnonzero(np.all(states==row['label']['target_locations'],axis=1))[0])
            result['joint_brier_unbiased']=result['joint_brier'] if name=='nep_product' else unbiased_sample_brier(hist.cpu().numpy(),truth_index)
            estimate=nep_mc if name=='nep_product' else pflow
            result['tv_equal_sample_budget']=float(np.abs(estimate-oracle).sum()/2)
            result['oracle_sample_tv_floor']=float(np.abs(oracle_mc-oracle).sum()/2)
            result.update(scene=row['scene'],step=row['step'],family=row['family']);records[name].append(result)
    return {name:{**summary(values),'records':values} for name,values in records.items()}


def paired_bootstrap(reports):
    # Cluster by held-out household; retain all times and model seeds together.
    values={}
    for report in reports:
        for n,f in zip(report['nep_product']['records'],report['latent_dfm']['records']):
            assert (n['scene'],n['step'])==(f['scene'],f['step'])
            row=values.setdefault(n['scene'],[])
            row.append([f['joint_brier_unbiased']-n['joint_brier_unbiased'],f['marginal_accuracy']-n['marginal_accuracy']]+
                [f['search'][b]['expected_success']-n['search'][b]['expected_success'] for b in ('2','3','4')])
    x=np.asarray([np.mean(v,axis=0) for v in values.values()]);rng=np.random.default_rng(31)
    boot=np.asarray([x[rng.integers(len(x),size=len(x))].mean(0) for _ in range(2000)])
    names=['unbiased_joint_Brier_delta_lower_better','accuracy_delta_higher_better','search2_delta','search3_delta','search4_delta']
    return {name:{'mean':float(x[:,i].mean()),'ci95':np.quantile(boot[:,i],[.025,.975]).tolist()} for i,name in enumerate(names)}


def markdown_report(reports,intervals):
    lines=['# Joint location comparison: held-out test', '',
      'SGM controlled extension; all seeds included. NEP-product denotes the explicitly added marginal-product joint distribution.',
      '', '| Method | Marginal accuracy | Joint Brier (lower better) | Search B=2 success | B=3 | B=4 |',
      '|---|---:|---:|---:|---:|---:|']
    for method in ('nep_product','latent_dfm'):
        groups=[r[method]['overall'] for r in reports]
        acc=np.mean([g['mean']['marginal_accuracy'] for g in groups])
        score=np.mean([g['mean']['joint_brier_unbiased'] for g in groups])
        search=[np.mean([g['search'][str(b)]['success'] for g in groups]) for b in (2,3,4)]
        lines.append(f'| {method} | {acc:.2%} | {score:.6f} | '+ ' | '.join(f'{s:.2%}' for s in search)+' |')
    lines += ['', '| Family | Method | Joint Brier | B=3 expected success |', '|---|---|---:|---:|']
    for family in reports[0]['nep_product']['by_family']:
        for method in ('nep_product','latent_dfm'):
            gs=[r[method]['by_family'][family] for r in reports]
            score=np.mean([g['mean']['joint_brier_unbiased'] for g in gs]);success=np.mean([g['search']['3']['expected_success'] for g in gs])
            lines.append(f'| {family} | {method} | {score:.6f} | {success:.2%} |')
    lines += ['', 'Paired differences are LatentWorld minus NEP, with household-cluster bootstrap 95% intervals:', '']
    for metric,x in intervals.items():lines.append(f"- {metric}: {x['mean']:.6f} [{x['ci95'][0]:.6f}, {x['ci95'][1]:.6f}]")
    lines += ['', 'Actual and posterior-expected search success are distinct metrics. Search is nonadaptive.',
      'Raw 4096-state empirical TV is sampling-biased; see equal-sample and oracle-floor diagnostics in JSON.',
      'This is an end-to-end system comparison; memory summaries and predictor architectures both differ.',
      'The explicit observation graph is still updated by program and re-encoded; Flow generates locations, not memory updates.','']
    return '\n'.join(lines)


def main(a):
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);a.owns_output=True;cfg=read_json(a.config);start=time.monotonic()
    if a.smoke:
        cfg.pop('extend_dataset',None)
        cfg.update(train_scenes=4,val_scenes=4,test_scenes=4,steps=3,seeds=[41],codec_updates=2,
          codec_eval_every=1,prediction_updates=2,evaluate_every=1,codec_validation_scenes=4,
          codec_validation_stride=1,evaluation_times=[1,3],evaluation_samples=16,early_stop_evaluations=2)
        if cfg.get('flow_start_policy') == 'after_codec_training':
            cfg['collection_seed_offset']=5000000
    flow_policy=cfg.get('flow_start_policy','require_preservation')
    if flow_policy not in ('require_preservation','after_codec_training'):
        raise ValueError(f'Unknown Flow start policy {flow_policy}')
    cfg_path=a.output/'locked_config.json';write_json(cfg_path,cfg)
    sources=[Path(__file__),ROOT/'scripts/collect_joint_benchmark.py',ROOT/'scripts/train_joint_nep.py',
      ROOT/'src/latentworld/joint_benchmark.py',ROOT/'src/latentworld/joint_pair_codec.py',ROOT/'src/latentworld/joint_discrete_flow.py',
      ROOT/'scripts/run_joint_location.py',ROOT/'scripts/extract_sgm_agent_memory.py',ROOT/'src/latentworld/sgm_worker.py',
      ROOT/'src/latentworld/joint_codec.py',ROOT/'src/latentworld/bayesian_evidence.py',ROOT/'src/latentworld/lg_evidence.py',
      ROOT/'src/latentworld/lg_vae_sgm.py',ROOT/'src/latentworld/relation_evidence.py',ROOT/'src/latentworld/common.py',
      ROOT/'vendor/sgm/memsearch/models.py',ROOT/'vendor/sgm/memsearch/dataset.py',ROOT/'vendor/sgm/memsearch/agents.py',
      ROOT/'vendor/sgm/memsearch/scene.py']
    for source in sources:
        dst=a.output/'source_snapshot'/source.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(source.read_bytes())
    write_json(a.output/'provenance.json',{'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
       'job':os.environ.get('SLURM_JOB_ID'),'step':os.environ.get('SLURM_STEP_ID'),'config_hash':digest(cfg),
       'full_inspection_evidence':a.full_inspection_evidence,
       'test_selection':'Model and calibration selected on val only; test evaluated once after all fits',
       'comparison':'system-level; NEP uses explicit SGM memory, ours encodes richer public window evidence',
       'no_claim':'Not an isolated causal attribution of all gains to Flow or latent compression'})
    def status(stage,**kw):write_json(a.output/'status.json',dict(stage=stage,elapsed=time.monotonic()-start,**kw))
    def log(v):
        v=dict(v,elapsed=round(time.monotonic()-start,2));print(json.dumps(v),flush=True)
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    def deadline():
        if time.monotonic()-start>a.max_seconds:raise TimeoutError('Experiment time limit')
    def nep(seed,mode):
        subprocess.run([SGM_PYTHON,str(ROOT/'scripts/train_joint_nep.py'),'--dataset',str(a.dataset),
          '--output',str(a.output/f'nep_seed{seed}'),'--config',str(cfg_path),'--seed',str(seed),'--mode',mode],
          env=worker_environment(),check=True);deadline()
    status('collecting',test_accessed=False,flow_started=False)
    if not a.dataset.exists():
        subprocess.run([SGM_PYTHON,str(ROOT/'scripts/collect_joint_benchmark.py'),'--config',str(cfg_path),
          '--output',str(a.dataset)],env=worker_environment(),check=True)
    manifest=read_json(a.dataset/'manifest.json')
    if manifest['config']!=cfg or not read_json(a.dataset/'audit.json')['passed']:raise ValueError('Dataset/config mismatch')
    write_json(a.output/'dataset_identity.json', {'path': str(a.dataset), 'manifest_digest': digest(manifest)})
    if a.reuse_nep_from:
        previous = a.reuse_nep_from.resolve()
        if (previous/'dataset_identity.json').is_file():
            old_digest = read_json(previous/'dataset_identity.json')['manifest_digest']
        else:
            launch = read_json(previous/'launch.json')['launch_command']
            old_dataset = Path(launch[launch.index('--dataset') + 1])
            old_digest = digest(read_json(old_dataset/'manifest.json'))
        if read_json(previous/'locked_config.json') != cfg or old_digest != digest(manifest):
            raise ValueError('Cannot reuse NEP on a different benchmark')
        status('reuse_nep',test_accessed=False,flow_started=False)
        locked = read_json(previous/'selection_locked.json')['checkpoint_sha256']
        for seed in cfg['seeds']:
            name = f'nep_seed{seed}'
            old = previous/name
            if hashlib.sha256((old/'best.pt').read_bytes()).hexdigest() != locked[f'{name}/best.pt']:
                raise ValueError(f'NEP checkpoint mismatch for seed {seed}')
            (a.output/name).mkdir()
            for file in ('best.pt', 'val_predictions.json.gz', 'fit_complete.json'):
                shutil.copy2(old/file,a.output/name/file)
        write_json(a.output/'nep_reuse.json', {'source':str(previous),'seeds':cfg['seeds'],
                   'manifest_digest':old_digest, 'test_predictions_recomputed_after_selection':True})
    else:
        status('nep_training',test_accessed=False,flow_started=False)
        for seed in cfg['seeds']:nep(seed,'fit')
    device=torch.device(a.device);torch.set_num_threads(1);torch.manual_seed(cfg['seed']);rng=random.Random(cfg['seed'])
    if device.type=='cuda' and not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm allocation required')
    protocol=read_json(ROOT/cfg['codec_protocol']);codec=WindowCodec(protocol['base_config'],protocol['relations']).to(device)
    checkpoint_path=ROOT/cfg['codec_checkpoint']
    initial=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    initialization=cfg.get('codec_initialization','shared_topology_and_evidence')
    if initialization=='full_window_codec':
        if initial['protocol']['relations']!=protocol['relations'] or initial['protocol']['base_config']!=protocol['base_config']:
            raise ValueError('Previous window codec has a different graph protocol')
        codec.load_state_dict(initial['model'],strict=True)
    elif initialization=='shared_topology_and_evidence':
        shared={k:v for k,v in initial['model'].items() if not k.startswith(('co_network.','co_head.'))}
        missing,extra=codec.load_state_dict(shared,strict=False)
        if extra or any(not k.startswith(('co_network.','co_head.')) for k in missing):raise ValueError((missing,extra))
    else:
        raise ValueError(f'Unknown codec initialization {initialization}')
    write_json(a.output/'codec_initialization.json',{'source':str(checkpoint_path),'scope':initialization,
        'source_update':initial.get('update'),'sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        'optimizer':'fresh AdamW','additional_updates':cfg['codec_updates']})
    del initial
    rows={split:load_rows(a.dataset,manifest,split,protocol,full_inspection=a.full_inspection_evidence) for split in ('train','val')}
    val_scenes=sorted({r['scene'] for r in rows['val']})[:cfg['codec_validation_scenes']]
    smallval=[r for r in rows['val'] if r['scene'] in val_scenes and r['step']%cfg['codec_validation_stride']==0]
    status('memory_codec_training',test_accessed=False,flow_started=False);codec.requires_grad_(True)
    opt=torch.optim.AdamW(codec.parameters(),lr=cfg['lr']);best=float('inf')
    for step in range(1,cfg['codec_updates']+1):
        codec.train();d=batch(rng.choices(rows['train'],k=cfg['codec_batch']),device);loss=codec.joint_loss(d)
        opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(codec.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('Nonfinite memory loss')
        opt.step();deadline()
        if step==1 or step%100==0:log({'stage':'codec','update':step,'loss':float(loss.detach())})
        if step%cfg['codec_eval_every']==0 or step==cfg['codec_updates']:
            m=evaluate(codec,smallval,device);log({'stage':'codec_val','update':step,'metrics':m})
            payload={'model':codec.state_dict(),'update':step,'optimizer':opt.state_dict(),'metrics':m,'protocol':protocol}
            save(a.output/'codec_last.pt',payload)
            if m['score']<best:best=m['score'];save(a.output/'codec_best.pt',payload)
    chosen=torch.load(a.output/'codec_best.pt',map_location=device,weights_only=False);codec.load_state_dict(chosen['model'])
    codec.eval().requires_grad_(False);metrics=evaluate(codec,rows['val'],device);checks=codec_checks(codec,rows['val'],device)
    decision=preservation_gate(metrics,checks)
    write_json(a.output/'preservation.json',{'selected_update':chosen['update'],'val':metrics,'checks':checks,
        'gate':decision,'flow_start_policy':flow_policy})
    if flow_policy=='require_preservation' and not decision['passed']:
        status('stopped_at_memory_gate',gate=decision,test_accessed=False,flow_started=False);return
    status('encoding_flow_inputs',gate=decision,flow_start_policy=flow_policy,test_accessed=False,flow_started=False)
    log({'stage':'codec_complete','passed_preservation':decision['passed'],'flow_start_policy':flow_policy,
         'next_stage':'encode selected checkpoint and train discrete flow'})
    # Cache only latent and public references; training normalizer sees train only.
    for split in rows:
        for r in rows[split]:
            with torch.no_grad():r['z']=codec.encode(batch([r],device))[0].cpu()
            r['q']=r.pop('data').q.cpu()
    all_z=torch.cat([r['z'] for r in rows['train']]);mean=all_z.mean(0);std=all_z.std(0).clamp_min(.05)
    save(a.output/'normalizer.pt',{'mean':mean,'std':std})
    archive={split:[{k:r[k] for k in ('z','q','keys','object_indices','candidate_indices','scene','step')} for r in rs] for split,rs in rows.items()}
    save(a.output/'latents_train_val.pt',archive)
    write_json(a.output/'memory_storage.json',{'latent_float_bytes':sum(r['z'].numel()*r['z'].element_size() for rs in archive.values() for r in rs),
       'archive_bytes':(a.output/'latents_train_val.pt').stat().st_size,'registry_and_q_included':True,
       'not_fixed_global_capacity':True})
    archive=torch.load(a.output/'latents_train_val.pt',weights_only=False)
    for split in rows:
        for r,stored in zip(rows[split],archive[split]):
            assert (r['scene'],r['step'])==(stored['scene'],stored['step']);r['z']=stored['z']
    del archive
    for split in rows:
        for r in rows[split]:r['z']=(r['z']-mean)/std
    for seed in cfg['seeds']:
        status('flow_training',seed=seed,test_accessed=False,flow_started=True)
        torch.manual_seed(seed);rng=random.Random(seed);fit_start=time.monotonic()
        model=LocationModel(dim=60,width=cfg['flow_width'],layers=cfg['flow_layers'],heads=cfg['flow_heads']).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr']);best=float('inf');stale=0
        for step in range(1,cfg['prediction_updates']+1):
            model.train();loss=flow_loss(model,condition_batch(rng.choices(rows['train'],k=cfg['prediction_batch']),device,augment=True))
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('Nonfinite DFM update')
            opt.step();deadline()
            if step%cfg['evaluate_every']==0 or step==cfg['prediction_updates']:
                model.eval();vloss=0.;num=0
                with torch.no_grad(),torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
                    torch.manual_seed(917)
                    for i in range(0,len(rows['val']),32):
                        chunk=rows['val'][i:i+32];vloss+=len(chunk)*float(flow_loss(model,condition_batch(chunk,device)));num+=len(chunk)
                vloss/=num;log({'stage':'dfm','seed':seed,'update':step,'val_loss':vloss})
                save(a.output/f'dfm_seed{seed}_last.pt',{'model':model.state_dict(),'update':step,'optimizer':opt.state_dict()})
                if vloss<best:
                    best=vloss;stale=0;save(a.output/f'dfm_seed{seed}_best.pt',{'model':model.state_dict(),'update':step,'val_loss':vloss,'seed':seed})
                else:stale+=1
                if stale>=cfg['early_stop_evaluations']:break
        selected=torch.load(a.output/f'dfm_seed{seed}_best.pt',map_location=device,weights_only=False)
        write_json(a.output/f'dfm_seed{seed}_fit.json',{'updates':step,'selected_update':selected['update'],
          'training_seconds':time.monotonic()-fit_start,'parameters':sum(p.numel() for p in model.parameters()),
          'test_accessed':False,'seed':seed})
        model.load_state_dict(selected['model'])
        report=compare_predictions(model,rows['val'],read_json(a.output/f'nep_seed{seed}/val_predictions.json.gz'),cfg,device)
        write_json(a.output/f'val_comparison_seed{seed}.json',report)
    # Freeze checkpoint choices before first test read. No test-to-training branch.
    checkpoint_files=[a.output/'codec_best.pt']+[a.output/f'dfm_seed{s}_best.pt' for s in cfg['seeds']]+[a.output/f'nep_seed{s}/best.pt' for s in cfg['seeds']]
    write_json(a.output/'selection_locked.json',{'checkpoint_sha256':{str(p.relative_to(a.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint_files},'test_accessed':False})
    status('final_test',test_accessed=True,flow_started=True)
    test=load_rows(a.dataset,manifest,'test',protocol,full_inspection=a.full_inspection_evidence)
    write_json(a.output/'test_memory_preservation.json',evaluate(codec,test,device))
    for r in test:
        with torch.no_grad():r['z']=(codec.encode(batch([r],device))[0].cpu()-mean)/std
    reports=[]
    for seed in cfg['seeds']:
        nep(seed,'test');model=LocationModel(dim=60,width=cfg['flow_width'],layers=cfg['flow_layers'],heads=cfg['flow_heads']).to(device)
        selected=torch.load(a.output/f'dfm_seed{seed}_best.pt',map_location=device,weights_only=False);model.load_state_dict(selected['model'])
        report=compare_predictions(model,test,read_json(a.output/f'nep_seed{seed}/test_predictions.json.gz'),cfg,device)
        write_json(a.output/f'test_comparison_seed{seed}.json',report);reports.append(report)
    intervals=paired_bootstrap(reports)
    write_json(a.output/'comparison_summary.json',{'paired_household_bootstrap':intervals,
      'per_seed':[{method:report[method]['overall'] for method in report} for report in reports],
      'notes':['NEP product is an explicit extension of NEP marginals, not an original joint NEP output.',
         'Budgeted search is a nonadaptive set of inspections with world frozen during execution, not online replanning.',
         'Full-history oracle defines TV; neither learned method receives the oracle or hidden family.',
         'Sparse 4096-state empirical TV is not a primary ranking metric. Equal-sample NEP TV and oracle sampling floor are included.',
         'Joint Brier uses an unbiased iid-sample estimator for DFM and exact product probabilities for NEP.',
         'DFM sample estimates have Monte Carlo noise; 3 seeds and household-cluster CI are reported.',
         'System comparison does not separately isolate representation, co-evidence, and generator contributions.']})
    report_text=markdown_report(reports,intervals)
    report_text+=f"\nValidation memory preservation passed: {decision['passed']}. Flow start policy: {flow_policy}.\n"
    (a.output/'comparison_report.md').write_text(report_text)
    status('complete',test_accessed=True,flow_started=True,gate=decision,flow_start_policy=flow_policy)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/joint_nep_benchmark_v2.json')
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true');p.add_argument('--max-seconds',type=int,default=43200)
    p.add_argument('--full-inspection-evidence',action='store_true',
                   help='Replay public windows with complete negative evidence and one clock tick per world step.')
    p.add_argument('--reuse-nep-from',type=Path,help='Reuse locked NEP controls trained on the identical benchmark.')
    args=p.parse_args();args.output=args.output.resolve();args.dataset=args.dataset.resolve()
    try:main(args)
    except Exception as exc:
        if getattr(args,'owns_output',False):
            error={'type':type(exc).__name__,'error':str(exc)};write_json(args.output/'failure.json',error)
            previous=read_json(args.output/'status.json') if (args.output/'status.json').exists() else {}
            write_json(args.output/'status.json',{**previous,'stage':'failed','last_stage':previous.get('stage'),'error':error})
        raise
