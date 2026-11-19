"""Slurm stage entry point. Test data is generated only after model selection is locked."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
from latentworld.common import ROOT,SGM_PYTHON,read_json,write_json,worker_environment,digest


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def audit(path,split,cfg):
    from latentworld.medium_data import dynamics_arms, search_tasks, shards
    arms=dynamics_arms(cfg)
    moves=dict.fromkeys(arms,0)
    count=0
    total_bytes=0
    files=shards(path,split,cfg)
    for i in range(0,len(files),len(arms)):
        trajectories=files[i:i+len(arms)]
        directory=trajectories[0].parent
        meta=read_json(directory/'complete.json')
        for name,h in meta.get('sha256',{}).items():
            if sha(directory/name)!=h:
                raise ValueError('Public tape or target artifact changed')
        schedules=[]
        _,expected_queries=search_tasks(cfg,meta['seed'],cfg['steps'])
        for f in trajectories:
            pub,lab=[read_json(f.with_suffix(ext)) for ext in ('.public.json.gz','.labels.json.gz')]
            if pub['seed']!=meta['seed'] or pub['queries']!=expected_queries:
                raise ValueError('Query schedule differs from the predetermined public task')
            if lab['family']!=(meta['family'] if f.name=='controlled' else 'native'):
                raise ValueError('Wrong dynamics family')
            sites=pub['candidates']
            indices={o['description']:i for i,o in enumerate(pub['objects'])}
            if len(sites)!=16 or len(indices)!=32 or len(pub['windows'])!=cfg['steps'] or len(lab['target'])!=cfg['steps']:
                raise ValueError('Invalid world or time geometry')
            if len(set(sites))!=16 or set(lab['initial'].count(i) for i in range(16))!={2}:
                raise ValueError('Invalid initial occupancy')
            if set(pub)!={'seed','context','candidates','objects','steps','windows','queries'}:
                raise ValueError('Unexpected public input fields')
            checks=[]
            for t,window in enumerate(pub['windows']):
                old=lab['target'][t-1] if t else lab['initial']
                y=lab['target'][t]
                if len(y)!=32 or not all(0<=i<16 for i in y) or max(y.count(i) for i in range(16))>cfg['capacity']:
                    raise ValueError('Invalid next-step labels')
                query=pub['queries'][t]
                if len(set(query))!=8 or min(query)<0 or max(query)>=32:
                    raise ValueError('Invalid public Q8 sample')
                locations=[]
                for idx in window:
                    event=pub['steps'][idx]['observation']
                    where=sites.index(event['location'])
                    locations.append(where)
                    if set(indices[r['description']] for r in event['records'])!={i for i,l in enumerate(old) if l==where}:
                        raise ValueError('Sensor/label timeline mismatch')
                    if not event['exhaustive'] or event['detection_probability']!=1:
                        raise ValueError('Partial local inventory')
                if len(set(locations))!=4 or len(window)!=4:
                    raise ValueError('Invalid inspection policy')
                checks.append(locations)
            schedules.append(digest([pub['context'],sites,pub['objects'],pub['queries'],checks,lab['initial']]))
            moves[f.name]+=lab['changes']
            count+=len(pub['windows'])
            total_bytes+=sum(p.stat().st_size for p in f.parent.glob(f.name+'.*'))
        if len(set(schedules))!=1:
            raise ValueError('Twin layout, initial state or schedules differ')
    if not all(moves.values()) or count!=cfg[split]*len(arms)*cfg['steps']:
        raise ValueError('Incomplete or immobile split')
    return dict(layouts=cfg[split],prefixes=count,arms=list(arms),changes=moves,bytes=total_bytes)


def main(a):
    cfg=read_json(a.config)
    run=a.run.resolve()
    dataset=a.dataset.resolve()
    manifest=run/'source_manifest.json'
    if manifest.exists():
        for name,expected in read_json(manifest).items():
            if sha(ROOT/name)!=expected:
                raise ValueError('Snapshot or pretrained input changed: '+name)
    pilot=a.stage=='pilot'
    out=run/('pilot' if pilot else 'formal')
    out.mkdir(parents=True,exist_ok=True)
    config=a.config.resolve()
    start=time.monotonic()
    log=out/('stage_%s_%s.jsonl'%(a.stage,a.seed))
    def event(name,**kw):
        rec=dict(event=name,elapsed_s=round(time.monotonic()-start,2),**kw)
        print(json.dumps(rec),flush=True)
        with log.open('a') as f:
            f.write(json.dumps(rec)+'\n')
    def launch(script,args,legacy=False):
        cmd=[SGM_PYTHON if legacy else sys.executable,ROOT/'scripts'/script,'--config',config,'--dataset',dataset,*args]
        now=time.monotonic()
        event('start',script=script,args=list(map(str,args)))
        subprocess.run(list(map(str,cmd)),env=worker_environment() if legacy else None,check=True)
        event('complete',script=script,seconds=round(time.monotonic()-now,2))
    def collect(split):
        lock=['--lock',out/'selection_locked.json'] if split=='test' else []
        launch('collect_joint_medium.py',['--split',split,*lock],True)
        res=audit(dataset,split,cfg)
        write_json(out/('audit_'+split+'.json'),res)
        event('data_audit',split=split,**res)
    def train(stage,seed):
        launch('train_joint_medium.py',[stage,'--output',out,'--seed',seed,*(['--pilot'] if pilot else [])])
    def predictors(seed,mode):
        for method in cfg.get('methods',('flow','ar','nep')):
            if method != 'nep':
                train(('test-' if mode=='test' else '')+method,seed)
        launch('train_nep_medium.py',['--output',out,'--seed',seed,*(['--pilot'] if pilot else []),
                                      *(['--test'] if mode=='test' else [])],True)
    if a.stage in ('pilot','prepare'):
        if not pilot and not (run/'pilot/technical_pass.json').exists():
            raise ValueError('Pilot has not completed its technical checks')
        for split in (('pilot_train','pilot_val') if pilot else ('train','val')):
            collect(split)
        train('prepare',41)
        train('memory',41)
        if pilot:
            predictors(41,'fit')
            from report_joint_medium import report
            report(out,dataset,cfg,'pilot_val')
            from latentworld.medium_data import dynamics_arms, shards
            arms=dynamics_arms(cfg)
            files=shards(dataset,'pilot_train',cfg)+shards(dataset,'pilot_val',cfg)
            disk=sum(sum(p.stat().st_size for p in f.parent.glob(f.name+'.*')) for f in files)
            full_prefixes=len(arms)*cfg['steps']*(cfg['train']+cfg['val']+cfg['test'])
            write_json(out/'technical_pass.json',dict(pilot_layouts=len(files)//len(arms),arms=list(arms),finite_metrics=True,
                scope='data contracts, forward/backward, sampling, scoring and complete baselines',
                estimated_full_dataset_bytes=disk*full_prefixes/(len(files)*cfg['steps']),
                elapsed_seconds=time.monotonic()-start))
    elif a.stage=='seed':
        predictors(a.seed,'fit')
    elif a.stage=='confirmation':
        files=[out/'memory.pt',config,ROOT/cfg['normalizer'],ROOT/cfg['protocol'],run/'source_manifest.json']
        if cfg.get('native_transition'):
            files.append(out/'native_motion.json')
        for seed in cfg['seeds']:
            for method in cfg.get('methods',('flow','ar','nep')):
                if not (out/str(seed)/(method+'_trained.json')).is_file():
                    raise ValueError('Missing validation selection')
                files.append(out/str(seed)/(method+'.pt'))
        lock={str(p):sha(p) for p in files}
        locked=out/'selection_locked.json'
        if locked.exists() and read_json(locked)!=lock:
            raise ValueError('Locked selection has changed')
        write_json(locked,lock)
        from report_joint_medium import report
        report(out,dataset,cfg,'val')
        collect('test')
        train('test-cache',41)
        for seed in cfg['seeds']:
            predictors(seed,'test')
        report(out,dataset,cfg,'test')
    else:
        raise ValueError(a.stage)
    event('stage_complete',stage=a.stage)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('pilot','prepare','seed','confirmation'))
    for name in ('config','run','dataset'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--seed',type=int,default=41)
    main(p.parse_args())
