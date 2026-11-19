"""Compare forecasts on the same public search tasks and held-out households."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from latentworld.common import read_json,write_json
from latentworld.medium_data import dynamics_arms,priors,supervision,shards,pack
from latentworld.medium_scoring import product_samples,score_samples
from train_joint_medium import setup,latent


PRIMARY={'accuracy':1,'pair_brier':-1,'search8':1}
SECONDARY=('kernel_score','search4','search6','fraction4','fraction6','fraction8','exact_sample_hit')


@torch.no_grad()
def baselines(files,cfg,seeds,out):
    device=torch.device('cuda:0')
    _,head,_,_=setup(cfg,device,out/'memory.pt')
    head.eval()
    records=defaultdict(list)
    for f in files:
        label=supervision(f)
        for t in cfg['times']:
            item=latent(out,f)[t-1]
            public=priors(f)
            for q in cfg['query_sizes']:
                ids=item['public_query'][:q]
                marg=head(**pack([item],q,device)).softmax(-1)[0].cpu().numpy()
                methods={name:p[t-1,ids] for name,p in public.items()}
                methods['shared_independent']=marg
                if cfg.get('native_transition'):
                    methods['native_filter_product']=item['site_prior'][ids]
                for seed in seeds:
                    for name,p in methods.items():
                        rng=np.random.default_rng([seed,int(f.parent.name),t-1,q])
                        samples=product_samples(p,cfg['evaluation_samples'],rng)
                        truth=np.asarray(label['target'][t-1])[ids]
                        records[name].append(dict(scene=int(f.parent.name),seed=seed,step=t,arm=f.name,
                            q=q,family=label['family'],**score_samples(samples,truth,cfg['sites'],cfg['budgets'])))
    return records


def summarize(records,cfg,offset,count,seeds):
    keys=['accuracy','pair_brier','search8',*SECONDARY]
    scenes=np.arange(offset,offset+count)
    expected={(int(s),t,seed) for s in scenes for t in cfg['times'] for seed in seeds}
    output={}
    all_diffs=[]
    arms=dynamics_arms(cfg)
    for name,rows in records.items():
        if {r['arm'] for r in rows}!=set(arms):
            raise ValueError('Unexpected dynamics in predictions for '+name)
    for arm in arms:
        for q in cfg['query_sizes']:
            matrices={}
            cell={}
            families={}
            for name,rows in records.items():
                grouped=defaultdict(list)
                sub=[r for r in rows if r['arm']==arm and r['q']==q]
                if len(sub)!=len(expected) or {(r['scene'],r['step'],r['seed']) for r in sub}!=expected:
                    raise ValueError('Unpaired or duplicated contexts for '+name)
                for r in sub:
                    grouped[r['scene']].append([r[k] for k in keys])
                    families[r['scene']]=r['family']
                a=np.array([np.mean(grouped[s],axis=0) for s in scenes])
                matrices[name]=a
                cell[name]=dict(mean=dict(zip(keys,a.mean(0).tolist())),families={
                    family:dict(zip(keys,a[[families[s]==family for s in scenes]].mean(0).tolist()))
                    for family in sorted(set(families.values()))})
            diffs={name:(matrices['flow'][:,:3]-v[:,:3])*np.array(list(PRIMARY.values()))
                   for name,v in matrices.items() if name!='flow'}
            output['%s_Q%d'%(arm,q)]=dict(methods=cell,flow_advantage={})
            all_diffs.extend([('%s_Q%d'%(arm,q),name,d) for name,d in diffs.items()])
    # Keep each layout's forecasts together, stratified by its dynamics family.
    rng=np.random.default_rng(17041)
    strata=([np.arange(i,count,4) for i in range(4) if i<count] if 'controlled' in arms
            else [np.arange(count)])
    idx=np.concatenate([rng.choice(x,(5000,len(x)),replace=True) for x in strata],axis=1)
    distributions=[d[idx].mean(1) for cell,name,d in all_diffs]
    radius=np.quantile(np.stack([(s-d.mean(0)).max(1) for (_,_,d),s in zip(all_diffs,distributions)]).max(0),.95)
    for (cell,name,d),s in zip(all_diffs,distributions):
        point=d.mean(0)
        output[cell]['flow_advantage'][name]={k:dict(gain=float(point[i]),paired_ci95=np.quantile(s[:,i],[.025,.975]).tolist(),
              simultaneous_lower95=float(point[i]-radius)) for i,k in enumerate(PRIMARY)}
    return output


def report(out,dataset,cfg,split):
    pilot=split=='pilot_val'
    seeds=cfg['seeds'][:1] if pilot else cfg['seeds']
    files=shards(dataset,split,cfg)
    records=baselines(files,cfg,seeds,out)
    suffix='test' if split=='test' else 'val'
    for method in cfg.get('methods',('flow','ar','nep')):
        for seed in seeds:
            records[method].extend(read_json(out/str(seed)/(method+'_'+suffix+'.json.gz')))
    cells=summarize(records,cfg,cfg['offsets'][split],cfg[split],seeds)
    write_json(out/(split+'_forecasts.json.gz'),records)
    supported=all(v['simultaneous_lower95']>0 for cell in cells.values()
                  for metrics in cell['flow_advantage'].values() for v in metrics.values())
    write_json(out/(split+'_summary.json'),dict(layouts=cfg[split],seeds=seeds,arms=list(dynamics_arms(cfg)),
        query_policy=cfg.get('query_policy','uniform'),
        samples=cfg['evaluation_samples'],times=cfg['times'],cells=cells,
        simultaneous_superiority_supported=supported,split=split))
    lines=['# Joint-location forecasts on SGM households','',
        '| Dynamics / objects | Method | Single-object Top-1 | Pair Brier ↓ | All found at B=4 | B=6 | B=8 | Hamming-kernel score ↓ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for cell,values in cells.items():
        for name,v in values['methods'].items():
            m=v['mean']
            lines.append('| %s | %s | %.2f%% | %.5f | %.2f%% | %.2f%% | %.2f%% | %.5f |'%(
                cell,name,100*m['accuracy'],m['pair_brier'],100*m['search4'],100*m['search6'],100*m['search8'],m['kernel_score']))
    lines.extend(['','The search budget counts furniture inspected. Success requires finding all queried objects.',
                  'Intervals resample paired layouts across model seeds, query sizes and forecast times.'])
    dest=out/(split+'_report.md')
    pending=dest.with_suffix('.md.tmp')
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(dest)
