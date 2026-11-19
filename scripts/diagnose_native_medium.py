"""Explain the original paired pilot using its own validation queries and labels."""
import argparse
from pathlib import Path
import numpy as np
from latentworld.common import read_json, write_json
from latentworld.medium_data import shards
from latentworld.medium_scoring import product_samples, score_samples
from latentworld.native_motion import fit_motion, forecasts


def diagnose(dataset, pilot):
    train=[f for f in shards(dataset,'pilot_train') if f.name=='native']
    val=shards(dataset,'pilot_val')
    model=fit_motion(train)
    archived=read_json(pilot/'pilot_val_forecasts.json.gz')
    metrics=('accuracy','pair_brier','search8')
    output=dict(movement={}, native={})
    for arm in ('native','controlled'):
        trajectories=[read_json(f.with_suffix('.labels.json.gz')) for f in val if f.name==arm]
        changes=[]
        total=0
        for trajectory in trajectories:
            positions=np.asarray([trajectory['initial'],*trajectory['target']])
            changes.extend((positions[:-1]!=positions[1:]).sum(1).tolist())
            total+=positions[1:].size
        output['movement'][arm]=dict(steps=len(changes),object_steps=total,changes=sum(changes),
            move_fraction=sum(changes)/total,min_changes=min(changes),max_changes=max(changes))
    for method in ('last_seen','shared_independent','flow','nep'):
        output['native'][method]={str(q):{k:float(np.mean([r[k] for r in archived[method]
            if r['arm']=='native' and r['q']==q])) for k in metrics} for q in (4,8)}
    rows={4:[],8:[]}
    for f in val:
        if f.name!='native':
            continue
        public=read_json(f.with_suffix('.public.json.gz'))
        probs=forecasts(public,model)
        target=read_json(f.with_suffix('.labels.json.gz'))['target']
        for t in (10,30,60):
            for q in rows:
                ids=public['queries'][t-1][:q]
                rng=np.random.default_rng([41,int(f.parent.name),t-1,q])
                x=product_samples(probs[t-1,ids],1024,rng)
                rows[q].append(score_samples(x,np.asarray(target[t-1])[ids],len(public['candidates']),[4,6,8]))
    output['native']['new_filter_only']={str(q):{k:float(np.mean([r[k] for r in rs])) for k in metrics}
                                         for q,rs in rows.items()}
    output['scope']='Original pilot. The new filter uses training sightings and training query labels only.'
    output['observed_training_trials']=sum(model['trials'].values())
    output['fitted_move_probability']=model['rate']
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('dataset','pilot','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    write_json(a.output,diagnose(a.dataset,a.pilot))
