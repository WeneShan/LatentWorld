"""Exhaustive, typed graph reconstruction metrics; no sampled-negative F1."""
import copy
import random
import torch
from .node_graph_memory import (GraphBatch, GraphLatentState, NODE_FIELDS, EDGE_FIELDS, BOOLS, inverse)
from .sgm_graph_snapshot_v21 import make_swap

class Metrics:
    def __init__(self):
        self.counts={k:[0,0,0] for k in ('static','dynamic')}; self.errors={}; self.targets={}; self.validity={}
        self.graphs=0; self.exact=0
    def add(self,teacher,b,state):
        logits,node=teacher.decoder.decode_graph(state)
        pred=logits>0; truth=b.labels.bool()
        self.graphs+=1; self.exact+=int(torch.equal(pred[b.legal],truth[b.legal]))
        for name,dyn in (('static',False),('dynamic',True)):
            mask=b.legal & (b.dynamic==dyn)[:,:,None]
            p=pred[mask]; t=truth[mask]
            values=[int((p&t).sum()),int((p&~t).sum()),int((~p&t).sum())]
            self.counts[name]=[a+c for a,c in zip(self.counts[name],values)]
        pairs=[('node',NODE_FIELDS,node,b.node_raw,b.node_valid)]
        if len(b.edges):
            pairs.append(('edge',EDGE_FIELDS,teacher.decoder.edge_attributes(state.z,b.edge_index,b.edge_rel),b.edge_raw,b.edge_valid))
        for kind,fields,output,raw,valid in pairs:
            value,known=output.chunk(2,-1)
            for j,f in enumerate(fields):
                key=f'{kind}.{f}'; mask=valid[:,j]
                correct=int(((known[:,j]>0)==mask).sum())
                a,c=self.validity.get(key,(0,0)); self.validity[key]=(a+correct,c+len(mask))
                if mask.any():
                    prediction=inverse(value[mask,j],f)
                    if f in BOOLS: prediction=(prediction>.5).float()
                    self.errors.setdefault(key,[]).extend((prediction-raw[mask,j]).abs().cpu().tolist())
                    self.targets.setdefault(key,set()).update(raw[mask,j].cpu().tolist())
        return logits
    def result(self):
        out={'graphs':self.graphs,'exact_graph_fraction':self.exact/max(1,self.graphs),'attributes':{}}
        for name,(tp,fp,fn) in self.counts.items():
            out[name]={'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn)}
        for key,errors in self.errors.items():
            x=torch.tensor(errors); a,n=self.validity[key]
            out['attributes'][key]={'support':len(errors),'distinct_targets':len(self.targets[key]),'constant':len(self.targets[key])<2,
                'mae':float(x.mean()),'p95':float(torch.quantile(x,.95)),'accuracy':float((x==0).float().mean()),'validity_accuracy':a/max(1,n)}
        return out


def gate(metrics, *, preflight=False):
    normal=metrics['normal']; checks={}
    if preflight:
        checks['dynamic_f1']=normal['dynamic']['f1']>=.99
        checks['paired_both']=metrics['paired_both'] is not None and metrics['paired_both']>=.99
    else:
        for g in ('static','dynamic'):
            for m in ('precision','recall'): checks[f'{g}_{m}']=normal[g][m]>=.95
        checks['paired_both']=metrics['paired_both'] is not None and metrics['paired_both']>=.95
        checks['permutation']=metrics['permutation_max_error']<=1e-4
        checks['renaming']=metrics['rename_f1_drop']<=.02
        checks['zero_gap']=normal['dynamic']['f1']-metrics['zero']['dynamic']['f1']>=.2
        support={'time':False,'count':False}
        for k,v in normal['attributes'].items():
            checks[k+'.validity']=v['validity_accuracy']>=.99
            if v['constant']: continue
            f=k.split('.')[1]
            if v['support']<100:
                checks[k+'.support']=False; continue
            if f.startswith('time_since'): support['time']=True
            if f.startswith('times_'): support['count']=True
            if f in BOOLS: passed=v['accuracy']>=.99
            elif f=='prob': passed=v['mae']<=.02
            else: passed=v['mae']<=1 and v['p95']<=2
            checks[k]=passed
        checks.update({k+'_support':v for k,v in support.items()})
    return {'passed':all(checks.values()),'checks':checks,'flow_authorized':not preflight and all(checks.values())}


@torch.no_grad()
def evaluate(teacher,rows,device,*,diagnostics=True):
    teacher.eval(); normal=Metrics(); zero=Metrics(); foreign=Metrics(); renamed=Metrics()
    paired_correct=paired_total=0; perm_error=0.; rename_drops=[]
    size={'latent_bytes':0,'registry_bytes':0,'graph_json_bytes':0}; foreign_coverage=[]
    import json
    foreign_row=rows[-1]
    for index,row in enumerate(rows):
        b=GraphBatch(row['graph'],teacher.relations,teacher.templates,device)
        state=teacher.encode_graph(b); logits=normal.add(teacher,b,state)
        size['latent_bytes']+=state.z.numel()*state.z.element_size()
        size['registry_bytes']+=len(json.dumps(state.registry).encode())
        size['graph_json_bytes']+=len(json.dumps(row['graph']).encode())
        if not diagnostics: continue
        zero.add(teacher,b,GraphLatentState(state.registry,torch.zeros_like(state.z)))
        # Foreign scene is aligned by public key, never by arbitrary row number.
        other=next((r for r in (foreign_row,rows[(index+len(rows)//2)%len(rows)],rows[0]) if r.get('scene')!=row.get('scene')),None)
        if other is not None:
            fb=GraphBatch(other['graph'],teacher.relations,teacher.templates,device); fs=teacher.encode_graph(fb)
            lookup={n['key']:i for i,n in enumerate(fs.registry)}; fz=torch.zeros_like(state.z); matched=0
            for i,n in enumerate(state.registry):
                if n['key'] in lookup: fz[i]=fs.z[lookup[n['key']]]; matched+=1
            foreign.add(teacher,b,GraphLatentState(state.registry,fz)); foreign_coverage.append(matched/len(state.z))
        swapped=make_swap(row,seed=index+71)
        if swapped is not None:
            sb=GraphBatch(swapped['graph'],teacher.relations,teacher.templates,device)
            sl=teacher.decoder.decode_graph(teacher.encode_graph(sb))[0]; mask=sb.labels!=b.labels
            correct=((logits>0)==b.labels.bool()) & ((sl>0)==sb.labels.bool())
            paired_correct+=int(correct[mask].sum()); paired_total+=int(mask.sum())
        # Bounded audit subset, selected deterministically independent of outcomes.
        if index<32:
            p=torch.arange(len(state.z)-1,-1,-1,device=device); inv=torch.argsort(p)
            ps=GraphLatentState([state.registry[i] for i in p.tolist()],state.z[p])
            pl=teacher.decoder.decode_graph(ps)[0][inv][:,inv]
            perm_error=max(perm_error,float((pl-logits).abs().max()))
            base=Metrics(); base.add(teacher,b,state)
            for seed in range(5):
                renamed_graph=copy.deepcopy(row['graph']); keys=[n['key'] for n in renamed_graph['nodes']]
                rng=random.Random(193+index*5+seed); names=[f'renamed::{i}::{rng.getrandbits(64)}' for i in range(len(keys))]
                mapping=dict(zip(keys,names))
                for n in renamed_graph['nodes']: n['key']=mapping[n['key']]
                for e in renamed_graph['edges']: e['source']=mapping[e['source']]; e['target']=mapping[e['target']]
                rb=GraphBatch(renamed_graph,teacher.relations,teacher.templates,device)
                rm=Metrics(); rs=teacher.encode_graph(rb); rm.add(teacher,rb,rs); renamed.add(teacher,rb,rs)
                rename_drops.append(base.result()['dynamic']['f1']-rm.result()['dynamic']['f1'])
    return {'normal':normal.result(),'zero':zero.result(),'foreign':foreign.result(),
        'foreign_key_coverage':sum(foreign_coverage)/max(1,len(foreign_coverage)),
        'renamed':renamed.result(),'rename_f1_drop':max(rename_drops,default=0.),
        'paired_queries':paired_total,'paired_both':paired_correct/paired_total if paired_total else None,
        'permutation_max_error':perm_error,'storage_totals':size}
