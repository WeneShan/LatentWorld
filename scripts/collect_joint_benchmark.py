#!/usr/bin/env python
"""SGM sampled houses, explicitly extended correlated dynamics, sealed labels."""
import argparse
import copy
import hashlib
import random
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
ORIGINAL_CWD=Path.cwd()
import numpy as np
import torch
from latentworld.common import read_json,write_json,digest,sensor
from latentworld.joint_benchmark import hypotheses,JointOracle,augment_windows,FAMILIES
from latentworld import sgm_worker as w
from extract_sgm_agent_memory import _import_sgm,extract_scene


def house(seed):
    rng=random.Random(seed)
    with w.random_stream(rng),w.uuid_stream(random.Random(seed+700000)):
        sampler,_=w.make_scene_sampler_and_evolver(w.config().scene_gen)
        sampler.room_layout={'bedroom':{'desk':4},'kitchen':{'counter_top':4},
            'bathroom':{'sink':4},'living_room':{'dining_table':4}}
        sampler.min_rooms=sampler.max_rooms=4; sampler.min_objects=sampler.max_objects=1
        scene=sampler.sample(); rooms=scene.scene_graph.get_nodes(w.NodeType.ROOM)
        rng.shuffle(rooms); selected=rooms[:2]; furniture=[]
        for room in selected:
            fs=[n for n in room.get_children_nodes() if n.type==w.NodeType.FURNITURE]
            if len(fs)!=4: raise ValueError('Expected four supports per sampled room')
            rng.shuffle(fs); furniture.extend(fs)
        objects=[e.node2 for f in furniture for e in f.get_edges_from_me() if e.node2.type==w.NodeType.OBJECT]
        rng.shuffle(objects); objects=objects[:4]
        if len(objects)!=4: raise ValueError('Insufficient SGM sampled objects')
        for i,obj in enumerate(objects): obj.description=f'instance_{i}_{obj.description}'
        keep=set(furniture+objects); pending=list(keep)
        while pending:
            for parent in pending.pop().get_parent_nodes():
                if parent not in keep: keep.add(parent); pending.append(parent)
        for node in list(scene.scene_graph.nodes):
            if node not in keep: scene.scene_graph.remove_node(node)
        relations=[next(e.type for f in furniture for e in f.get_edges_from_me() if e.node2 is obj) for obj in objects]
    return scene,furniture,objects,relations


def generate(seed,steps,family,cfg):
    scene,furniture,objects,relations=house(seed)
    context,aliases=w.public_context(scene); candidates=[aliases[f.unique_id] for f in furniture]
    # Public room pairing is layout metadata, not hidden household dynamics.
    context['paired_locations']=[[candidates[i],candidates[i+4]] for i in range(4)]
    inventory=[{'description':o.description,'category':o.category,'label':o.label} for o in objects]
    states,priors,_,names=hypotheses(8,cfg['exception_probability'])
    rng=np.random.default_rng(seed+100000); policy=random.Random(seed+200000)
    regimes=[i for i,x in enumerate(names) if x==family]; regime=int(rng.choice(regimes))
    oracle=JointOracle(8,cfg['redraw_probability'],cfg['exception_probability'])
    location=states[rng.choice(len(states),p=priors[regime])]; tape=[]; windows=[]; labels=[]; positions=[]
    for t in range(1,steps+2):
        if t>1 and rng.random()<cfg['redraw_probability']:
            location=states[rng.choice(len(states),p=priors[regime])]
        for i,obj in enumerate(objects):
            old=next(f for f in furniture if any(e.node2 is obj for e in f.get_edges_from_me()))
            scene.move_object(obj,old,furniture[int(location[i])],relations[i])
        world={aliases[f.unique_id]:[{'object_id':e.node2.unique_id,'description':e.node2.description,
              'category':e.node2.category,'label':e.node2.label,'relation':e.type.value}
              for e in f.get_edges_from_me() if e.node2.type==w.NodeType.OBJECT] for f in furniture}
        actual=[next(j for j,f in enumerate(furniture) if any(x['object_id']==o.unique_id for x in world[aliases[f.unique_id]])) for o in objects]
        assert actual==location.tolist(); positions.append(actual)
        if t>steps: break  # final target is generated, never observed or encoded
        inspect=policy.sample(range(8),2); seen=[]; window=[]
        for j,loc in enumerate(inspect):
            event=sensor(world,candidates[loc],seed,2*(t-1)+j+1,probability=1.)
            flags=[any(x['description']==o.description for x in event['records']) for o in objects]
            assert flags==[p==loc for p in actual]
            seen.append(flags); window.append(len(tape)); tape.append({'query':inventory[0],'observation':event})
        windows.append(window)
        forecast=oracle.observe(inspect,seen,first=t==1)
        labels.append({'time':t,'target_time':t+1,'oracle_joint':forecast.tolist()})
    for t,label in enumerate(labels): label['target_locations']=positions[t+1]
    public={'schema':'joint_public_v2','seed':seed,'context':context,'objects':inventory,
            'candidates':candidates,'steps':tape,'windows':windows}
    private={'schema':'joint_labels_v2','seed':seed,'family':family,'hidden_regime':regime,'steps':labels}
    return public,private


def nep_records(rows,node_feat,edge_feat):
    """Unchanged official featurizers/HEAT contract, no currently_true features.

    Missing candidate edges receive the known uniform prior. All four declared
    query nodes and all eight candidates are present even before any sighting.
    """
    from memsearch.graphs import SGMNode,SGMEdge,NodeType,EdgeType
    output=[]
    for row in rows:
        nodes={}
        for item in row['graph']['nodes']:
            n=SGMNode(item['label'],NodeType(item['type']),item.get('category'),
                      description=item.get('description'),unique_id=item['key'])
            for field in ('time_since_observed','times_observed','time_since_state_change','times_state_changed'):
                setattr(n,field,item.get(field,getattr(n,field)))
            nodes[item['key']]=n
        keys=list(nodes); edges={}
        for item in row['graph']['edges']:
            a,b,r=item['source'],item['target'],item['relation']
            probability=item.get('prob')
            if probability is None: probability=1./len(row['candidates']) if nodes[b].type==NodeType.OBJECT else 1.
            edge=SGMEdge(nodes[a],nodes[b],EdgeType(r),prob=probability)
            for field in ('time_since_observed','times_observed','times_state_true','time_since_state_change','times_state_changed','last_observed_state'):
                setattr(edge,field,item.get(field,0))
            edges[(a,b)]=edge
        candidate_edges=[]
        for obj in row['objects']:
            local=[]
            for loc in row['candidates']:
                edge=edges.get((loc,obj))
                if edge is None:
                    edge=SGMEdge(nodes[loc],nodes[obj],EdgeType.UNDER,prob=1./len(row['candidates']))
                    edges[(loc,obj)]=edge
                local.append(edge)
            candidate_edges.append(local)
        node_matrix=np.stack([node_feat.featurize_to_vec(n) for n in nodes.values()])
        # Public corresponding-location feature shared with Flow's registry.
        # Official NEP otherwise sees identical furniture labels inside a room.
        identity=np.zeros((len(keys),len(row['objects'])+len(row['candidates'])),dtype=np.float32)
        for i,key in enumerate(row['candidates']): identity[keys.index(key),i]=1
        for i,key in enumerate(row['objects']): identity[keys.index(key),len(row['candidates'])+i]=1
        node_matrix=np.concatenate([node_matrix[:,:-5],identity,node_matrix[:,-5:]],1)
        index=np.asarray([[keys.index(e.node2.unique_id),keys.index(e.node1.unique_id)] for e in edges.values()]).T
        attrs=np.stack([edge_feat.featurize_to_vec(e) for e in edges.values()])
        query=np.asarray([[[keys.index(e.node2.unique_id),keys.index(e.node1.unique_id)] for e in es] for es in candidate_edges])
        features=np.stack([[edge_feat.featurize_to_vec(e) for e in es] for es in candidate_edges])
        if not all(np.isfinite(x).all() for x in (node_matrix,attrs,features)): raise ValueError('Nonfinite NEP features')
        output.append({'x':torch.tensor(node_matrix,dtype=torch.float),'edge_index':torch.tensor(index,dtype=torch.long),
          'edge_attr':torch.tensor(attrs,dtype=torch.float),'query_index':torch.tensor(query,dtype=torch.long),
          'query_features':torch.tensor(features,dtype=torch.float),'scene':row['scene'],'step':row['step']})
    return output


def existing_households(cfg, out):
    """Reuse exact benchmark files, including the sealed validation/test split."""
    if 'extend_dataset' not in cfg:
        return {}
    source = (ROOT / cfg['extend_dataset']).resolve()
    manifest = read_json(source / 'manifest.json')
    if manifest['schema'] != 'joint_nep_dataset_v2' or not read_json(source/'audit.json')['passed']:
        raise ValueError('Expected an audited v2 benchmark')
    for key in ('locations', 'objects', 'steps', 'inspections_per_step', 'redraw_probability',
                'exception_probability', 'val_scenes', 'test_scenes'):
        if cfg[key] != manifest['config'][key]:
            raise ValueError(f'Cannot reuse original data after changing {key}')
    if not manifest['config']['train_scenes'] < cfg['train_scenes'] <= 100000:
        raise ValueError('Expanded training seeds must be distinct from held-out seeds')
    entries = {}
    for split, offset in [('train',1100000),('val',1200000),('test',1300000)]:
        original = manifest['splits'][split]
        if len(original) != manifest['config'][split+'_scenes']:
            raise ValueError(f'Incomplete parent split {split}')
        (out/split).mkdir(exist_ok=True)
        for i,entry in enumerate(original):
            prefix = entry['prefix']
            if prefix != f'{split}/{offset+i}':
                raise ValueError(f'Unexpected seed in {prefix}')
            for suffix in ('.public.json.gz', '.labels.json.gz', '.memory.pt', '.nep.pt'):
                original_file = source/(prefix+suffix)
                if not original_file.is_file():
                    raise FileNotFoundError(original_file)
                (out/(prefix+suffix)).symlink_to(original_file)
            entries[prefix] = entry
    return entries


def main(a):
    cfg=read_json(a.config); out=a.output
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    symbols=_import_sgm(ROOT/'vendor/sgm')
    from memsearch.dataset import make_featurizers
    nf,ef=make_featurizers(w.config().model,False,2*cfg['steps'])
    if ef.include_labels: raise RuntimeError('NEP features must not include labels')
    manifest={'schema':'joint_nep_dataset_v2','config':cfg,'splits':{},
       'protocol':'O_1:t -> positions at t+1 before next inspection',
       'controlled_extension':True,'test_used_for_training':False,
       'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    reused = {} if a.confirmation_only else existing_households(cfg, out)
    seed_offset = cfg.get('collection_seed_offset', 0)
    if reused:
        if seed_offset:
            raise ValueError('The expanded dataset must use its parent seed ranges')
        manifest['parent_manifest_hash'] = digest(read_json((ROOT/cfg['extend_dataset'])/'manifest.json'))
        print(f'Reused {len(reused)} original households; generating {cfg["train_scenes"]+cfg["val_scenes"]+cfg["test_scenes"]-len(reused)} new households', flush=True)
    checked_private_fields = False
    splits = [('train',cfg['train_scenes'],1100000),('val',cfg['val_scenes'],1200000),('test',cfg['test_scenes'],1300000)]
    if a.confirmation_only:
        splits = [('test',cfg['test_scenes'],2300000)]
        seed_offset = 0
    for split,count,offset in splits:
        offset += seed_offset
        manifest['splits'][split]=[]
        for i in range(count):
            prefix=f'{split}/{offset+i}'
            if prefix in reused:
                manifest['splits'][split].append(reused[prefix])
                continue
            pub,lab=generate(offset+i,cfg['steps'],FAMILIES[i%4],cfg)
            rows=augment_windows(pub,extract_scene(pub,symbols)); nep=nep_records(rows,nf,ef)
            if (split=='train' or a.confirmation_only) and not checked_private_fields:
                mutated=copy.deepcopy(rows[:1])
                for edge in mutated[0]['graph']['edges']:
                    edge['currently_true']=not edge.get('currently_true',False)
                mutated[0]['private_truth']={'target_locations':[7,7,7,7]}
                audit=nep_records(mutated,nf,ef)[0]
                for field in ('x','edge_index','edge_attr','query_index','query_features'):
                    assert torch.equal(nep[0][field],audit[field]),'Private label leaked into NEP input'
                checked_private_fields = True
            write_json(out/(prefix+'.public.json.gz'),pub)
            write_json(out/(prefix+'.labels.json.gz'),lab)
            torch.save(rows,out/(prefix+'.memory.pt')); torch.save(nep,out/(prefix+'.nep.pt'))
            manifest['splits'][split].append({'prefix':prefix,'public_hash':digest(pub),
              'labels_hash':digest(lab),'memory_hash':hashlib.sha256((out/(prefix+'.memory.pt')).read_bytes()).hexdigest(),
              'nep_hash':hashlib.sha256((out/(prefix+'.nep.pt')).read_bytes()).hexdigest()})
            print(f'COLLECT {split} {i+1}/{count}',flush=True)
    states,priors,_,_=hypotheses(8,cfg['exception_probability'])
    from latentworld.joint_benchmark import marginalize
    error=max(float(np.abs(marginalize(p,states,8)-1/8).max()) for p in priors)
    write_json(out/'manifest.json',manifest)
    write_json(out/'audit.json',{'passed':error<1e-10 and checked_private_fields,'single_object_marginal_max_error':error,
       'sgm_scene_sampler':True,'sgm_move_object':True,'sgm_agent_replay':True,
       'dynamics':'Custom controlled extension, not original SGM evolver',
       'test_training_access':False,'nep_label_features':False,'private_field_mutation_invariant':checked_private_fields,
       'reused_households':len(reused),'generated_households':sum(map(len,manifest['splits'].values()))-len(reused)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument("--confirmation-only", action="store_true")
    args=p.parse_args();args.config=(ORIGINAL_CWD/args.config).resolve();args.output=(ORIGINAL_CWD/args.output).resolve();main(args)
