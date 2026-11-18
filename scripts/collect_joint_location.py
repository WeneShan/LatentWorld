#!/usr/bin/env python
"""Run with the pinned SGM interpreter; labels never enter the public tape."""
import argparse
import copy
import hashlib
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from latentworld.common import read_json, write_json, digest, sensor
from latentworld.joint_evidence import ExactBelief, augment_rows, object_key
ORIGINAL_CWD=Path.cwd()
from latentworld import sgm_worker as w
from extract_sgm_agent_memory import extract_scene, _import_sgm


def small_world(seed):
    rng = random.Random(seed)
    with w.random_stream(rng), w.uuid_stream(random.Random(seed+700000)):
        sampler, _ = w.make_scene_sampler_and_evolver(w.config().scene_gen)
        # Actual SGM sampled priors, four interchangeable supports in each room.
        sampler.room_layout = {'bedroom': {'desk': 4}, 'kitchen': {'counter_top': 4},
                               'bathroom': {'sink': 4}, 'living_room': {'dining_table': 4}}
        sampler.min_rooms = sampler.max_rooms = 4
        sampler.min_objects = sampler.max_objects = 1
        scene = sampler.sample()
        groups = {}
        for n in scene.scene_graph.get_nodes(w.NodeType.FURNITURE):
            groups.setdefault(n.category, []).append(n)
        furniture = rng.choice([v for v in groups.values() if len(v) == 4])
        objects = [e.node2 for n in furniture for e in n.get_edges_from_me()
                   if e.node2.type == w.NodeType.OBJECT]
        rng.shuffle(objects)
        objects = objects[:2]
        if len(objects) != 2:
            raise ValueError('SGM failed to sample target objects')
        for i, obj in enumerate(objects):
            obj.description = f'instance_{i}_{obj.description}'
        keep = set(furniture+objects)
        pending = list(keep)
        while pending:
            for parent in pending.pop().get_parent_nodes():
                if parent not in keep:
                    keep.add(parent); pending.append(parent)
        for n in list(scene.scene_graph.nodes):
            if n not in keep:
                scene.scene_graph.remove_node(n)
        relations = [next(e.type for n in furniture for e in n.get_edges_from_me()
                          if e.node2 is obj) for obj in objects]
    return scene, furniture, objects, relations


def generate(seed, steps, regime, forced=None):
    scene, furniture, objects, relations = small_world(seed)
    context, aliases = w.public_context(scene)
    candidates = [aliases[f.unique_id] for f in furniture]
    inventory = [{'description': o.description, 'category': o.category, 'label': o.label} for o in objects]
    rng, policy = random.Random(seed+100000), random.Random(seed+200000)
    belief = ExactBelief()
    location = None
    public, labels = [], []
    for t in range(1, steps+1):
        if forced is not None:
            location, inspect = forced[t-1]
        else:
            if location is None or rng.random() < .2:
                a = rng.randrange(4)
                location = [a, a if regime else rng.randrange(4)]
            inspect = policy.randrange(4)
        for i, obj in enumerate(objects):
            old = next(f for f in furniture if any(e.node2 is obj for e in f.get_edges_from_me()))
            scene.move_object(obj, old, furniture[location[i]], relations[i])
        world = {aliases[f.unique_id]: [{'object_id': e.node2.unique_id,
                 'description': e.node2.description, 'category': e.node2.category,
                 'label': e.node2.label, 'relation': e.type.value}
                 for e in f.get_edges_from_me() if e.node2.type == w.NodeType.OBJECT] for f in furniture}
        actual = [next(j for j, f in enumerate(furniture) if any(
            x['object_id'] == o.unique_id for x in world[aliases[f.unique_id]])) for o in objects]
        assert actual == list(location)
        # Candidate order changes only category indices, never the target fact.
        perm=list(range(4)); random.Random(seed+t+400000).shuffle(perm)
        inverse=[perm.index(j) for j in range(4)]
        reordered=[candidates[j] for j in perm]
        assert all(reordered[inverse[j]]==candidates[j] for j in actual)
        event = sensor(world, candidates[inspect], seed, t, probability=1.)
        observed = {x['description'] for x in event['records']}
        assert observed == {o.description for i, o in enumerate(objects) if actual[i] == inspect}
        public.append({'query': inventory[0], 'observation': event})
        posterior = belief.update(inspect, [o.description in observed for o in objects]) if forced is None else None
        labels.append({'time': t, 'target_locations': actual, 'oracle_joint': None if posterior is None else posterior.tolist()})
    tape = {'schema': 'joint_public_v1', 'seed': seed, 'context': context,
            'objects': inventory, 'candidates': candidates, 'steps': public}
    labels = {'schema': 'joint_labels_v1', 'seed': seed, 'hidden_regime': regime, 'steps': labels}
    return tape, labels


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True); p.add_argument('--smoke', action='store_true')
    a=p.parse_args(); cfg=read_json(ORIGINAL_CWD/a.config); out=(ORIGINAL_CWD/a.output).resolve()
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    symbols=_import_sgm(ROOT/'vendor/sgm')
    # First exercise the unmodified sampler/evolver and existing observation path.
    native, truth, _=w.collect_scene(w.config(), 960001, 3, 1.)
    for step, target in zip(native['steps'], truth['steps']):
        event=step['observation']; values=target['world'][event['location']]
        assert sorted(x['description'] for x in values)==sorted(x['description'] for x in event['records'])
    write_json(out/'native_audit.json', {'passed': True, 'steps': 3, 'public_hash': digest(native),
                                       'truth_hash': digest(truth), 'test_accessed': False})
    manifest={'schema': 'joint_location_dataset_v1', 'splits': {}, 'test_accessed': False,
              'dynamic': 'controlled extension; .8 stay + .2 shared/independent uniform redraw',
              'source_hashes': {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in [Path(__file__), ROOT/'vendor/sgm/memsearch/scene.py', ROOT/'vendor/sgm/memsearch/agents.py', ROOT/'scripts/extract_sgm_agent_memory.py', ROOT/'src/latentworld/joint_evidence.py']}}
    for split, count, offset in [('train',cfg['train_scenes'],970000),('val',cfg['val_scenes'],980000)]:
        manifest['splits'][split]=[]
        for i in range(2 if a.smoke else count):
            seed=offset+i
            pub, lab=generate(seed, 5 if a.smoke else cfg['steps'], i%2)
            rows=augment_rows(pub,extract_scene(pub,symbols))
            prefix=f'{split}/{seed}'
            write_json(out/(prefix+'.public.json.gz'),pub)
            write_json(out/(prefix+'.labels.json.gz'),lab)
            # torch is only a container; encoder is run in a different interpreter.
            import torch
            torch.save(rows,out/(prefix+'.memory.pt'))
            manifest['splits'][split].append({'prefix':prefix,'public_hash':digest(pub),'labels_hash':digest(lab),'memory_hash':hashlib.sha256((out/(prefix+'.memory.pt')).read_bytes()).hexdigest()})
            print(f'COLLECT {split} {i+1}/{count}',flush=True)
    # Real SGM worlds differing only in co-inspection, with equal edge summaries.
    manifest['probes']=[]
    for i in range(2 if a.smoke else 20):
        seed=990000+i
        sequences={
          'co_a':[([0,0],0)]+[([0,0],0)]*5+[([1,1],0)]*5+[([0,0],0)],
          'co_b':[([0,0],0)]+[([0,1],0)]*5+[([1,0],0)]*5+[([0,0],0)],
          'one':[([0,0],1)]*9+[([0,0],0)], 'ten':[([0,0],0)]*10}
        group={}
        for name, forced in sequences.items():
            pub,_=generate(seed,len(forced),0,forced)
            row=augment_rows(pub,extract_scene(pub,symbols))[-1]
            group[name]={'row':row,'public':pub}
        assert group['co_a']['row']['evidence']==group['co_b']['row']['evidence']
        assert group['co_a']['row']['co_observation']!=group['co_b']['row']['co_observation']
        import torch
        path=f'probe_{i}.pt'; torch.save(group,out/path); manifest['probes'].append(path)
    write_json(out/'manifest.json',manifest)
    write_json(out/'audit.json', {'passed':True,'target_mapping':1.,'local_sensor_consistency':1.,
        'same_edge_different_co_pairs':len(manifest['probes']),'test_accessed':False,
        'label_boundary':'Only *.labels.json.gz contains hidden positions, regime and oracle posterior'})

if __name__=='__main__': main()
