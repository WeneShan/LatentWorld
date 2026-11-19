"""Pinned SGM simulator and public SGMAgent replay for paired medium households."""
import argparse
from collections import Counter
import copy
import hashlib
from pathlib import Path
import random
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from latentworld.common import read_json, write_json, digest, sensor
from latentworld import sgm_worker as w
from latentworld.joint_benchmark import FAMILIES
from latentworld.medium_evidence import MediumEvidence
from latentworld.medium_data import dynamics_arms, search_tasks
from latentworld.joint_baselines import ObservationBaselines
from collect_joint_benchmark import nep_records
from extract_sgm_agent_memory import _import_sgm, _context_graph, _observation_node, _serialize_graph


def house(seed, cfg):
    with w.random_stream(random.Random(seed)), w.uuid_stream(random.Random(seed+700000)):
        sampler, evolver = w.make_scene_sampler_and_evolver(w.config().scene_gen)
        sampler.min_rooms = sampler.max_rooms = cfg['rooms']
        sampler.min_objects = sampler.max_objects = cfg['initial_per_site']
        layout = {}
        for room in sampler.base_priors_graph.get_nodes(w.NodeType.ROOM):
            eligible = [e for e in room.get_edges_from_me() if e.node2.type == w.NodeType.FURNITURE
                        and 'chair' not in e.node2.category and e.prob > 0 and e.node2.get_edges_from_me()]
            chosen = random.choices(eligible, weights=[e.prob for e in eligible], k=cfg['per_room'])
            layout[room.label] = dict(Counter(e.node2.label for e in chosen))
        sampler.room_layout = layout
        scene = sampler.sample()
        rooms = scene.scene_graph.get_nodes(w.NodeType.ROOM)
        random.shuffle(rooms)
        furniture = []
        for room in rooms:
            nodes = [n for n in room.get_children_nodes() if n.type == w.NodeType.FURNITURE]
            random.shuffle(nodes)
            assert len(nodes) == cfg['per_room']
            furniture.extend(nodes)
        objects = list(scene.scene_graph.get_nodes(w.NodeType.OBJECT))
        random.shuffle(objects)
        assert len(furniture) == cfg['sites'] and len(objects) == cfg['objects']
        assert all(len(f.get_children_nodes()) == cfg['initial_per_site'] for f in furniture)
    return scene, furniture, objects, evolver


def placement(furniture, objects):
    obj_id = {o.unique_id:i for i,o in enumerate(objects)}
    loc = np.full(len(objects), -1, dtype=int)
    rel = [None]*len(objects)
    for j,f in enumerate(furniture):
        for e in f.get_edges_from_me():
            if e.node2.type == w.NodeType.OBJECT:
                i = obj_id[e.node2.unique_id]
                if loc[i] >= 0:
                    raise ValueError('Multiple parents')
                loc[i], rel[i] = j, e.type
    if min(loc) < 0:
        raise ValueError('Missing public instance')
    return loc,rel


def controlled_step(current, groups, family, partner, cfg, rng):
    pos = current.copy()
    k = cfg['sites']
    load = np.bincount(pos,minlength=k)
    fallback = 0
    for block in rng.permutation(len(groups)):
        group = groups[block]
        if rng.random() >= cfg['redraw']:
            continue
        load -= np.bincount(pos[group],minlength=k)
        for _ in range(32):
            if family == 'independent' or rng.random() < cfg['exception']:
                dest = rng.integers(k,size=4)
            elif family == 'together':
                dest = np.repeat(rng.integers(k),4)
            else:
                a = rng.integers(k)
                b = partner[a] if family == 'cross_location' else rng.integers(k)
                dest = np.repeat([a,b],2)
            if max(load+np.bincount(dest,minlength=k)) <= cfg['capacity']:
                pos[group] = dest
                break
        else:
            fallback += 1
        load += np.bincount(pos[group],minlength=k)
    return pos, fallback


def twins(seed, cfg, steps, family):
    scene, furniture, objects, evolver = house(seed,cfg)
    arms = dynamics_arms(cfg)
    if 'native' in arms:
        native, nf, no = copy.deepcopy((scene,furniture,objects))
    context,aliases = w.public_context(scene)
    candidates = [aliases[f.unique_id] for f in furniture]
    partner = np.arange(len(furniture)) ^ cfg['per_room']
    context['paired_locations'] = [[candidates[i],candidates[j]] for i,j in enumerate(partner) if i<j]
    inventory = [dict(label=o.label,category=o.label,description='instance_%02d_%s'%(i,o.label))
                 for i,o in enumerate(objects)]
    policy = np.random.default_rng(seed+200000)
    inspections = [policy.choice(len(furniture),cfg['inspections'],replace=False).tolist() for _ in range(steps)]
    public_groups, queries = search_tasks(cfg, seed, steps)
    rng = np.random.default_rng(seed+100000)
    # Pair roles inside each public quartet are private and independent of query order.
    groups = (rng.permutation(len(objects)).reshape(-1,4) if public_groups is None
              else np.stack([rng.permutation(group) for group in public_groups]))
    routine = None
    if cfg.get('routine'):
        from latentworld.household_routines import HouseholdRoutines
        routine = HouseholdRoutines(public_groups, cfg['sites'], family, rng)
    with w.random_stream(random.Random(seed+300000)), w.uuid_stream(random.Random(seed+400000)):
        if 'native' in arms:
            if type(evolver).__name__!='PriorsSceneEvolver':
                raise ValueError('Incorrect native dynamics')
            evolver.add_or_remove_objs = False
            evolver.scene_max_objs_per_furniture = cfg['capacity']
            evolver.set_new_scene(native)
        for arm in arms:
            fs, objs = (nf,no) if arm=='native' else (furniture,objects)
            events, targets, windows = [], [], []
            initial, relations = placement(fs,objs)
            if routine is not None:
                start = routine.locations()
                for i in np.flatnonzero(start != initial):
                    scene.move_object(objs[i], fs[initial[i]], fs[start[i]], relations[i])
                initial, relations = placement(fs, objs)
                if not np.array_equal(start, initial):
                    raise ValueError('SGM initial routine placement mismatch')
            loc = initial.copy()
            fallback = changes = 0
            for t,inspect in enumerate(inspections,1):
                world = {candidates[j]:[dict(inventory[i], object_id=objs[i].unique_id,relation=relations[i].value)
                                        for i in np.flatnonzero(loc==j)] for j in inspect}
                window = []
                for j in inspect:
                    event = sensor(world,candidates[j],seed,len(events)+1,probability=1.)
                    assert len(event['records']) == int((loc==j).sum())
                    window.append(len(events))
                    events.append({'observation':event})
                windows.append(window)
                if arm=='native':
                    evolver.evolve()
                else:
                    if routine is None:
                        dest, exhausted = controlled_step(loc,groups,family,partner,cfg,rng)
                    else:
                        dest = routine.advance(rng, 1. if t in cfg['times'] else cfg['redraw'])
                        exhausted = 0
                    fallback += exhausted
                    for i in np.flatnonzero(dest!=loc):
                        scene.move_object(objs[i],fs[loc[i]],fs[dest[i]],relations[i])
                newloc, relations = placement(fs,objs)
                if arm=='controlled' and not np.array_equal(dest,newloc):
                    raise ValueError('Simulator move disagrees with requested placement')
                assert np.bincount(newloc,minlength=cfg['sites']).max() <= cfg['capacity']
                changes += int((newloc!=loc).sum())
                targets.append(newloc.tolist())
                loc = newloc
            public = dict(seed=seed,context=context,candidates=candidates,objects=inventory,steps=events,
                          windows=windows,queries=queries)
            if routine is not None:
                public.update(support=routine.support.tolist(), reset=[t+1 in cfg['times'] for t in range(steps)])
            yield arm, public, dict(initial=initial.tolist(),target=targets,
                            family=family if arm=='controlled' else 'native',changes=changes,fallback=fallback)


def replay(public, cfg, symbols):
    Agent,Edge,EdgeType,Graph,Node,NodeType,PriorsGraph,Scene,TaskType = symbols
    graph,nodes = _context_graph(public['context'],Graph,Node,NodeType,Edge,EdgeType)
    agent = Agent(PriorsGraph([]),TaskType.PREDICT_LOC,constant_prior_probs=True,observation_prob=1.,
                  memorization_baseline=False,use_priors=False,use_model=False,reverse_edges=True)
    agent.transition_to_new_scene(Scene(graph))
    mem = MediumEvidence(public['context'],public['objects'],public['candidates'])
    base = (None if cfg.get('routine') else
            ObservationBaselines(public['objects'],public['candidates'],cfg['redraw']))
    for t,window in enumerate(public['windows'],1):
        events = [public['steps'][i]['observation'] for i in window]
        for e in events:
            agent.receive_observation(_observation_node({'observation':e},nodes,Node,NodeType,Edge,EdgeType))
        graph = _serialize_graph(agent)
        existing = {n['key'] for n in graph['nodes']}
        graph['nodes'].extend(dict(mem.nodes[k]) for k in mem.objects if k not in existing)
        mem.window(events)
        if base is not None:
            base.observe(events)
        yield dict(graph=graph,scene=public['seed'],step=t,objects=mem.objects,candidates=mem.locations,
                   evidence=mem.snapshot(),absence_only=mem.absence_only(),observation=events[-1],
                   co_compact=mem.sample_counts(np.random.default_rng([public['seed'],t]),cfg['co_caps'],cfg['unknown_cap']),
                   public_query=public['queries'][t-1],test_accessed=False), (base.marginals() if base is not None else None)
        agent.step()


def save_torch(path, value):
    temp = path.with_name(path.name+'.tmp')
    torch.save(value,temp)
    temp.replace(path)


def collect(args):
    from memsearch.dataset import make_featurizers
    cfg = read_json(args.config)
    nf,ef = make_featurizers(w.config().model,False,cfg['steps'])
    assert not ef.include_labels
    symbols = _import_sgm(ROOT/'vendor/sgm')
    if args.split=='test' and (not args.lock or not args.lock.is_file()):
        raise ValueError('Confirmation data requires locked checkpoints')
    count = args.limit or cfg[args.split]
    for i in range(count):
        seed = cfg['offsets'][args.split]+i
        directory = args.dataset/args.split/str(seed)
        directory.mkdir(parents=True,exist_ok=True)
        marker = directory/'complete.json'
        signature = digest([cfg,args.steps or cfg['steps']])
        if marker.exists():
            if read_json(marker)['protocol'] != signature:
                raise ValueError('Incompatible existing dataset shard')
            continue
        family = FAMILIES[i%4] if 'controlled' in dynamics_arms(cfg) else 'native'
        if cfg.get('routine'):
            family = ('linked', 'independent')[i % 2]
        initial = None
        hashes = {}
        for arm,pub,lab in twins(seed,cfg,args.steps or cfg['steps'],family):
            if initial is not None and initial != lab['initial']:
                raise ValueError('Twins did not start together')
            initial = lab['initial']
            prefix = directory/arm
            write_json(prefix.with_suffix('.public.json.gz'),pub)
            write_json(prefix.with_suffix('.labels.json.gz'),lab)
            rows,neps,base = [],[],[]
            for row,probs in replay(pub,cfg,symbols):
                row['test_accessed'] = args.split=='test'
                nrow = nep_records([row],nf,ef)[0]
                # Query features already exist verbatim in the directed message edges.
                edge_lookup = {tuple(key):n for n,key in enumerate(nrow['edge_index'].T.tolist())}
                qi = nrow.pop('query_index')
                index = torch.tensor([[edge_lookup[tuple(pair)] for pair in obj] for obj in qi.tolist()])
                if not torch.equal(nrow['edge_attr'][index],nrow.pop('query_features')):
                    raise ValueError('Inconsistent candidate feature projection')
                nrow['query_rows'] = index.to(torch.int16)
                neps.append(nrow)
                rows.append(row)
                if probs is not None:
                    base.append({k:v.astype('float32') for k,v in probs.items()})
            save_torch(prefix.with_suffix('.nep.pt'),neps)
            # Transient public rows are converted to graph shards by the modern LG-VAE interpreter.
            save_torch(prefix.with_suffix('.records.pt'),rows)
            if base:
                with prefix.with_suffix('.baselines.npz').open('wb') as f:
                    np.savez_compressed(f,**{k:np.stack([d[k] for d in base]) for k in base[0]})
            for suffix in ('.public.json.gz','.labels.json.gz'):
                artifact = prefix.with_suffix(suffix)
                hashes[artifact.name] = hashlib.sha256(artifact.read_bytes()).hexdigest()
            print('collected',args.split,seed,arm,'moves',lab['changes'],'fallback',lab['fallback'],flush=True)
        write_json(marker,dict(protocol=signature,seed=seed,family=family,sha256=hashes))
    write_json(args.dataset/args.split/'manifest.json',dict(protocol=signature,layouts=count,offset=cfg['offsets'][args.split],
               steps=args.steps or cfg['steps'],schema=cfg['schema'],arms=list(dynamics_arms(cfg))))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--split',required=True)
    p.add_argument('--lock',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--steps',type=int)
    collect(p.parse_args())
