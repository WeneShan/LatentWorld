"""Parallel SGM simulator collector for Benchmark 2 (432 houses: Q=6, K=4, linked/mixed/independent)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import random
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from collect_joint_medium import house, placement, replay, save_torch
from extract_sgm_agent_memory import _import_sgm
from latentworld.common import digest, read_json, sensor, write_json
from latentworld.complex_routines import ComplexHouseholdRoutines, FAMILIES_V2, complex_search_tasks
from latentworld import sgm_worker as w


def generate_complex_house(seed, cfg, steps, family):
    scene, furniture, objects, _ = house(seed, cfg)
    context, aliases = w.public_context(scene)
    candidates = [aliases[f.unique_id] for f in furniture]
    inventory = [
        dict(label=o.label, category=o.label, description='instance_%02d_%s' % (i, o.label))
        for i, o in enumerate(objects)
    ]
    policy = np.random.default_rng(seed + 200000)
    inspections = [policy.choice(len(furniture), cfg['inspections'], replace=False).tolist() for _ in range(steps)]
    public_groups, queries = complex_search_tasks(cfg, seed, steps)
    rng = np.random.default_rng(seed + 100000)
    routine = ComplexHouseholdRoutines(
        public_groups,
        cfg['sites'],
        family,
        rng,
        k=cfg['candidates_per_object'],
        mixed_coupled=cfg['mixed_coupled_size'],
    )

    events, targets, windows = [], [], []
    initial, relations = placement(furniture, objects)
    start = routine.locations()
    for i in np.flatnonzero(start != initial):
        scene.move_object(objects[i], furniture[initial[i]], furniture[start[i]], relations[i])
    initial, relations = placement(furniture, objects)
    if not np.array_equal(start, initial):
        raise ValueError('SGM initial complex routine placement mismatch')

    loc = initial.copy()
    changes = 0
    for t, inspect in enumerate(inspections, 1):
        world = {
            candidates[j]: [
                dict(inventory[i], object_id=objects[i].unique_id, relation=relations[i].value)
                for i in np.flatnonzero(loc == j)
            ]
            for j in inspect
        }
        window = []
        for j in inspect:
            event = sensor(world, candidates[j], seed, len(events) + 1, probability=1.0)
            assert len(event['records']) == int((loc == j).sum())
            window.append(len(events))
            events.append({'observation': event})
        windows.append(window)

        dest = routine.advance(rng, 1.0 if t in cfg['times'] else cfg['redraw'])
        for i in np.flatnonzero(dest != loc):
            scene.move_object(objects[i], furniture[loc[i]], furniture[dest[i]], relations[i])
        newloc, relations = placement(furniture, objects)
        if not np.array_equal(dest, newloc):
            raise ValueError('Simulator move disagrees with requested complex placement')
        if np.bincount(newloc, minlength=cfg['sites']).max() > cfg['capacity']:
            raise ValueError('Furniture capacity exceeded')
        changes += int((newloc != loc).sum())
        targets.append(newloc.tolist())
        loc = newloc

    public = dict(
        seed=seed,
        context=context,
        candidates=candidates,
        objects=inventory,
        steps=events,
        windows=windows,
        queries=queries,
        support=routine.support.tolist(),
        reset=[t + 1 in cfg['times'] for t in range(steps)],
    )
    labels = dict(
        initial=initial.tolist(),
        target=targets,
        changes=changes,
        fallback=0,
        **routine.private_metadata(),
    )
    return public, labels


def _collect_one(task):
    i, split, cfg, dataset_str, steps, signature = task
    dataset = Path(dataset_str)
    seed = cfg['offsets'][split] + i
    directory = dataset / split / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / 'complete.json'
    if marker.exists():
        if read_json(marker)['protocol'] != signature:
            raise ValueError(f'Incompatible existing shard: {directory}')
        return seed, 'cached'

    family = FAMILIES_V2[i % len(FAMILIES_V2)]
    symbols = _import_sgm(ROOT / 'vendor/sgm')
    pub, lab = generate_complex_house(seed, cfg, steps, family)
    prefix = directory / 'controlled'
    write_json(prefix.with_suffix('.public.json.gz'), pub)
    write_json(prefix.with_suffix('.labels.json.gz'), lab)

    rows = []
    for row, _ in replay(pub, cfg, symbols):
        row['test_accessed'] = (split == 'test')
        rows.append(row)
    save_torch(prefix.with_suffix('.records.pt'), rows)

    hashes = {
        artifact.name: hashlib.sha256(artifact.read_bytes()).hexdigest()
        for artifact in (prefix.with_suffix('.public.json.gz'), prefix.with_suffix('.labels.json.gz'))
    }
    write_json(marker, dict(protocol=signature, seed=seed, family=family, sha256=hashes))
    return seed, f'{family}:moves={lab["changes"]}'


def collect(args):
    cfg = read_json(args.config)
    steps = args.steps or cfg['steps']
    signature = digest([cfg, steps])
    for split in args.splits:
        count = args.limit or cfg[split]
        tasks = [(i, split, cfg, str(args.dataset), steps, signature) for i in range(count)]
        done = 0
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for seed, status in pool.map(_collect_one, tasks):
                    done += 1
                    if done == 1 or done % 24 == 0 or done == count:
                        print(f'[{split}] {done}/{count} seed={seed} ({status})', flush=True)
        else:
            for task in tasks:
                seed, status = _collect_one(task)
                done += 1
                if done == 1 or done % 24 == 0 or done == count:
                    print(f'[{split}] {done}/{count} seed={seed} ({status})', flush=True)
        write_json(
            args.dataset / split / 'manifest.json',
            dict(
                protocol=signature,
                layouts=count,
                offset=cfg['offsets'][split],
                steps=steps,
                schema=cfg['schema'],
                arms=['controlled'],
            ),
        )
        print(f'Finished split {split}: {count} houses', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int)
    p.add_argument('--steps', type=int)
    collect(p.parse_args())
