"""Upgrade 2A: Frozen-Weight OOD Stress Tests Breaking Generator Assumptions (ZERO Retraining!).

Generates 3 fresh held-out OOD test splits (96 unseen houses each: 32 linked / 32 mixed / 32 independent):
  1. slow_r005: true redraw rate r = 0.05 (all frozen models still assume r = 0.20!)
  2. fast_r040: true redraw rate r = 0.40 (all frozen models still assume r = 0.20!)
  3. noisy_couple_080: true r = 0.20, coupled objects follow group mode with p = 0.80 (20% stochastic breakaway!)
Encodes each split with the exact same frozen LG-VAE and evaluates frozen V4 Flow/AR, V3d Flow, V2 Gated Pair Flow,
Online Chow-Liu Forest (still assuming r = 0.20), and Single-Object Bayesian (still assuming r = 0.20).
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from latentworld.common import read_json, sensor, write_json
from latentworld.complex_data import answer, evaluations, private_house, public_house
from latentworld.complex_routines import (
    ComplexHouseholdRoutines,
    FAMILIES_V2,
    complex_search_tasks,
    complex_training_marginals,
)

OOD_SPECS = {
    'slow_r005': dict(offset=7400000, count=96, true_redraw=0.05, p_follow=1.0),
    'fast_r040': dict(offset=7500000, count=96, true_redraw=0.40, p_follow=1.0),
    'noisy_couple_080': dict(offset=7600000, count=96, true_redraw=0.20, p_follow=0.80),
}


def advance_ood(routine, rng, redraw, p_follow):
    for gi, g in enumerate(routine.groups):
        group_jumped = rng.random() < redraw
        if group_jumped:
            routine.group_modes[gi] = int(rng.integers(routine.k))
        m = routine.group_modes[gi]
        for obj in g:
            if routine.coupled[obj]:
                if group_jumped:
                    if p_follow >= 1.0 or rng.random() < p_follow:
                        routine.alts[obj] = routine.mode_maps[obj, m]
                    else:
                        # Stochastic routine breakaway (e.g., charger left behind at another site).
                        routine.alts[obj] = int(rng.integers(routine.k))
            elif rng.random() < redraw:
                routine.alts[obj] = int(rng.integers(routine.k))
    return routine.locations()


def generate_ood_house(seed, cfg, steps, family, true_redraw, p_follow):
    from collect_joint_medium import house, placement
    from latentworld import sgm_worker as w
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
    if p_follow < 1.0:
        for obj in range(len(objects)):
            if routine.coupled[obj] and rng.random() >= p_follow:
                routine.alts[obj] = int(rng.integers(routine.k))

    events, targets, windows = [], [], []
    initial, relations = placement(furniture, objects)
    start = routine.locations()
    for i in np.flatnonzero(start != initial):
        scene.move_object(objects[i], furniture[initial[i]], furniture[start[i]], relations[i])
    initial, relations = placement(furniture, objects)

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
            window.append(len(events))
            events.append({'observation': event})
        windows.append(window)

        step_r = 1.0 if t in cfg['times'] else true_redraw
        dest = advance_ood(routine, rng, step_r, p_follow)
        for i in np.flatnonzero(dest != loc):
            scene.move_object(objects[i], furniture[loc[i]], furniture[dest[i]], relations[i])
        newloc, relations = placement(furniture, objects)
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
        true_redraw=true_redraw,
        p_follow=p_follow,
        **routine.private_metadata(),
    )
    return public, labels


def _collect_ood_one(task):
    from collect_joint_medium import replay, save_torch
    from extract_sgm_agent_memory import _import_sgm
    i, split_name, spec, cfg, ood_root_str = task
    ood_root = Path(ood_root_str)
    seed = spec['offset'] + i
    directory = ood_root / split_name / str(seed)
    marker = directory / 'complete.json'
    if marker.exists():
        return 'cached'
    directory.mkdir(parents=True, exist_ok=True)
    family = FAMILIES_V2[i % len(FAMILIES_V2)]
    symbols = _import_sgm(ROOT / 'vendor/sgm')
    pub, lab = generate_ood_house(seed, cfg, cfg['steps'], family, spec['true_redraw'], spec['p_follow'])
    prefix = directory / 'controlled'
    write_json(prefix.with_suffix('.public.json.gz'), pub)
    write_json(prefix.with_suffix('.labels.json.gz'), lab)
    rows = []
    for row, _ in replay(pub, cfg, symbols):
        row['test_accessed'] = True
        rows.append(row)
    save_torch(prefix.with_suffix('.records.pt'), rows)
    write_json(marker, dict(split=split_name, seed=seed, family=family, **spec))
    return 'built'


def collect_ood_splits(ood_root, cfg, workers=4):
    for split_name, spec in OOD_SPECS.items():
        tasks = [(i, split_name, spec, cfg, str(ood_root)) for i in range(spec['count'])]
        pending = [t for t in tasks if not (ood_root / split_name / str(spec['offset'] + t[0]) / 'complete.json').exists()]
        if pending:
            print(f'Generating {len(pending)}/{spec["count"]} OOD houses for {split_name}...', flush=True)
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as ex:
                for idx, _ in enumerate(ex.map(_collect_ood_one, pending), 1):
                    if idx % 24 == 0 or idx == len(pending):
                        print(f'  [{split_name}] {idx}/{len(pending)}', flush=True)
        else:
            print(f'[{split_name}] all {spec["count"]} OOD houses already cached.', flush=True)


@torch.no_grad()
def eval_ood_split(split_name, files, cfg, run, v2_run, ood_cache_run, best_cl, device):
    from latentworld.complex_flow import ComplexEdgeGatedPairForecaster, sample_pairs_k
    from latentworld.complex_graphical import OnlineChowLiuForest, binary_auroc_auprc
    from latentworld.complex_metrics import sample_independent_marginals
    from latentworld.complex_v3_flow import LocalGateDualTimescaleForecaster
    from latentworld.complex_v4_flow import V4BeliefPropLocalGateForecaster
    from latentworld.extended_metrics import score_extended
    from latentworld.medium_data import load_pt
    from run_complex_benchmark import condition_batch
    from run_complex_v3_val import condition_v3

    refs = evaluations(files, cfg)
    cache_root = ood_cache_run / 'cache'
    k = cfg['candidates_per_object']
    pubs = {f: public_house(f) for f in files}
    privs = {f: private_house(f) for f in files}

    out_json = run / f'ood_{split_name}_summary.json'
    if out_json.exists():
        return read_json(out_json)

    # All models STILL assume training r = 0.20 (misspecified for slow_r005 & fast_r040!).
    assumed_r = cfg['redraw']
    results = {}
    edge_auroc_mix = {}

    # 1. Single-Object Bayesian (assuming r = 0.20)
    bayes_rows = []
    bayes_cache = {f: complex_training_marginals(pubs[f]['history'], pubs[f]['reset'], assumed_r) for f in files}
    for seed in cfg['seeds']:
        for f, t in refs:
            hid = int(f.parent.name)
            p = bayes_cache[f][t, pubs[f]['queries'][t]]
            draws = sample_independent_marginals(p, cfg['evaluation_samples'], np.random.default_rng([seed, hid, t, 77001]))
            m = score_extended(draws, answer(f, t), k=k, hit_k=k, tie_rng=np.random.default_rng([seed, hid, t, 555]))
            bayes_rows.append(dict(family=privs[f]['family'], reset=bool(pubs[f]['reset'][t]), **m))
    results['bayesian'] = bayes_rows

    # 2. Online Smoothed Chow-Liu Forest (val-locked hyperparams, still assuming r = 0.20)
    clf = OnlineChowLiuForest(
        redraw=assumed_r,
        alpha=best_cl['alpha'],
        mi_thresh=best_cl['mi_thresh'],
        beta=best_cl['beta'],
        use_partial=best_cl['use_partial'],
    )
    cl_rows, cl_mix_y, cl_mix_s = [], [], []
    for seed in cfg['seeds']:
        for f, t in refs:
            hid = int(f.parent.name)
            pub = pubs[f]
            draws, st = clf.sample(pub['history'], pub['reset'], pub['queries'][t], t, samples=cfg['evaluation_samples'], rng=np.random.default_rng([seed, hid, t, 88001]))
            m = score_extended(draws, answer(f, t), k=k, hit_k=k, tie_rng=np.random.default_rng([seed, hid, t, 555]))
            cl_rows.append(dict(family=privs[f]['family'], reset=bool(pub['reset'][t]), **m))
            if seed == cfg['seeds'][0] and privs[f]['family'] == 'mixed':
                q_objs = pub['queries'][t]
                coup = privs[f]['coupled']
                for a in range(len(q_objs)):
                    for b in range(a + 1, len(q_objs)):
                        cl_mix_y.append(1 if (coup[q_objs[a]] and coup[q_objs[b]]) else 0)
                        cl_mix_s.append(float(st['mi'][a, b]))
    results['chow_liu_forest'] = cl_rows
    edge_auroc_mix['chow_liu_MI'] = binary_auroc_auprc(cl_mix_y, cl_mix_s)

    # 3. Frozen neural models (ZERO retraining!): v4_flow, v4_ar, v3d_flow, gated_pair_flow
    specs = [
        ('v4_flow', V4BeliefPropLocalGateForecaster, run, 'v4_flow.pt', 'flow', True, dict(relation_window=60, redraw=assumed_r)),
        ('v4_ar', V4BeliefPropLocalGateForecaster, run, 'v4_ar.pt', 'ar', True, dict(relation_window=60, redraw=assumed_r)),
        ('v3d_flow', LocalGateDualTimescaleForecaster, run, 'v3d_flow.pt', 'flow', True, dict(relation_window=60)),
        ('gated_pair_flow', ComplexEdgeGatedPairForecaster, v2_run, 'gated_pair_flow.pt', 'flow', False, dict()),
    ]
    for name, cls, root_dir, fname, alg, is_v3, extra_kw in specs:
        rows = []
        mix_y, mix_g = [], []
        for seed in cfg['seeds']:
            hist_arg = cfg['steps'] if is_v3 else cfg['history']
            model = cls(cfg['width'], hist_arg, k=k, **extra_kw).to(device)
            model.load_state_dict(load_pt(root_dir / str(seed) / fname)['model'])
            model.eval()
            for i in range(0, len(refs), 16):
                chunk = refs[i:i + 16]
                cond = condition_v3(model, chunk, cfg, cache_root, device) if is_v3 else condition_batch(model, chunk, cfg, ood_cache_run, device)
                draws = sample_pairs_k(model, cond, cfg['evaluation_samples'], alg)
                gates = cond[4].cpu().numpy()
                for (f, t), d, gmat in zip(chunk, draws, gates):
                    hid = int(f.parent.name)
                    m = score_extended(d, answer(f, t), k=k, hit_k=k, tie_rng=np.random.default_rng([seed, hid, t, 555]))
                    rows.append(dict(family=privs[f]['family'], reset=bool(pubs[f]['reset'][t]), **m))
                    if privs[f]['family'] == 'mixed':
                        q_objs = pubs[f]['queries'][t]
                        coup = privs[f]['coupled']
                        for a in range(len(q_objs)):
                            for b in range(a + 1, len(q_objs)):
                                mix_y.append(1 if (coup[q_objs[a]] and coup[q_objs[b]]) else 0)
                                mix_g.append(float(gmat[a, b]))
        results[name] = rows
        edge_auroc_mix[f'{name}_gate'] = binary_auroc_auprc(mix_y, mix_g)
        print(f'[{split_name}] {name}: 6-cell Brier={np.mean([r["joint_brier"] for r in rows]):.4f}, FA={np.mean([r["found_all"] for r in rows]):.2%}', flush=True)

    summary = {'edge_auroc_mix': edge_auroc_mix, 'metrics': {}}
    for name, rows in results.items():
        summary['metrics'][name] = {}
        for fam in FAMILIES_V2:
            for rst in (True, False):
                cell = f'{fam}_{"redraw" if rst else "ordinary"}'
                sub = [r for r in rows if r['family'] == fam and r['reset'] == rst]
                summary['metrics'][name][cell] = dict(
                    found_all=float(np.mean([r['found_all'] for r in sub])),
                    avg_checks=float(np.mean([r['avg_checks'] for r in sub])),
                    hit_at_m=float(np.mean([r['hit_at_m'] for r in sub])),
                    joint_brier=float(np.mean([r['joint_brier'] for r in sub])),
                    joint_nll=float(np.mean([r['joint_nll'] for r in sub])),
                )
        summary['metrics'][name]['ALL'] = dict(
            found_all=float(np.mean([r['found_all'] for r in rows])),
            avg_checks=float(np.mean([r['avg_checks'] for r in rows])),
            hit_at_m=float(np.mean([r['hit_at_m'] for r in rows])),
            joint_brier=float(np.mean([r['joint_brier'] for r in rows])),
            joint_nll=float(np.mean([r['joint_nll'] for r in rows])),
        )
    write_json(out_json, summary)
    return summary


def write_ood_report(run, summaries):
    lines = [
        '# Upgrade 2A: Frozen-Weight OOD Stress Tests (Zero Retraining · 96 Unseen Houses per Regime · 3 Seeds)',
        '',
        'All neural models (`v4_flow`, `v4_ar`, `v3d_flow`, `gated_pair_flow`) were trained ONLY at `r = 0.20, p_follow = 1.0`.',
        'All models (including `chow_liu_forest` and `bayesian`) are evaluated frozen under the misspecified assumption `r = 0.20` (never told test perturbations).',
        '',
    ]
    for split_name, title in [
        ('slow_r005', 'Regime 1: Misspecified Slow Redraw (`r_true = 0.05` vs assumed `0.20`)'),
        ('fast_r040', 'Regime 2: Misspecified Fast Redraw (`r_true = 0.40` vs assumed `0.20`)'),
        ('noisy_couple_080', 'Regime 3: Imperfect Stochastic Coupling (`p_follow = 0.80`, 20% breakaway, `r = 0.20`)'),
    ]:
        s = summaries[split_name]
        lines += [
            f'## {title}',
            '',
            '| Predictor | 6-Cell Brier ↓ | 6-Cell FA ↑ | 6-Cell Checks ↓ | 6-Cell Hit@4 ↑ | 6-Cell NLL ↓ | `linked_ord` Brier | `mixed_ord` Brier / FA / NLL | `indep_ord` Brier |',
            '|---|---:|---:|---:|---:|---:|---:|---|---:|',
        ]
        for m in ('v4_flow', 'v4_ar', 'v3d_flow', 'gated_pair_flow', 'chow_liu_forest', 'bayesian'):
            a = s['metrics'][m]['ALL']
            lo = s['metrics'][m]['linked_ordinary']
            mo = s['metrics'][m]['mixed_ordinary']
            io = s['metrics'][m]['independent_ordinary']
            lines.append(
                f'| {m} | {a["joint_brier"]:.4f} | {a["found_all"]:.2%} | {a["avg_checks"]:.2f} '
                f'| {a["hit_at_m"]:.2%} | {a["joint_nll"]:.4f} | {lo["joint_brier"]:.4f} '
                f'| {mo["joint_brier"]:.4f} / {mo["found_all"]:.2%} / {mo["joint_nll"]:.2f} | {io["joint_brier"]:.4f} |'
            )
        lines.append('')
        lines.append('Mixed-only hidden-edge AUROC / AUPRC: ' + ', '.join(
            f'`{k}`={v[0]:.4f}/{v[1]:.4f}' for k, v in s['edge_auroc_mix'].items()
        ))
        lines.append('')
    out_md = run / 'upgrade2a_ood_stress_tests.md'
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def encode_ood_split(files, cfg, run, device):
    from torch_geometric.data import Batch
    from latentworld.joint_pair_codec import tensorize_window
    from latentworld.medium_data import load_pt, save_pt
    from run_complex_benchmark import cache_location
    from train_joint_medium import setup

    model, _, stats, proto = setup(cfg, device)
    encoded = 0
    for f in files:
        dest = cache_location(run, f)
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows = load_pt(f.with_suffix('.records.pt'))
        objects, furniture, cache = [], [], {}
        for i in range(0, len(rows), 4):
            chunk = [
                tensorize_window(r, proto['relations'], proto['base_config'], cache, public_evaluation=True)
                for r in rows[i:i + 4]
            ]
            with torch.no_grad():
                z, _ = model.encode(Batch.from_data_list([item['data'] for item in chunk]).to(device))
                z = (z - stats['mean']) / stats['std']
            for item, nodes in zip(chunk, z.split([len(item['keys']) for item in chunk])):
                objects.append(nodes[item['object_indices']].cpu())
                furniture.append(nodes[item['candidate_indices']].cpu())
        objs = torch.stack(objects)
        furn = torch.stack(furniture)
        save_pt(dest, dict(objects=objs, furniture=furn))
        encoded += 1
        if encoded % 24 == 0 or encoded == len(files):
            print(f'Encoded {encoded}/{len(files)} ({f.parent.parent.name})', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=('collect', 'eval'), required=True)
    p.add_argument('--v2-run', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--ood-dataset', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()

    cfg = read_json(args.v2_run / 'protocol.json')
    if args.phase == 'collect':
        if not os.getenv('SLURM_JOB_ID'):
            raise RuntimeError('Must run collection inside a Slurm job')
        collect_ood_splits(args.ood_dataset, cfg, workers=args.workers)
        return

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Must run eval inside an allocated GPU job')

    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    best_cl = read_json(args.run / 'chow_liu_locked.json')['best']
    ood_cache_run = args.run / 'ood_cache_run'
    ood_cache_run.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for split_name, spec in OOD_SPECS.items():
        files = [args.ood_dataset / split_name / str(spec['offset'] + i) / 'controlled' for i in range(spec['count'])]
        encode_ood_split(files, cfg, ood_cache_run, device)
        summaries[split_name] = eval_ood_split(split_name, files, cfg, args.run, args.v2_run, ood_cache_run, best_cl, device)
    write_ood_report(args.run, summaries)


if __name__ == '__main__':
    main()
