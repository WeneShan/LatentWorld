"""Encode LG-VAE memories, train, validate, lock, and test all Benchmark 2 models and baselines."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house, public_batch, public_house, targets, training_refs
from latentworld.complex_flow import (
    ComplexEdgeGatedPairForecaster,
    ComplexPairForecaster,
    ComplexRoutineForecaster,
    objective_k,
    pair_objective_k,
    sample_k,
    sample_pairs_k,
)
from latentworld.complex_metrics import (
    evaluate_baselines_for_house,
    record_complex,
    sample_independent_marginals,
    shuffle_objects,
)
from latentworld.complex_routines import FAMILIES_V2
from latentworld.joint_pair_codec import tensorize_window
from latentworld.medium_data import load_pt, save_pt
from train_joint_medium import setup, update


def single_nn_loss(model, condition, y, soft, method, weight):
    unary = condition[0]
    kl = F.kl_div(unary.log_softmax(-1), soft, reduction='none').sum(-1).mean()
    ce = F.cross_entropy(unary.flatten(0, 1), y.flatten())
    return ce + weight * kl


@torch.no_grad()
def sample_single_nn(model, condition, samples, method):
    probs = condition[0].softmax(-1).cpu().numpy()  # [B, Q, K]
    out = []
    for i, p in enumerate(probs):
        rng = np.random.default_rng([709, i, int(torch.randint(1 << 30, (1,)).item())])
        out.append(sample_independent_marginals(p, samples, rng))
    return np.stack(out, axis=0)


METHODS = {
    'gated_pair_flow': (ComplexEdgeGatedPairForecaster, pair_objective_k, sample_pairs_k, 'flow'),
    'gated_pair_ar': (ComplexEdgeGatedPairForecaster, pair_objective_k, sample_pairs_k, 'ar'),
    'pair_flow': (ComplexPairForecaster, pair_objective_k, sample_pairs_k, 'flow'),
    'pair_ar': (ComplexPairForecaster, pair_objective_k, sample_pairs_k, 'ar'),
    'flow': (ComplexRoutineForecaster, objective_k, sample_k, 'flow'),
    'ar': (ComplexRoutineForecaster, objective_k, sample_k, 'ar'),
    'single_nn': (ComplexRoutineForecaster, single_nn_loss, sample_single_nn, 'single'),
}

NON_NEURAL = ('myopic', 'frequentist', 'bayesian', 'random', 'routine_oracle')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_location(run, prefix):
    return run / 'cache' / prefix.parent.parent.name / (prefix.parent.name + '.pt')


def encode_split(files, cfg, run, device):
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
                tensorize_window(
                    r,
                    proto['relations'],
                    proto['base_config'],
                    cache,
                    public_evaluation=(f.parent.parent.name == 'test'),
                )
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
        if not torch.isfinite(objs).all() or not torch.isfinite(furn).all():
            raise ValueError(f'Nonfinite LG-VAE encoding for {f}')
        save_pt(dest, dict(objects=objs, furniture=furn))
        encoded += 1
        if encoded % 32 == 0 or encoded == len(files):
            print(f'Encoded {encoded}/{len(files)} ({f.parent.parent.name})', flush=True)
    print(f'Split {files[0].parent.parent.name} cache ready ({len(files)} houses)', flush=True)


@lru_cache(maxsize=256)
def load_cache(run, f):
    return load_pt(cache_location(run, f))


def condition_batch(model, refs, cfg, run, device):
    public = public_batch(refs, cfg['history'])
    nodes = [load_cache(run, f) for f, _ in refs]
    objects, furniture = (
        torch.stack([row[key][t] for row, (_, t) in zip(nodes, refs)]).to(device)
        for key in ('objects', 'furniture')
    )
    latent = model.encode(objects, furniture, public['history'].to(device), public['support'].to(device))
    return model.condition(latent, public['query'].to(device), public['reset'].to(device))


@torch.no_grad()
def evaluate_model(model, refs, cfg, run, device, seed, method, count, controls, seed_offset=90001):
    model.eval()
    _, _, sampler, algorithm = METHODS[method]
    k = cfg['candidates_per_object']
    records = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + seed_offset)
        for i in range(0, len(refs), 8):
            chunk = refs[i:i + 8]
            cond = condition_batch(model, chunk, cfg, run, device)
            draws = sampler(model, cond, count, algorithm)
            for (f, t), x in zip(chunk, draws):
                records.append(record_complex(f, t, seed, method, x, k=k))
                if controls and method == 'gated_pair_flow':
                    rng = np.random.default_rng([831, int(f.parent.name), t, seed])
                    shuffled = shuffle_objects(x, rng)
                    records.append(record_complex(f, t, seed, method + '_shuffled', shuffled, k=k))
    return records


def fit_method(run, dataset, cfg, method, seed, device):
    folder = run / str(seed)
    folder.mkdir(exist_ok=True)
    dest = folder / f'{method}.pt'
    fit_meta = folder / f'{method}_fit.json'
    model_cls, loss_fn, _, alg = METHODS[method]
    k = cfg['candidates_per_object']
    model = model_cls(cfg['width'], cfg['history'], k=k).to(device)
    val_files = households(dataset, 'val', cfg)
    val_refs = evaluations(val_files, cfg)
    if not fit_meta.exists():
        train_files = households(dataset, 'train', cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
        resume = folder / f'{method}_last.pt'
        start, best = 0, float('inf')
        if resume.exists():
            ck = load_pt(resume)
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['cpu'])
            torch.cuda.set_rng_state(ck['gpu'])
            start, best = ck['step'], ck['best']
        for step in range(start + 1, cfg['updates'] + 1):
            model.train()
            batch = training_refs(train_files, cfg, seed, step)
            cond = condition_batch(model, batch, cfg, run, device)
            y, soft = targets(batch, cfg['redraw'], device)
            loss = loss_fn(model, cond, y, soft, alg, cfg['distill_weight'])
            update(opt, loss)
            if step == 1 or step % 500 == 0:
                print(f'seed={seed} {method} step={step} loss={float(loss.detach()):.4f}', flush=True)
            if step % cfg['validate_every'] and step != cfg['updates']:
                continue
            scores = evaluate_model(model, val_refs, cfg, run, device, seed, method, cfg['selection_samples'], False)
            metric = float(np.mean([r['joint_brier'] for r in scores]))
            if metric < best:
                best = metric
                save_pt(dest, dict(model=model.state_dict(), step=step, val_joint_brier=best))
            save_pt(
                resume,
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    best=best,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                ),
            )
            print(f'seed={seed} {method} val@{step} joint_brier={metric:.4f} (best={best:.4f})', flush=True)
        ck = load_pt(dest)
        write_json(fit_meta, dict(selected=ck['step'], val_joint_brier=ck['val_joint_brier']))

    val_out = folder / f'{method}_val.json.gz'
    if not val_out.exists():
        ck = load_pt(dest)
        model.load_state_dict(ck['model'])
        res = evaluate_model(model, val_refs, cfg, run, device, seed, method, cfg['evaluation_samples'], True)
        write_json(val_out, res)


def eval_split_all(run, dataset, cfg, split, device):
    files = households(dataset, split, cfg)
    refs = evaluations(files, cfg)
    eval_steps = sorted([t - 1 for t in cfg['times'] + cfg['ordinary_eval']])
    k = cfg['candidates_per_object']
    for seed in cfg['seeds']:
        folder = run / str(seed)
        folder.mkdir(exist_ok=True)
        # Neural models
        for method in cfg['methods']:
            out = folder / f'{method}_{split}.json.gz'
            if out.exists():
                continue
            model_cls = METHODS[method][0]
            model = model_cls(cfg['width'], cfg['history'], k=k).to(device)
            model.load_state_dict(load_pt(folder / f'{method}.pt')['model'])
            torch.manual_seed(seed)
            print(f'evaluate {method} seed={seed} split={split}', flush=True)
            res = evaluate_model(model, refs, cfg, run, device, seed, method, cfg['evaluation_samples'], True)
            write_json(out, res)
        # Non-neural baselines + Exact Joint Oracle
        missing_base = [b for b in NON_NEURAL if not (folder / f'{b}_{split}.json.gz').exists()]
        if missing_base:
            print(f'evaluate baselines {missing_base} seed={seed} split={split}', flush=True)
            by_b = defaultdict(list)
            for f in files:
                for row in evaluate_baselines_for_house(f, eval_steps, cfg, seed, cfg['evaluation_samples']):
                    by_b[row['method']].append(row)
            for b in missing_base:
                write_json(folder / f'{b}_{split}.json.gz', by_b[b])


def write_report(run, cfg, split, reference='gated_pair_flow'):
    all_methods = [*cfg['methods'], *NON_NEURAL, reference + '_shuffled']
    keys = ('found_all', 'single_top1', 'joint_brier', 'pair_brier')
    groups = defaultdict(dict)
    for seed in cfg['seeds']:
        for src in [*cfg['methods'], *NON_NEURAL]:
            for r in read_json(run / str(seed) / f'{src}_{split}.json.gz'):
                if r['method'] in all_methods:
                    groups[r['method']][(r['house'], r['seed'], r['step'])] = r

    lines = [
        f'# Benchmark 2: Complex Multi-Candidate Household Search ({split})',
        '',
        f'{split} · {cfg[split]} households (Q={cfg["group_size"]}, K={cfg["candidates_per_object"]}, '
        f'{cfg["candidates_per_object"] ** cfg["group_size"]:,} states) · seeds {cfg["seeds"]}.',
        '',
        '| Family | Decision | Predictor | Found all 6 | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ | Valid Mode Mass | Valid Plan |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    results = {}
    for family in FAMILIES_V2:
        for reset in (True, False):
            label = 'redraw' if reset else 'ordinary'
            members = sorted(k for k, r in groups[reference].items() if r['family'] == family and r['reset'] == reset)
            houses = sorted({k[0] for k in members})
            cell = results[f'{family}_{label}'] = dict(households=len(houses), methods={}, differences_pp={})
            matrices = {}
            for m in all_methods:
                rows = groups[m]
                matrices[m] = np.array(
                    [np.mean([[rows[k][field] for field in keys] for k in members if k[0] == h], 0) for h in houses]
                )
                mean = matrices[m].mean(0)
                rec = dict(zip(keys, mean.tolist()))
                if family == 'linked':
                    mm = float(np.mean([rows[k]['mode_mass'] for k in members]))
                    vp = float(np.mean([rows[k]['valid_plan'] for k in members]))
                    rec.update(mode_mass=mm, valid_plan=vp)
                    extra = f'{mm:.2%} | {vp:.2%}'
                else:
                    extra = '— | —'
                cell['methods'][m] = rec
                lines.append(
                    f'| {family} | {label} | {m} | {mean[0]:.2%} | {mean[1]:.2%} '
                    f'| {mean[2]:.4f} | {mean[3]:.4f} | {extra} |'
                )
            rng = np.random.default_rng(941)
            index = rng.integers(len(houses), size=(5000, len(houses)))
            for m in all_methods:
                if m == reference:
                    continue
                diff = 100.0 * (matrices[reference][:, 0] - matrices[m][:, 0])
                cell['differences_pp'][m] = dict(
                    mean=float(diff.mean()),
                    paired_ci95=np.quantile(diff[index].mean(1), [0.025, 0.975]).tolist(),
                )

    for section, title in (
        ('linked_redraw', 'Linked redraw 6-found differences (pp)'),
        ('linked_ordinary', 'Linked ordinary 6-found differences (pp)'),
        ('mixed_ordinary', 'Mixed ordinary 6-found differences (pp)'),
    ):
        lines.extend(['', f'### {title}', ''])
        for m, v in results[section]['differences_pp'].items():
            lo, hi = v['paired_ci95']
            lines.append(f'- {reference} minus {m}: {v["mean"]:+.2f} pp (95% CI {lo:+.2f} to {hi:+.2f})')

    write_json(run / f'{split}_summary.json', dict(split=split, cells=results, seeds=cfg['seeds']))
    (run / f'{split}_report.md').write_text('\n'.join(lines) + '\n')


@torch.no_grad()
def diagnose_edge_gates(run, dataset, cfg, split, device):
    """Evaluate per-edge learned coupling gate g_ij across linked, mixed (coupled vs uncoupled edges!), and independent."""
    files = households(dataset, split, cfg)
    refs = evaluations(files, cfg)
    k = cfg['candidates_per_object']
    q = cfg['group_size']
    left, right = np.triu_indices(q, k=1)

    lines = [
        f'# Per-Edge Coupling Gate Diagnostics ({split}, {len(files)} households)',
        '',
        'No household family or subgroup coupling mask is ever provided to the model.',
        '',
        '| Method | Edge Category | Decision | Mean g_ij | Std g_ij | Step 10/9 | Step 30/29 | Step 60/59 |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    stats = {}
    categories = ('linked_all', 'mixed_coupled_edge', 'mixed_uncoupled_edge', 'independent_all')
    for method in ('gated_pair_flow', 'gated_pair_ar'):
        by_cat = defaultdict(list)
        by_step = defaultdict(list)
        for seed in cfg['seeds']:
            model = ComplexEdgeGatedPairForecaster(cfg['width'], cfg['history'], k=k).to(device)
            model.load_state_dict(load_pt(run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            for i in range(0, len(refs), 8):
                chunk = refs[i:i + 8]
                public = public_batch(chunk, cfg['history'])
                nodes = [load_cache(run, f) for f, _ in chunk]
                objects, furniture = (
                    torch.stack([row[key][t] for row, (_, t) in zip(nodes, chunk)]).to(device)
                    for key in ('objects', 'furniture')
                )
                latent = model.encode(objects, furniture, public['history'].to(device), public['support'].to(device))
                gmat = model.edge_gate_matrix(
                    latent, public['query'].to(device), public['reset'].to(device)
                ).cpu().numpy()
                for (prefix, t), g in zip(chunk, gmat):
                    priv = private_house(prefix)
                    pub = public_house(prefix)
                    fam = priv['family']
                    label = 'redraw' if bool(pub['reset'][t]) else 'ordinary'
                    q_ids = pub['queries'][t]
                    c_mask = np.asarray(priv['coupled'], dtype=bool)[q_ids]
                    vals = g[left, right]
                    if fam == 'linked':
                        by_cat[('linked_all', label)].extend(vals.tolist())
                        by_step[('linked_all', label, t + 1)].extend(vals.tolist())
                    elif fam == 'independent':
                        by_cat[('independent_all', label)].extend(vals.tolist())
                        by_step[('independent_all', label, t + 1)].extend(vals.tolist())
                    else:
                        is_c_edge = c_mask[left] & c_mask[right]
                        c_vals = vals[is_c_edge].tolist()
                        u_vals = vals[~is_c_edge].tolist()
                        by_cat[('mixed_coupled_edge', label)].extend(c_vals)
                        by_cat[('mixed_uncoupled_edge', label)].extend(u_vals)
                        by_step[('mixed_coupled_edge', label, t + 1)].extend(c_vals)
                        by_step[('mixed_uncoupled_edge', label, t + 1)].extend(u_vals)
        stats[method] = {}
        for cat in categories:
            for label in ('redraw', 'ordinary'):
                v = by_cat[(cat, label)]
                s_nums = (10, 30, 60) if label == 'redraw' else (9, 29, 59)
                s_means = [float(np.mean(by_step[(cat, label, s)])) for s in s_nums]
                stats[method][f'{cat}_{label}'] = dict(
                    mean=float(np.mean(v)),
                    std=float(np.std(v)),
                    by_step=dict(zip(map(str, s_nums), s_means)),
                )
                lines.append(
                    f'| {method} | {cat} | {label} | {np.mean(v):.4f} | {np.std(v):.4f} '
                    f'| {s_means[0]:.4f} | {s_means[1]:.4f} | {s_means[2]:.4f} |'
                )
    write_json(run / f'{split}_edge_gate_diagnostics.json', stats)
    (run / f'{split}_edge_gate_diagnostics.md').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('encode', 'train_val', 'test', 'all'))
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--methods', nargs='+', help='Optional subset of methods to fit')
    args = p.parse_args()

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Benchmark 2 GPU pipeline must run inside an allocated GPU job')
    cfg = read_json(args.config)
    if args.methods:
        cfg['methods'] = args.methods
    elif 'single_nn' not in cfg['methods']:
        cfg['methods'] = [*cfg['methods'], 'single_nn']

    args.run.mkdir(parents=True, exist_ok=True)
    proto_path = args.run / 'protocol.json'
    if not proto_path.exists():
        write_json(proto_path, cfg)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')

    if args.phase in ('encode', 'all'):
        for split in ('train', 'val', 'test'):
            encode_split(households(args.dataset, split, cfg), cfg, args.run, device)

    if args.phase in ('train_val', 'all'):
        for seed in cfg['seeds']:
            for method in cfg['methods']:
                torch.manual_seed(seed)
                fit_method(args.run, args.dataset, cfg, method, seed, device)
        eval_split_all(args.run, args.dataset, cfg, 'val', device)
        write_report(args.run, cfg, 'val', reference='gated_pair_flow')
        diagnose_edge_gates(args.run, args.dataset, cfg, 'val', device)
        # Lock selected checkpoints before touching held-out test set.
        lock = {'protocol.json': sha256(proto_path)}
        for seed in cfg['seeds']:
            for method in cfg['methods']:
                ck = args.run / str(seed) / f'{method}.pt'
                lock[f'{seed}/{method}.pt'] = sha256(ck)
        write_json(args.run / 'selection_locked.json', lock)
        print('Validation complete and checkpoints locked:', args.run / 'val_report.md', flush=True)

    if args.phase in ('test', 'all'):
        if not (args.run / 'selection_locked.json').exists():
            raise ValueError('Held-out test requires selection_locked.json')
        eval_split_all(args.run, args.dataset, cfg, 'test', device)
        write_report(args.run, cfg, 'test', reference='gated_pair_flow')
        diagnose_edge_gates(args.run, args.dataset, cfg, 'test', device)
        print('Held-out test complete:', args.run / 'test_report.md', flush=True)


if __name__ == '__main__':
    main()
