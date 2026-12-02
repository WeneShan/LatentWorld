"""Train and validate V3a (Reset-Aware episodic encoder) and V3b (+ full-prefix 60-step lag=0 relation memory) on Benchmark 2 val."""
import argparse
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, evaluations, households, private_house, public_house, targets, training_refs
from latentworld.complex_flow import pair_objective_k, sample_pairs_k
from latentworld.complex_metrics import encode_config, valid_linked_modes
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v3_flow import DualTimescaleGatedPairForecaster, public_batch_v3
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt, save_pt
from train_joint_medium import update

V3_SPECS = {
    'v3a_flow': (24, 'flow'),
    'v3a_ar': (24, 'ar'),
    'v3b_flow': (60, 'flow'),
    'v3b_ar': (60, 'ar'),
}


@lru_cache(maxsize=256)
def load_cache(cache_root, f):
    return load_pt(cache_root / f.parent.parent.name / (f.parent.name + '.pt'))


def condition_v3(model, refs, cfg, cache_root, device):
    pub = public_batch_v3(refs, max_steps=cfg['steps'])
    nodes = [load_cache(cache_root, f) for f, _ in refs]
    objects, furniture = (
        torch.stack([row[key][t] for row, (_, t) in zip(nodes, refs)]).to(device)
        for key in ('objects', 'furniture')
    )
    lat = model.encode_v3(
        objects,
        furniture,
        pub['seq_events'].to(device),
        pub['seq_resets'].to(device),
        pub['seq_valid'].to(device),
        pub['support'].to(device),
    )
    return model.condition(lat, pub['query'].to(device), pub['reset'].to(device))


@torch.no_grad()
def evaluate_v3(model, refs, cfg, cache_root, device, seed, method, alg, count, seed_offset=90001):
    model.eval()
    k = cfg['candidates_per_object']
    num_states = k ** cfg['group_size']
    rows = []
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed + seed_offset)
        for i in range(0, len(refs), 8):
            chunk = refs[i:i + 8]
            cond = condition_v3(model, chunk, cfg, cache_root, device)
            draws = sample_pairs_k(model, cond, count, alg)
            for (f, t), x in zip(chunk, draws):
                hid = int(f.parent.name)
                truth = answer(f, t)
                fam = private_house(f)['family']
                rst = bool(public_house(f)['reset'][t])
                tie_rng = np.random.default_rng([seed, hid, t, 555])
                m = score_extended(x, truth, k=k, hit_k=k, tie_rng=tie_rng)
                if fam == 'linked':
                    counts = np.bincount(encode_config(x, k=k), minlength=num_states)
                    modes = valid_linked_modes(f, t, k=k)
                    best = counts == counts.max()
                    m['mode_mass'] = float(counts[modes].sum() / count)
                    m['valid_plan'] = float(best[modes].sum() / best.sum())
                rows.append(dict(house=hid, step=t + 1, seed=seed, method=method, family=fam, reset=rst, **m))
    return rows


def fit_v3_method(run, v2_run, dataset, cfg, method, seed, device):
    rel_win, alg = V3_SPECS[method]
    folder = run / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f'{method}.pt'
    fit_meta = folder / f'{method}_fit.json'
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    model = DualTimescaleGatedPairForecaster(cfg['width'], cfg['steps'], k=k, relation_window=rel_win).to(device)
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
            cond = condition_v3(model, batch, cfg, cache_root, device)
            y, soft = targets(batch, cfg['redraw'], device)
            loss = pair_objective_k(model, cond, y, soft, alg, cfg['distill_weight'])
            update(opt, loss)
            if step == 1 or step % 500 == 0:
                print(f'seed={seed} {method} step={step} loss={float(loss.detach()):.4f}', flush=True)
            if step % cfg['validate_every'] and step != cfg['updates']:
                continue
            scores = evaluate_v3(model, val_refs, cfg, cache_root, device, seed, method, alg, cfg['selection_samples'])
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

    val_out = folder / f'{method}_val_ext.json.gz'
    if not val_out.exists():
        ck = load_pt(dest)
        model.load_state_dict(ck['model'])
        res = evaluate_v3(model, val_refs, cfg, cache_root, device, seed, method, alg, cfg['evaluation_samples'])
        write_json(val_out, res)


@torch.no_grad()
def diagnose_v3_gates(run, v2_run, dataset, cfg, device):
    files = households(dataset, 'val', cfg)
    refs = evaluations(files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    q = cfg['group_size']
    left, right = np.triu_indices(q, k=1)
    cats = ('linked_all', 'mixed_coupled_edge', 'mixed_uncoupled_edge', 'independent_all')
    lines = [
        '# V3a / V3b Per-Edge Coupling Gate Diagnostics (48 Validation Households)',
        '',
        '| Method | Edge Category | Decision | Mean g_ij | Step 10/9 | Step 30/29 | Step 60/59 |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for method in ('v3a_flow', 'v3b_flow', 'v3b_ar'):
        rel_win, _ = V3_SPECS[method]
        by_cat, by_step = defaultdict(list), defaultdict(list)
        for seed in cfg['seeds']:
            model = DualTimescaleGatedPairForecaster(cfg['width'], cfg['steps'], k=k, relation_window=rel_win).to(device)
            model.load_state_dict(load_pt(run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            for i in range(0, len(refs), 8):
                chunk = refs[i:i + 8]
                gmat = condition_v3(model, chunk, cfg, cache_root, device)[4].cpu().numpy()
                for (prefix, t), g in zip(chunk, gmat):
                    priv, pub = private_house(prefix), public_house(prefix)
                    fam = priv['family']
                    dec = 'redraw' if bool(pub['reset'][t]) else 'ordinary'
                    c_mask = np.asarray(priv['coupled'], dtype=bool)[pub['queries'][t]]
                    vals = g[left, right]
                    if fam == 'linked':
                        by_cat[('linked_all', dec)].extend(vals.tolist())
                        by_step[('linked_all', dec, t + 1)].extend(vals.tolist())
                    elif fam == 'independent':
                        by_cat[('independent_all', dec)].extend(vals.tolist())
                        by_step[('independent_all', dec, t + 1)].extend(vals.tolist())
                    else:
                        is_c = c_mask[left] & c_mask[right]
                        by_cat[('mixed_coupled_edge', dec)].extend(vals[is_c].tolist())
                        by_cat[('mixed_uncoupled_edge', dec)].extend(vals[~is_c].tolist())
                        by_step[('mixed_coupled_edge', dec, t + 1)].extend(vals[is_c].tolist())
                        by_step[('mixed_uncoupled_edge', dec, t + 1)].extend(vals[~is_c].tolist())
        for cat in cats:
            for dec in ('redraw', 'ordinary'):
                s_nums = (10, 30, 60) if dec == 'redraw' else (9, 29, 59)
                sm = [float(np.mean(by_step[(cat, dec, s)])) for s in s_nums]
                lines.append(
                    f'| {method} | {cat} | {dec} | {np.mean(by_cat[(cat, dec)]):.4f} '
                    f'| {sm[0]:.4f} | {sm[1]:.4f} | {sm[2]:.4f} |'
                )
    (run / 'val_edge_gates.md').write_text('\n'.join(lines) + '\n')


def write_v3_val_report(run, v2_run, cfg):
    # Compare V3a/V3b directly against V2 gated_pair_flow/ar, bayesian, routine_oracle (from V2 val json.gz!)
    all_rows = defaultdict(list)
    for seed in cfg['seeds']:
        for m in V3_SPECS:
            for r in read_json(run / str(seed) / f'{m}_val_ext.json.gz'):
                all_rows[m].append(r)
        for m in ('gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'bayesian', 'routine_oracle'):
            for r in read_json(v2_run / str(seed) / f'{m}_val.json.gz'):
                if r['method'] == m:
                    all_rows[m].append(r)

    order = ['v3b_flow', 'v3b_ar', 'v3a_flow', 'v3a_ar', 'gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'bayesian', 'routine_oracle']
    lines = [
        '# Benchmark 2 Validation Comparison: V3a (Reset-Aware) & V3b (+ Full-Prefix 60-Step lag=0) vs V2',
        '',
        '48 unseen validation households (16 linked / 16 mixed / 16 independent) · seeds [41, 42, 43].',
        '',
        '| Family | Decision | Predictor | Found-All ↑ | Single Top-1 ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            for m in order:
                sub = [r for r in all_rows[m] if r['family'] == fam and r['reset'] == rst]
                if not sub:
                    continue
                avg = lambda key: float(np.mean([r[key] for r in sub])) if key in sub[0] else None
                fa = avg('found_all')
                jb = avg('joint_brier')
                st1 = avg('single_top1')
                ac = avg('avg_checks')
                h4 = avg('hit_at_m')
                nll = avg('joint_nll')
                vm = avg('mode_mass')
                vp = avg('valid_plan')
                ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub]) if 'top_conf' in sub[0] else None
                fmt_pct = lambda v: f'{v:.2%}' if v is not None else '—'
                fmt_f4 = lambda v: f'{v:.4f}' if v is not None else '—'
                fmt_f2 = lambda v: f'{v:.2f}' if v is not None else '—'
                lines.append(
                    f'| {fam} | {dec} | {m} | {fmt_pct(fa)} | {fmt_pct(st1)} | {fmt_f4(jb)} '
                    f'| {fmt_f2(ac)} | {fmt_pct(h4)} | {fmt_f4(nll)} | {fmt_pct(vm)} | {fmt_pct(vp)} | {fmt_f4(ece)} |'
                )
    (run / 'val_comparison.md').write_text('\n'.join(lines) + '\n')
    print('Wrote', run / 'val_comparison.md', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v2-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Must run inside an allocated GPU job')
    cfg = read_json(args.v2_run / 'protocol.json')
    args.run.mkdir(parents=True, exist_ok=True)
    write_json(args.run / 'protocol.json', cfg)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')

    for seed in cfg['seeds']:
        for method in V3_SPECS:
            torch.manual_seed(seed)
            fit_v3_method(args.run, args.v2_run, args.dataset, cfg, method, seed, device)

    write_v3_val_report(args.run, args.v2_run, cfg)
    diagnose_v3_gates(args.run, args.v2_run, args.dataset, cfg, device)


if __name__ == '__main__':
    main()
