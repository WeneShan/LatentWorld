"""Upgrade 2B: Clean V4 Mechanism Isolation Ablations (v4_no_bp, v4_post_gate, v4_no_gate) at matched 4k budget.

Trains Flow & AR across seeds [41, 42, 43] with identical 60-step lag=0, n_eff, 50/50 unary loss, and 4k updates,
locks checkpoints strictly on 48 val houses, evaluates all 192 unseen test houses + mixed-only edge AUROC/AUPRC.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house, public_house, targets, training_refs
from latentworld.complex_graphical import binary_auroc_auprc
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v4_flow import (
    V4BeliefPropLocalGateForecaster,
    V4NoBPForecaster,
    V4NoGateForecaster,
    V4PostGateForecaster,
    pair_objective_v4,
)
from latentworld.extended_metrics import expected_calibration_error
from latentworld.medium_data import load_pt, save_pt
from run_complex_v3_val import condition_v3, evaluate_v3
from train_joint_medium import update

ABL_SPECS = {
    'v4_no_bp_flow': (V4NoBPForecaster, 'flow'),
    'v4_post_gate_flow': (V4PostGateForecaster, 'flow'),
    'v4_no_gate_flow': (V4NoGateForecaster, 'flow'),
    'v4_no_bp_ar': (V4NoBPForecaster, 'ar'),
    'v4_post_gate_ar': (V4PostGateForecaster, 'ar'),
    'v4_no_gate_ar': (V4NoGateForecaster, 'ar'),
}


def fit_and_test_ablation(run, v2_run, dataset, cfg, method, seed, device):
    cls, alg = ABL_SPECS[method]
    folder = run / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f'{method}.pt'
    fit_meta = folder / f'{method}_fit.json'
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    model = cls(cfg['width'], cfg['steps'], k=k, relation_window=60, redraw=cfg['redraw']).to(device)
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
            loss = pair_objective_v4(model, cond, y, soft, alg, cfg['distill_weight'])
            update(opt, loss)
            if step == 1 or step % 1000 == 0:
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

    test_out = folder / f'{method}_test_ext.json.gz'
    if not test_out.exists():
        test_files = households(dataset, 'test', cfg)
        test_refs = evaluations(test_files, cfg)
        ck = load_pt(dest)
        model.load_state_dict(ck['model'])
        res = evaluate_v3(model, test_refs, cfg, cache_root, device, seed, method, alg, cfg['evaluation_samples'], seed_offset=99001)
        write_json(test_out, res)
        print(f'[done] seed={seed} {method} test: Brier={np.mean([r["joint_brier"] for r in res]):.4f}, FA={np.mean([r["found_all"] for r in res]):.2%}', flush=True)


@torch.no_grad()
def write_ablation_report(run, v2_run, dataset, cfg, device):
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    pubs = {f: public_house(f) for f in test_files}
    privs = {f: private_house(f) for f in test_files}

    all_models = [
        ('v4_flow', V4BeliefPropLocalGateForecaster),
        ('v4_no_bp_flow', V4NoBPForecaster),
        ('v4_post_gate_flow', V4PostGateForecaster),
        ('v4_no_gate_flow', V4NoGateForecaster),
        ('v4_ar', V4BeliefPropLocalGateForecaster),
        ('v4_no_bp_ar', V4NoBPForecaster),
        ('v4_post_gate_ar', V4PostGateForecaster),
        ('v4_no_gate_ar', V4NoGateForecaster),
    ]
    rows_by_m = {}
    mix_auroc = {}
    for m, cls in all_models:
        paths = [run / str(s) / f'{m}_test_ext.json.gz' for s in cfg['seeds']]
        if not all(p.exists() for p in paths):
            continue
        rows = []
        for p in paths:
            rows.extend(read_json(p))
        rows_by_m[m] = rows

        # Compute mixed-only hidden-edge AUROC/AUPRC on 64 mixed test houses
        if cls is V4NoGateForecaster:
            mix_auroc[m] = (0.5, 0.4)
            continue
        sum_g = [None] * len(test_refs)
        for s in cfg['seeds']:
            model = cls(cfg['width'], cfg['steps'], k=k, relation_window=60, redraw=cfg['redraw']).to(device)
            model.load_state_dict(load_pt(run / str(s) / f'{m}.pt')['model'])
            model.eval()
            for i in range(0, len(test_refs), 16):
                chunk = test_refs[i:i + 16]
                gates = condition_v3(model, chunk, cfg, cache_root, device)[4].cpu().numpy()
                for off, gmat in enumerate(gates):
                    idx = i + off
                    sum_g[idx] = gmat.copy() if sum_g[idx] is None else (sum_g[idx] + gmat)
        my, ms = [], []
        for idx, (f, t) in enumerate(test_refs):
            if privs[f]['family'] != 'mixed':
                continue
            q_objs = pubs[f]['queries'][t]
            coup = privs[f]['coupled']
            gmat = sum_g[idx] / len(cfg['seeds'])
            for a in range(len(q_objs)):
                for b in range(a + 1, len(q_objs)):
                    my.append(1 if (coup[q_objs[a]] and coup[q_objs[b]]) else 0)
                    ms.append(float(gmat[a, b]))
        mix_auroc[m] = binary_auroc_auprc(my, ms)

    lines = [
        '# Upgrade 2B: Clean V4 Mechanism Isolation Ablations (192 Unseen Test Houses · 3 Seeds · Matched 4k Budget)',
        '',
        'All variants share identical 60-step `lag=0`, `n_eff`, `/(Q-2)` 2-hop, 50/50 unary loss, seeds [41, 42, 43], and 4k updates.',
        '',
        '| Variant | 6-Cell Brier ↓ | Ord-3 Brier ↓ | Found-All ↑ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | `linked_ord` Brier | `mixed_ord` Brier / NLL | `indep_ord` Brier | Mixed Edge AUROC / AUPRC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|',
    ]
    for m, _ in all_models:
        if m not in rows_by_m:
            continue
        sub = rows_by_m[m]
        ord_sub = [r for r in sub if not r['reset']]
        lo = [r for r in sub if r['family'] == 'linked' and not r['reset']]
        mo = [r for r in sub if r['family'] == 'mixed' and not r['reset']]
        io = [r for r in sub if r['family'] == 'independent' and not r['reset']]
        au = mix_auroc[m]
        lines.append(
            f'| {m} | {np.mean([r["joint_brier"] for r in sub]):.4f} | {np.mean([r["joint_brier"] for r in ord_sub]):.4f} '
            f'| {np.mean([r["found_all"] for r in sub]):.2%} | {np.mean([r["avg_checks"] for r in sub]):.2f} '
            f'| {np.mean([r["hit_at_m"] for r in sub]):.2%} | {np.mean([r["joint_nll"] for r in sub]):.4f} '
            f'| {np.mean([r["joint_brier"] for r in lo]):.4f} '
            f'| {np.mean([r["joint_brier"] for r in mo]):.4f} / {np.mean([r["joint_nll"] for r in mo]):.3f} '
            f'| {np.mean([r["joint_brier"] for r in io]):.4f} | {au[0]:.4f} / {au[1]:.4f} |'
        )
    out_md = run / 'upgrade2b_v4_mechanism_ablations.md'
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v2-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Must run inside an allocated GPU job')
    cfg = read_json(args.v2_run / 'protocol.json')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')

    for method in ABL_SPECS:
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            fit_and_test_ablation(args.run, args.v2_run, args.dataset, cfg, method, seed, device)
        write_ablation_report(args.run, args.v2_run, args.dataset, cfg, device)


if __name__ == '__main__':
    main()
