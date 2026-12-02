"""Finish Seed 43 of V3a/V3b, run Codex's unary-vs-full diagnostic, and train Step 3 (C: V3b-6k, A: V3c lag=1,2)."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, evaluations, households, private_house, public_house, targets, training_refs
from latentworld.complex_flow import pair_objective_k, sample_pairs_k
from latentworld.complex_metrics import encode_config, sample_independent_marginals, valid_linked_modes
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v3_flow import DualTimescaleGatedPairForecaster, DualTimescaleLagGatedForecaster
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt, save_pt
from run_complex_v3_val import (
    V3_SPECS,
    condition_v3,
    diagnose_v3_gates,
    evaluate_v3,
    fit_v3_method,
    write_v3_val_report,
)
from train_joint_medium import update

STEP3_UPDATES = 6000

STEP3_SPECS = {
    'v3b_6k_flow': (DualTimescaleGatedPairForecaster, 60, 'flow', 'v3b_flow'),
    'v3b_6k_ar': (DualTimescaleGatedPairForecaster, 60, 'ar', 'v3b_ar'),
    'v3c_flow': (DualTimescaleLagGatedForecaster, 60, 'flow', None),
    'v3c_ar': (DualTimescaleLagGatedForecaster, 60, 'ar', None),
}


@torch.no_grad()
def run_unary_vs_full_diagnostic(run, v2_run, dataset, cfg, device):
    """Compare full v3b_flow vs its own unary-only marginals (zeroed relation residual) vs single-object Bayesian."""
    out_md = run / 'val_unary_vs_full.md'
    if out_md.exists():
        return
    files = households(dataset, 'val', cfg)
    refs = evaluations(files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    n_samples = cfg['evaluation_samples']

    by_mode = {'full': defaultdict(list), 'unary_only': defaultdict(list), 'bayesian': defaultdict(list)}
    for seed in cfg['seeds']:
        model = DualTimescaleGatedPairForecaster(cfg['width'], cfg['steps'], k=k, relation_window=60).to(device)
        model.load_state_dict(load_pt(run / str(seed) / 'v3b_flow.pt')['model'])
        model.eval()
        for r in read_json(run / str(seed) / 'v3b_flow_val_ext.json.gz'):
            by_mode['full'][(r['family'], r['reset'])].append(r)
        for r in read_json(v2_run / str(seed) / 'bayesian_val.json.gz'):
            by_mode['bayesian'][(r['family'], r['reset'])].append(r)
        for i in range(0, len(refs), 8):
            chunk = refs[i:i + 8]
            cond = condition_v3(model, chunk, cfg, cache_root, device)
            probs = cond[0].softmax(-1).cpu().numpy()  # pure unary marginals (zero relation residual!)
            for (f, t), p in zip(chunk, probs):
                hid = int(f.parent.name)
                truth = answer(f, t)
                fam = private_house(f)['family']
                rst = bool(public_house(f)['reset'][t])
                draws = sample_independent_marginals(p, n_samples, np.random.default_rng([seed, hid, t, 777]))
                m = score_extended(draws, truth, k=k, hit_k=k, tie_rng=np.random.default_rng([seed, hid, t, 555]))
                by_mode['unary_only'][(fam, rst)].append(m)

    lines = [
        '# Diagnostic: v3b_flow Full vs Unary-Only (Relation Residual Disabled) vs Single-Object Bayesian',
        '',
        '48 validation households · seeds [41, 42, 43]. Isolates whether mixed/independent Brier gap comes from unary filtering or relation coupling.',
        '',
        '| Cell | Variant | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Joint NLL ↓ |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            for mode in ('full', 'unary_only', 'bayesian'):
                sub = by_mode[mode][(fam, rst)]
                fa = float(np.mean([r['found_all'] for r in sub]))
                jb = float(np.mean([r['joint_brier'] for r in sub]))
                ac = f'{np.mean([r["avg_checks"] for r in sub]):.2f}' if 'avg_checks' in sub[0] else '—'
                nll = f'{np.mean([r["joint_nll"] for r in sub]):.4f}' if 'joint_nll' in sub[0] else '—'
                lines.append(f'| {fam}_{dec} | {mode} | {fa:.2%} | {jb:.4f} | {ac} | {nll} |')
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def fit_step3_method(run, v2_run, dataset, cfg, method, seed, device):
    cls, rel_win, alg, init_from = STEP3_SPECS[method]
    folder = run / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f'{method}.pt'
    fit_meta = folder / f'{method}_fit.json'
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    model = cls(cfg['width'], cfg['steps'], k=k, relation_window=rel_win).to(device)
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
        elif init_from is not None:
            # Continue seamlessly from v3b's step-4000 checkpoint without redoing steps 1..4000.
            prev_last = folder / f'{init_from}_last.pt'
            prev_best = folder / f'{init_from}.pt'
            shutil.copyfile(prev_best, dest)
            ck = load_pt(prev_last)
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['cpu'])
            torch.cuda.set_rng_state(ck['gpu'])
            start, best = ck['step'], ck['best']
            print(f'seed={seed} {method} resumed from {init_from}@{start} (best={best:.4f})', flush=True)

        for step in range(start + 1, STEP3_UPDATES + 1):
            model.train()
            batch = training_refs(train_files, cfg, seed, step)
            cond = condition_v3(model, batch, cfg, cache_root, device)
            y, soft = targets(batch, cfg['redraw'], device)
            loss = pair_objective_k(model, cond, y, soft, alg, cfg['distill_weight'])
            update(opt, loss)
            if step == 1 or step % 500 == 0:
                print(f'seed={seed} {method} step={step} loss={float(loss.detach()):.4f}', flush=True)
            if step % cfg['validate_every'] and step != STEP3_UPDATES:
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


def write_step3_report(run, v2_run, cfg):
    all_rows = defaultdict(list)
    v3_models = ['v3c_flow', 'v3c_ar', 'v3b_6k_flow', 'v3b_6k_ar', 'v3b_flow', 'v3b_ar', 'v3a_flow']
    for seed in cfg['seeds']:
        for m in v3_models:
            p = run / str(seed) / f'{m}_val_ext.json.gz'
            if p.exists():
                all_rows[m].extend(read_json(p))
        for m in ('gated_pair_flow', 'bayesian', 'routine_oracle'):
            for r in read_json(v2_run / str(seed) / f'{m}_val.json.gz'):
                if r['method'] == m:
                    all_rows[m].append(r)

    order = [*v3_models, 'gated_pair_flow', 'bayesian', 'routine_oracle']
    lines = [
        '# Benchmark 2 Step 3 Validation Comparison: V3c (Lag 1-2 + Period Gate) & V3b-6k vs V3b / V3a / V2',
        '',
        '48 unseen validation households · seeds [41, 42, 43].',
        '',
        '| Family | Decision | Predictor | Found-All ↑ | Joint Brier ↓ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ | Valid Mass | Valid Plan | ECE ↓ |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            for m in order:
                sub = [r for r in all_rows[m] if r['family'] == fam and r['reset'] == rst]
                if not sub:
                    continue
                avg = lambda key: float(np.mean([r[key] for r in sub])) if key in sub[0] else None
                ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub]) if 'top_conf' in sub[0] else None
                fp = lambda v: f'{v:.2%}' if v is not None else '—'
                f4 = lambda v: f'{v:.4f}' if v is not None else '—'
                f2 = lambda v: f'{v:.2f}' if v is not None else '—'
                lines.append(
                    f'| {fam} | {dec} | {m} | {fp(avg("found_all"))} | {f4(avg("joint_brier"))} '
                    f'| {f2(avg("avg_checks"))} | {fp(avg("hit_at_m"))} | {f4(avg("joint_nll"))} '
                    f'| {fp(avg("mode_mass"))} | {fp(avg("valid_plan"))} | {f4(ece)} |'
                )
    (run / 'val_step3_comparison.md').write_text('\n'.join(lines) + '\n')
    print('Wrote', run / 'val_step3_comparison.md', flush=True)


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

    # 1. Finish any remaining seeds of V3a / V3b (Seed 43) and write full 3-seed V3a/V3b report & gate diagnostics.
    for seed in cfg['seeds']:
        for method in V3_SPECS:
            torch.manual_seed(seed)
            fit_v3_method(args.run, args.v2_run, args.dataset, cfg, method, seed, device)
    write_v3_val_report(args.run, args.v2_run, cfg)
    diagnose_v3_gates(args.run, args.v2_run, args.dataset, cfg, device)

    # 2. Run Codex's unary-only vs full vs Bayesian diagnostic on v3b_flow.
    run_unary_vs_full_diagnostic(args.run, args.v2_run, args.dataset, cfg, device)

    # 3. Train Step 3: C (v3b_6k_flow/ar) first (fast resume from step 4000), then A (v3c_flow/ar).
    for method in ('v3b_6k_flow', 'v3b_6k_ar', 'v3c_flow', 'v3c_ar'):
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            fit_step3_method(args.run, args.v2_run, args.dataset, cfg, method, seed, device)
        write_step3_report(args.run, args.v2_run, cfg)


if __name__ == '__main__':
    main()
