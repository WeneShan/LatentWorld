"""Step 3.5 controlled ablation (V3d): V3b with the 4 global house-level ctx_* features removed from edge_gate_net."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house, public_house, targets, training_refs
from latentworld.complex_flow import pair_objective_k
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v3_flow import LocalGateDualTimescaleForecaster
from latentworld.extended_metrics import expected_calibration_error
from latentworld.medium_data import load_pt, save_pt
from run_complex_v3_val import condition_v3, evaluate_v3
from train_joint_medium import update

V3D_SPECS = {
    'v3d_flow': (LocalGateDualTimescaleForecaster, 60, 'flow'),
    'v3d_ar': (LocalGateDualTimescaleForecaster, 60, 'ar'),
}


def fit_v3d_method(run, v2_run, dataset, cfg, method, seed, device):
    cls, rel_win, alg = V3D_SPECS[method]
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
def diagnose_v3d_gates(run, v2_run, dataset, cfg, device):
    files = households(dataset, 'val', cfg)
    refs = evaluations(files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']

    lines = [
        '# V3d (Local-Gate V3b) Per-Edge Coupling Gate Diagnostics (48 Validation Households)',
        '',
        '| Method | Edge Category | Decision | Mean g_ij | Step 10/9 | Step 30/29 | Step 60/59 |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for method in ('v3d_flow', 'v3d_ar'):
        cls, rel_win, _ = V3D_SPECS[method]
        buckets = defaultdict(list)
        by_step = defaultdict(list)
        for seed in cfg['seeds']:
            model = cls(cfg['width'], cfg['steps'], k=k, relation_window=rel_win).to(device)
            model.load_state_dict(load_pt(run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            for i in range(0, len(refs), 8):
                chunk = refs[i:i + 8]
                gates = condition_v3(model, chunk, cfg, cache_root, device)[4].cpu().numpy()
                for (f, t), gmat in zip(chunk, gates):
                    priv = private_house(f)
                    pub = public_house(f)
                    fam = priv['family']
                    dec = 'redraw' if bool(pub['reset'][t]) else 'ordinary'
                    q_objs = pub['queries'][t]
                    coup = priv['coupled']
                    q = gmat.shape[0]
                    for a in range(q):
                        for b in range(a + 1, q):
                            val = float(gmat[a, b])
                            if fam == 'linked':
                                cat = 'linked_all'
                            elif fam == 'independent':
                                cat = 'independent_all'
                            else:
                                cat = 'mixed_coupled_edge' if (coup[q_objs[a]] and coup[q_objs[b]]) else 'mixed_uncoupled_edge'
                            buckets[(cat, dec)].append(val)
                            by_step[(cat, dec, t)].append(val)
        for cat in ('linked_all', 'mixed_coupled_edge', 'mixed_uncoupled_edge', 'independent_all'):
            for dec, steps in (('redraw', (10, 30, 60)), ('ordinary', (9, 29, 59))):
                vals = buckets[(cat, dec)]
                s_vals = [float(np.mean(by_step[(cat, dec, s)])) if by_step[(cat, dec, s)] else float('nan') for s in steps]
                lines.append(
                    f'| {method} | {cat} | {dec} | {np.mean(vals):.4f} | {s_vals[0]:.4f} | {s_vals[1]:.4f} | {s_vals[2]:.4f} |'
                )
    out = run / 'val_v3d_edge_gates.md'
    out.write_text('\n'.join(lines) + '\n')
    print('Wrote', out, flush=True)


def write_step35_report(run, v2_run, cfg):
    all_rows = defaultdict(list)
    v3_models = ['v3d_flow', 'v3d_ar', 'v3b_flow', 'v3b_ar', 'v3c_flow', 'v3c_ar']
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
        '# Benchmark 2 Step 3.5 Validation Comparison: V3d (Local-Gate V3b) vs V3b / V3c / V2',
        '',
        '48 unseen validation households · seeds [41, 42, 43] · matched 4,000-update budget (`v3d` vs `v3b`).',
        '',
        '## Overall 6-Cell Averages',
        '',
        '| Predictor | Overall Brier ↓ | Found-All ↑ | Avg Checks ↓ | Hit@4 ↑ | Joint NLL ↓ |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for m in v3_models:
        sub = all_rows[m]
        if not sub:
            continue
        lines.append(
            f'| {m} | {np.mean([r["joint_brier"] for r in sub]):.4f} | {np.mean([r["found_all"] for r in sub]):.2%} '
            f'| {np.mean([r["avg_checks"] for r in sub]):.2f} | {np.mean([r["hit_at_m"] for r in sub]):.2%} '
            f'| {np.mean([r["joint_nll"] for r in sub]):.4f} |'
        )

    lines += [
        '',
        '## Per-Cell Comparison',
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

    # Paired household-level deltas: v3d - v3b (negative Brier/Checks/NLL = improvement).
    lines += [
        '',
        '## Paired Household-Level Delta (`v3d - v3b`, 16 houses/family × 3 seeds)',
        '',
        '| Pair | Cell | Δ Joint Brier (mean ± SE) | Δ Avg Checks (mean ± SE) | Δ Joint NLL (mean ± SE) | Δ Found-All |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for new_m, base_m in (('v3d_flow', 'v3b_flow'), ('v3d_ar', 'v3b_ar')):
        if not all_rows[new_m] or not all_rows[base_m]:
            continue
        for fam in FAMILIES_V2:
            for rst in (True, False):
                dec = 'redraw' if rst else 'ordinary'
                by_h_new = defaultdict(list)
                by_h_base = defaultdict(list)
                for r in all_rows[new_m]:
                    if r['family'] == fam and r['reset'] == rst:
                        by_h_new[r['house']].append(r)
                for r in all_rows[base_m]:
                    if r['family'] == fam and r['reset'] == rst:
                        by_h_base[r['house']].append(r)
                houses = sorted(set(by_h_new) & set(by_h_base))
                if not houses:
                    continue
                d_brier = np.array([np.mean([x['joint_brier'] for x in by_h_new[h]]) - np.mean([x['joint_brier'] for x in by_h_base[h]]) for h in houses])
                d_chk = np.array([np.mean([x['avg_checks'] for x in by_h_new[h]]) - np.mean([x['avg_checks'] for x in by_h_base[h]]) for h in houses])
                d_nll = np.array([np.mean([x['joint_nll'] for x in by_h_new[h]]) - np.mean([x['joint_nll'] for x in by_h_base[h]]) for h in houses])
                d_fa = np.mean([np.mean([x['found_all'] for x in by_h_new[h]]) - np.mean([x['found_all'] for x in by_h_base[h]]) for h in houses])
                se = lambda arr: float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
                lines.append(
                    f'| {new_m} - {base_m} | {fam}_{dec} | {d_brier.mean():+.4f} ± {se(d_brier):.4f} '
                    f'| {d_chk.mean():+.2f} ± {se(d_chk):.2f} | {d_nll.mean():+.4f} ± {se(d_nll):.4f} | {d_fa:+.2%} |'
                )

    out = run / 'val_step35_comparison.md'
    out.write_text('\n'.join(lines) + '\n')
    print('Wrote', out, flush=True)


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

    for method in ('v3d_flow', 'v3d_ar'):
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            fit_v3d_method(args.run, args.v2_run, args.dataset, cfg, method, seed, device)
        write_step35_report(args.run, args.v2_run, cfg)
    diagnose_v3d_gates(args.run, args.v2_run, args.dataset, cfg, device)


if __name__ == '__main__':
    main()
