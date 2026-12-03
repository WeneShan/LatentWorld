"""Locked 192-household Benchmark 2 Test Set Evaluation for V4 (Primary) and V3a/V3b/V3d (Ablations).

Zero retraining, zero test peeking: loads validation-locked checkpoints from *_fit.json, computes
the full 9-metric standard suite + project diagnostics + unsupervised edge-gate evolution, and
merges with all existing Benchmark 2 test baselines from extended_metrics_20261202.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import evaluations, households, private_house, public_house
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v3_flow import DualTimescaleGatedPairForecaster, LocalGateDualTimescaleForecaster
from latentworld.complex_v4_flow import V4BeliefPropLocalGateForecaster
from latentworld.extended_metrics import expected_calibration_error
from latentworld.medium_data import load_pt
from run_complex_v3_val import condition_v3, evaluate_v3

TEST_SPECS = {
    'v4_flow': (V4BeliefPropLocalGateForecaster, 60, 'flow'),
    'v4_ar': (V4BeliefPropLocalGateForecaster, 60, 'ar'),
    'v3d_flow': (LocalGateDualTimescaleForecaster, 60, 'flow'),
    'v3d_ar': (LocalGateDualTimescaleForecaster, 60, 'ar'),
    'v3b_flow': (DualTimescaleGatedPairForecaster, 60, 'flow'),
    'v3b_ar': (DualTimescaleGatedPairForecaster, 60, 'ar'),
    'v3a_flow': (DualTimescaleGatedPairForecaster, 24, 'flow'),
    'v3a_ar': (DualTimescaleGatedPairForecaster, 24, 'ar'),
}

BASELINE_ORDER = [
    'gated_pair_flow',
    'gated_pair_ar',
    'pair_flow',
    'pair_ar',
    'flow',
    'ar',
    'single_nn',
    'bayesian',
    'frequentist',
    'priors',
    'myopic',
    'random',
    'routine_oracle',
]


def build_model(method, cfg, device):
    cls, rel_win, _ = TEST_SPECS[method]
    kwargs = dict(k=cfg['candidates_per_object'], relation_window=rel_win)
    if cls is V4BeliefPropLocalGateForecaster:
        kwargs['redraw'] = cfg['redraw']
    return cls(cfg['width'], cfg['steps'], **kwargs).to(device)


def lock_manifest(run, cfg):
    locked = {}
    for method in TEST_SPECS:
        locked[method] = {}
        for seed in cfg['seeds']:
            meta_path = run / str(seed) / f'{method}_fit.json'
            ckpt_path = run / str(seed) / f'{method}.pt'
            if not meta_path.exists() or not ckpt_path.exists():
                raise FileNotFoundError(f'Missing locked checkpoint or fit metadata for {method} seed {seed}')
            locked[method][str(seed)] = read_json(meta_path)
    write_json(run / 'test_selection_locked.json', locked)
    return locked


def eval_all_test(run, v2_run, dataset, cfg, device):
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    cache_root = v2_run / 'cache'
    print(f'Evaluating {len(test_files)} test households ({len(test_refs)} queries) × {len(cfg["seeds"])} seeds', flush=True)

    for method, (_, _, alg) in TEST_SPECS.items():
        for seed in cfg['seeds']:
            out_path = run / str(seed) / f'{method}_test_ext.json.gz'
            if out_path.exists():
                print(f'[skip] seed={seed} {method} test already exists', flush=True)
                continue
            model = build_model(method, cfg, device)
            ck = load_pt(run / str(seed) / f'{method}.pt')
            model.load_state_dict(ck['model'])
            model.eval()
            res = evaluate_v3(
                model,
                test_refs,
                cfg,
                cache_root,
                device,
                seed,
                method,
                alg,
                cfg['evaluation_samples'],
                seed_offset=99001,
            )
            write_json(out_path, res)
            brier = float(np.mean([r['joint_brier'] for r in res]))
            fa = float(np.mean([r['found_all'] for r in res]))
            print(f'[done] seed={seed} {method} test: 6-cell Brier={brier:.4f}, FA={fa:.2%}', flush=True)


@torch.no_grad()
def diagnose_test_edge_gates(run, v2_run, dataset, cfg, device):
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    cache_root = v2_run / 'cache'
    out = run / 'test_v4_edge_gates.md'

    lines = [
        '# Benchmark 2 Test Set (192 Households) Unsupervised Per-Edge Gate & |g*R| Diagnostics',
        '',
        '192 unseen test households (64 linked / 64 mixed / 64 independent) · seeds [41, 42, 43]. Zero family or coupling supervision.',
        '',
        '| Method | Edge Category | Decision | Mean g_ij | Mean |g*R| | Step 9/10 g | Step 29/30 g | Step 59/60 g |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    for method in ('v4_flow', 'v4_ar', 'v3d_flow', 'v3b_flow'):
        g_b, gr_b, g_step = defaultdict(list), defaultdict(list), defaultdict(list)
        for seed in cfg['seeds']:
            model = build_model(method, cfg, device)
            model.load_state_dict(load_pt(run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            for i in range(0, len(test_refs), 16):
                chunk = test_refs[i:i + 16]
                cond = condition_v3(model, chunk, cfg, cache_root, device)
                grel = cond[3].abs().mean(dim=(-2, -1)).cpu().numpy()
                gates = cond[4].cpu().numpy()
                for (f, t), gmat, rmat in zip(chunk, gates, grel):
                    priv = private_house(f)
                    pub = public_house(f)
                    fam = priv['family']
                    dec = 'redraw' if bool(pub['reset'][t]) else 'ordinary'
                    q_objs = pub['queries'][t]
                    coup = priv['coupled']
                    q = gmat.shape[0]
                    for a in range(q):
                        for b in range(a + 1, q):
                            if fam == 'linked':
                                cat = 'linked_all'
                            elif fam == 'independent':
                                cat = 'independent_all'
                            else:
                                cat = 'mixed_coupled_edge' if (coup[q_objs[a]] and coup[q_objs[b]]) else 'mixed_uncoupled_edge'
                            g_b[(cat, dec)].append(float(gmat[a, b]))
                            gr_b[(cat, dec)].append(float(rmat[a, b]))
                            g_step[(cat, dec, int(t))].append(float(gmat[a, b]))
        for cat in ('linked_all', 'mixed_coupled_edge', 'mixed_uncoupled_edge', 'independent_all'):
            # 0-indexed eval steps: redraw=(9, 29, 59), ordinary=(8, 28, 58).
            for dec, steps in (('redraw', (9, 29, 59)), ('ordinary', (8, 28, 58))):
                gv = g_b[(cat, dec)]
                rv = gr_b[(cat, dec)]
                sv = [float(np.mean(g_step[(cat, dec, s)])) if g_step[(cat, dec, s)] else float('nan') for s in steps]
                lines.append(
                    f'| {method} | {cat} | {dec} | {np.mean(gv):.4f} | {np.mean(rv):.4f} '
                    f'| {sv[0]:.4f} | {sv[1]:.4f} | {sv[2]:.4f} |'
                )
    out.write_text('\n'.join(lines) + '\n')
    print('Wrote', out, flush=True)


def summarize_rows(sub):
    out = {}
    for key in ('found_all', 'progress', 'avg_checks', 'mrr', 'ndcg', 'hit_at_m', 'joint_brier', 'joint_nll'):
        out[key] = float(np.mean([r[key] for r in sub]))
    out['ece'] = float(expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub]))
    if 'mode_mass' in sub[0]:
        out['mode_mass'] = float(np.mean([r['mode_mass'] for r in sub]))
        out['valid_plan'] = float(np.mean([r['valid_plan'] for r in sub]))
    return out


def write_full_test_report(run, v2_run, ext_json, cfg):
    ext_base = read_json(ext_json)
    v2_summary = read_json(v2_run / 'test_summary.json')

    new_rows = defaultdict(list)
    for method in TEST_SPECS:
        for seed in cfg['seeds']:
            new_rows[method].extend(read_json(run / str(seed) / f'{method}_test_ext.json.gz'))

    # Also load raw V2 gated_pair_flow test rows for paired 192-house significance tests.
    v2_gpf_rows = []
    for seed in cfg['seeds']:
        for r in read_json(v2_run / str(seed) / 'gated_pair_flow_test.json.gz'):
            if r['method'] == 'gated_pair_flow':
                v2_gpf_rows.append(r)

    merged = {}
    cells = [f'{fam}_{"redraw" if rst else "ordinary"}' for fam in FAMILIES_V2 for rst in (True, False)]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            cell = f'{fam}_{"redraw" if rst else "ordinary"}'
            merged[cell] = {}
            for m in TEST_SPECS:
                sub = [r for r in new_rows[m] if r['family'] == fam and r['reset'] == rst]
                merged[cell][m] = summarize_rows(sub)
            for m in BASELINE_ORDER:
                if m in ext_base[cell]:
                    entry = dict(ext_base[cell][m])
                    # Attach project-specific linked diagnostics from v2_summary if present.
                    if fam == 'linked' and cell in v2_summary and m in v2_summary[cell]:
                        for k_diag in ('mode_mass', 'valid_plan'):
                            if k_diag in v2_summary[cell][m]:
                                entry[k_diag] = v2_summary[cell][m][k_diag]
                    merged[cell][m] = entry

    write_json(run / 'test_v4_full_summary.json', merged)

    all_methods = [*TEST_SPECS.keys(), *BASELINE_ORDER]
    lines = [
        '# Benchmark 2 Held-Out Test Set Report (192 Unseen Households · V4 Locked & V3 Ablations vs All Baselines)',
        '',
        '192 unseen test households (64 linked / 64 mixed / 64 independent), Q=6, K=4 (4,096 states), seeds [41, 42, 43], 1,024 samples/query.',
        'All checkpoints locked strictly on the 48-household validation set (`test_selection_locked.json`).',
        '',
        '## 1. Overall 6-Cell & Ordinary-3-Cell Macro Averages (9 Standard Metrics)',
        '',
        '| Predictor | 6-Cell Brier ↓ | Ord-3 Brier ↓ | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | Hit@4 ↑ | Joint NLL ↓ | Mean ECE ↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    ord_cells = [c for c in cells if c.endswith('_ordinary')]
    for m in all_methods:
        if not all(m in merged[c] for c in cells):
            continue
        avg_all = lambda k: float(np.mean([merged[c][m][k] for c in cells]))
        avg_ord = lambda k: float(np.mean([merged[c][m][k] for c in ord_cells]))
        lines.append(
            f'| {m} | {avg_all("joint_brier"):.4f} | {avg_ord("joint_brier"):.4f} | {avg_all("found_all"):.2%} '
            f'| {avg_all("progress"):.2%} | {avg_all("avg_checks"):.2f} | {avg_all("mrr"):.4f} '
            f'| {avg_all("ndcg"):.4f} | {avg_all("hit_at_m"):.2%} | {avg_all("joint_nll"):.4f} | {avg_all("ece"):.4f} |'
        )

    lines += [
        '',
        '## 2. Per-Cell 9-Metric Standard Main Table',
        '',
        '| Family | Decision | Predictor | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            cell = f'{fam}_{dec}'
            for m in all_methods:
                if m not in merged[cell]:
                    continue
                e = merged[cell][m]
                lines.append(
                    f'| {fam} | {dec} | {m} | {e["found_all"]:.2%} | {e["progress"]:.2%} | {e["avg_checks"]:.2f} '
                    f'| {e["mrr"]:.4f} | {e["ndcg"]:.4f} | {e["hit_at_m"]:.2%} | {e["joint_brier"]:.4f} '
                    f'| {e["joint_nll"]:.4f} | {e["ece"]:.4f} |'
                )

    lines += [
        '',
        '## 3. Project-Specific Linked Structure Diagnostics (Not SGM Main-Table Metrics)',
        '',
        '| Decision | Predictor | Valid Mode Mass ↑ | Valid Plan Rate ↑ |',
        '|---|---|---:|---:|',
    ]
    for dec in ('redraw', 'ordinary'):
        cell = f'linked_{dec}'
        for m in ('v4_flow', 'v4_ar', 'v3d_flow', 'v3d_ar', 'v3b_flow', 'v3b_ar', 'v3a_flow', 'gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'bayesian', 'routine_oracle'):
            if m in merged[cell] and 'mode_mass' in merged[cell][m]:
                e = merged[cell][m]
                lines.append(f'| {dec} | {m} | {e["mode_mass"]:.2%} | {e["valid_plan"]:.2%} |')

    lines += [
        '',
        '## 4. Paired Household-Level Statistical Comparison (64 Test Houses / Family × 3 Seeds)',
        '',
        '| Comparison | Cell | Δ Joint Brier (mean ± SE) | Δ Found-All | Δ Avg Checks | Δ Joint NLL |',
        '|---|---|---:|---:|---:|---:|',
    ]
    pair_sets = [
        ('v4_flow', 'gated_pair_flow', new_rows['v4_flow'], v2_gpf_rows),
        ('v4_flow', 'v4_ar', new_rows['v4_flow'], new_rows['v4_ar']),
        ('v4_flow', 'v3d_flow', new_rows['v4_flow'], new_rows['v3d_flow']),
        ('v4_flow', 'v3b_flow', new_rows['v4_flow'], new_rows['v3b_flow']),
    ]
    for name_a, name_b, rows_a, rows_b in pair_sets:
        for fam in FAMILIES_V2:
            for rst in (True, False):
                dec = 'redraw' if rst else 'ordinary'
                by_a, by_b = defaultdict(list), defaultdict(list)
                for r in rows_a:
                    if r['family'] == fam and r['reset'] == rst:
                        by_a[r['house']].append(r)
                for r in rows_b:
                    if r['family'] == fam and r['reset'] == rst:
                        by_b[r['house']].append(r)
                houses = sorted(set(by_a) & set(by_b))
                if not houses:
                    continue
                d_jb = np.array([np.mean([x['joint_brier'] for x in by_a[h]]) - np.mean([x['joint_brier'] for x in by_b[h]]) for h in houses])
                d_fa = float(np.mean([np.mean([x['found_all'] for x in by_a[h]]) - np.mean([x['found_all'] for x in by_b[h]]) for h in houses]))
                se = float(np.std(d_jb, ddof=1) / np.sqrt(len(d_jb))) if len(d_jb) > 1 else 0.0
                if 'avg_checks' in by_b[houses[0]][0]:
                    d_ac = f'{np.mean([np.mean([x["avg_checks"] for x in by_a[h]]) - np.mean([x["avg_checks"] for x in by_b[h]]) for h in houses]):+.2f}'
                    d_nll = f'{np.mean([np.mean([x["joint_nll"] for x in by_a[h]]) - np.mean([x["joint_nll"] for x in by_b[h]]) for h in houses]):+.4f}'
                else:
                    d_ac, d_nll = '—', '—'
                lines.append(f'| {name_a} - {name_b} | {fam}_{dec} | {d_jb.mean():+.4f} ± {se:.4f} | {d_fa:+.2%} | {d_ac} | {d_nll} |')

    out_md = run / 'test_v4_full_report.md'
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v2-run', type=Path, required=True)
    p.add_argument('--ext-json', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()

    if not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Must run inside an allocated GPU job')
    cfg = read_json(args.v2_run / 'protocol.json')
    torch.set_num_threads(1)
    device = torch.device('cuda:0')

    lock_manifest(args.run, cfg)
    eval_all_test(args.run, args.v2_run, args.dataset, cfg, device)
    write_full_test_report(args.run, args.v2_run, args.ext_json, cfg)
    diagnose_test_edge_gates(args.run, args.v2_run, args.dataset, cfg, device)


if __name__ == '__main__':
    main()
