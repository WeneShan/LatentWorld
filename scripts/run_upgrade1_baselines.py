"""Upgrade 1 Part A: Online Smoothed Chow-Liu Forest (val-tuned -> 192 test), V4 Shuffled-Marginal Control, and Hidden-Edge AUROC/AUPRC."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.complex_data import answer, evaluations, households, private_house, public_house
from latentworld.complex_flow import ComplexEdgeGatedPairForecaster, sample_pairs_k
from latentworld.complex_graphical import OnlineChowLiuForest, binary_auroc_auprc
from latentworld.complex_metrics import encode_config, valid_linked_modes
from latentworld.complex_routines import FAMILIES_V2
from latentworld.complex_v3_flow import DualTimescaleGatedPairForecaster, LocalGateDualTimescaleForecaster
from latentworld.complex_v4_flow import V4BeliefPropLocalGateForecaster
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt
from run_complex_benchmark import condition_batch
from run_complex_v3_val import condition_v3


def _score_draws(f, t, seed, method, draws, k, seed_offset=99001):
    truth = answer(f, t)
    hid = int(f.parent.name)
    priv = private_house(f)
    fam = priv['family']
    rst = bool(public_house(f)['reset'][t])
    tie_rng = np.random.default_rng([seed, hid, t, 555])
    metrics = score_extended(draws, truth, k=k, hit_k=k, tie_rng=tie_rng)
    if fam == 'linked':
        num_states = k ** draws.shape[1]
        counts = np.bincount(encode_config(draws, k=k), minlength=num_states)
        modes = valid_linked_modes(f, t, k=k)
        best = counts == counts.max()
        metrics['mode_mass'] = float(counts[modes].sum() / len(draws))
        metrics['valid_plan'] = float(best[modes].sum() / best.sum())
    return dict(house=hid, step=int(t + 1), family=fam, reset=rst, seed=int(seed), method=method, **metrics)


def tune_chow_liu_on_val(dataset, cfg, out_dir):
    lock_path = out_dir / 'chow_liu_locked.json'
    if lock_path.exists():
        return read_json(lock_path)

    val_files = households(dataset, 'val', cfg)
    val_refs = evaluations(val_files, cfg)
    k = cfg['candidates_per_object']
    # Preload public histories for fast tuning.
    pubs = {f: public_house(f) for f in val_files}

    best_cfg, best_brier = None, float('inf')
    trials = []
    for use_partial in (True, False):
        for alpha in (0.05, 0.15, 0.35):
            for mi_thresh in (0.05, 0.15, 0.30, 0.50):
                for beta in (0.5, 1.0, 1.5):
                    clf = OnlineChowLiuForest(
                        redraw=cfg['redraw'],
                        alpha=alpha,
                        mi_thresh=mi_thresh,
                        beta=beta,
                        use_partial=use_partial,
                    )
                    briers = []
                    for f, t in val_refs:
                        pub = pubs[f]
                        hid = int(f.parent.name)
                        rng = np.random.default_rng([41, hid, t, 61001])
                        draws, _ = clf.sample(pub['history'], pub['reset'], pub['queries'][t], t, samples=cfg['selection_samples'], rng=rng)
                        rec = _score_draws(f, t, 41, 'chow_liu_forest', draws, k)
                        briers.append(rec['joint_brier'])
                    jb = float(np.mean(briers))
                    entry = dict(use_partial=use_partial, alpha=alpha, mi_thresh=mi_thresh, beta=beta, val_joint_brier=jb)
                    trials.append(entry)
                    if jb < best_brier:
                        best_brier = jb
                        best_cfg = entry
    print(f'[Chow-Liu val tuning] Best: {best_cfg}', flush=True)
    write_json(lock_path, dict(best=best_cfg, n_trials=len(trials)))
    return dict(best=best_cfg, n_trials=len(trials))


def eval_chow_liu_test(dataset, cfg, run, best_cfg):
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    pubs = {f: public_house(f) for f in test_files}
    k = cfg['candidates_per_object']
    clf = OnlineChowLiuForest(
        redraw=cfg['redraw'],
        alpha=best_cfg['alpha'],
        mi_thresh=best_cfg['mi_thresh'],
        beta=best_cfg['beta'],
        use_partial=best_cfg['use_partial'],
    )
    all_rows = []
    for seed in cfg['seeds']:
        out_path = run / str(seed) / 'chow_liu_forest_test_ext.json.gz'
        if out_path.exists():
            rows = read_json(out_path)
        else:
            rows = []
            for f, t in test_refs:
                pub = pubs[f]
                hid = int(f.parent.name)
                rng = np.random.default_rng([seed, hid, t, 99001])
                draws, _ = clf.sample(pub['history'], pub['reset'], pub['queries'][t], t, samples=cfg['evaluation_samples'], rng=rng)
                rows.append(_score_draws(f, t, seed, 'chow_liu_forest', draws, k))
            write_json(out_path, rows)
            print(f'[done] seed={seed} chow_liu_forest test: Brier={np.mean([r["joint_brier"] for r in rows]):.4f}, FA={np.mean([r["found_all"] for r in rows]):.2%}', flush=True)
        all_rows.extend(rows)
    return all_rows


@torch.no_grad()
def eval_v4_shuffled_test(run, v2_run, dataset, cfg, device):
    """Evaluate product of V4's own marginals by independently shuffling sample rows per object."""
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']

    results = {}
    for base_m, alg in (('v4_flow', 'flow'), ('v4_ar', 'ar')):
        shuf_m = f'{base_m}_shuffled'
        all_rows = []
        for seed in cfg['seeds']:
            out_path = run / str(seed) / f'{shuf_m}_test_ext.json.gz'
            if out_path.exists():
                rows = read_json(out_path)
            else:
                model = V4BeliefPropLocalGateForecaster(
                    cfg['width'], cfg['steps'], k=k, relation_window=60, redraw=cfg['redraw']
                ).to(device)
                model.load_state_dict(load_pt(run / str(seed) / f'{base_m}.pt')['model'])
                model.eval()
                rows = []
                for i in range(0, len(test_refs), 16):
                    chunk = test_refs[i:i + 16]
                    cond = condition_v3(model, chunk, cfg, cache_root, device)
                    for idx, (f, t) in enumerate(chunk):
                        hid = int(f.parent.name)
                        gen = torch.Generator(device=device).manual_seed(int(seed * 1000003 + hid * 101 + t + 99001))
                        sub_cond = tuple(c[idx:idx + 1] for c in cond)
                        draws = sample_pairs_k(model, sub_cond, cfg['evaluation_samples'], alg, generator=gen)[0]
                        # Independently permute sample indices per object -> exact product of V4's own marginals!
                        shuf_rng = np.random.default_rng([seed, hid, t, 88001])
                        shuf_draws = draws.copy()
                        for obj_idx in range(draws.shape[1]):
                            shuf_draws[:, obj_idx] = shuf_draws[shuf_rng.permutation(len(shuf_draws)), obj_idx]
                        rows.append(_score_draws(f, t, seed, shuf_m, shuf_draws, k))
                write_json(out_path, rows)
                print(f'[done] seed={seed} {shuf_m} test: Brier={np.mean([r["joint_brier"] for r in rows]):.4f}, FA={np.mean([r["found_all"] for r in rows]):.2%}', flush=True)
            all_rows.extend(rows)
        results[shuf_m] = all_rows
    return results


@torch.no_grad()
def compute_edge_auroc_auprc_test(run, v2_run, dataset, cfg, best_cl_cfg, device):
    """Offline hidden-edge detection AUROC/AUPRC across all 192 test houses AND within the 64 mixed houses ONLY."""
    test_files = households(dataset, 'test', cfg)
    test_refs = evaluations(test_files, cfg)
    cache_root = v2_run / 'cache'
    k = cfg['candidates_per_object']
    pubs = {f: public_house(f) for f in test_files}
    privs = {f: private_house(f) for f in test_files}

    # Build ground-truth edge labels per (f, t)
    def edge_labels(f, t):
        priv = privs[f]
        fam = priv['family']
        q_objs = pubs[f]['queries'][t]
        coup = priv['coupled']
        q = len(q_objs)
        ys = []
        for a in range(q):
            for b in range(a + 1, q):
                if fam == 'linked':
                    ys.append(1)
                elif fam == 'independent':
                    ys.append(0)
                else:
                    ys.append(1 if (coup[q_objs[a]] and coup[q_objs[b]]) else 0)
        return ys

    def eval_predictor_scores(name, score_fn):
        # Collect (y, score) for all houses, mixed-only, and per-step bucket (early=8/9, mid=28/29, late=58/59).
        all_y, all_s = [], []
        mix_y, mix_s = [], []
        by_stage = defaultdict(lambda: ([], []))
        by_stage_mix = defaultdict(lambda: ([], []))
        for f, t, mat in score_fn():
            ys = edge_labels(f, t)
            q = mat.shape[0]
            ss = [float(mat[a, b]) for a in range(q) for b in range(a + 1, q)]
            fam = privs[f]['family']
            stage = 't=9/10' if t in (8, 9) else ('t=29/30' if t in (28, 29) else 't=59/60')
            all_y.extend(ys); all_s.extend(ss)
            by_stage[stage][0].extend(ys); by_stage[stage][1].extend(ss)
            if fam == 'mixed':
                mix_y.extend(ys); mix_s.extend(ss)
                by_stage_mix[stage][0].extend(ys); by_stage_mix[stage][1].extend(ss)
        res = {
            'all': binary_auroc_auprc(all_y, all_s),
            'mixed': binary_auroc_auprc(mix_y, mix_s),
        }
        for st in ('t=9/10', 't=29/30', 't=59/60'):
            res[f'all_{st}'] = binary_auroc_auprc(*by_stage[st])
            res[f'mix_{st}'] = binary_auroc_auprc(*by_stage_mix[st])
        return res

    results = {}
    # 1. Chow-Liu MI score (deterministic across seeds)
    clf = OnlineChowLiuForest(
        redraw=cfg['redraw'],
        alpha=best_cl_cfg['alpha'],
        mi_thresh=best_cl_cfg['mi_thresh'],
        beta=best_cl_cfg['beta'],
        use_partial=best_cl_cfg['use_partial'],
    )
    def cl_gen():
        for f, t in test_refs:
            pub = pubs[f]
            st = clf.fit_query(pub['history'], pub['reset'], pub['queries'][t], t)
            yield f, t, st['mi']
    results['chow_liu_MI'] = eval_predictor_scores('chow_liu_MI', cl_gen)

    # 2. Neural models averaged over 3 seeds (both g_ij and |g*R|)
    model_specs = [
        ('v4_flow', V4BeliefPropLocalGateForecaster, run, 'v4_flow.pt', True, dict(relation_window=60, redraw=cfg['redraw'])),
        ('v4_ar', V4BeliefPropLocalGateForecaster, run, 'v4_ar.pt', True, dict(relation_window=60, redraw=cfg['redraw'])),
        ('v3d_flow', LocalGateDualTimescaleForecaster, run, 'v3d_flow.pt', True, dict(relation_window=60)),
        ('v3b_flow', DualTimescaleGatedPairForecaster, run, 'v3b_flow.pt', True, dict(relation_window=60)),
        ('v2_gated_pair_flow', ComplexEdgeGatedPairForecaster, v2_run, 'gated_pair_flow.pt', False, dict()),
    ]
    for name, cls, root_dir, fname, is_v3, extra_kw in model_specs:
        # Average per-(f, t) score matrices across seeds [41, 42, 43]
        sum_g = [None] * len(test_refs)
        sum_gr = [None] * len(test_refs)
        for seed in cfg['seeds']:
            hist_arg = cfg['steps'] if is_v3 else cfg['history']
            model = cls(cfg['width'], hist_arg, k=k, **extra_kw).to(device)
            model.load_state_dict(load_pt(root_dir / str(seed) / fname)['model'])
            model.eval()
            for i in range(0, len(test_refs), 16):
                chunk = test_refs[i:i + 16]
                cond = condition_v3(model, chunk, cfg, cache_root, device) if is_v3 else condition_batch(model, chunk, cfg, v2_run, device)
                grel = cond[3].abs().mean(dim=(-2, -1)).cpu().numpy()
                gates = cond[4].cpu().numpy()
                for offset, (gmat, rmat) in enumerate(zip(gates, grel)):
                    idx = i + offset
                    sum_g[idx] = gmat.copy() if sum_g[idx] is None else (sum_g[idx] + gmat)
                    sum_gr[idx] = rmat.copy() if sum_gr[idx] is None else (sum_gr[idx] + rmat)
        n_s = float(len(cfg['seeds']))
        results[f'{name} (g_ij)'] = eval_predictor_scores(f'{name}_g', lambda: ((test_refs[i][0], test_refs[i][1], sum_g[i] / n_s) for i in range(len(test_refs))))
        results[f'{name} (|g*R|)'] = eval_predictor_scores(f'{name}_gr', lambda: ((test_refs[i][0], test_refs[i][1], sum_gr[i] / n_s) for i in range(len(test_refs))))
    return results


def _paired_ci95(rows_a, rows_b, fam, rst, metric):
    by_a, by_b = defaultdict(list), defaultdict(list)
    for r in rows_a:
        if (fam is None or r['family'] == fam) and (rst is None or r['reset'] == rst):
            by_a[r['house']].append(r[metric])
    for r in rows_b:
        if (fam is None or r['family'] == fam) and (rst is None or r['reset'] == rst):
            by_b[r['house']].append(r[metric])
    houses = sorted(set(by_a) & set(by_b))
    diffs = np.array([np.mean(by_a[h]) - np.mean(by_b[h]) for h in houses], dtype=np.float64)
    mean = float(diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    return mean, 1.96 * se


def write_upgrade1_report(run, cfg, best_cl_cfg, cl_rows, shuf_map, edge_audit):
    rows_by_m = {'chow_liu_forest': cl_rows, **shuf_map}
    for m in ('v4_flow', 'v4_ar', 'v3d_flow', 'v3b_flow'):
        rows_by_m[m] = []
        for s in cfg['seeds']:
            rows_by_m[m].extend(read_json(run / str(s) / f'{m}_test_ext.json.gz'))

    order = ['v4_flow', 'v4_ar', 'chow_liu_forest', 'v4_flow_shuffled', 'v4_ar_shuffled', 'v3d_flow', 'v3b_flow']
    lines = [
        '# Upgrade 1 Part A: Online Smoothed Chow-Liu Forest, V4 Shuffled-Marginal Control & Hidden-Edge Detection (192 Test Houses)',
        '',
        f'Chow-Liu Forest val-locked config (`48 val houses`): `alpha={best_cl_cfg["alpha"]}, mi_thresh={best_cl_cfg["mi_thresh"]}, beta={best_cl_cfg["beta"]}, use_partial={best_cl_cfg["use_partial"]}` (val Brier={best_cl_cfg["val_joint_brier"]:.4f}).',
        '',
        '## 1. Overall 6-Cell Macro Averages (192 Unseen Test Houses · 3 Seeds)',
        '',
        '| Predictor | 6-Cell Brier ↓ | Ord-3 Brier ↓ | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | Hit@4 ↑ | Joint NLL ↓ | Mean ECE ↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for m in order:
        sub = rows_by_m[m]
        ord_sub = [r for r in sub if not r['reset']]
        eces = []
        for fam in FAMILIES_V2:
            for rst in (True, False):
                c = [r for r in sub if r['family'] == fam and r['reset'] == rst]
                eces.append(expected_calibration_error([r['top_conf'] for r in c], [r['found_all'] for r in c]))
        lines.append(
            f'| {m} | {np.mean([r["joint_brier"] for r in sub]):.4f} | {np.mean([r["joint_brier"] for r in ord_sub]):.4f} '
            f'| {np.mean([r["found_all"] for r in sub]):.2%} | {np.mean([r["progress"] for r in sub]):.2%} '
            f'| {np.mean([r["avg_checks"] for r in sub]):.2f} | {np.mean([r["mrr"] for r in sub]):.4f} '
            f'| {np.mean([r["ndcg"] for r in sub]):.4f} | {np.mean([r["hit_at_m"] for r in sub]):.2%} '
            f'| {np.mean([r["joint_nll"] for r in sub]):.4f} | {np.mean(eces):.4f} |'
        )

    lines += [
        '',
        '## 2. Per-Cell Comparison (V4 vs Online Chow-Liu Forest vs V4 Shuffled Marginals)',
        '',
        '| Family | Decision | Predictor | Found-All ↑ | Avg Checks ↓ | MRR ↑ | Hit@4 ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ | Valid Mass |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fam in FAMILIES_V2:
        for rst in (True, False):
            dec = 'redraw' if rst else 'ordinary'
            for m in ('v4_flow', 'v4_ar', 'chow_liu_forest', 'v4_flow_shuffled', 'v4_ar_shuffled'):
                sub = [r for r in rows_by_m[m] if r['family'] == fam and r['reset'] == rst]
                ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub])
                mm = f'{np.mean([r["mode_mass"] for r in sub]):.2%}' if 'mode_mass' in sub[0] else '—'
                lines.append(
                    f'| {fam} | {dec} | {m} | {np.mean([r["found_all"] for r in sub]):.2%} | {np.mean([r["avg_checks"] for r in sub]):.2f} '
                    f'| {np.mean([r["mrr"] for r in sub]):.4f} | {np.mean([r["hit_at_m"] for r in sub]):.2%} '
                    f'| {np.mean([r["joint_brier"] for r in sub]):.4f} | {np.mean([r["joint_nll"] for r in sub]):.4f} '
                    f'| {ece:.4f} | {mm} |'
                )

    lines += [
        '',
        '## 3. Paired 192-Household 95% Confidence Intervals (Mean ± 1.96·SE)',
        '',
        '| Comparison | Cell | Δ Joint Brier (95% CI) | Δ Found-All (95% CI) | Δ Avg Checks (95% CI) | Δ Joint NLL (95% CI) |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for a, b in (('v4_flow', 'chow_liu_forest'), ('v4_ar', 'chow_liu_forest'), ('v4_flow', 'v4_flow_shuffled'), ('v4_ar', 'v4_ar_shuffled')):
        for fam, rst, label in [
            (None, None, 'ALL 6-CELL'),
            ('linked', True, 'linked_redraw'),
            ('linked', False, 'linked_ordinary'),
            ('mixed', False, 'mixed_ordinary'),
            ('independent', False, 'independent_ordinary'),
        ]:
            jb_m, jb_ci = _paired_ci95(rows_by_m[a], rows_by_m[b], fam, rst, 'joint_brier')
            fa_m, fa_ci = _paired_ci95(rows_by_m[a], rows_by_m[b], fam, rst, 'found_all')
            ac_m, ac_ci = _paired_ci95(rows_by_m[a], rows_by_m[b], fam, rst, 'avg_checks')
            nl_m, nl_ci = _paired_ci95(rows_by_m[a], rows_by_m[b], fam, rst, 'joint_nll')
            lines.append(
                f'| {a} - {b} | {label} | {jb_m:+.4f} ± {jb_ci:.4f} | {fa_m:+.2%} ± {fa_ci:.2%} '
                f'| {ac_m:+.2f} ± {ac_ci:.2f} | {nl_m:+.4f} ± {nl_ci:.4f} |'
            )

    lines += [
        '',
        '## 4. Offline Unsupervised Hidden-Edge Detection AUROC & AUPRC (192 Test Houses)',
        '',
        'Measures whether unsupervised edge scores recover true coupled pairs, both across all 192 houses AND **strictly within the 64 `mixed` houses** (where household-level cues cannot separate coupled vs uncoupled edges).',
        '',
        '| Score | All Houses AUROC / AUPRC | Mixed-Only AUROC / AUPRC | Mixed t=9/10 AUROC | Mixed t=29/30 AUROC | Mixed t=59/60 AUROC |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, r in edge_audit.items():
        lines.append(
            f'| {name} | {r["all"][0]:.4f} / {r["all"][1]:.4f} | **{r["mixed"][0]:.4f} / {r["mixed"][1]:.4f}** '
            f'| {r["mix_t=9/10"][0]:.4f} | {r["mix_t=29/30"][0]:.4f} | {r["mix_t=59/60"][0]:.4f} |'
        )

    out_md = run / 'upgrade1_chow_liu_and_edge_audit.md'
    out_md.write_text('\n'.join(lines) + '\n')
    write_json(run / 'upgrade1_edge_audit.json', edge_audit)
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

    best_cl = tune_chow_liu_on_val(args.dataset, cfg, args.run)['best']
    cl_rows = eval_chow_liu_test(args.dataset, cfg, args.run, best_cl)
    shuf_map = eval_v4_shuffled_test(args.run, args.v2_run, args.dataset, cfg, device)
    edge_audit = compute_edge_auroc_auprc_test(args.run, args.v2_run, args.dataset, cfg, best_cl, device)
    write_upgrade1_report(args.run, cfg, best_cl, cl_rows, shuf_map, edge_audit)


if __name__ == '__main__':
    main()
