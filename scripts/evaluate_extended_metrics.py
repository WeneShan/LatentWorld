"""Compute comprehensive 8-metric test tables for both Benchmark 1 (Q=4,K=2) and Benchmark 2 (Q=6,K=4)."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from latentworld.common import read_json, write_json
from latentworld.extended_metrics import expected_calibration_error, score_extended
from latentworld.medium_data import load_pt


METRIC_KEYS = ('found_all', 'progress', 'avg_checks', 'mrr', 'ndcg', 'hit_at_m', 'joint_brier', 'joint_nll')


def summarize_to_markdown(rows, families, method_order, title, subtitle, hit_label, out_md, out_json):
    by_method = defaultdict(list)
    for r in rows:
        by_method[r['method']].append(r)

    lines = [
        f'# {title}',
        '',
        subtitle,
        '',
        f'| Family | Decision | Predictor | Found-All ↑ | Progress ↑ | Avg Checks ↓ | MRR ↑ | NDCG ↑ | {hit_label} ↑ | Joint Brier ↓ | Joint NLL ↓ | ECE ↓ |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    summary = {}
    for fam in families:
        for reset in (True, False):
            dec = 'redraw' if reset else 'ordinary'
            cell = summary[f'{fam}_{dec}'] = {}
            for m in method_order:
                sub = [r for r in by_method[m] if r['family'] == fam and r['reset'] == reset]
                if not sub:
                    continue
                # Aggregate equally across households (matching protocol), plus group-level 10-bin ECE.
                houses = sorted({r['house'] for r in sub})
                per_house = np.array([
                    np.mean([[r[k] for k in METRIC_KEYS] for r in sub if r['house'] == h], axis=0)
                    for h in houses
                ])
                means = per_house.mean(axis=0)
                ece = expected_calibration_error([r['top_conf'] for r in sub], [r['found_all'] for r in sub])
                rec = {k: float(v) for k, v in zip(METRIC_KEYS, means)}
                rec['ece'] = float(ece)
                cell[m] = rec
                lines.append(
                    f'| {fam} | {dec} | {m} '
                    f'| {rec["found_all"]:.2%} | {rec["progress"]:.2%} | {rec["avg_checks"]:.2f} '
                    f'| {rec["mrr"]:.4f} | {rec["ndcg"]:.4f} | {rec["hit_at_m"]:.2%} '
                    f'| {rec["joint_brier"]:.4f} | {rec["joint_nll"]:.4f} | {rec["ece"]:.4f} |'
                )
    write_json(out_json, summary)
    out_md.write_text('\n'.join(lines) + '\n')
    print('Wrote', out_md, flush=True)


def evaluate_b1(args, device):
    from latentworld.routine_data import answer, evaluations, households, private_house, public_house
    from latentworld.routine_metrics import shuffle_objects
    from train_routine_flow import METHODS, condition

    cfg = read_json(args.b1_orig / 'protocol.json')
    files = households(args.b1_dataset, 'test', cfg)
    refs = evaluations(files, cfg)
    n_samples = cfg['evaluation_samples']
    rows = read_json(args.b1_sgm_json) if args.b1_sgm_json.exists() else []

    sources = {
        'gated_pair_flow': args.b1_gated,
        'gated_pair_ar': args.b1_gated,
        'pair_flow': args.b1_gated,
        'pair_ar': args.b1_gated,
        'flow': args.b1_orig,
        'ar': args.b1_orig,
    }
    for method, ckpt_root in sources.items():
        model_cls, _, sampler, alg = METHODS[method]
        model = model_cls(cfg['width'], cfg['history']).to(device)
        for seed in cfg['seeds']:
            model.load_state_dict(load_pt(ckpt_root / str(seed) / f'{method}.pt')['model'])
            model.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[device]):
                torch.manual_seed(seed + 90001)
                for i in range(0, len(refs), 8):
                    chunk = refs[i:i + 8]
                    cond = condition(model, chunk, cfg, args.b1_orig, device)
                    draws = sampler(model, cond, n_samples, alg)
                    for (f, t), x in zip(chunk, draws):
                        house_id = int(f.parent.name)
                        truth = answer(f, t)
                        fam = private_house(f)['family']
                        rst = bool(public_house(f)['reset'][t])
                        tie_rng = np.random.default_rng([seed, house_id, t, 555])
                        m = score_extended(x, truth, k=2, hit_k=2, tie_rng=tie_rng)
                        rows.append(dict(house=house_id, step=t + 1, seed=seed, method=method, family=fam, reset=rst, **m))
                        if method == 'gated_pair_flow':
                            shuf_rng = np.random.default_rng([831, house_id, t, seed])
                            shuf = shuffle_objects(x, shuf_rng)
                            tie_rng2 = np.random.default_rng([seed, house_id, t, 555])
                            ms = score_extended(shuf, truth, k=2, hit_k=2, tie_rng=tie_rng2)
                            rows.append(dict(house=house_id, step=t + 1, seed=seed, method='gated_pair_flow_shuffled', family=fam, reset=rst, **ms))
        print(f'B1 neural extended done: {method}', flush=True)

    order = [
        'gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'pair_ar', 'flow', 'ar',
        'nep', 'nep_gcn', 'nep_mlp', 'myopic', 'frequentist', 'bayesian', 'priors', 'random',
        'gated_pair_flow_shuffled', 'routine_oracle',
    ]
    summarize_to_markdown(
        rows,
        ('linked', 'independent'),
        order,
        'Benchmark 1 Extended Multi-Metric Evaluation (96 Held-Out Test Households)',
        'Q=4 objects, K=2 candidates (16 states), seeds [41, 42, 43]. Avg Checks in [4, 8]; Hit@2 measures whether the true placement ranks in top 2.',
        'Hit@2',
        args.out_dir / 'benchmark1_test_extended.md',
        args.out_dir / 'benchmark1_test_extended.json',
    )


def evaluate_b2(args, device):
    from latentworld.complex_data import answer, evaluations, households, private_house, public_house
    from latentworld.complex_metrics import sample_independent_marginals, shuffle_objects
    from latentworld.complex_routines import FAMILIES_V2, complex_training_marginals, exact_complex_oracle_posteriors
    from run_complex_benchmark import METHODS, condition_batch

    cfg = read_json(args.b2_run / 'protocol.json')
    files = households(args.b2_dataset, 'test', cfg)
    refs = evaluations(files, cfg)
    n_samples = cfg['evaluation_samples']
    k = cfg['candidates_per_object']
    rows = []

    # 1. All 7 locked neural models + shuffle control
    for method in cfg['methods']:
        model_cls, _, sampler, alg = METHODS[method]
        model = model_cls(cfg['width'], cfg['history'], k=k).to(device)
        for seed in cfg['seeds']:
            model.load_state_dict(load_pt(args.b2_run / str(seed) / f'{method}.pt')['model'])
            model.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[device]):
                torch.manual_seed(seed + 90001)
                for i in range(0, len(refs), 8):
                    chunk = refs[i:i + 8]
                    cond = condition_batch(model, chunk, cfg, args.b2_run, device)
                    draws = sampler(model, cond, n_samples, alg)
                    for (f, t), x in zip(chunk, draws):
                        house_id = int(f.parent.name)
                        truth = answer(f, t)
                        fam = private_house(f)['family']
                        rst = bool(public_house(f)['reset'][t])
                        tie_rng = np.random.default_rng([seed, house_id, t, 555])
                        m = score_extended(x, truth, k=k, hit_k=k, tie_rng=tie_rng)
                        rows.append(dict(house=house_id, step=t + 1, seed=seed, method=method, family=fam, reset=rst, **m))
                        if method == 'gated_pair_flow':
                            shuf = shuffle_objects(x, np.random.default_rng([831, house_id, t, seed]))
                            tie_rng2 = np.random.default_rng([seed, house_id, t, 555])
                            ms = score_extended(shuf, truth, k=k, hit_k=k, tie_rng=tie_rng2)
                            rows.append(dict(house=house_id, step=t + 1, seed=seed, method='gated_pair_flow_shuffled', family=fam, reset=rst, **ms))
        print(f'B2 neural extended done: {method}', flush=True)

    # 2. All 5 non-neural baselines + Exact Joint Oracle
    eval_steps = sorted([t - 1 for t in cfg['times'] + cfg['ordinary_eval']])
    redraw = cfg['redraw']
    for f in files:
        pub = public_house(f)
        priv = private_house(f)
        house_id = int(f.parent.name)
        history, resets, queries = pub['history'], pub['reset'], pub['queries']
        bayes_marg = complex_training_marginals(history, resets, redraw)
        ind_post, group_mode_post = exact_complex_oracle_posteriors(history, resets, redraw, queries, priv)
        coupled_all = np.asarray(priv['coupled'], dtype=bool)
        mode_maps = np.asarray(priv['mode_maps'], dtype=int)
        for t in eval_steps:
            q_ids = queries[t]
            q = len(q_ids)
            truth = answer(f, t)
            fam = priv['family']
            rst = bool(resets[t])

            myopic_p = np.full((q, k), 1.0 / k, dtype=np.float64)
            freq_p = np.full((q, k), 1.0 / k, dtype=np.float64)
            for j, obj in enumerate(q_ids):
                seen_hist = history[:t + 1, obj, :, 1]
                hits = np.flatnonzero(seen_hist.any(axis=1))
                if len(hits):
                    last = seen_hist[hits[-1]]
                    myopic_p[j] = last / last.sum()
                sc = seen_hist.sum(axis=0).astype(np.float64)
                if sc.sum() > 0:
                    freq_p[j] = sc / sc.sum()

            for seed in cfg['seeds']:
                base_seed = [seed, house_id, t]
                b_draws = {
                    'random': np.random.default_rng(base_seed + [101]).integers(k, size=(n_samples, q)),
                    'myopic': sample_independent_marginals(myopic_p, n_samples, np.random.default_rng(base_seed + [102])),
                    'frequentist': sample_independent_marginals(freq_p, n_samples, np.random.default_rng(base_seed + [103])),
                    'bayesian': sample_independent_marginals(bayes_marg[t, q_ids], n_samples, np.random.default_rng(base_seed + [104])),
                }
                rng_o = np.random.default_rng(base_seed + [105])
                odraws = np.empty((n_samples, q), dtype=np.int64)
                c_mask = coupled_all[q_ids]
                if c_mask.any():
                    mp = group_mode_post[tuple(sorted(q_ids.tolist()))][t]
                    mp = mp / mp.sum()
                    cm = rng_o.choice(k, size=n_samples, p=mp)
                    for j, obj in enumerate(q_ids):
                        if c_mask[j]:
                            odraws[:, j] = mode_maps[obj, cm]
                for j, obj in enumerate(q_ids):
                    if not c_mask[j]:
                        p = ind_post[t, obj].astype(np.float64)
                        odraws[:, j] = rng_o.choice(k, size=n_samples, p=p / p.sum())
                b_draws['routine_oracle'] = odraws

                for bname, draws in b_draws.items():
                    tie_rng = np.random.default_rng([seed, house_id, t, 555])
                    m = score_extended(draws, truth, k=k, hit_k=k, tie_rng=tie_rng)
                    rows.append(dict(house=house_id, step=t + 1, seed=seed, method=bname, family=fam, reset=rst, **m))
    print('B2 baselines & oracle extended done', flush=True)

    order = [
        'gated_pair_flow', 'gated_pair_ar', 'pair_flow', 'pair_ar', 'flow', 'ar', 'single_nn',
        'myopic', 'frequentist', 'bayesian', 'random', 'gated_pair_flow_shuffled', 'routine_oracle',
    ]
    summarize_to_markdown(
        rows,
        FAMILIES_V2,
        order,
        'Benchmark 2 Extended Multi-Metric Evaluation (192 Held-Out Test Households)',
        'Q=6 objects, K=4 candidates (4,096 states), seeds [41, 42, 43]. Avg Checks in [6, 24]; Hit@4 measures whether the true placement ranks in top 4.',
        'Hit@4',
        args.out_dir / 'benchmark2_test_extended.md',
        args.out_dir / 'benchmark2_test_extended.json',
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--b1-orig', type=Path, required=True)
    p.add_argument('--b1-gated', type=Path, required=True)
    p.add_argument('--b1-dataset', type=Path, required=True)
    p.add_argument('--b1-sgm-json', type=Path, required=True)
    p.add_argument('--b2-run', type=Path, required=True)
    p.add_argument('--b2-dataset', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    evaluate_b1(args, device)
    evaluate_b2(args, device)


if __name__ == '__main__':
    main()
