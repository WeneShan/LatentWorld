"""Upgrade 3: Closed-Loop Travel-Budgeted Multi-Object Search on External HOMER+ (CoRL 2023)."""
import argparse
from collections import defaultdict
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch

from latentworld.active_search import permute_marginals_exact
from latentworld.common import read_json, write_json
from latentworld.complex_graphical import binary_auroc_auprc
from latentworld.extended_metrics import _digit_table, brier_from_counts, encode_digits, rank_metrics_from_counts
from latentworld.homer_closed_loop import (
    TRAVEL_BUDGETS,
    HomerSelectiveForecaster,
    HomerVanillaForecaster,
    LongitudinalChowLiuForest,
    LongitudinalHMMFilter,
    build_eval_episodes,
    exact_shortest_tour_meters,
    homer_srf_objective,
    homer_vanilla_objective,
    load_homer_household,
    make_homer_batch,
    run_furniture_search_episode,
    sample_homer_srf,
    sample_homer_vanilla,
    sample_training_refs,
)

HOUSEHOLDS = ('HouseholdA', 'HouseholdB', 'HouseholdC')
SEEDS = (41, 42, 43)
POLICIES = ('rate_greedy', 'lookahead')
NEURAL_SPECS = (
    ('srf_flow', 'srf', 'flow'),
    ('srf_ar', 'srf', 'ar'),
    ('vanilla_flow', 'vanilla', 'flow'),
    ('vanilla_ar', 'vanilla', 'ar'),
)
METHOD_LABELS = {
    'srf_flow': 'SRF (Ours, Flow)',
    'srf_flow_shuffled': 'SRF-Shuffled (Exact Marginals)',
    'srf_ar': 'SRF w/ AR Variant',
    'srf_ar_shuffled': 'SRF-AR-Shuffled',
    'longitudinal_chow_liu': 'Longitudinal Chow-Liu Forest',
    'vanilla_flow': 'Vanilla Flow',
    'vanilla_ar': 'Vanilla AR',
    'longitudinal_hmm': 'Longitudinal HMM-Bayesian',
    'oracle_tour': 'Omniscient Shortest Tour (Lower/Upper Bound)',
}
METHOD_ORDER = (
    'srf_flow',
    'srf_flow_shuffled',
    'srf_ar',
    'srf_ar_shuffled',
    'longitudinal_chow_liu',
    'vanilla_flow',
    'vanilla_ar',
    'longitudinal_hmm',
    'oracle_tour',
)
SEARCH_KEYS = (
    'travel_meters',
    'visits',
    'total_effort',
    *(f'found_at_{b}m' for b in TRAVEL_BUDGETS),
    'post_visit1_untouched_l1_shift',
)
FORECAST_KEYS = ('joint_brier', 'joint_nll', 'found_all', 'single_top1', 'hit_at_4')


def parse_args():
    parser = argparse.ArgumentParser(description='Run Upgrade 3 closed-loop search on HOMER+')
    parser.add_argument('--homer-root', type=Path, default=Path('/gpfs/work/cpt/haoranzheng23/dataset/HOMER_PLUS'))
    parser.add_argument('--run', type=Path, default=Path('runs/upgrade3_homer_20261204'))
    parser.add_argument('--updates', type=int, default=2400)
    parser.add_argument('--validate-every', type=int, default=600)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--width', type=int, default=96)
    parser.add_argument('--window', type=int, default=48)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gate-l1', type=float, default=0.004)
    parser.add_argument('--gate-warmup', type=int, default=600)
    parser.add_argument('--dock-gap', type=int, default=0)
    parser.add_argument('--clock-blind', action='store_true')
    parser.add_argument('--patrol-per-step', type=int, default=3)
    parser.add_argument('--eval-samples', type=int, default=1024)
    parser.add_argument('--sel-samples', type=int, default=256)
    return parser.parse_args()


def _config_fingerprint(args):
    return dict(
        version='upgrade3_v3',
        updates=args.updates,
        validate_every=args.validate_every,
        batch_size=args.batch_size,
        width=args.width,
        window=args.window,
        lr=args.lr,
        gate_l1=args.gate_l1,
        gate_warmup=args.gate_warmup,
        dock_gap=args.dock_gap,
        clock_blind=bool(args.clock_blind),
        patrol_per_step=args.patrol_per_step,
        eval_samples=args.eval_samples,
        sel_samples=args.sel_samples,
    )


def verify_gpu_allocation():
    nodes = os.environ.get('SLURM_JOB_NODELIST')
    if not os.environ.get('SLURM_JOB_ID') or not nodes:
        raise RuntimeError('Run inside a Slurm GPU compute allocation')
    hosts = subprocess.check_output(['scontrol', 'show', 'hostnames', nodes], text=True).split()
    if socket.gethostname().split('.')[0] not in {h.split('.')[0] for h in hosts} or not torch.cuda.is_available():
        raise RuntimeError('Active hostname is not an allocated GPU compute node')
    torch.set_num_threads(2)
    return torch.device('cuda:0')


def _forecast_metrics(draws, truth, k_counts, k_max):
    n, q = draws.shape
    counts_full = np.bincount(encode_digits(draws, k_max), minlength=k_max ** q)
    digits = _digit_table(q, k_max)
    valid_mask = (digits < k_counts[None, :]).all(axis=1)
    valid_states = int(valid_mask.sum())

    in_support = bool((truth >= 0).all() and (truth < k_counts).all())
    if in_support:
        true_full_idx = int(encode_digits(truth, k_max))
        c_true = int(counts_full[true_full_idx])
        joint_brier = brier_from_counts(counts_full, true_full_idx)
        p_true = (float(c_true) + 1.0 / valid_states) / (float(n) + 1.0)
        joint_nll = float(-math.log(p_true))

        valid_counts = counts_full[valid_mask]
        true_valid_idx = int(valid_mask[:true_full_idx].sum())
        best = valid_counts == valid_counts.max()
        found_all = float(best[true_valid_idx] / best.sum())
        _, _, hit_at_4 = rank_metrics_from_counts(valid_counts, true_valid_idx, 4)
    else:
        joint_brier = float(1.0 + (counts_full @ (counts_full - 1)) / (n * (n - 1)))
        p_true = (1.0 / valid_states) / (float(n) + 1.0)
        joint_nll = float(-math.log(p_true))
        found_all = 0.0
        hit_at_4 = 0.0

    single_hits = []
    for j in range(q):
        kj = int(k_counts[j])
        c_j = np.bincount(draws[:, j], minlength=k_max)[:kj]
        b_j = c_j == c_j.max()
        if 0 <= truth[j] < kj:
            single_hits.append(float(b_j[truth[j]] / b_j.sum()))
        else:
            single_hits.append(0.0)

    return dict(
        joint_brier=joint_brier,
        joint_nll=joint_nll,
        found_all=found_all,
        single_top1=float(np.mean(single_hits)),
        hit_at_4=hit_at_4,
        out_of_support=not in_support,
    )


def _ep_rng(seed, household, day, step, episode_id, tag):
    hh_id = sum(ord(c) for c in household)
    return np.random.default_rng([int(seed), hh_id, int(day), int(step), int(episode_id), int(tag)])


def tune_classical_and_planner(datasets, val_episodes, args):
    cache_path = args.run / 'val_tuning.json'
    fp = _config_fingerprint(args)
    if cache_path.exists():
        cached = read_json(cache_path)
        if cached.get('fingerprint') == fp:
            return cached

    window = args.window
    best_blend, best_hmm_brier = 0.08, float('inf')
    for tod_blend in (0.02, 0.06, 0.12, 0.20):
        briers = []
        for hh, data in datasets.items():
            hmm = LongitudinalHMMFilter(
                data, tod_blend=tod_blend, dock_gap=args.dock_gap, clock_blind=args.clock_blind,
            )
            hist = data['splits']['val']['history']
            slot = data['splits']['val']['slot']
            for ep in val_episodes[hh]:
                rng = _ep_rng(41, hh, ep['day'], ep['step'], ep['episode_id'], 101)
                draws = hmm.sample(hist[ep['day']], ep['query'], ep['step'], samples=256, window=window, rng=rng)
                truth = slot[ep['day'], ep['step'], ep['query']]
                briers.append(_forecast_metrics(draws, truth, data['k_counts'][ep['query']], data['k_max'])['joint_brier'])
        mean_b = float(np.mean(briers))
        if mean_b < best_hmm_brier:
            best_hmm_brier = mean_b
            best_blend = tod_blend

    best_cl = dict(mi_thresh=0.02, beta=1.0)
    best_cl_brier = float('inf')
    for mi_thresh in (0.01, 0.03, 0.06):
        for beta in (0.6, 0.85, 1.0, 1.25):
            briers = []
            for hh, data in datasets.items():
                hmm = LongitudinalHMMFilter(
                    data, tod_blend=best_blend, dock_gap=args.dock_gap, clock_blind=args.clock_blind,
                )
                cl = LongitudinalChowLiuForest(
                    data, hmm, mi_thresh=mi_thresh, beta=beta, clock_blind=args.clock_blind,
                )
                hist = data['splits']['val']['history']
                slot = data['splits']['val']['slot']
                for ep in val_episodes[hh]:
                    rng = _ep_rng(41, hh, ep['day'], ep['step'], ep['episode_id'], 102)
                    draws = cl.sample(hist[ep['day']], ep['query'], ep['step'], samples=256, window=window, rng=rng)
                    truth = slot[ep['day'], ep['step'], ep['query']]
                    briers.append(_forecast_metrics(draws, truth, data['k_counts'][ep['query']], data['k_max'])['joint_brier'])
            mean_b = float(np.mean(briers))
            if mean_b < best_cl_brier:
                best_cl_brier = mean_b
                best_cl = dict(mi_thresh=mi_thresh, beta=beta)

    # Tune shrinkage kappa_0 strictly on validation episodes (disclosed in protocol metadata).
    best_kappa, best_meters = 12.0, float('inf')
    for kappa_0 in (2.0, 4.0, 8.0, 14.0):
        meters = []
        for hh, data in datasets.items():
            hmm = LongitudinalHMMFilter(
                data, tod_blend=best_blend, dock_gap=args.dock_gap, clock_blind=args.clock_blind,
            )
            cl = LongitudinalChowLiuForest(
                data, hmm, **best_cl, clock_blind=args.clock_blind,
            )
            hist = data['splits']['val']['history']
            slot = data['splits']['val']['slot']
            rec = data['splits']['val']['rec']
            dist = data['floorplan']['dist']
            hub = data['floorplan']['hub_idx']
            for ep in val_episodes[hh]:
                q_ids = ep['query']
                draws = cl.sample(hist[ep['day']], q_ids, ep['step'], samples=512, window=window,
                                  rng=_ep_rng(41, hh, ep['day'], ep['step'], ep['episode_id'], 103))
                truth = slot[ep['day'], ep['step'], q_ids]
                truth_r = rec[ep['day'], ep['step'], q_ids]
                res = run_furniture_search_episode(
                    draws, truth, data['support'][q_ids], data['valid_alt'][q_ids], dist, hub,
                    _ep_rng(41, hh, ep['day'], ep['step'], ep['episode_id'], 555),
                    truth_rec=truth_r, num_receptacles=data['num_receptacles'],
                    policy='rate_greedy', kappa_0=kappa_0,
                )
                meters.append(res['travel_meters'])
        mean_m = float(np.mean(meters))
        if mean_m < best_meters:
            best_meters = mean_m
            best_kappa = kappa_0

    tuned = dict(
        fingerprint=fp,
        tod_blend=best_blend,
        val_hmm_brier=best_hmm_brier,
        chow_liu=best_cl,
        val_chow_liu_brier=best_cl_brier,
        kappa_0=best_kappa,
        kappa_tuning_source='validation_chow_liu_rate_greedy',
        val_chow_liu_meters=best_meters,
    )
    tmp = cache_path.with_suffix('.json.tmp')
    write_json(tmp, tuned)
    tmp.replace(cache_path)
    return tuned


def build_neural_model(kind, data, width, device):
    cls = HomerSelectiveForecaster if kind == 'srf' else HomerVanillaForecaster
    return cls(
        num_objects=data['num_objects'],
        num_receptacles=data['num_receptacles'],
        obj_dim=data['obj_emb'].shape[1],
        rec_dim=data['rec_emb'].shape[1],
        width=width,
        k=data['k_max'],
    ).to(device)


@torch.no_grad()
def infer_neural_episodes(model, kind, alg, data, split_name, episodes, args, count, seed, device):
    model.eval()
    refs = [(ep['day'], ep['step'], ep['query']) for ep in episodes]
    out = []
    for i in range(0, len(refs), 16):
        chunk_eps = episodes[i:i + 16]
        chunk_refs = refs[i:i + 16]
        batch = make_homer_batch(
            data, split_name, chunk_refs,
            window=args.window, dock_gap=args.dock_gap, clock_blind=args.clock_blind, device=device,
        )
        cond = model.condition_from_batch(batch)
        ep0 = chunk_eps[0]
        gen_seed = int(_ep_rng(seed, data['household'], ep0['day'], ep0['step'], ep0['episode_id'], 910).integers(2 ** 63 - 1))
        generator = torch.Generator(device=device).manual_seed(gen_seed)
        if kind == 'srf':
            draws = sample_homer_srf(model, cond, count, alg, generator=generator)
            gates = cond[4].cpu().numpy()
            valid_alt = cond[5]
            q = valid_alt.shape[1]
            off_diag = ~torch.eye(q, dtype=torch.bool, device=valid_alt.device)[None, :, :, None, None]
            pair_valid = valid_alt[:, :, None, :, None] & valid_alt[:, None, :, None, :] & off_diag
            pair_cnt = pair_valid.sum(dim=(-1, -2)).clamp_min(1)
            rel_mag = ((cond[3].abs() * pair_valid).sum(dim=(-1, -2)) / pair_cnt).cpu().numpy()
        else:
            draws = sample_homer_vanilla(model, cond, count, alg, generator=generator)
            gates = [None] * len(chunk_eps)
            rel_mag = [None] * len(chunk_eps)
        out.extend(zip(chunk_eps, draws, gates, rel_mag))
    return out


def train_or_load_neural(name, kind, alg, data, val_eps, args, seed, device):
    ckpt_dir = args.run / data['household'] / name / f'seed_{seed}'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / 'best.pt'
    meta_path = ckpt_dir / 'train_meta.json'
    fp = _config_fingerprint(args)

    # Seed RNG BEFORE constructing the model so initial parameters are strictly deterministic per seed.
    hh_offset = sum(ord(c) for c in data['household'])
    alg_offset = sum(ord(c) for c in name)
    torch.manual_seed(seed * 1009 + hh_offset * 17 + alg_offset)
    np_rng = np.random.default_rng([seed, hh_offset, alg_offset, 2026])

    model = build_neural_model(kind, data, args.width, device)
    if best_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta.get('fingerprint') == fp:
            state = torch.load(best_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            return model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_brier = float('inf')
    best_step = 0
    history_log = []
    t0 = time.time()

    for step in range(1, args.updates + 1):
        model.train()
        refs = sample_training_refs(data, args.batch_size, np_rng)
        batch = make_homer_batch(
            data, 'train', refs,
            window=args.window, dock_gap=args.dock_gap, clock_blind=args.clock_blind, device=device,
        )
        cond = model.condition_from_batch(batch)
        if kind == 'srf':
            ramp = 1.0 if args.updates <= args.gate_warmup else max(
                0.0, float(step - args.gate_warmup) / float(args.updates - args.gate_warmup)
            )
            loss = homer_srf_objective(model, cond, batch['targets'], alg, gate_l1=args.gate_l1 * ramp)
        else:
            loss = homer_vanilla_objective(model, cond, batch['targets'], alg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.validate_every == 0 or step == args.updates:
            preds = infer_neural_episodes(
                model, kind, alg, data, 'val', val_eps, args, args.sel_samples, seed, device,
            )
            slot = data['splits']['val']['slot']
            briers = []
            for ep, draws, _, _ in preds:
                truth = slot[ep['day'], ep['step'], ep['query']]
                briers.append(_forecast_metrics(draws, truth, data['k_counts'][ep['query']], data['k_max'])['joint_brier'])
            val_brier = float(np.mean(briers))
            history_log.append(dict(step=step, train_loss=float(loss.item()), val_brier=val_brier))
            if val_brier < best_brier:
                best_brier = val_brier
                best_step = step
                tmp_pt = best_path.with_suffix('.pt.tmp')
                torch.save(model.state_dict(), tmp_pt)
                tmp_pt.replace(best_path)

    print(f"[{data['household']} | {name} | seed {seed}] best_step={best_step} val_brier={best_brier:.4f} ({time.time() - t0:.1f}s)",
          flush=True)
    tmp_meta = meta_path.with_suffix('.json.tmp')
    write_json(tmp_meta, dict(fingerprint=fp, best_step=best_step, best_val_brier=best_brier, history=history_log))
    tmp_meta.replace(meta_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    return model


def score_episode_row(data, ep, seed, method, draws, kappa_0, *, gate=None, rel_mag=None):
    q_ids = ep['query']
    slot = data['splits']['test']['slot']
    rec = data['splits']['test']['rec']
    truth = slot[ep['day'], ep['step'], q_ids]
    truth_r = rec[ep['day'], ep['step'], q_ids]
    dist = data['floorplan']['dist']
    hub = data['floorplan']['hub_idx']
    support_q = data['support'][q_ids]
    valid_alt_q = data['valid_alt'][q_ids]

    search = {}
    for policy in POLICIES:
        search[policy] = run_furniture_search_episode(
            draws, truth, support_q, valid_alt_q, dist, hub,
            _ep_rng(seed, data['household'], ep['day'], ep['step'], ep['episode_id'], 555),
            truth_rec=truth_r, num_receptacles=data['num_receptacles'],
            policy=policy, kappa_0=kappa_0,
        )

    fc = _forecast_metrics(draws, truth, data['k_counts'][q_ids], data['k_max'])
    displaced_count = int((truth != 0).sum())
    row = dict(
        household=data['household'],
        day=int(ep['day']),
        step=int(ep['step']),
        episode_id=int(ep['episode_id']),
        seed=int(seed),
        family=ep['family'],
        displaced_count=displaced_count,
        method=method,
        search=search,
        **fc,
    )
    if gate is not None and rel_mag is not None and ep['family'] == 'mixed':
        sub_nmi = data['nmi'][np.ix_(q_ids, q_ids)]
        iu = np.triu_indices(len(q_ids), 1)
        vals = sub_nmi[iu]
        keep = (vals >= 0.20) | (vals < 0.12)
        if keep.any():
            row['edge_labels'] = (vals[keep] >= 0.20).astype(int).tolist()
            row['edge_scores'] = {
                'g_ij': gate[iu][keep].tolist(),
                '|g*R|': rel_mag[iu][keep].tolist(),
            }
    return row


def oracle_episode_row(data, ep, seed):
    q_ids = ep['query']
    slot = data['splits']['test']['slot']
    rec = data['splits']['test']['rec']
    truth = slot[ep['day'], ep['step'], q_ids]
    truth_rec = rec[ep['day'], ep['step'], q_ids]
    dist = data['floorplan']['dist']
    hub = data['floorplan']['hub_idx']
    opt_m = exact_shortest_tour_meters(dist, hub, truth_rec)
    uniq_visits = float(len(set(int(u) for u in truth_rec)))
    s_entry = dict(
        travel_meters=opt_m,
        visits=uniq_visits,
        total_effort=opt_m + uniq_visits,
        post_visit1_untouched_l1_shift=0.0,
        **{f'found_at_{b}m': float(opt_m <= b + 1e-9) for b in TRAVEL_BUDGETS},
    )
    return dict(
        household=data['household'],
        day=int(ep['day']),
        step=int(ep['step']),
        episode_id=int(ep['episode_id']),
        seed=int(seed),
        family=ep['family'],
        displaced_count=int((truth != 0).sum()),
        method='oracle_tour',
        search={p: s_entry for p in POLICIES},
        joint_brier=0.0,
        joint_nll=0.0,
        found_all=1.0,
        single_top1=1.0,
        hit_at_4=1.0,
        out_of_support=bool((truth < 0).any()),
    )


def evaluate_household_seed(data, val_eps, test_eps, tuned, args, seed, device):
    out_gz = args.run / data['household'] / f'test_rows_seed_{seed}.json.gz'
    fp = _config_fingerprint(args)
    if out_gz.exists():
        with gzip.open(out_gz, 'rt') as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and payload.get('fingerprint') == fp:
            return payload['rows']

    rows = []
    hmm = LongitudinalHMMFilter(
        data, tod_blend=tuned['tod_blend'], dock_gap=args.dock_gap, clock_blind=args.clock_blind,
    )
    cl = LongitudinalChowLiuForest(
        data, hmm, **tuned['chow_liu'], clock_blind=args.clock_blind,
    )
    hist = data['splits']['test']['history']

    for ep in test_eps:
        hmm_draws = hmm.sample(
            hist[ep['day']], ep['query'], ep['step'], samples=args.eval_samples, window=args.window,
            rng=_ep_rng(seed, data['household'], ep['day'], ep['step'], ep['episode_id'], 201),
        )
        rows.append(score_episode_row(data, ep, seed, 'longitudinal_hmm', hmm_draws, tuned['kappa_0']))

        cl_draws = cl.sample(
            hist[ep['day']], ep['query'], ep['step'], samples=args.eval_samples, window=args.window,
            rng=_ep_rng(seed, data['household'], ep['day'], ep['step'], ep['episode_id'], 202),
        )
        rows.append(score_episode_row(data, ep, seed, 'longitudinal_chow_liu', cl_draws, tuned['kappa_0']))
        rows.append(oracle_episode_row(data, ep, seed))

    for name, kind, alg in NEURAL_SPECS:
        model = train_or_load_neural(name, kind, alg, data, val_eps, args, seed, device)
        preds = infer_neural_episodes(
            model, kind, alg, data, 'test', test_eps, args, args.eval_samples, seed, device,
        )
        for ep, draws, gate, rel_mag in preds:
            rows.append(score_episode_row(
                data, ep, seed, name, draws, tuned['kappa_0'],
                gate=gate, rel_mag=rel_mag,
            ))
            if kind == 'srf':
                shuf = permute_marginals_exact(
                    draws, _ep_rng(seed, data['household'], ep['day'], ep['step'], ep['episode_id'], 88001),
                )
                rows.append(score_episode_row(data, ep, seed, f'{name}_shuffled', shuf, tuned['kappa_0']))

    tmp_gz = out_gz.with_suffix('.tmp.gz')
    with gzip.open(tmp_gz, 'wt') as handle:
        json.dump(dict(fingerprint=fp, rows=rows), handle)
    tmp_gz.replace(out_gz)
    return rows


def extract_qualitative_case_study(datasets, test_episodes, all_rows, tuned, args, device):
    """Select an illustrative held-out mixed episode reusing exact primary chunk order & RNG."""
    primary_lookup = {
        (r['household'], r['episode_id']): r['search']['rate_greedy']['travel_meters']
        for r in all_rows if r['seed'] == 41 and r['method'] == 'srf_flow'
    }
    best_cand = None
    best_gain = -1e9
    seed = 41
    for hh in HOUSEHOLDS:
        data = datasets[hh]
        model = build_neural_model('srf', data, args.width, device)
        ckpt = args.run / hh / 'srf_flow' / f'seed_{seed}' / 'best.pt'
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        # Run over exact full `test_episodes[hh]` so chunk membership & RNG match primary evaluation bit-for-bit!
        preds = infer_neural_episodes(
            model, 'srf', 'flow', data, 'test', test_episodes[hh], args, args.eval_samples, seed, device,
        )
        slot = data['splits']['test']['slot']
        rec = data['splits']['test']['rec']
        dist = data['floorplan']['dist']
        hub = data['floorplan']['hub_idx']
        rec_labels = data['floorplan']['rec_labels']

        for ep, draws, _, _ in preds:
            if ep['family'] != 'mixed':
                continue
            q_ids = ep['query']
            truth = slot[ep['day'], ep['step'], q_ids]
            truth_r = rec[ep['day'], ep['step'], q_ids]
            obj_names = [data['object_names'][j] for j in q_ids]
            shuf = permute_marginals_exact(
                draws, _ep_rng(seed, hh, ep['day'], ep['step'], ep['episode_id'], 88001),
            )
            ep_srf = run_furniture_search_episode(
                draws, truth, data['support'][q_ids], data['valid_alt'][q_ids], dist, hub,
                _ep_rng(seed, hh, ep['day'], ep['step'], ep['episode_id'], 555),
                truth_rec=truth_r, num_receptacles=data['num_receptacles'],
                policy='rate_greedy', kappa_0=tuned['kappa_0'],
                object_names=obj_names, rec_labels=rec_labels, return_trace=True,
            )
            assert abs(ep_srf['travel_meters'] - primary_lookup[(hh, ep['episode_id'])]) < 1e-9
            ep_shuf = run_furniture_search_episode(
                shuf, truth, data['support'][q_ids], data['valid_alt'][q_ids], dist, hub,
                _ep_rng(seed, hh, ep['day'], ep['step'], ep['episode_id'], 555),
                truth_rec=truth_r, num_receptacles=data['num_receptacles'],
                policy='rate_greedy', kappa_0=tuned['kappa_0'],
                object_names=obj_names, rec_labels=rec_labels, return_trace=True,
            )
            meter_saved = ep_shuf['travel_meters'] - ep_srf['travel_meters']
            score = meter_saved + 6.0 * ep_srf['post_visit1_untouched_l1_shift']
            if meter_saved >= 1.5 and ep_srf['post_visit1_untouched_l1_shift'] >= 0.04 and score > best_gain:
                best_gain = score
                init_p = {}
                for jj, name_j in enumerate(obj_names):
                    kj = int(data['k_counts'][q_ids[jj]])
                    c_j = np.bincount(draws[:, jj], minlength=kj) / float(len(draws))
                    init_p[name_j] = {
                        rec_labels[int(data['support'][q_ids[jj], a])]: round(float(c_j[a]), 4)
                        for a in range(kj)
                    }
                best_cand = dict(
                    selection_note='Illustrative held-out mixed episode selected for large observed travel saving and cross-object belief update.',
                    household=hh,
                    day=int(ep['day']),
                    episode_id=int(ep['episode_id']),
                    step=int(ep['step']),
                    time_of_day=f"{6 + (ep['step'] * 10) // 60:02d}:{(ep['step'] * 10) % 60:02d}",
                    family=ep['family'],
                    seed=seed,
                    queried_objects=obj_names,
                    true_locations={
                        obj_names[jj]: rec_labels[int(truth_r[jj])]
                        for jj in range(len(q_ids))
                    },
                    initial_marginals=init_p,
                    srf_flow=ep_srf,
                    srf_flow_shuffled=ep_shuf,
                    meters_saved=round(float(meter_saved), 3),
                    visits_saved=int(round(ep_shuf['visits'] - ep_srf['visits'])),
                )
    return best_cand


def paired_day_ci(rows, left, right, metric, policy_left=None, policy_right=None):
    """Cluster-paired 95% CI across the held-out (household, test_day) trajectories."""
    def _panel(method, pol):
        return {
            (r['household'], r['day'], r['episode_id'], r['seed']):
            (r['search'][pol][metric] if pol is not None else r[metric])
            for r in rows if r['method'] == method
        }

    pa, pb = _panel(left, policy_left), _panel(right, policy_right)
    if not pa or pa.keys() != pb.keys():
        raise ValueError(f'Mismatched paired keys between {left} and {right}')
    by_day = defaultdict(list)
    for k in pa:
        by_day[(k[0], k[1])].append(pa[k] - pb[k])
    diffs = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    mean = float(diffs.mean())
    crit = 2.045 if len(diffs) == 30 else 1.96
    half = float(crit * diffs.std(ddof=1) / np.sqrt(len(diffs)))
    return dict(clusters=len(diffs), delta=mean, lower=mean - half, upper=mean + half)


def _table(lines, title, headers, rows):
    lines.extend(['', f'## {title}', '', '| ' + ' | '.join(headers) + ' |',
                  '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    for r in rows:
        vals = ['—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v) for v in r]
        lines.append('| ' + ' | '.join(vals) + ' |')


def summarize_and_write_reports(all_rows, datasets, test_episodes, tuned, case_study, args):
    def _agg_search(sub_rows):
        out = {}
        for m in METHOD_ORDER:
            m_rows = [r for r in sub_rows if r['method'] == m]
            if not m_rows:
                continue
            out[m] = {}
            for pol in POLICIES:
                out[m][pol] = {
                    k: float(np.mean([r['search'][pol][k] for r in m_rows]))
                    for k in SEARCH_KEYS
                }
        return out

    srf_rows = [r for r in all_rows if r['method'] == 'srf_flow']
    unique_eps_per_seed = sum(len(v) for v in test_episodes.values())
    realized_days = len({(r['household'], r['day']) for r in srf_rows})
    oos_rate = float(np.mean([r['out_of_support'] for r in srf_rows]))

    overall_search = _agg_search(all_rows)
    displaced_rows = [r for r in all_rows if r['displaced_count'] >= 2]
    displaced_search = _agg_search(displaced_rows)
    by_family_search = {fam: _agg_search([r for r in all_rows if r['family'] == fam])
                        for fam in ('mixed', 'coupled', 'general')}
    by_household_search = {hh: _agg_search([r for r in all_rows if r['household'] == hh])
                           for hh in HOUSEHOLDS}

    forecast_summary = {}
    for m in METHOD_ORDER:
        if m == 'oracle_tour':
            continue
        m_rows = [r for r in all_rows if r['method'] == m]
        entry = {k: float(np.mean([r[k] for r in m_rows])) for k in FORECAST_KEYS}
        if m in ('srf_flow', 'srf_ar'):
            labels, g_scores, gr_scores = [], [], []
            for r in m_rows:
                if 'edge_labels' in r:
                    labels.extend(r['edge_labels'])
                    g_scores.extend(r['edge_scores']['g_ij'])
                    gr_scores.extend(r['edge_scores']['|g*R|'])
            g_auc, g_ap = binary_auroc_auprc(labels, g_scores)
            gr_auc, gr_ap = binary_auroc_auprc(labels, gr_scores)
            entry.update(
                mixed_gate_auroc=g_auc, mixed_gate_auprc=g_ap,
                mixed_effective_auroc=gr_auc, mixed_effective_auprc=gr_ap,
            )
        else:
            entry.update(
                mixed_gate_auroc=None, mixed_gate_auprc=None,
                mixed_effective_auroc=None, mixed_effective_auprc=None,
            )
        forecast_summary[m] = entry

    cis = []
    comparisons = [
        ('srf_flow', 'srf_flow_shuffled'),
        ('srf_flow', 'longitudinal_chow_liu'),
        ('srf_flow', 'vanilla_flow'),
        ('srf_flow', 'vanilla_ar'),
        ('srf_flow', 'longitudinal_hmm'),
        ('srf_flow', 'srf_ar'),
        ('srf_ar', 'srf_ar_shuffled'),
    ]
    for left, right in comparisons:
        for pol in POLICIES:
            for metric in ('travel_meters', 'visits', 'found_at_20m', 'found_at_25m', 'found_at_30m'):
                cis.append(dict(
                    scope='all_episodes', left=left, right=right, policy=pol, metric=metric,
                    **paired_day_ci(all_rows, left, right, metric, pol, pol),
                ))
        for metric in ('joint_brier', 'joint_nll'):
            cis.append(dict(
                scope='all_episodes', left=left, right=right, policy=None, metric=metric,
                **paired_day_ci(all_rows, left, right, metric),
            ))

    mixed_rows = [r for r in all_rows if r['family'] == 'mixed']
    for right in ('srf_flow_shuffled', 'longitudinal_chow_liu', 'vanilla_flow', 'vanilla_ar', 'longitudinal_hmm'):
        for pol in POLICIES:
            for metric in ('travel_meters', 'found_at_25m', 'found_at_30m'):
                cis.append(dict(
                    scope='mixed_only', left='srf_flow', right=right, policy=pol, metric=metric,
                    **paired_day_ci(mixed_rows, 'srf_flow', right, metric, pol, pol),
                ))
        if displaced_rows:
            for metric in ('travel_meters', 'found_at_25m', 'found_at_30m'):
                cis.append(dict(
                    scope='displaced_ge2', left='srf_flow', right=right, policy='rate_greedy', metric=metric,
                    **paired_day_ci(displaced_rows, 'srf_flow', right, metric, 'rate_greedy', 'rate_greedy'),
                ))

    learned_hazards = {}
    for hh in HOUSEHOLDS:
        learned_hazards[hh] = {}
        for name in ('srf_flow', 'srf_ar'):
            vals = []
            for seed in SEEDS:
                st = torch.load(args.run / hh / name / f'seed_{seed}' / 'best.pt',
                                map_location='cpu', weights_only=True)
                vals.append(float(torch.sigmoid(st['logit_hazard']).clamp(0.01, 0.95).item()))
            learned_hazards[hh][name] = vals

    summary = dict(
        dataset='HOMER+ (Patel, Prakash & Chernova, CoRL 2023)',
        distance_definition='Modeled VirtualHome room-and-CLOSE-adjacency shortest-path travel distance (meters), shared identically across all predictors and oracle tour.',
        households={
            hh: dict(
                dynamic_objects=datasets[hh]['num_objects'],
                static_receptacles=datasets[hh]['num_receptacles'],
                coupled_objects=int(len(datasets[hh]['coupled_pool'])),
                independent_objects=int(len(datasets[hh]['indep_pool'])),
            )
            for hh in HOUSEHOLDS
        },
        protocol=dict(
            train_days_per_household=int(datasets['HouseholdA']['splits']['train']['slot'].shape[0]),
            val_days_per_household=int(datasets['HouseholdA']['splits']['val']['slot'].shape[0]),
            test_days_per_household=int(datasets['HouseholdA']['splits']['test']['slot'].shape[0]),
            held_out_test_days_total=realized_days,
            test_episodes_per_seed=unique_eps_per_seed,
            seeds=list(SEEDS),
            total_paired_episode_evals_per_method=len(srf_rows),
            displaced_ge2_episode_evals_per_method=len([r for r in displaced_rows if r['method'] == 'srf_flow']),
            out_of_support_episode_rate=oos_rate,
            episode_selection='Zero held-out truth conditioning: day/step/query frozen from train55 NMI pools and train55 daytime activity schedule.',
            query_size_q=6,
            k_max=4,
            patrol_receptacles_per_step=args.patrol_per_step,
            patrol_window_steps=args.window,
            dock_gap_steps=args.dock_gap,
            clock_blind=bool(args.clock_blind),
            updates=args.updates,
            gate_l1=args.gate_l1,
            gate_warmup=args.gate_warmup,
            eval_samples=args.eval_samples,
            val_tuned=tuned,
        ),
        learned_hazards=learned_hazards,
        overall_search=overall_search,
        displaced_ge2_search=displaced_search,
        by_family_search=by_family_search,
        by_household_search=by_household_search,
        forecasting=forecast_summary,
        paired_day_cis=cis,
    )

    lines = [
        '# Upgrade 3: Closed-Loop Travel-Budgeted Multi-Object Search on External `HOMER+` (CoRL 2023)',
        '',
        '- **External Dataset**: `HOMER+` (Patel, Prakash & Chernova, CoRL 2023) — `HouseholdA`, `HouseholdB`, `HouseholdC`.',
        '- **Chronological Split per Household**: `55` train days (`000..054`), `10` val days (`055..064`), `10` official held-out test days (`test/000..009`).',
        f'- **Unconditioned Held-Out Benchmark Scale**: `{realized_days}` independent held-out household-days, `{unique_eps_per_seed}` held-out `Q=6` search episodes × `{len(SEEDS)}` seeds = **`{len(srf_rows)}` paired evaluations per method/policy** (selected strictly from `train55` pools and `train55` daytime schedule with zero test-truth filtering; out-of-support episode rate `{100 * oos_rate:.2f}%`).',
        '- **Shared-Furniture Floorplan Search**: Robot starts at `hallway_hub`; visiting receptacle `u` traverses modeled VirtualHome room-and-`CLOSE`-adjacency floorplan distance `d(pos, u)` (meters) and simultaneously reveals presence/absence of **all** target objects for which `u` is a candidate receptacle.',
    ]

    headers_s = [
        'Predictor', 'Policy', 'Modeled Travel (m) ↓', 'Visits ↓',
        'FA@20m ↑', 'FA@25m ↑', 'FA@30m ↑', 'FA@35m ↑', '1st-Visit Cross-Obj Shift',
    ]
    sections = [
        (f'Primary Unconditioned Benchmark (`{unique_eps_per_seed}` Held-Out Episodes × `{len(SEEDS)}` Seeds)', overall_search),
        ('Headline `mixed` Family (`4` Routine-Coupled + `2` Independent Objects)', by_family_search['mixed']),
        ('`coupled` Family (`6` Routine-Coupled Objects)', by_family_search['coupled']),
        ('`general` Family (`6` Uniform Dynamic Objects)', by_family_search['general']),
    ]
    if displaced_search:
        n_disp = len([r for r in displaced_rows if r['method'] == 'srf_flow']) // len(SEEDS)
        sections.insert(1, (f'Active Routine Secondary Slice (`>=2` Queried Objects Displaced, `{n_disp}` Episodes/Seed)', displaced_search))

    for title, group in sections:
        rows_t = []
        for m in METHOD_ORDER:
            if m not in group:
                continue
            for pol in POLICIES:
                if m == 'oracle_tour' and pol == 'lookahead':
                    continue
                e = group[m][pol]
                rows_t.append([
                    METHOD_LABELS[m], pol,
                    e['travel_meters'], e['visits'],
                    e['found_at_20m'], e['found_at_25m'], e['found_at_30m'], e['found_at_35m'],
                    e['post_visit1_untouched_l1_shift'],
                ])
        _table(lines, title, headers_s, rows_t)

    rows_f = []
    for m in METHOD_ORDER:
        if m == 'oracle_tour':
            continue
        f = forecast_summary[m]
        rows_f.append([
            METHOD_LABELS[m],
            f['joint_brier'], f['joint_nll'], f['found_all'], f['single_top1'], f['hit_at_4'],
            f['mixed_gate_auroc'], f['mixed_effective_auroc'], f['mixed_effective_auprc'],
        ])
    _table(
        lines,
        'Joint Probabilistic Forecasting & Hidden-Coupling Discovery on `HOMER+`',
        ['Predictor', 'Joint Brier ↓', 'Joint NLL ↓', 'Exact Joint Top-1 ↑', 'Single Top-1 ↑', 'Hit@4 ↑',
         'Mixed g_ij AUROC', 'Mixed |g*R| AUROC ↑', 'Mixed |g*R| AUPRC ↑'],
        rows_f,
    )

    rows_hh = []
    for hh in HOUSEHOLDS:
        for m in ('srf_flow', 'srf_flow_shuffled', 'longitudinal_chow_liu', 'vanilla_flow', 'vanilla_ar', 'longitudinal_hmm'):
            e = by_household_search[hh][m]['rate_greedy']
            rows_hh.append([
                hh, METHOD_LABELS[m], e['travel_meters'], e['visits'],
                e['found_at_25m'], e['found_at_30m'],
            ])
    _table(
        lines,
        'Per-Household Breakdown (`rate_greedy`)',
        ['Household', 'Predictor', 'Modeled Travel (m) ↓', 'Visits ↓', 'FA@25m ↑', 'FA@30m ↑'],
        rows_hh,
    )

    _table(
        lines,
        '30-Test-Day Cluster-Paired 95% Confidence Intervals (`t_{0.975, 29} = 2.045`)',
        ['Scope', 'Left', 'Right', 'Policy', 'Metric', 'Day Clusters', 'Delta (Left - Right)', '95% Lower', '95% Upper'],
        ([c['scope'], METHOD_LABELS[c['left']], METHOD_LABELS[c['right']], c['policy'] or 'forecast',
          c['metric'], c['clusters'], c['delta'], c['lower'], c['upper']] for c in cis),
    )

    write_json(args.run / 'upgrade3_homer_summary.json', summary)
    (args.run / 'upgrade3_homer_closed_loop_report.md').write_text('\n'.join(lines) + '\n')

    if case_study is not None:
        write_json(args.run / 'upgrade3_case_study_episode.json', case_study)
        cs_lines = [
            '# Qualitative Closed-Loop Episode Trace on Held-Out `HOMER+` Test Day',
            '',
            f"> Note: {case_study['selection_note']}",
            '',
            f"- **Household / Test Day / Time**: `{case_study['household']}`, Held-Out Test Day `{case_study['day']}`, Step `{case_study['step']}` (`{case_study['time_of_day']}`)",
            f"- **Query Family**: `{case_study['family']}` (`Q = 6` target objects)",
            f"- **Ground-Truth Locations**: `{json.dumps(case_study['true_locations'])}`",
            f"- **Modeled Travel Outcome (`rate_greedy`)**:",
            f"  - **`SRF (Ours, Flow)`**: **`{case_study['srf_flow']['travel_meters']:.2f} m`** in **`{int(case_study['srf_flow']['visits'])}` furniture visits** (Post-Visit-1 untouched-object L1 belief shift = `{case_study['srf_flow']['post_visit1_untouched_l1_shift']:.3f}`)",
            f"  - **`SRF-Shuffled` (exact same 1,024-draw single-object marginals!)**: **`{case_study['srf_flow_shuffled']['travel_meters']:.2f} m`** in **`{int(case_study['srf_flow_shuffled']['visits'])}` furniture visits**",
            f"  - **Net Saving from Joint Routine Coupling Alone**: **`-{case_study['meters_saved']:.2f} m`** (`-{case_study['visits_saved']}` furniture visits)",
            '',
            '## Initial Single-Object Furniture Marginals (Identical in `SRF` and `SRF-Shuffled`!)',
            '```json',
            json.dumps(case_study['initial_marginals'], indent=2),
            '```',
            '',
            '## Step-by-Step Trajectory: `SRF (Ours, Flow)`',
        ]
        for step_info in case_study['srf_flow']['trace']:
            cs_lines.extend([
                f"### Visit {step_info['visit']}: `{step_info['from_receptacle']}` → `{step_info['to_receptacle']}` (`+{step_info['step_meters']:.2f} m`, cum `{step_info['cum_meters']:.2f} m`)",
                f"- **Found here**: `{step_info['found_objects']}` | **Ruled out here**: `{step_info['ruled_out_objects']}` | **Surviving joint particles**: `{step_info['surviving_particles']}/1024`",
                '- **Updated Beliefs on Remaining Objects**:',
                '```json',
                json.dumps(step_info['posterior_after'], indent=2),
                '```',
            ])
        cs_lines.append('')
        cs_lines.append('## Step-by-Step Trajectory: `SRF-Shuffled` (Independent Marginals Control)')
        for step_info in case_study['srf_flow_shuffled']['trace']:
            cs_lines.extend([
                f"### Visit {step_info['visit']}: `{step_info['from_receptacle']}` → `{step_info['to_receptacle']}` (`+{step_info['step_meters']:.2f} m`, cum `{step_info['cum_meters']:.2f} m`)",
                f"- **Found here**: `{step_info['found_objects']}` | **Ruled out here**: `{step_info['ruled_out_objects']}`",
            ])
        (args.run / 'upgrade3_case_study_episode.md').write_text('\n'.join(cs_lines) + '\n')


def main():
    args = parse_args()
    device = verify_gpu_allocation()
    args.run.mkdir(parents=True, exist_ok=True)

    with (args.run / '.upgrade3.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t_start = time.time()
        print('Loading HOMER+ households (HouseholdA, HouseholdB, HouseholdC)...', flush=True)
        datasets = {
            hh: load_homer_household(args.homer_root, hh, patrol_per_step=args.patrol_per_step)
            for hh in HOUSEHOLDS
        }
        val_episodes = {hh: build_eval_episodes(datasets[hh], 'val', per_day_per_family=3, seed=2026)
                        for hh in HOUSEHOLDS}
        test_episodes = {hh: build_eval_episodes(datasets[hh], 'test', per_day_per_family=6, seed=2027)
                         for hh in HOUSEHOLDS}

        for hh in HOUSEHOLDS:
            print(f"  {hh}: dyn={datasets[hh]['num_objects']} rec={datasets[hh]['num_receptacles']} "
                  f"val_eps={len(val_episodes[hh])} test_eps={len(test_episodes[hh])}", flush=True)

        print('Tuning classical longitudinal baselines & shrinkage on validation days...', flush=True)
        tuned = tune_classical_and_planner(datasets, val_episodes, args)
        print('Validation tuning complete:', json.dumps(tuned), flush=True)

        all_rows = []
        for hh in HOUSEHOLDS:
            for seed in SEEDS:
                rows = evaluate_household_seed(
                    datasets[hh], val_episodes[hh], test_episodes[hh], tuned, args, seed, device,
                )
                all_rows.extend(rows)

        print('Extracting qualitative held-out case-study episode trace...', flush=True)
        case_study = extract_qualitative_case_study(datasets, test_episodes, all_rows, tuned, args, device)
        summarize_and_write_reports(all_rows, datasets, test_episodes, tuned, case_study, args)
        print(f'Upgrade 3 complete in {time.time() - t_start:.1f}s -> {args.run}', flush=True)


if __name__ == '__main__':
    main()
