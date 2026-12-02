"""Fit a frozen-reader extension on sparse public training prefixes and evaluate paired validation decisions."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from evaluate_sparse_pair_revision import ALGORITHMS, EARLY_STEPS, evaluation_slices, subset_table, summarize
from latentworld.common import read_json, write_json
from latentworld.medium_data import load_pt, save_pt
from latentworld.routine_data import evaluations, households, targets, training_refs
from latentworld.routine_lag_pairs import LAGS, LaggedPairForecaster
from latentworld.routine_metrics import linked_mode_scores
from latentworld.routine_pair_flow import pair_objective, sparse_contexts
from train_joint_medium import update
from train_routine_flow import condition, evaluate


UPDATES = 1500


def fit(model, algorithm, seed, cfg, parent, train, regular, folder, device):
    path, fit_path = folder/(algorithm+'_lag.pt'), folder/(algorithm+'_fit.json')
    if not fit_path.exists():
        model.requires_grad_(False)
        model.lag_score.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.lag_score.parameters(), lr=cfg['lr'])
        curve = []
        attempts = examples = 0
        for step in range(UPDATES + 1):
            if step:
                model.train()
                while True:
                    attempts += 1
                    batch = training_refs(train, cfg, seed, attempts)
                    cond, counts = condition(model, batch, cfg, parent, device, with_pair_counts=True)
                    active = sparse_contexts(counts)
                    if active.any():
                        break
                refs = [batch[i] for i in active.nonzero().flatten().tolist()]
                examples += len(refs)
                y, soft = targets(refs, cfg['redraw'], device)
                loss = pair_objective(model, tuple(value[active] for value in cond), y, soft, algorithm,
                                      cfg['distill_weight'])
                update(optimizer, loss)
            if step % cfg['validate_every'] and step != UPDATES:
                continue
            scores = evaluate(model, regular, cfg, parent, device, seed, 'pair_'+algorithm,
                              cfg['selection_samples'], False)
            brier = float(np.mean([r['joint_brier'] for r in scores]))
            if not curve or brier < min(row['brier'] for row in curve):
                save_pt(path, dict(step=step, adapter=model.lag_score.state_dict()))
            curve.append(dict(step=step, brier=brier))
            print(f'{algorithm} seed {seed} step {step} validation joint Brier {brier:.5f}', flush=True)
        selected = min(curve, key=lambda row: row['brier'])
        write_json(fit_path, dict(selected=selected, curve=curve, updates=UPDATES, batches=attempts,
                                  sparse_training_queries=examples,
                                  trainable_parameters=sum(p.numel() for p in model.lag_score.parameters())))
    saved = load_pt(path)
    if saved['step'] != read_json(fit_path)['selected']['step']:
        raise ValueError('Adapter checkpoint and recorded selection disagree')
    model.lag_score.load_state_dict(saved['adapter'])


def score_model(model, algorithm, seed, cfg, parent, baseline, device, regular, early):
    archive = read_json(baseline/str(seed)/(algorithm+'_val.json.gz'))
    controls = {(r['house'],r['step']): r for r in archive if r['method'] == algorithm+'_base'}
    out = list(controls.values())
    for refs, offset in ((regular, 90001), (early, 190001)):
        rows = evaluate(model, refs, cfg, parent, device, seed, 'pair_'+algorithm,
                        cfg['evaluation_samples'], False, include_counts=True, seed_offset=offset)
        for row in rows:
            base = controls[row['house'], row['step']]
            if row['true_configuration'] != base['true_configuration'] or row['family'] != base['family']:
                raise ValueError('Different inputs in the paired validation panels')
            if not base['sparse'] and row['configuration_counts'] != base['configuration_counts']:
                raise ValueError('Lag module changed a dense decision')
            row.update(method=algorithm+'_lag', sparse=base['sparse'], pair_checks=base['pair_checks'],
                       draws=cfg['evaluation_samples'], sample_forward_calls=2*cfg['evaluation_samples'])
            if row['family'] == 'linked':
                row['mode_mass'], row['valid_plan'] = linked_mode_scores(row['configuration_counts'], row['true_configuration'])
            out.append(row)
    return out


def run_lags(run, parent, baseline, dataset):
    if run in (parent, baseline) or not os.getenv('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Use a separate output directory in a GPU allocation')
    cfg = read_json(parent/'protocol.json')
    sparse_protocol = read_json(baseline/'sparse_protocol.json')
    if str(parent) != sparse_protocol['parent'] or str(dataset) != sparse_protocol['dataset']:
        raise ValueError('Baseline uses a different paired reader or dataset')
    protocol = dict(base=parent.as_posix(), sparse_baseline=baseline.as_posix(), lags=list(LAGS), updates=UPDATES,
                    selection='original all-cell validation joint Brier at steps 0, 750, 1500',
                    train='lag head only, sparse public queries', sampling='two calls, 1024 draws per context')
    spec = run/'lag_protocol.json'
    if spec.exists() and read_json(spec) != protocol:
        raise ValueError('Incompatible existing protocol')
    write_json(spec, protocol)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    train, val = (households(dataset, split, cfg) for split in ('train', 'val'))
    regular = evaluations(val, cfg)
    early = [(f,t-1) for f in val for t in EARLY_STEPS]
    all_rows = []
    for seed in cfg['seeds']:
        folder = run/str(seed)
        folder.mkdir(exist_ok=True)
        for algorithm in ALGORITHMS:
            torch.manual_seed(seed)
            model = LaggedPairForecaster(cfg['width'], cfg['history']).to(device)
            key = f'{seed}/pair_{algorithm}.pt'
            if hashlib.sha256((parent/key).read_bytes()).hexdigest() != sparse_protocol['checkpoints'][key]:
                raise ValueError(f'Frozen checkpoint has changed: {key}')
            loaded = model.load_state_dict(load_pt(parent/key)['model'], strict=False)
            expected = {'lag_score.' + name for name in model.lag_score.state_dict()}
            if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
                raise ValueError('Could not transfer the entire original network')
            fit(model, algorithm, seed, cfg, parent, train, regular, folder, device)
            rows = score_model(model.eval(), algorithm, seed, cfg, parent, baseline, device, regular, early)
            write_json(folder/(algorithm+'_val.json.gz'), rows)
            all_rows.extend(rows)
    methods = ['flow_base', 'flow_lag', 'ar_base', 'ar_lag']
    pairs = [('flow_lag','flow_base'), ('ar_lag','ar_base'), ('flow_lag','ar_lag')]
    cells = {k: summarize([r for r in all_rows if select(r)], methods, pairs) for k,select in evaluation_slices(cfg).items()}
    write_json(run/'lag_val_summary.json', cells)
    lines = ['# Sparse validation with nearby inspections', '',
             'Household-weighted means for fixed encoders and the same two-call planner inputs.',
             'The adapter receives inspections separated by one, two or three steps within a public redraw period.', '',
             *subset_table(cells)]
    dest = run/'lag_val_report.md'
    tmp = dest.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)
    print('Completed', dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run','parent','baseline','dataset'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    run_lags(args.run.resolve(), args.parent.resolve(), args.baseline.resolve(), args.dataset.resolve())
