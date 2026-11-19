"""Paired household estimates for the prespecified four-check search task."""
from collections import defaultdict
import numpy as np
from latentworld.common import read_json, write_json


def report(run, cfg, split):
    methods = [*cfg['methods'], 'flow_shuffled']
    keys = ('found4', 'single_top1', 'joint_brier', 'pair_brier')
    groups = defaultdict(dict)
    for seed in cfg['seeds']:
        for predictor in cfg['methods']:
            for r in read_json(run/str(seed)/(predictor+'_'+split+'.json.gz')):
                key = (r['house'], r['seed'], r['step'])
                cell = groups[r['method']]
                if key in cell or r['seed'] != seed:
                    raise ValueError('Unexpected or duplicate prediction')
                cell[key] = r
    expected = {(cfg['offsets'][split]+i, s, t) for i in range(cfg[split]) for s in cfg['seeds']
                for t in cfg['times']+cfg['ordinary_eval']}
    if any(set(groups[m]) != expected for m in methods):
        raise ValueError('Incomplete paired evaluation')
    lines = ['# Four-object search on SGM household routines', '',
             f'{split} · {cfg[split]} households · training seeds {cfg["seeds"]}. '
             'All four objects must be found in four furniture inspections chosen before the search.', '',
             '| Households | Decision | Predictor | Found all four | Single Top-1 | Joint Brier ↓ | Pair Brier ↓ |',
             '|---|---|---|---:|---:|---:|---:|']
    results = {}
    for family in ('linked', 'independent'):
        for reset in (True, False):
            members = sorted(k for k, r in groups['flow'].items() if r['family'] == family and r['reset'] == reset)
            houses = sorted({k[0] for k in members})
            matrices = {}
            label = 'redraw' if reset else 'ordinary'
            cell = results[family+'_'+label] = dict(households=len(houses), methods={}, differences_pp={})
            for m in methods:
                rows = groups[m]
                matrices[m] = np.array([np.mean([[rows[k][field] for field in keys] for k in members if k[0] == house], 0)
                                        for house in houses])
                mean = matrices[m].mean(0)
                cell['methods'][m] = dict(zip(keys, mean.tolist()))
                lines.append(f'| {family} | {label} | {m} | {mean[0]:.2%} | {mean[1]:.2%} | {mean[2]:.4f} | {mean[3]:.4f} |')
            rng = np.random.default_rng(941)
            index = rng.integers(len(houses), size=(5000, len(houses)))
            for m in methods:
                if m == 'flow':
                    continue
                diff = 100 * (matrices['flow'][:, 0] - matrices[m][:, 0])
                cell['differences_pp'][m] = dict(mean=float(diff.mean()),
                                                paired_ci95=np.quantile(diff[index].mean(1), [.025, .975]).tolist())
    primary = results['linked_redraw']['differences_pp']
    lines.extend(['', 'Paired differences in four-check success on linked redraws, in percentage points.', ''])
    for m, v in primary.items():
        lo, hi = v['paired_ci95']
        lines.append(f'- Flow minus {m} is {v["mean"]:+.2f} pp (household bootstrap 95% interval {lo:+.2f} to {hi:+.2f}).')
    write_json(run/(split+'_summary.json'), dict(split=split, cells=results, seeds=cfg['seeds']))
    dest = run/(split+'_report.md')
    temp = dest.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(dest)
