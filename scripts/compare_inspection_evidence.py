"""Pair the legacy and full-inspection Flow results by household, time and training seed."""
import argparse
from pathlib import Path

import numpy as np

from latentworld.common import read_json, write_json


def metrics(row):
    return {'object_accuracy': row['marginal_accuracy'], 'joint_brier': row['joint_brier_unbiased'],
            'actual_four_sites': row['search']['4']['success'],
            **{f'expected_{budget}_sites': row['search'][str(budget)]['expected_success']
               for budget in (2, 3, 4)}}


def collect(run, split, cfg):
    result = {}
    for seed in cfg['seeds']:
        report = read_json(run / f'{split}_comparison_seed{seed}.json')
        for row in report['latent_dfm']['records']:
            key = (row['scene'], row['step'], seed)
            if key in result:
                raise ValueError(f'Duplicate evaluation record {key}')
            result[key] = metrics(row)
    return result


def compare(old, new):
    cfg = read_json(new / 'locked_config.json')
    if cfg != read_json(old / 'locked_config.json'):
        raise ValueError('Benchmark settings differ')
    if not read_json(new / 'provenance.json')['full_inspection_evidence']:
        raise ValueError('Expected the full-inspection run')
    if read_json(old / 'codec_initialization.json')['sha256'] != read_json(new / 'codec_initialization.json')['sha256']:
        raise ValueError('Encoder initializations differ')
    output = {}
    for split in ('val', 'test'):
        before, after = collect(old, split, cfg), collect(new, split, cfg)
        scenes = sorted({scene for scene, _, _ in before})
        keys = [(s, t, seed) for s in scenes for t in cfg['evaluation_times'] for seed in cfg['seeds']]
        if len(scenes) != cfg[f'{split}_scenes'] or set(keys) != set(before) or before.keys() != after.keys():
            raise ValueError(f'Unmatched {split} households, times or seeds')
        names = list(before[keys[0]])
        by_home = [np.array([[records[k][name] for name in names] for k in keys])
                   .reshape(len(scenes), -1, len(names)).mean(1) for records in (before, after)]
        delta = by_home[1] - by_home[0]
        draws = np.random.default_rng(41).integers(len(scenes), size=(5000, len(scenes)))
        intervals = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
        output[split] = {name: {'old': float(by_home[0][:, i].mean()), 'new': float(by_home[1][:, i].mean()),
                                'delta': float(delta[:, i].mean()), 'ci95': intervals[:, i].tolist()}
                         for i, name in enumerate(names)}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    args = parser.parse_args()
    result = compare(args.old, args.new)
    write_json(args.new / 'inspection_comparison.json', result)
    lines = ['# 完整检查证据重跑', '',
             '按家庭配对，保留同一家庭的全部时刻和种子。差值为新版减旧版，联合 Brier 越低越好。',
             '', '| 划分 | 指标 | 旧版 | 新版 | 差值 | 家庭 bootstrap 95% 区间 |',
             '|---|---|---:|---:|---:|---:|']
    for split, values in result.items():
        for name, m in values.items():
            lo, hi = m['ci95']
            lines.append(f"| {split} | {name} | {m['old']:.4f} | {m['new']:.4f} | {m['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines.extend(['', '## 测试集解读', ''])
    for name, label in [('object_accuracy', '单物品准确率'), ('joint_brier', '联合 Brier'),
                        ('expected_4_sites', '四位置期望找齐率'), ('actual_four_sites', '四位置实际找齐率')]:
        m = result['test'][name]
        lo, hi = m['ci95']
        lower_is_better = name == 'joint_brier'
        gain_lo, gain_hi = (-hi, -lo) if lower_is_better else (lo, hi)
        verdict = ('配对区间支持改善' if gain_lo > 0 else
                   '配对区间支持退化' if gain_hi < 0 else '配对区间含零，变化方向尚不确定')
        change = f"{m['delta']:+.4f}" if lower_is_better else f"{100*m['delta']:+.2f} 个百分点"
        lines.append(f"- {label}变化 {change}，{verdict}。")
    lines.extend(['', '本次同时修改完整缺席证据和窗口时钟，单次重跑测得两项合并的效果。'])
    (args.new / 'inspection_comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
