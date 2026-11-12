#!/usr/bin/env python3
"""Export small, auditable LG-VAE reports without loading data or checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    'official_lg_vae_20261102_174727',
    'official_lg_vae_full_20261103_181600',
    'lg_vae_repair100_20261104_180600',
    'lg_vae_data500_20261104_180600',
    'lg_vae_data1000_20261110_112400',
    'lg_vae_data1000_budget80k_20261110_163821',
    'lg_vae_decoder_diagnostic_20261110_112400',
    'lg_vae_joint_refinement_20261110_172507',
    'lg_vae_encoder_refinement_20261111_000133',
]
LAUNCHES = [
    'lgvae_parallel_20261104_180600', 'lgvae_scale_diagnose_20261110_112400',
    'lgvae_budget80k_20261110_163821', 'lgvae_refinement_20261110_172507',
    'lgvae_encoder_refinement_20261111_000133',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def overall(value):
    return value.get('overall', value)


def metric_row(run, kind, update, seed, val, train=None):
    v = overall(val)
    t = overall(train) if train else {}
    return {'run': run, 'kind': kind, 'update': update, 'evaluation_seed': seed,
            'val_graphs': v['graphs'], 'val_exact': v['whole_graph_accuracy'],
            'val_edge_f1': v['all']['f1'], 'val_dynamic_f1': v['dynamic']['f1'],
            'val_fp': v['all']['fp'], 'val_fn': v['all']['fn'],
            'train_graphs_evaluated': t.get('graphs'),
            'train_exact': t.get('whole_graph_accuracy')}


def export(output):
    if output.exists():
        raise ValueError('Choose a new archive directory; existing evidence is never overwritten')
    output.mkdir(parents=True)
    manifest = {'schema': 'lgvae_result_archive_v1', 'runs': RUNS, 'files': [],
                'data_or_checkpoints_loaded': False, 'test_accessed': False,
                'note': 'Raw reports are copied verbatim. Paths/hashes identify local artifacts, not downloadable weights.'}

    def copy(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest['files'].append({'source': str(src.relative_to(ROOT)),
            'archive': str(dst.relative_to(output)), 'bytes': dst.stat().st_size,
            'sha256': sha(dst)})

    rows, curves, training = [], [], []
    for run in RUNS:
        source = ROOT/'runs'/run
        status, result = read(source/'status.json'), read(source/'results.json')
        if status['stage'] != 'completed' or result.get('test_accessed', True) or result.get('flow_started', True):
            raise ValueError(f'Unexpected experiment boundary: {run}')
        for name in ['status.json', 'results.json', 'protocol.json', 'latest_metrics.json',
                     'baseline.json', 'decoder_integrity.json']:
            if (source/name).exists():
                copy(source/name, output/'runs'/run/name)
        for seed, values in result.get('seeded_evaluations', {}).items():
            rows.append(metric_row(run, 'selected_checkpoint', result['checkpoint_update'],
                                   seed, values['val'], values.get('train')))
        for seed, values in result.get('validation', {}).items():
            rows.append(metric_row(run, 'selected_checkpoint', result['checkpoint_update'],
                                   seed, values, result.get('train_probe')))
        latest = source/'latest_metrics.json'
        if latest.exists():
            values = read(latest)
            if 'val' in values:
                rows.append(metric_row(run, 'last_update', values['update'], 1501,
                                       values['val'], values.get('train_probe', values.get('train'))))
        progress = source/'progress.jsonl'
        if progress.exists():
            manifest.setdefault('original_progress', []).append({'source': str(progress.relative_to(ROOT)), 'sha256': sha(progress)})
            for line in progress.read_text().splitlines():
                item = json.loads(line)
                values = item.get('evaluation', item)
                if 'val' in values and 'update' in item:
                    curves.append(metric_row(run, 'validation_checkpoint', item['update'], 1501,
                                             values['val'], values.get('train_probe', values.get('train'))))
                if 'loss' in item:
                    training.append({'run': run, **{k: v for k, v in item.items() if not isinstance(v, (dict, list))}})
        for arm in ['original_decoder_finetune', 'pair_mlp_decoder']:
            if arm in result:
                a = result[arm]
                rows.append(metric_row(run, arm, a['best_update'], 1501, a['val'], a['train_probe']))

    for launch in LAUNCHES:
        source = ROOT/'runs'/launch
        for name in ['launch.json', 'gpu_preflight.json', 'exit_code']:
            if (source/name).is_file():
                copy(source/name, output/'execution'/launch/name)
        # Historical code is needed to audit protocol hashes after later edits.
        snapshot = source/'source_snapshot'
        if snapshot.is_dir():
            for f in sorted(snapshot.rglob('*')):
                if f.is_file() and f.suffix in {'.py', '.json', '.slurm', '.sh', '.md'}:
                    copy(f, output/'execution'/launch/'source_snapshot'/f.relative_to(snapshot))
    write(output/'summary.json', rows)
    write(output/'learning_curves.json', curves)
    write(output/'training_samples.json', training)
    for name, values in [('summary.csv', rows), ('learning_curves.csv', curves)]:
        with (output/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader(); writer.writerows(values)
    manifest['generated'] = {name: sha(output/name) for name in
                             ['summary.json', 'summary.csv', 'learning_curves.json', 'learning_curves.csv', 'training_samples.json']}
    write(output/'manifest.json', manifest)
    print(json.dumps({'output': str(output), 'runs': len(RUNS), 'summary_rows': len(rows),
                      'curve_rows': len(curves), 'copied_files': len(manifest['files'])}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    export(parser.parse_args().output.resolve())
