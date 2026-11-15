#!/usr/bin/env python3
"""Archive evidence reconstruction reports without loading data or model tensors.

Requires the historical local runs. Refuses to overwrite an existing destination.
Large checkpoints/latent exports are hashed and indexed, never copied into Git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ('lg_evidence20', 'lg_relation_evidence_flow_20261113_040400',
     'relation_evidence_launch_20261113_035000'),
    ('bayesian20', 'lg_bayesian_evidence_20261113_132719',
     'bayesian_evidence_launch_20261113_132719'),
    ('bayesian200_interrupted', 'lg_bayesian_evidence200_20261113_160841',
     'bayesian_scale200_launch_20261113_160841'),
    ('bayesian200_resumed', 'lg_bayesian_evidence200_resume_20261115_190326',
     'bayesian_scale200_resume_launch_20261115_190326'),
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema': 'evidence_result_archive_v1', 'copied_files': [],
                'local_only_artifacts': [], 'current_code': [],
                'scope': 'Report packaging only; no tensor load, dataset read, training or test evaluation.'}

    def record(path):
        return {'source': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}

    def copy(source, relative):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        item = record(source)
        assert sha(target) == item['sha256']
        manifest['copied_files'].append({'archive': str(relative), **item})

    summaries, curves = [], []
    for key, run_name, launch_name in RUNS:
        run = ROOT / 'runs' / run_name
        protocol = read(run / 'protocol.json')
        status = read(run / 'status.json')
        for path in sorted(run.iterdir()):
            if path.suffix in ('.json', '.jsonl'):
                copy(path, Path('runs') / key / path.name)
            elif path.suffix == '.pt':
                manifest['local_only_artifacts'].append(record(path))
        launch = ROOT / 'runs' / launch_name
        for path in sorted(launch.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.sh', '.py'):
                copy(path, Path('execution') / key / path.relative_to(launch))
            elif path.is_file() and path.suffix in ('.out', '.err'):
                manifest['local_only_artifacts'].append(record(path))
        rows = [json.loads(line) for line in (run / 'progress.jsonl').read_text().splitlines() if line.strip()]
        validations = [row for row in rows if row.get('stage') == 'codec_val']
        for row in validations:
            m = row['metrics']
            curves.append({'run': key, 'update': row['update'],
                           'attribute_tolerance_accuracy': m['attribute_tolerance_accuracy'],
                           'whole_memory_accuracy': m['whole_memory_accuracy'],
                           'last_supported_accuracy': m['last_supported_accuracy']})
        item = {'run': key, 'source_directory': str(run), 'config': protocol['config'],
                'recorded_status': status,
                'resolved_status': 'failed' if (run / 'failure.json').exists() else status['stage'],
                'last_validation': validations[-1] if validations else None}
        trained = [row for row in rows if row.get('stage') == 'codec_train']
        if trained:
            item['last_training_record'] = trained[-1]
        if (run / 'reconstruction.json').exists():
            reconstruction = read(run / 'reconstruction.json')
            probe = reconstruction['same_topology_probe']['records']
            item.update(selected_update=reconstruction['codec_update'],
                        selected_val=reconstruction['val'], selected_train=reconstruction['train'],
                        codec_gate_passed=reconstruction['codec_gate_passed'],
                        decoded_from_reloaded_latents_only=reconstruction['decoded_from_reloaded_latents_only'],
                        base_unchanged=reconstruction['base_parameters_and_buffers_unchanged'])
            item['count_probe'] = {
                'pairs': len(probe), 'within_one_pairs': sum(p['within_one'] for p in probe),
                'ordered_pairs': sum(p['ordered'] for p in probe),
                'mean_predictions': [sum(p['predicted_support'][i] for p in probe) / len(probe) for i in range(2)],
                'scope': reconstruction.get('probe_scope', reconstruction['same_topology_probe']['scope'])}
            item['evidence_only_interventions'] = reconstruction.get('evidence_only_interventions')
        summaries.append(item)

    # Preserve the source excerpts and their licenses for the separate CPU paper probes.
    review = ROOT / 'runs/paper_memory_review_20261113'
    for path in sorted(review.rglob('*')):
        if path.is_file() and (path.suffix in ('.json', '.py') or path.name == 'LICENSE'):
            copy(path, Path('paper_mechanisms') / path.relative_to(review))

    current = read(ROOT / 'runs' / RUNS[-1][1] / 'protocol.json')
    for relative, expected in current['code_sha256'].items():
        path = ROOT / relative
        item = record(path)
        item.update(path=relative, matches_completed_run=item['sha256'] == expected)
        if not item['matches_completed_run']:
            raise ValueError(f'Current source changed since completed run: {relative}')
        manifest['current_code'].append(item)
    frozen = Path(current['source']) / 'best.pt'
    frozen_record = record(frozen)
    if frozen_record['sha256'] != current['source_checkpoint_sha256']:
        raise ValueError('Frozen topology checkpoint hash differs from protocol')
    manifest['local_only_artifacts'].append(frozen_record)
    write(output / 'summary.json', {'runs': summaries,
          'comparison_scope': 'One seed; same 5 validation scenes / 200 snapshots. Scaling changes data and budget.',
          'latest_flow_started': False, 'latest_codec_gate_passed': False})
    with (output / 'learning_curves.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(curves)
    # A single accounting lookup records already finished jobs, not a polling loop.
    command = ['sacct', '-j', '3175065.7,3175065.10,3175065.11,3192862.0',
               '--format=JobID,State,Elapsed,ExitCode,NodeList', '--noheader', '--parsable2']
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        accounting = {'command': command, 'exit_code': result.returncode,
                      'stdout': result.stdout, 'stderr': result.stderr}
    except OSError as error:
        accounting = {'command': command, 'unavailable': str(error)}
    write(output / 'execution/accounting.json', accounting)
    manifest['generated_files'] = [dict(path=str(p.relative_to(output)), bytes=p.stat().st_size, sha256=sha(p))
                                   for p in [output / 'summary.json', output / 'learning_curves.csv',
                                             output / 'execution/accounting.json']]
    write(output / 'manifest.json', manifest)
    print(json.dumps({'output': str(output), 'copied_files': len(manifest['copied_files']),
                      'local_only_artifacts': len(manifest['local_only_artifacts']),
                      'validation_curve_records': len(curves)}, indent=2))


if __name__ == '__main__':
    main()
