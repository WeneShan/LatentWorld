"""Independent Slurm pipeline with a hard, aggregate 24 GPU-hour budget."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import source_manifest


def remaining_budget(limit_hours, charged_seconds, running_seconds=0):
    if limit_hours <= 0 or charged_seconds < 0 or running_seconds < 0:
        raise ValueError('Invalid GPU budget ledger')
    return max(0., limit_hours * 3600 - charged_seconds - running_seconds)


def elapsed_job(job_id):
    text = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', str(job_id),
                                    '--format=JobIDRaw,State,ElapsedRaw,AllocTRES'], text=True)
    for line in text.splitlines():
        fields = line.split('|')
        if fields[0] != str(job_id):
            continue
        if fields[1] in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING'):
            raise RuntimeError('Previous budget job has not finished: ' + str(job_id))
        gpus = re.search(r'(?:^|,)gres/gpu=(\d+)', fields[3])
        # A cancelled pending job used zero resources. All executed jobs require
        # an explicit GPU allocation in Slurm accounting; never guess it away.
        seconds = int(fields[2])
        if seconds and gpus is None:
            raise RuntimeError('Missing GPU accounting for ' + str(job_id))
        return seconds * int(gpus[1]) if gpus else 0
    raise RuntimeError('Slurm accounting not yet available for ' + str(job_id))


def initialize(run, config, dataset, old_run, old_cache):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    cfg = read_json(config)
    if cfg['format_version'] != 3 or sum(cfg['stage_gpu_hours'].values()) > 23 or cfg['total_gpu_hours'] != 24:
        raise ValueError('Unexpected v3 version or approved GPU budget')
    write_json(run / 'config.json', cfg)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
        dataset_id=digest(read_json(Path(dataset) / 'manifest.json')), old_run=str(Path(old_run).resolve()),
        old_cache=str(Path(old_cache).resolve()), sources=source_manifest(), created=datetime.now().isoformat(),
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    write_json(run / 'budget.json', {'limit_gpu_hours': 24, 'jobs': []})
    (run / 'logs').mkdir()
    (run / 'slurm').mkdir()
    return {'status': 'initialized', 'run': str(run)}


def run_pipeline(run, mode):
    from .cli import require_allocation, training_deadline
    run = Path(run).resolve()
    spec = read_json(run / 'run.json')
    if source_manifest() != spec['sources']:
        raise ValueError('Source files changed after initialization; initialize a new run')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Dataset changed after initialization')
    allocation = require_allocation()
    cfg = spec['config']
    ledger = read_json(run / 'budget.json')
    previous = sum(elapsed_job(job) for job in ledger['jobs'] if job != allocation['job_id'])
    if allocation['job_id'] in ledger['jobs']:
        raise RuntimeError('This job has already launched the pipeline')
    ledger['jobs'].append(allocation['job_id'])
    started_text = re.search(r'\bStartTime=(\S+)', allocation['slurm_details'])[1]
    allocation_start = datetime.fromisoformat(started_text).timestamp()
    global_deadline = min(training_deadline(allocation), allocation_start + remaining_budget(24, previous) - 1800)
    if global_deadline <= time.time():
        raise RuntimeError('No approved budget remains after the completion buffer')
    ledger.update(charged_prior_gpu_seconds=previous, active_job=allocation['job_id'],
                  allocation_start=started_text, deadline=global_deadline)
    write_json(run / 'budget.json', ledger)
    status_path = run / ('preflight_status.json' if mode == 'preflight' else 'pipeline.json')
    state = dict(status='running', mode=mode, job_id=allocation['job_id'], stages=[], **{'allocation': allocation})
    write_json(status_path, state)

    def launch(name, hours, arguments, module='latentworld.v3_cli'):
        deadline = min(global_deadline, time.time() + hours * 3600)
        if deadline - time.time() < 120:
            raise TimeoutError('Aggregate GPU budget exhausted')
        command = [str(ROOT / '.venv/bin/python'), '-u', '-m', module] + arguments + ['--deadline', str(deadline)]
        log_path = run / 'logs' / f'{len(state["stages"]):02d}_{name}_{allocation["job_id"]}.log'
        record = dict(name=name, command=command, status='running', started=time.time(), log=str(log_path))
        state['stages'].append(record)
        write_json(status_path, state)
        print('LAUNCH', name, 'deadline', datetime.fromtimestamp(deadline).isoformat(), flush=True)
        with log_path.open('x') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=max(1, deadline - time.time() + 60))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 3
        record.update(finished=time.time(), exit_code=code, status='completed' if code == 0 else 'failed')
        write_json(status_path, state)
        if code:
            result_path = run / name / 'status.json'
            if result_path.exists():
                record['status'] = read_json(result_path).get('status', 'failed')
            raise StageFailure(name, record['status'], code)
        return record

    base = ['--config', str(run / 'config.json'), '--dataset', spec['dataset']]
    try:
        if mode == 'preflight':
            launch('preflight', .5, ['preflight', *base, '--output', str(run / 'preflight.json')])
            if read_json(run / 'preflight.json')['status'] != 'passed':
                raise RuntimeError('GPU preflight did not pass')
        else:
            if not (run / 'preflight.json').exists() or read_json(run / 'preflight.json')['status'] != 'passed':
                raise RuntimeError('A successful independent GPU preflight is required')
            launch('diagnostics', cfg['stage_gpu_hours']['diagnostics'], ['diagnose', *base,
                '--old-run', spec['old_run'], '--cache', spec['old_cache'], '--output', str(run / 'diagnostics')])
            previous_checkpoint = None
            for phase in ('align', 'toy', 'teacher'):
                args = [phase, *base, '--output', str(run / phase)]
                if previous_checkpoint:
                    args += ['--checkpoint', str(previous_checkpoint)]
                launch(phase, cfg['stage_gpu_hours'][phase], args)
                stage_status = read_json(run / phase / 'status.json')
                if stage_status['status'] != 'completed' or not stage_status['gate']['passed']:
                    raise StageFailure(phase, stage_status['status'], 2)
                previous_checkpoint = run / phase / 'best.pt'
            cache_dir = DATA / 'targets' / run.name
            launch('cache', cfg['stage_gpu_hours']['cache'], ['cache', '--dataset', spec['dataset'],
                '--teacher', str(previous_checkpoint), '--output', str(cache_dir)], module='latentworld.cli')
            if read_json(cache_dir / 'manifest.json')['status'] != 'completed':
                raise StageFailure('cache', 'incomplete', 3)
            for phase in ('student', 'rollout'):
                launch(phase, cfg['stage_gpu_hours'][phase], [phase, *base, '--output', str(run / phase),
                    '--checkpoint', str(previous_checkpoint), '--cache', str(cache_dir),
                    '--teacher-metrics', str(run / 'teacher/selected_validation.json')])
                phase_status = read_json(run / phase / 'status.json')
                if phase_status['status'] != 'completed' or not phase_status['gate']['passed']:
                    raise StageFailure(phase, phase_status['status'], 2)
                previous_checkpoint = run / phase / 'best.pt'
            # Always re-evaluate the original SGM checkpoint with the same current
            # metric implementation; never retrain an extra baseline or ablation.
            heat_dir = Path(spec['old_run']) / 'sgm/attempt_001'
            evaluation_end = min(global_deadline, time.time() + cfg['stage_gpu_hours']['evaluation'] * 3600)
            launch('stage_matrix', min(1., (evaluation_end - time.time()) / 3600), ['stage-matrix', *base,
                '--checkpoint', str(previous_checkpoint), '--student-checkpoint', str(run / 'student/best.pt'),
                '--cache', str(cache_dir), '--teacher-metrics', str(run / 'teacher/selected_validation.json'),
                '--output', str(run / 'stage_matrix')])
            launch('comparison', max(0., (evaluation_end - time.time()) / 3600), ['compare', '--dataset', spec['dataset'],
                '--checkpoint', str(previous_checkpoint), '--heat-dir', str(heat_dir),
                '--output', str(run / 'comparison')], module='latentworld.cli')
            if read_json(run / 'comparison/manifest.json')['status'] != 'completed':
                raise StageFailure('comparison', 'time_limit', 3)
            from .flow_artifacts import export_student
            export_student(previous_checkpoint, run / 'online.pt')
        state['status'] = 'completed'
    except StageFailure as exc:
        state.update(status=exc.status, stopped_at=exc.stage, error=str(exc))
        for record in state['stages']:
            if record['name'] == exc.stage:
                record['status'] = exc.status
    except BaseException as exc:
        state.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        state['finished'] = datetime.now().isoformat()
        write_json(status_path, state)
        ledger.update(active_elapsed_gpu_seconds=time.time() - allocation_start,
                      remaining_gpu_seconds=remaining_budget(24, previous, time.time() - allocation_start))
        write_json(run / 'budget.json', ledger)
        if mode == 'main':
            render_report(run, state)
    return state


class StageFailure(RuntimeError):
    def __init__(self, stage, status, code):
        self.stage, self.status = stage, status
        super().__init__(f'{stage}: {status}, exit {code}; downstream stages were not launched')


def render_report(run, state):
    lines = ['# LatentWorld v3', '', f'Status: **{state["status"]}**', '',
             'Only the main LatentWorld method and original SGM + NEP-HEAT are compared.', '',
             '| Stage | Status | Elapsed GPU hours |', '|---|---|---:|']
    for stage in state['stages']:
        lines.append(f'| {stage["name"]} | {stage["status"]} | {(stage.get("finished", time.time()) - stage["started"]) / 3600:.4f} |')
    for phase in ('align', 'toy', 'teacher', 'student', 'rollout'):
        path = run / phase / 'gate.json'
        if path.exists():
            lines += ['', f'{phase} gate: `{json.dumps(read_json(path))}`']
    lines += ['', 'A low flow loss is not a task-quality gate. Missing downstream results are not zero-valued scores.',
              'Raw logits, per-stratum metrics, validation artifacts and training logs remain in this run directory.']
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    logs = [(phase, run / phase / 'training.jsonl') for phase in ('align', 'toy', 'teacher', 'student', 'rollout')]
    if any(path.exists() for _, path in logs):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for phase, path in logs:
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            axes[0].plot([r['update'] for r in rows], [r['total'] for r in rows], label=phase)
            validation = [r for r in rows if 'validation_quality' in r]
            if validation:
                axes[1].plot([r['update'] for r in validation], [r['validation_quality'] for r in validation], label=phase)
        for ax, label in zip(axes, ('Training loss', 'Validation task quality')):
            ax.set(xlabel='Update', ylabel=label)
            if ax.lines:
                ax.legend()
        fig.tight_layout()
        fig.savefig(run / 'training_curves.png', dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['initialize', 'preflight', 'main'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/flow_v3.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--old-run', default=str(ROOT / 'runs/flow_main_20260926_121013_seed0_bf16fix'))
    parser.add_argument('--old-cache', default=str(DATA / 'targets/flow_main_20260926_121013_seed0_bf16fix'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        return initialize(args.run, args.config, args.dataset, args.old_run, args.old_cache)
    result = run_pipeline(args.run, args.mode)
    if result['status'] != 'completed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
