"""Fail-fast Slurm workflow with explicit status, budget and result artifacts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import traceback

from latentworld.common import ROOT, DATA, SGM, SGM_PYTHON, read_json, write_json, worker_environment

parser = argparse.ArgumentParser()
parser.add_argument('run_name')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--prepare-only', action='store_true')
parser.add_argument('--validate-only', action='store_true')
args = parser.parse_args()
assert os.environ.get('SLURM_JOB_ID'), 'Submit through Slurm'
run = ROOT / 'runs' / args.run_name
run.mkdir(parents=True, exist_ok=args.resume)
logs = run / 'logs'; logs.mkdir(exist_ok=True)
os.chdir(ROOT)
cfg = read_json(ROOT / 'configs/default.json')
config_path = run / 'config.json'
if not args.resume: write_json(config_path, cfg)
state_path = run / 'status.json'
state = read_json(state_path) if args.resume and state_path.exists() else {
    'run_name': args.run_name, 'job_id': os.environ['SLURM_JOB_ID'], 'steps': [], 'status': 'running',
    'started_at': datetime.now(timezone.utc).isoformat(), 'gpu_seconds_completed_jobs': 0}
if args.resume and 'error' in state:
    state.setdefault('previous_errors', []).append({'job_id': state['job_id'], 'error': state.pop('error')})
state['job_id'] = os.environ['SLURM_JOB_ID']
state['gpu_seconds_completed_jobs'] += float(os.environ.get('LATENTWORLD_BOOTSTRAP_SECONDS', '0'))
started = time.time()
deadline = started + cfg['budget_gpu_hours'] * 3600 - state.get('gpu_seconds_completed_jobs', 0) - 180
allocation = subprocess.check_output(['scontrol', 'show', 'job', state['job_id'], '-o'], text=True)
def duration_seconds(value):
    days, clock = value.split('-') if '-' in value else ('0', value)
    hours, minutes, seconds = map(int, clock.split(':'))
    return int(days) * 86400 + hours * 3600 + minutes * 60 + seconds
remaining = duration_seconds(re.search(r'\bTimeLimit=(\S+)', allocation)[1]) - duration_seconds(re.search(r'\bRunTime=(\S+)', allocation)[1])
deadline = min(deadline, started + remaining - 180)
manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ['src', 'scripts', 'tests', 'configs'] for p in (ROOT / folder).rglob('*')
            if p.is_file() and p.suffix in ['.py', '.json', '.sh', '.slurm']}
write_json(run / ('source_manifest_%s.json' % state['job_id']), manifest)


def execute(name, command, env=None, cwd=ROOT):
    if args.resume and name not in ['gpu_allocation', 'contracts', 'sgm_contracts', 'sgm_gpu_contracts'] and any(s['name'] == name and s['status'] == 'passed' for s in state['steps']):
        return
    log = logs / (name + '_%s.log' % state['job_id'])
    entry = {'name': name, 'command': [str(x) for x in command], 'log': str(log), 'status': 'running'}
    state['steps'].append(entry); state['current_step'] = name; state['status'] = 'running'
    write_json(state_path, state)
    print('START', name, flush=True)
    began = time.time()
    with log.open('w') as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=max(1, deadline - time.time()))
    entry.update(seconds=time.time() - began, returncode=result.returncode,
                 status='passed' if result.returncode == 0 else 'failed')
    write_json(state_path, state)
    if result.returncode:
        print(log.read_text(errors='replace')[-10000:], flush=True)
        raise RuntimeError('%s failed; see %s' % (name, log))
    print('PASS', name, '%.1fs' % entry['seconds'], flush=True)


def cli(name, command, *arguments):
    execute(name, [sys.executable, '-u', '-m', 'latentworld.legacy_cli', command, '--config', str(config_path)] + list(map(str, arguments)))


class ValidationComplete(Exception):
    pass


try:
    execute('gpu_allocation', [sys.executable, 'scripts/gpu_check.py', str(run / 'gpu.json')])
    execute('contracts', [sys.executable, '-m', 'pytest', '-q', 'tests'])
    execute('sgm_contracts', [SGM_PYTHON, '-u', str(ROOT / 'scripts/sgm_contract_check.py')], env=worker_environment())
    execute('sgm_gpu_contracts', [SGM_PYTHON, '-u', str(ROOT / 'scripts/sgm_gpu_check.py')], env=worker_environment())
    execute('pretrained_and_toy', [sys.executable, '-u', 'scripts/gpu_validation.py', '--output', str(run / ('gpu_validation_%s.json' % state['job_id']))])
    if args.validate_only: raise ValidationComplete()
    dataset = DATA / 'trajectories' / args.run_name
    if not (dataset / 'manifest.json').exists():
        execute('collect', [SGM_PYTHON, '-u', '-m', 'latentworld.sgm_worker', 'collect', '--output', str(dataset)], env=worker_environment())
    else:
        check = read_json(dataset / 'manifest.json')
        assert [len(check['splits'][s]) for s in ['train', 'val', 'test']] == [100, 20, 100]
    heat_data = DATA / 'sgm_heat' / args.run_name
    if not (heat_data / 'manifest.json').exists():
        execute('heat_prepare', [SGM_PYTHON, '-u', '-m', 'latentworld.sgm_worker', 'heat_prepare',
                '--dataset', str(dataset), '--output', str(heat_data)], env=worker_environment())
    heat_output = run / 'sgm_heat'; heat_output.mkdir(exist_ok=True)
    execute('heat_train', [SGM_PYTHON, '-u', str(ROOT / 'scripts/train_heat.py'), 'experiment=example', 'model=heat',
        'run_name=' + args.run_name, 'log_path=' + str(heat_output), 'models_dir=' + str(heat_output),
        'processed_dataset_dir=' + str(heat_data / 'processed'), 'task.eps_per_scene=100',
        'batch_size=100', 'num_train_epochs=25', 'hydra.run.dir=' + str(heat_output / 'training')],
        env=worker_environment(), cwd=SGM)
    for variant in cfg['variants']:
        calibration = run / ('calibration_' + variant + '.json')
        cli('benchmark_' + variant, 'benchmark', '--dataset', dataset, '--variant', variant, '--output', calibration)
        for task in ['fixed', 'predict_location', 'find_object']:
            cli('probe_' + variant + '_' + task, 'evaluate', '--dataset', dataset,
                '--checkpoint', calibration.with_suffix('.pt'), '--task', task, '--split', 'val', '--scenes', 1,
                '--output', run / ('probe_' + variant + '_' + task + '.json'))
    if args.prepare_only:
        state['status'] = 'prepared'
    else:
        budget_path = run / 'budget.json'
        if args.resume and budget_path.exists():
            budget = read_json(budget_path)
        else:
            training_cost = sum(read_json(run / ('calibration_' + v + '.json'))['estimated_seconds_per_update'] for v in cfg['variants'])
            evaluation_cost = sum(read_json(run / ('probe_' + v + '_' + task + '.json'))['seconds'] * cfg['test_scenes']
                for v in cfg['variants'] for task in ['fixed', 'predict_location', 'find_object'])
            reserved = max(cfg['min_evaluation_hours'] * 3600, evaluation_cost * 1.25 + 1800)
            available = deadline - time.time() - reserved
            per_epoch_windows = cfg['train_scenes'] * math.ceil(cfg['scene_steps'] / cfg['unroll'])
            updates = min(int(available / (training_cost * 1.25)), cfg['epochs'] * per_epoch_windows // cfg['accumulate'])
            if updates < 100: raise RuntimeError('Measured workload leaves fewer than 100 fair updates within 24 GPU hours')
            budget = {'common_updates': updates, 'reserved_evaluation_seconds': reserved,
                      'measured_seconds_per_update_all_variants': training_cost,
                      'evaluation_estimate_seconds': evaluation_cost, 'deadline_unix': deadline,
                      'allocation_hours_limit': cfg['budget_gpu_hours'], 'selection_uses_validation_timing_only': True}
            write_json(budget_path, budget)
        for variant in cfg['variants']:
            output = run / variant
            command = ['--dataset', dataset, '--variant', variant, '--output', output, '--updates', budget['common_updates'], '--deadline', deadline]
            if args.resume and (output / 'checkpoint.pt').exists(): command.append('--resume')
            cli('train_' + variant, 'train', *command)
            assert read_json(output / 'status.json')['status'] == 'completed', 'Training budget exhausted'
        for variant in cfg['variants']:
            for task in ['fixed', 'predict_location', 'find_object']:
                cli('evaluate_' + variant + '_' + task, 'evaluate', '--dataset', dataset,
                    '--checkpoint', run / variant / 'checkpoint.pt', '--task', task,
                    '--output', run / variant / (task + '.json'))
        cli('diagnostics', 'evaluate', '--dataset', dataset, '--checkpoint', run / 'latent/checkpoint.pt',
            '--task', 'diagnostics', '--output', run / 'diagnostics')
        for baseline in ['random', 'bayesian', 'heat']:
            for task in ['predict_location', 'find_object']:
                command = ['--dataset', dataset, '--agent', baseline, '--task', task,
                           '--output', run / 'baselines' / (baseline + '_' + task + '.json')]
                if baseline == 'heat': command += ['--heat-dir', heat_output]
                cli('baseline_' + baseline + '_' + task, 'baseline', *command)
        execute('report', [sys.executable, 'scripts/report.py', str(run)])
        state['status'] = 'completed'
    state['finished_at'] = datetime.now(timezone.utc).isoformat()
except ValidationComplete:
    state['status'] = 'validated'
    state['finished_at'] = datetime.now(timezone.utc).isoformat()
except BaseException:
    state['status'] = 'failed'; state['error'] = traceback.format_exc()
    raise
finally:
    state['gpu_seconds_completed_jobs'] += time.time() - started
    write_json(state_path, state)
