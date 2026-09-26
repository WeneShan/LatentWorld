"""Independent Slurm preflight and resumable two-method formal comparison."""
import argparse
import fcntl
import json
import os
import pwd
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from .common import DATA, ROOT, SGM, SGM_PYTHON, digest, read_json, write_json, worker_environment


class AllocationDeadline(TimeoutError):
    pass


def read_if(path, default=None):
    return read_json(path) if Path(path).exists() else default


def runtime_sources():
    from .flow_artifacts import source_manifest
    from .flow_evaluation import file_sha256
    sources = source_manifest()
    for folder in (ROOT / 'vendor/sgm/configs', ROOT / 'vendor/sgm/scripts', ROOT / 'vendor/sgm/priors'):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'):
                sources[str(path.relative_to(ROOT))] = file_sha256(path)
    return sources


def package_versions():
    from importlib.metadata import version
    return {name: version(name) for name in ('torch', 'transformers', 'accelerate', 'huggingface-hub', 'numpy')}


def initialize_run(run_dir, dataset, config):
    """Prepare a new immutable run description before any sbatch submission."""
    from .flow_artifacts import asset_identity, validate_config
    run_dir, dataset, config = (Path(p).resolve() for p in (run_dir, dataset, config))
    cfg, manifest = read_json(config), read_json(dataset / 'manifest.json')
    validate_config(cfg)
    if {k: len(v) for k, v in manifest['splits'].items()} != {'train': 100, 'val': 20, 'test': 100} or manifest['steps'] != 100:
        raise ValueError('Formal comparison requires the approved 100/20/100 trajectories with 100 steps')
    if cfg['stage_updates'] != {'teacher': 2000, 'student': 4000, 'rollout': 2500}:
        raise ValueError('Unexpected formal update budget')
    run_dir.mkdir(parents=True, exist_ok=False)
    for folder in ('logs', 'slurm', 'preflight'):
        (run_dir / folder).mkdir()
    write_json(run_dir / 'config.json', cfg)
    spec = {'format_version': 1, 'run_id': run_dir.name, 'run_dir': str(run_dir),
            'dataset': str(dataset), 'dataset_id': digest(manifest), 'config_id': digest(cfg),
            'source_config': str(config), 'asset_identity': asset_identity(),
            'packages': package_versions(),
            'sources': runtime_sources(), 'updates': cfg['stage_updates'], 'seed': cfg['seed'],
            'methods': ['latentworld_flow', 'sgm_nep_heat'],
            'cache': str(DATA / 'targets' / run_dir.name),
            'sgm_data': str(DATA / 'sgm_heat' / run_dir.name),
            'created_unix': time.time()}
    write_json(run_dir / 'run.json', spec)
    return spec


def check_run(run_dir):
    from .flow_artifacts import asset_identity
    spec = read_json(run_dir / 'run.json')
    cfg = read_json(run_dir / 'config.json')
    if digest(cfg) != spec['config_id'] or digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Run configuration or dataset changed')
    if asset_identity() != spec['asset_identity'] or runtime_sources() != spec['sources']:
        raise ValueError('Run assets/source changed since submission; create a new run after reviewing changes')
    if package_versions() != spec['packages']:
        raise ValueError('Model environment changed since submission')
    if spec['run_dir'] != str(run_dir.resolve()):
        raise ValueError('Run directory changed')
    return spec, cfg


def stage_outcome(returncode, status, expected_updates=None):
    """Exit code zero alone must never unlock the next stage."""
    if status and status.get('status') == 'time_limit':
        if returncode not in (0, 1):
            raise RuntimeError('Stage process terminated without a recoverable exit')
        return 'time_limit'
    if returncode or not status or status.get('status') != 'completed':
        raise RuntimeError('Stage did not complete: exit=%s status=%r' % (returncode, status))
    if expected_updates is not None and (status.get('updates') != expected_updates or status.get('pending_validation')):
        raise RuntimeError('Stage has incomplete updates or validation')
    return 'completed'


def launch(command, log, deadline=None, env=None, cwd=ROOT):
    log = Path(log)
    print('START', log.stem, 'log=' + str(log), flush=True)
    with log.open('x') as stream:
        stream.write(json.dumps({'command': list(map(str, command)), 'job_id': os.environ.get('SLURM_JOB_ID')}) + '\n')
        stream.flush()
        process = subprocess.Popen(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT,
                                   cwd=cwd, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=None if deadline is None else max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            print('TIME_LIMIT', log.stem, flush=True)
            return 124
    print('EXIT', log.stem, code, flush=True)
    if code:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-35:]), flush=True)
    return code


def preflight(run_dir, spec, allocation):
    output = run_dir / 'preflight'
    status_path = output / 'status.json'
    if status_path.exists():
        raise FileExistsError('Preflight was already attempted; preserve it and create a new run')
    status = {'status': 'running', 'config_id': spec['config_id'], 'dataset_id': spec['dataset_id'],
              'checks': {}, **allocation}
    write_json(status_path, status)
    try:
        for part in ('teacher', 'student'):
            command = [sys.executable, '-u', '-m', 'latentworld.flow_preflight', '--part', part,
                       '--config', run_dir / 'config.json', '--dataset', spec['dataset'],
                       '--output', output / (part + '.json')]
            code = launch(command, run_dir / 'logs' / ('preflight_' + part + '.log'))
            result = read_if(output / (part + '.json'), {})
            if code or result.get('status') != 'passed':
                raise RuntimeError('Real-size ' + part + ' preflight failed')
            status['checks'][part] = result
            write_json(status_path, status)
        code = launch([SGM_PYTHON, '-u', ROOT / 'scripts/sgm_gpu_check.py', '--output', output / 'sgm.json'],
                      run_dir / 'logs/preflight_sgm.log', env=worker_environment(), cwd=SGM)
        result = read_if(output / 'sgm.json', {})
        if code or result.get('status') != 'passed':
            raise RuntimeError('SGM GPU preflight failed')
        status['checks']['sgm'] = result
        status['status'] = 'passed'
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        write_json(status_path, status)
    return status


def progress(run_dir, spec, state):
    value = sum(s.get('status') == 'completed' for s in state.get('stages', {}).values())
    for phase in ('teacher', 'student', 'rollout'):
        value += read_if(run_dir / phase / 'status.json', {}).get('updates', 0)
    value += len(read_if(Path(spec['cache']) / 'manifest.json', {}).get('entries', {}))
    for path in (run_dir / 'comparison').glob('*.json'):
        value += len(read_if(path, {}).get('scenes', []))
    return value


def resume_submission(run_dir, state, allocation, initial_progress, current_progress):
    if current_progress <= initial_progress:
        raise RuntimeError('No measurable progress; automatic resubmission stopped')
    details = allocation['slurm_details']
    partition = re.search(r'\bPartition=(\S+)', details)[1]
    if partition not in ('gpu3090', 'gpu4090') or 'Account=gordonboateng_fyp ' not in details or 'QOS=1gpu ' not in details:
        raise ValueError('Automatic continuation is restricted to the approved account/QoS/partitions')
    owner = pwd.getpwuid(os.getuid()).pw_name
    associations = subprocess.check_output(['sacctmgr', '-n', '-P', 'show', 'assoc', 'user=' + owner,
                                            'format=Account,QOS'], text=True)
    if not any(row.split('|')[0] == 'gordonboateng_fyp' and '1gpu' in row.split('|')[1].split(',')
               for row in associations.splitlines() if '|' in row):
        raise ValueError('The approved single-GPU association is no longer available')
    partition_info = subprocess.check_output(['scontrol', 'show', 'partition', partition, '-o'], text=True)
    allowed_qos = re.search(r'\bAllowQos=(\S+)', partition_info)
    if 'State=UP' not in partition_info or not allowed_qos or (allowed_qos[1] != 'ALL' and '1gpu' not in allowed_qos[1].split(',')):
        raise ValueError('The approved partition/QoS is unavailable')
    command = ['sbatch', '--parsable', '--account=gordonboateng_fyp', '--qos=1gpu',
               '--partition=' + partition, '--time=24:00:00',
               '--dependency=afterany:' + allocation['job_id'],
               '--job-name=lw-main', '--output=' + str(run_dir / 'slurm/main-%j.out'),
               '--error=' + str(run_dir / 'slurm/main-%j.err'),
               str(ROOT / 'scripts/run_main_comparison.slurm'), '--stage', 'run',
               '--run-dir', str(run_dir), '--resume', '--auto-resubmit']
    job = subprocess.check_output(command, text=True).strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Could not parse continuation Job ID')
    state['continuation_job_id'] = job
    state.setdefault('continuations', []).append({'job_id': job, 'parent_job_id': allocation['job_id'],
        'command': command, 'progress_before': initial_progress, 'progress_after': current_progress})
    write_json(run_dir / 'pipeline.json', state)
    print('CONTINUATION_JOB', job, flush=True)


def training_report(run_dir, spec, state):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 2, figsize=(11, 9))
    lines = ['# 正式运行记录', '', '方法：LatentWorld Flow 与 SGM + NEP-HEAT；随机种子 0。',
             '数据：100 条训练、20 条验证、100 条测试轨迹，每条 100 步。', '',
             '| 阶段 | 完成更新数 | 最优检查点更新数 | 验证损失 |', '|---|---:|---:|---:|']
    for row, phase in enumerate(('teacher', 'student', 'rollout')):
        with (run_dir / phase / 'training.jsonl').open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        losses = [r for r in records if 'total' in r]
        validation = [r for r in records if 'validation' in r]
        axes[row, 0].plot([r['update'] for r in losses], [r['total'] for r in losses], linewidth=.7)
        axes[row, 1].plot([r['update'] for r in validation], [r['validation'] for r in validation], marker='o')
        for col in range(2):
            axes[row, col].set_title(phase + (' / training loss' if col == 0 else ' / validation loss'))
            axes[row, col].set_xlabel('Optimizer updates')
            axes[row, col].grid(alpha=.2)
        receipt = state['stages'][phase]
        lines.append('| %s | %d | %d | %.6f |' % (phase, receipt['updates'], receipt['best_update'], receipt['best_validation']))
    figure.tight_layout()
    figure.savefig(run_dir / 'training_curves.png', dpi=160)
    plt.close(figure)
    lines += ['', 'SGM 使用原始训练入口，25 epochs；任务成绩及场景置信区间见比较报告。',
              '这是固定预算、单训练种子的首轮结果；训练预算本身不代表已充分收敛。', '',
              '[任务比较](comparison/RESULTS_zh.md) · [运行与作业记录](pipeline.json)', '',
              '![训练与验证曲线](training_curves.png)', '']
    (run_dir / 'RUN_SUMMARY_zh.md').write_text('\n'.join(lines))


def pipeline(run_dir, spec, cfg, allocation, resume, auto_resubmit):
    from .cli import training_deadline
    from .flow_artifacts import read_checkpoint
    from .flow_evaluation import file_sha256
    gate = read_json(run_dir / 'preflight/status.json')
    if gate['status'] != 'passed' or gate['config_id'] != spec['config_id'] or gate['dataset_id'] != spec['dataset_id']:
        raise ValueError('Formal training requires the matching successful preflight')
    state_path = run_dir / 'pipeline.json'
    if state_path.exists() and not resume:
        raise FileExistsError(state_path)
    state = read_if(state_path, {'status': 'running', 'stages': {}, 'attempts': []})
    if state.get('status') == 'completed':
        return state
    deadline = training_deadline(allocation)
    initial_progress = progress(run_dir, spec, state)
    state.update(status='running', job_id=allocation['job_id'])
    state.pop('error', None)
    state.pop('continuation_job_id', None)
    write_json(state_path, state)
    cli = [sys.executable, '-u', '-m', 'latentworld.cli']

    def enough_time(seconds=300):
        if time.time() + seconds >= deadline:
            raise AllocationDeadline('Insufficient time before the allocation save buffer')

    def run_stage(name, command, status_path=None, expected=None, env=None, cwd=ROOT):
        enough_time()
        entry = {'stage': name, 'job_id': allocation['job_id'], 'command': list(map(str, command)),
                 'started_unix': time.time()}
        log = run_dir / 'logs' / ('%03d_%s_%s.log' % (len(state['attempts']), name, allocation['job_id']))
        entry['log'] = str(log)
        state['attempts'].append(entry)
        write_json(state_path, state)
        code = launch(command, log, deadline=deadline + 1740, env=env, cwd=cwd)
        entry.update(returncode=code, finished_unix=time.time())
        status = read_if(status_path) if status_path else {'status': 'completed'}
        if code and status_path and Path(status_path).exists() and Path(status_path).stat().st_mtime < entry['started_unix']:
            raise RuntimeError('Stage failed before updating its status; see ' + str(log))
        outcome = stage_outcome(code, status, expected)
        entry['status'] = outcome
        write_json(state_path, state)
        if outcome == 'time_limit':
            raise AllocationDeadline('Stage saved an incomplete checkpoint: ' + name)

    def receipt(name, **fields):
        state['stages'][name] = {'status': 'completed', **fields}
        write_json(state_path, state)

    def training(phase, extra):
        target = run_dir / phase
        status_path = target / 'status.json'
        status = read_if(status_path)
        complete = status and status.get('status') == 'completed'
        if not complete:
            command = cli + [phase, '--dataset', spec['dataset'], '--output', target,
                '--updates', str(spec['updates'][phase]), '--deadline', str(deadline)] + extra
            if (target / 'checkpoint.pt').exists():
                command += ['--resume']
            run_stage(phase, command, status_path, spec['updates'][phase])
        stage_outcome(0, read_json(status_path), spec['updates'][phase])
        latest, best = read_checkpoint(target / 'checkpoint.pt', phase), read_checkpoint(target / 'best.pt', phase)
        for saved in (latest, best):
            if saved['dataset_id'] != spec['dataset_id'] or saved['config'] != cfg or saved['asset_identity'] != spec['asset_identity']:
                raise ValueError('Checkpoint provenance mismatch: ' + phase)
        if latest['updates'] != spec['updates'][phase] or not 0 < best['updates'] <= latest['updates']:
            raise ValueError('Checkpoint budget mismatch: ' + phase)
        receipt(phase, updates=latest['updates'], best_update=best['updates'],
                best_validation=best['best_validation'], checkpoint=str(target / 'best.pt'),
                checkpoint_sha256=file_sha256(target / 'best.pt'))

    try:
        training('teacher', ['--config', run_dir / 'config.json'])
        cache_path = Path(spec['cache'])
        cache_status = read_if(cache_path / 'manifest.json')
        if not cache_status or cache_status.get('status') != 'completed':
            command = cli + ['cache', '--teacher', run_dir / 'teacher/best.pt', '--dataset', spec['dataset'],
                             '--output', cache_path, '--deadline', str(deadline)]
            if cache_status:
                command += ['--resume']
            run_stage('cache', command, cache_path / 'manifest.json')
        cache_status = read_json(cache_path / 'manifest.json')
        manifest = read_json(Path(spec['dataset']) / 'manifest.json')
        keys = {entry['prefix'] for split in ('train', 'val') for entry in manifest['splits'][split]}
        teacher = read_checkpoint(run_dir / 'teacher/best.pt', 'teacher')
        if (cache_status['dataset_id'] != spec['dataset_id'] or cache_status['target_space_id'] != teacher['target_space_id']
                or set(cache_status['entries']) != keys
                or any(v['prefixes'] != manifest['steps'] + 1 or not (cache_path / v['file']).is_file()
                       for v in cache_status['entries'].values())):
            raise ValueError('Incomplete or mismatched Teacher cache')
        del teacher
        receipt('cache', path=str(cache_path), scenes=len(keys), prefixes=len(keys) * (manifest['steps'] + 1))
        training('student', ['--teacher', run_dir / 'teacher/best.pt', '--cache', cache_path])
        training('rollout', ['--checkpoint', run_dir / 'student/best.pt', '--cache', cache_path])
        for name in ('sgm_prepare', 'sgm_train'):
            existing = state['stages'].get(name)
            if existing:
                file = Path(existing['path']) / ('manifest.json' if name == 'sgm_prepare' else 'heat.pt')
                if not file.is_file() or file_sha256(file) != existing['artifact_sha256']:
                    raise ValueError('SGM stage artifact changed')
                continue
            enough_time(3600)
            parent = Path(spec['sgm_data']) if name == 'sgm_prepare' else run_dir / 'sgm'
            parent.mkdir(parents=True, exist_ok=True)
            attempt = parent / ('attempt_%03d' % (len(list(parent.glob('attempt_*'))) + 1))
            command = cli + ['sgm', 'prepare' if name == 'sgm_prepare' else 'train',
                             '--dataset', spec['dataset'], '--output', attempt]
            if name == 'sgm_train':
                command += ['--prepared', state['stages']['sgm_prepare']['path']]
            run_stage(name, command)
            file = attempt / ('manifest.json' if name == 'sgm_prepare' else 'heat.pt')
            if name == 'sgm_prepare' and read_json(file)['dataset_id'] != spec['dataset_id']:
                raise ValueError('SGM prepared dataset mismatch')
            receipt(name, path=str(attempt), artifact_sha256=file_sha256(file))
        comparison = run_dir / 'comparison'
        command = cli + ['compare', '--checkpoint', run_dir / 'rollout/best.pt',
                         '--heat-dir', state['stages']['sgm_train']['path'], '--dataset', spec['dataset'],
                         '--split', 'test', '--output', comparison, '--deadline', str(deadline)]
        if comparison.exists():
            command += ['--resume']
        run_stage('comparison', command, comparison / 'manifest.json')
        for method in ('latentworld', 'sgm'):
            for task in ('fixed', 'predict_location', 'find_object'):
                result = read_json(comparison / (method + '_' + task + '.json'))
                if result['status'] != 'completed' or len(result['scenes']) != len(manifest['splits']['test']):
                    raise ValueError('Final comparison is missing test scenes')
        receipt('comparison', path=str(comparison / 'RESULTS_zh.md'))
        if not (run_dir / 'online.pt').exists():
            run_stage('export', cli + ['export', '--checkpoint', run_dir / 'rollout/best.pt', '--output', run_dir / 'online.pt'])
        deployment = read_checkpoint(run_dir / 'online.pt')
        if deployment['phase'] != 'deployment' or deployment['source_checkpoint'] != str(run_dir / 'rollout/best.pt'):
            raise ValueError('Deployment checkpoint does not match this run')
        receipt('export', path=str(run_dir / 'online.pt'))
        training_report(run_dir, spec, state)
        state['status'] = 'completed'
    except AllocationDeadline as exc:
        state.update(status='time_limit', error=str(exc))
        write_json(state_path, state)
        if auto_resubmit:
            try:
                resume_submission(run_dir, state, allocation, initial_progress, progress(run_dir, spec, state))
            except BaseException as continuation_error:
                state.update(status='failed', error=repr(continuation_error))
                raise
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        raise
    finally:
        write_json(state_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'run'], required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--auto-resubmit', action='store_true')
    args = parser.parse_args()
    from .cli import require_allocation
    allocation = require_allocation()
    run_dir = args.run_dir.resolve()
    with (run_dir / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec, cfg = check_run(run_dir)
        result = (preflight(run_dir, spec, allocation) if args.stage == 'preflight'
                  else pipeline(run_dir, spec, cfg, allocation, args.resume, args.auto_resubmit))
    print('MAIN_COMPARISON', args.stage, result['status'], flush=True)


if __name__ == '__main__':
    main()
