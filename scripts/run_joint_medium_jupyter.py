"""Run and resume one joint-search experiment within an existing Jupyter GPU allocation."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from latentworld.common import ROOT, read_json, write_json
from submit_joint_medium import snapshot


def available_minutes(remaining_seconds):
    # Leave at least 30 minutes and 20 percent of the selected work interval.
    return max(0, int(min(remaining_seconds - 1800, remaining_seconds / 1.2) // 60))


def allocation():
    job = os.environ.get('SLURM_JOB_ID')
    if not job:
        raise ValueError('Open this launcher inside the allocated Jupyter job')
    fields = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    job_info = dict(word.split('=', 1) for word in fields.split() if '=' in word)
    if (job_info['JobState'] != 'RUNNING' or job_info['UserId'].split('(')[-1] != str(os.getuid()) + ')'
            or 'gres/gpu=' not in job_info['AllocTRES']):
        raise ValueError('A running, owned GPU allocation is required')
    remaining = datetime.fromisoformat(job_info['EndTime']).timestamp() - time.time()
    return job, available_minutes(remaining)


def stages(run, config):
    formal = run / 'formal'
    yield 'pilot', 41, run / 'pilot/technical_pass.json'
    yield 'prepare', 41, formal / 'memory_validation.json'
    for seed in config['seeds']:
        yield 'seed', seed, formal / str(seed) / 'nep_trained.json'
    # The report is written last, after the locked fresh-household evaluation.
    yield 'confirmation', 41, formal / 'test_report.md'


def work(run, dataset, minutes):
    with (run / '.worker.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job, safe = allocation()
        # The parent also reserved a minute for shutdown inside this srun step.
        deadline = time.monotonic() + 60 * min(minutes, safe)
        step = os.environ['SLURM_STEP_ID']
        state = dict(job=job, step=step, node=os.uname().nodename)
        marker = run / 'jupyter_state.json'
        config = ROOT / 'configs/joint_medium.json'
        status = 'complete'
        for stage, seed, done in stages(run, read_json(config)):
            if done.is_file():
                continue
            state.update(stage=stage, seed=seed)
            left = deadline - time.monotonic()
            if left < 60:
                status = 'awaiting_next_session'
                break
            write_json(marker, dict(state, status='running'))
            print('Starting', stage, 'seed', seed, 'in allocation', job+'.'+step, flush=True)
            cmd = [sys.executable, '-u', ROOT / 'scripts/run_joint_medium.py', stage,
                   '--config', config, '--run', run, '--dataset', dataset, '--seed', str(seed)]
            # Only this experiment's subprocess group is stopped at the slice boundary.
            proc = subprocess.Popen(cmd, start_new_session=True)
            try:
                code = proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                status = 'awaiting_next_session'
                break
            if code or not done.is_file():
                write_json(marker, dict(state, status='failed', returncode=code))
                raise RuntimeError(f'{stage} exited with {code}, completion artifact {done.is_file()}')
        write_json(marker, dict(state, status=status))
        print(status, flush=True)


def launch(run, minutes, variant=None):
    job, safe = allocation()
    minutes = safe - 2 if minutes is None else minutes
    if not 1 <= minutes <= safe - 2:
        raise ValueError(f'The current allocation supports a slice of at most {safe-2} minutes')
    run.mkdir(exist_ok=True, parents=True)
    with (run / '.submit.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        manifest = run / 'source_manifest.json'
        if not manifest.is_file():
            snapshot(run,variant or 'controlled')
        if (run / 'slurm_jobs.json').exists():
            raise ValueError('Use a separate run directory from the batch queue')
        src = run / 'source'
        cfg = read_json(src / 'configs/joint_medium.json')
        if cfg.get('arms') not in (['controlled'],['native']) or (variant and cfg['arms']!=[variant]):
            raise ValueError('Run directory belongs to a different protocol')
        if (run / 'formal/test_report.md').is_file():
            print('Completed', run)
            return
        record = run / 'jupyter_launch.json'
        if record.is_file():
            prev = read_json(record)
            # A GPFS lock represents a live worker on any node. The launcher PID
            # covers the short interval before srun has actually started its step.
            with (run / '.worker.lock').open('a') as worker:
                try:
                    fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print('Already running', run)
                    return
            if prev['job']==job and prev['node']==os.uname().nodename:
                proc_cmdline = Path('/proc') / str(prev['pid']) / 'cmdline'
                try:
                    live_args = proc_cmdline.read_bytes().split(b'\0')
                except FileNotFoundError:
                    live_args = []
                if os.fsencode(str(run)) in live_args and b'srun' in live_args:
                    print('Already starting', run)
                    return
        dataset = ROOT.parent / 'dataset' / run.name
        logs = run / 'logs'
        logs.mkdir(exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        base = logs / ('jupyter_' + job + '_' + stamp)
        cmd = ['srun', '--export=ALL', '--jobid='+job, '--overlap', '--nodes=1', '--ntasks=1', '--cpus-per-task=1',
               '--gres=gpu:1', '--time='+str(minutes+2), '/bin/bash', str(src / 'scripts/run_joint_medium.slurm'),
               str(run), str(dataset), 'jupyter', str(minutes)]
        with base.with_suffix('.out').open('xb') as stdout, base.with_suffix('.err').open('xb') as stderr:
            proc = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        write_json(record, dict(job=job, node=os.uname().nodename, pid=proc.pid, minutes=minutes,
                               stdout=str(base.with_suffix('.out')), stderr=str(base.with_suffix('.err')), command=cmd))
        print('Jupyter allocation', job, 'run', run, 'stdout', base.with_suffix('.out'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--minutes', type=int, help='Length of this checkpointed work interval')
    parser.add_argument('--variant', choices=['controlled','native'], help='Protocol for a new run (default controlled)')
    parser.add_argument('--worker-dataset', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_dataset is None:
        launch(args.run.resolve(), args.minutes, args.variant)
    else:
        work(args.run.resolve(), args.worker_dataset.resolve(), args.minutes)
