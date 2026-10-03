"""Eight-hour task-history round within the inherited 24 GPU-hour ledger."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import time

from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest, validate_config
from .v3_pipeline import StageFailure, elapsed_job, remaining_budget

STAGES = ('preflight', 'toy', 'teacher', 'cache', 'student', 'rollout', 'evaluation')


def budget_deadline(started, allocation_deadline, cfg, charged_total, charged_round):
    buffer = cfg['completion_buffer_minutes'] * 60
    return min(allocation_deadline, started + remaining_budget(cfg['total_gpu_hours'], charged_total) - buffer,
               started + remaining_budget(cfg['round_gpu_hours'], charged_round) - buffer)


def inherited_round(parent_run, budget, charges):
    """A source repair starts a new artifact directory, not a new GPU allowance."""
    jobs = list(dict.fromkeys(budget.get('round_jobs', [])))
    if budget.get('round_gpu_hours', 8) != 8 or any(j not in charges for j in jobs):
        raise ValueError('Invalid parent round ledger')
    used = dict(budget.get('inherited_stage_seconds', {}))
    path = Path(parent_run) / 'pipeline.json'
    if jobs and path.exists():
        for record in read_json(path)['stages']:
            if record['job_id'] not in jobs:
                raise ValueError('Stage belongs to an unaccounted round job')
            finished = record.get('finished', record['allocation_start'] + charges[record['job_id']])
            used[record['name']] = used.get(record['name'], 0.) + max(0., finished - record['started'])
    return jobs, used


def initialize(run, cfg, dataset, parent_run, *, stages=STAGES, backend='task_history', config_validator=validate_config):
    from .v3_training import LoadedTrajectories
    config_validator(cfg)
    if cfg.get('teacher_backend') != backend or cfg['round_gpu_hours'] != 8 or cfg['total_gpu_hours'] != 24:
        raise ValueError('Expected the approved task-history eight-hour round')
    minutes = cfg['stage_minutes']
    if set(minutes) != set(stages) or sum(minutes.values()) + cfg['completion_buffer_minutes'] > min(480, cfg.get('allocation_minutes', 480)):
        raise ValueError('Stage caps exceed the approved walltime')
    if cfg['completion_buffer_minutes'] < max(30, .2 * sum(minutes.values())):
        raise ValueError('Insufficient completion buffer')
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    if len(train) != 100 or len(val) != 20:
        raise ValueError('This round requires the complete 100 train / 20 validation scenes')
    budget = read_json(Path(parent_run) / 'budget.json')
    if budget['limit_gpu_hours'] != 24:
        raise ValueError('Parent budget does not match the approved optimization budget')
    jobs = list(dict.fromkeys(budget['jobs']))
    charges = {j: elapsed_job(j) for j in jobs}
    charged = sum(charges.values())
    round_jobs, stage_seconds = inherited_round(parent_run, budget, charges)
    round_charged = sum(charges[j] for j in round_jobs)
    remaining_round = remaining_budget(8, round_charged)
    if remaining_budget(24, charged) < remaining_round:
        raise ValueError('Insufficient total budget for the remaining approved round')
    if remaining_round <= cfg['completion_buffer_minutes'] * 60:
        raise ValueError('Round budget exhausted after the completion buffer')
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    spec = dict(config=cfg, dataset=str(Path(dataset).resolve()), dataset_id=digest(train.manifest),
        train_entries=train.entries, validation_entries=val.entries, sources=source_manifest(),
        assets=asset_identity(cfg), inherited_jobs=jobs, parent_run=str(Path(parent_run).resolve()),
        created=datetime.now().isoformat(), code_commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), test_accessed=False)
    write_json(run / 'run.json', spec)
    write_json(run / 'config.json', cfg)
    write_json(run / 'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8, jobs=jobs, round_jobs=round_jobs,
        inherited_stage_seconds=stage_seconds, charged_round_gpu_seconds=round_charged,
        round_remaining_gpu_seconds=remaining_round, charged_prior_gpu_seconds=charged,
        remaining_gpu_seconds=remaining_budget(24, charged)))
    with tarfile.open(run / 'source_snapshot.tar.gz', 'w:gz') as archive:
        for name in sorted(spec['sources']):
            archive.add(ROOT / name, arcname=name)
    for name in ('logs', 'slurm'):
        (run / name).mkdir()
    return dict(status='initialized', run=str(run), charged_gpu_hours=charged / 3600)


def preflight(model, dataset_dir, output, deadline):
    import random
    import torch
    from .flow_data import prefix_records
    from .flow_model import task_losses
    from .v3_data import supervision
    from .v3_metrics import check_deadline
    from .v3_training import LoadedTrajectories
    from .flow_training import amp
    report = dict(status='running', backend='task_history', glm_loaded=hasattr(model, 'llm'), record_census={})
    for split in ('train', 'val'):
        dataset = LoadedTrajectories(dataset_dir, split)
        lengths = []
        for i in range(len(dataset)):
            check_deadline(deadline)
            public, _, _ = dataset.load(i)
            events = [s['observation'] for s in public['steps']]
            lengths.append(len(prefix_records(public['context'], events, events[-1]['time'])))
        longest = max(range(len(lengths)), key=lengths.__getitem__)
        report['record_census'][split] = dict(scenes=len(dataset), minimum=min(lengths), maximum=max(lengths), longest_scene=longest)
        if max(lengths) > model.cfg['max_history_records']:
            raise ValueError('Full histories exceed the configured capacity; truncation is forbidden')
        public, labels, _ = dataset.load(longest)
        events = [s['observation'] for s in public['steps']]
        model.train()
        model.zero_grad(set_to_none=True)
        with amp(model):
            memory = model(public['context'], events, events[-1]['time'])
            examples, _ = supervision(public, labels, len(events), random.Random(0))
            losses = task_losses(model.reader, memory, examples)
            loss = losses['state'] + losses['history']
        loss.backward()
        modules = ('adapter', 'history_encoder', 'bottleneck', 'reader')
        grads = {name: any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                          for p in getattr(model, name).parameters()) for name in modules}
        if not all(grads.values()) or any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()):
            raise RuntimeError('Trainable/frozen gradient contract failed')
        model.eval()
        with torch.no_grad():
            records = prefix_records(public['context'], events, events[-1]['time'])
            # Compare the same inference path. A gradient-enabled training
            # forward and a no-grad eval forward may use different kernels.
            evaluated = model.encode_records(records)
            reordered = model.encode_records(records[::-1])
            query = examples[0][0]
            original = evaluated.clone()
            before = model.reader(evaluated, query)
            permutation = model.reader(evaluated.flip(1), query)
            zero = model.reader(torch.zeros_like(evaluated), query)
            differences = dict(train_vs_eval_max_abs=float((memory - evaluated).abs().max()),
                train_vs_eval_rms=float((memory - evaluated).square().mean().sqrt()),
                record_permutation_max_abs=float((evaluated - reordered).abs().max()),
                record_permutation_rms=float((evaluated - reordered).square().mean().sqrt()),
                reader_permutation_max_abs=float((before - permutation).abs().max()))
            checks = dict(fp32_memory=memory.dtype == torch.float32,
                fp32_parameters=all(p.dtype == torch.float32 for p in model.parameters()),
                finite=bool(torch.isfinite(loss)), zero_constant=float(zero.std(unbiased=False)) < 1e-6,
                memory_set_invariant=bool(torch.allclose(before, permutation, atol=1e-5, rtol=1e-5)),
                records_set_invariant=bool(torch.allclose(evaluated, reordered, atol=1e-4, rtol=1e-4)),
                read_is_immutable=torch.equal(evaluated, original), no_glm=not hasattr(model, 'llm'))
        report[split] = dict(checks=checks, differences=differences,
                            gradients={k: bool(v) for k, v in grads.items()},
                            peak_gpu_bytes=torch.cuda.max_memory_allocated() if memory.is_cuda else 0)
        if not all(checks.values()):
            report.update(status='failed', failed_split=split)
            write_json(output / 'status.json', report)
            raise RuntimeError('Task-history preflight failed: ' + str(checks))
    report['parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report['status'] = 'completed'
    write_json(output / 'status.json', report)
    return report


def worker(run, stage, deadline, resume=False):
    import torch
    from .cli import require_allocation
    from .training import seed_all
    from .flow_artifacts import (build_teacher, load_student, load_teacher_state, read_checkpoint,
                                 require_flow_target, student_from_teacher)
    from .flow_training import cache_teacher
    from .task_training import train_task_stage
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg, dataset = spec['config'], spec['dataset']
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Worker source/assets changed after initialization')
    seed_all(cfg['seed'])
    output, cache = run / stage, run / 'targets'
    output.mkdir(parents=True, exist_ok=True)
    if stage == 'evaluation':
        from .task_evaluation import stage_matrix
        return stage_matrix(run, dataset, cache, deadline)
    if stage in ('preflight', 'toy', 'teacher', 'cache'):
        model = build_teacher(cfg, torch.device('cuda'), pretrained=False)
        if stage == 'preflight':
            return preflight(model, dataset, output, deadline)
        if stage == 'teacher':
            previous = read_checkpoint(run / 'toy/best.pt', 'toy')
            if not previous.get('quality_gate', {}).get('passed'):
                raise ValueError('Short-history acceptance must pass before real trajectories')
            if not resume:
                load_teacher_state(model, previous['model'])
        if stage == 'cache':
            previous = read_checkpoint(run / 'teacher/best.pt', 'teacher')
            require_flow_target(previous)
            load_teacher_state(model, previous['model'])
            result = cache_teacher(model, previous, dataset, cache, resume=resume, deadline=deadline)
            write_json(output / 'status.json', dict(status=result['status'], target_space_id=result['target_space_id']))
            return result
        return train_task_stage(model, dataset, output, stage, cfg['stage_updates'][stage], deadline, resume=resume)
    teacher = read_checkpoint(run / 'teacher/best.pt', 'teacher')
    require_flow_target(teacher)
    if stage == 'student':
        model = student_from_teacher(teacher, torch.device('cuda'), pretrained=not resume)
    else:
        model, previous = load_student(run / 'student/best.pt', torch.device('cuda'))
        if not previous.get('quality_gate', {}).get('passed') or previous['target_space_id'] != teacher['target_space_id']:
            raise ValueError('Passed ODE transfer gate is required before rollout')
    return train_task_stage(model, dataset, output, stage, cfg['stage_updates'][stage], deadline,
        resume=resume, cache_dir=cache, target_space_id=teacher['target_space_id'],
        teacher_metrics=teacher['final_validation']['summary']['normal'])


def write_report(run, state):
    lines = ['# Task-supervised full-history round', '', f'Status: **{state["status"]}**', '',
             '100 training scenes; 20 validation scenes; no GLM, test-set evaluation or new SGM run.', '',
             '| Stage | Status | GPU hours |', '|---|---|---:|']
    for record in state['stages']:
        duration = record.get('finished', time.time()) - record['started']
        lines.append(f'| {record["name"]} | {record["status"]} | {duration / 3600:.4f} |')
    for name in ('toy', 'teacher', 'student', 'rollout'):
        path = run / name / 'gate.json'
        if path.exists():
            gate = read_json(path)
            lines += ['', f'{name} gate: **{"passed" if gate["passed"] else "failed"}**; see `{name}/gate.json`.']
    if state.get('error'):
        lines += ['', state['error']]
    lines += ['', 'A failed or incomplete gate stops all downstream stages. Missing metrics are not zero scores.']
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run, resume=False, *, stages=STAGES, worker_module='latentworld.task_pipeline',
                 reporter=write_report, export=True, stage_namespace='', stage_minutes=None):
    from .cli import require_allocation, training_deadline
    run = Path(run).resolve()
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Source/assets changed; initialize a new run instead of changing a queued experiment')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Dataset changed after initialization')
    stage_caps = cfg['stage_minutes'] if stage_minutes is None else stage_minutes
    if any(stage not in stage_caps or stage_caps[stage] <= 0 for stage in stages):
        raise ValueError('Missing or invalid operational stage allowance')
    path = run / 'pipeline.json'
    if path.exists() and not resume:
        raise FileExistsError('Existing run requires explicit --resume')
    state = read_json(path) if path.exists() else dict(stages=[])
    allocation = require_allocation()
    ledger = read_json(run / 'budget.json')
    job = allocation['job_id']
    if job in ledger['jobs']:
        raise ValueError('Duplicate launch in this allocation')
    charges = {j: elapsed_job(j) for j in ledger['jobs']}
    charged, round_charged = sum(charges.values()), sum(charges[j] for j in ledger['round_jobs'])
    started = datetime.fromisoformat(re.search(r'\bStartTime=(\S+)', allocation['slurm_details'])[1]).timestamp()
    # training_deadline already reserves 30m; extend to the approved 80m buffer.
    allocation_deadline = training_deadline(allocation) - max(0, cfg['completion_buffer_minutes'] * 60 - 1800)
    end = budget_deadline(started, allocation_deadline, cfg, charged, round_charged)
    if end <= time.time():
        raise TimeoutError('Round/global budget exhausted; automatic resubmission is disabled')
    for record in state['stages']:
        if 'finished' not in record:
            record.update(finished=record['allocation_start'] + charges[record['job_id']], status='interrupted')
    ledger['jobs'].append(job)
    ledger['round_jobs'].append(job)
    ledger.update(active_job=job, charged_prior_gpu_seconds=charged, charged_round_gpu_seconds=round_charged,
                  deadline=end, completion_buffer_seconds=cfg['completion_buffer_minutes'] * 60)
    write_json(run / 'budget.json', ledger)
    state.update(status='running', job_id=job, allocation=allocation)
    state.pop('error', None)
    state.pop('stopped_at', None)
    write_json(path, state)
    try:
        for stage in stages:
            status_file = run / stage / 'status.json'
            previous = read_json(status_file) if status_file.exists() else {}
            if previous.get('status') == 'completed':
                if stage in ('toy', 'teacher', 'student', 'rollout') and not previous.get('gate', {}).get('passed'):
                    raise StageFailure(stage, 'quality_gate_failed', 2)
                continue
            if previous.get('status') == 'quality_gate_failed':
                raise StageFailure(stage, 'quality_gate_failed', 2)
            name = stage_namespace + stage
            used = ledger.get('inherited_stage_seconds', {}).get(name, 0.) + sum(
                max(0, r['finished'] - r['started']) for r in state['stages'] if r['name'] == name)
            deadline = min(end, time.time() + stage_caps[stage] * 60 - used)
            if deadline - time.time() < 30:
                raise StageFailure(stage, 'time_limit', 3)
            command = [str(ROOT / '.venv/bin/python'), '-u', '-m', worker_module,
                       'worker', '--run', str(run), '--stage', stage, '--deadline', str(deadline)]
            if (run / stage / 'checkpoint.pt').exists() or (stage == 'cache' and (run / 'targets/manifest.json').exists()):
                command.append('--resume')
            log_path = run / 'logs' / f'{len(state["stages"]):02d}_{stage}_{job}.log'
            record = dict(name=name, status='running', started=time.time(), deadline=deadline,
                          job_id=job, allocation_start=started, command=command, log=str(log_path))
            state['stages'].append(record)
            write_json(path, state)
            print('LAUNCH', stage, 'log', str(log_path), flush=True)
            with log_path.open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=max(1, deadline - time.time() + 30))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    code = 3
            result = read_json(status_file) if status_file.exists() else {}
            status = result.get('status', 'failed')
            if code and status == 'running':
                status = 'time_limit' if code == 3 else 'failed'
            record.update(finished=time.time(), exit_code=code, status=status)
            write_json(path, state)
            if code or status != 'completed':
                raise StageFailure(stage, status, code)
        if export:
            from .flow_artifacts import export_student
            export_student(run / 'rollout/best.pt', run / 'online.pt')
        state['status'] = 'completed'
    except StageFailure as exc:
        state.update(status=exc.status, stopped_at=exc.stage, error=str(exc))
    except BaseException as exc:
        state.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        state['finished'] = datetime.now().isoformat()
        write_json(path, state)
        elapsed = time.time() - started
        ledger.update(active_elapsed_gpu_seconds=elapsed,
                      remaining_gpu_seconds=remaining_budget(24, charged, elapsed),
                      round_remaining_gpu_seconds=remaining_budget(8, round_charged, elapsed))
        write_json(run / 'budget.json', ledger)
        reporter(run, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/task_history.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(ROOT / 'runs/teacher_native_20260929_133734_seed0'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset, args.parent_run))
        return
    if args.mode == 'worker':
        if args.stage is None or args.deadline is None:
            parser.error('worker requires --stage and --deadline')
        result = worker(args.run, args.stage, args.deadline, args.resume)
    else:
        result = run_pipeline(args.run, args.resume)
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
