"""Bounded, fail-closed binding diagnosis on the unchanged 64-episode bank."""
import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import tarfile
import time

from .binding_data import STAGE_TASKS, TRAIN_STAGES
from .common import ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest
from .task_pipeline import budget_deadline, inherited_round
from .v3_pipeline import StageFailure, elapsed_job, remaining_budget

STAGES = ('preflight', *STAGE_TASKS)
PARENT = ROOT / 'runs/task_history_20260929_231647_preflightfix_seed0'


def validate_binding_config(cfg):
    if (cfg.get('method') != 'binding_diagnostic' or cfg['toy_episodes'] != 64
            or cfg['slots'] != 128 or cfg['dimension'] != 512
            or cfg['total_gpu_hours'] != 24 or cfg['round_gpu_hours'] != 8
            or cfg['diagnostic_gpu_hours'] > 4):
        raise ValueError('Binding diagnosis must retain the approved dataset/capacity/budgets')
    if cfg['binding_threshold'] < .95 or not 0 <= cfg['maximum_task_regression'] <= .02:
        raise ValueError('Binding gates cannot be relaxed')
    if cfg.get('rename_augmentation') and (cfg.get('reference_dimension') != 64
            or cfg.get('current_threshold', 0) < .98 or cfg.get('candidate_consistency_threshold', 0) < .99
            or cfg.get('renamed_threshold', 0) < .95 or cfg.get('moved_renamed_threshold', 0) < .95
            or cfg.get('pair_weight', 0) <= 0):
        raise ValueError('Renaming diagnosis must retain ID encoding and strict new gates')
    minutes = cfg['stage_minutes']
    if (set(minutes) != set(STAGES) or set(cfg['stage_updates']) != set(TRAIN_STAGES)
            or any(m <= 0 for m in minutes.values())
            or sum(minutes.values()) + cfg['completion_buffer_minutes'] > cfg['diagnostic_gpu_hours'] * 60
            or cfg['completion_buffer_minutes'] < max(30, .2 * sum(minutes.values()))):
        raise ValueError('Invalid stage limits or insufficient completion buffer')


def file_id(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def binding_assets():
    # Frozen T5 only. No GLM or ELF weights are instantiated by this pipeline.
    return asset_identity({'teacher_backend': 'task_history'})


def initialize(run, cfg, parent_run, validator=validate_binding_config):
    from .task_curriculum import ShortHistoryBank
    validator(cfg)
    parent = Path(parent_run).resolve()
    manifest = ShortHistoryBank(cfg['seed'], cfg['toy_episodes']).manifest()
    parent_curriculum = parent / 'curriculum.json' if (parent / 'curriculum.json').exists() else parent / 'toy/curriculum.json'
    if digest(manifest) != digest(read_json(parent_curriculum)):
        raise ValueError('The controlled episodes changed; do not enlarge or replace the bank')
    archive = parent / 'direct_current/best.pt' if parent_curriculum.parent == parent else parent / 'toy/best.pt'
    archive_type = 'binding' if parent_curriculum.parent == parent else 'task_history'
    if not archive.exists() and (parent / 'run.json').exists():
        inherited = read_json(parent / 'run.json')
        archive = Path(inherited['archived_teacher'])
        archive_type = inherited.get('archived_teacher_type', 'task_history')
    if cfg.get('rename_augmentation') and archive_type != 'binding':
        raise ValueError('Renaming repair requires the previous direct-reader checkpoint')
    budget = read_json(parent / 'budget.json')
    if budget['limit_gpu_hours'] != 24:
        raise ValueError('Parent budget differs from the approved budget')
    jobs = list(dict.fromkeys(budget['jobs']))
    charges = {job: elapsed_job(job) for job in jobs}
    round_jobs, stage_seconds = inherited_round(parent, budget, charges)
    charged, round_charged = sum(charges.values()), sum(charges[j] for j in round_jobs)
    diagnostic_jobs = list(dict.fromkeys(budget.get('diagnostic_jobs', [])))
    if any(j not in charges for j in diagnostic_jobs):
        raise ValueError('Missing inherited diagnostic job charge')
    diagnostic_charged = sum(charges[j] for j in diagnostic_jobs)
    required = remaining_budget(cfg['diagnostic_gpu_hours'], diagnostic_charged)
    if required <= cfg['completion_buffer_minutes'] * 60:
        raise ValueError('Inherited diagnostic budget exhausted')
    if min(remaining_budget(24, charged), remaining_budget(8, round_charged)) < required:
        raise ValueError('Insufficient inherited budget for this bounded diagnostic')
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    spec = dict(config=cfg, parent_run=str(parent), curriculum_id=digest(manifest),
        archived_teacher=str(archive), archived_teacher_id=file_id(archive), archived_teacher_type=archive_type,
        sources=source_manifest(), assets=binding_assets(), created=datetime.now().isoformat(),
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        scope='controlled_training_only_not_benchmark', authorizes_flow=False)
    write_json(run / 'run.json', spec)
    write_json(run / 'config.json', cfg)
    write_json(run / 'curriculum.json', manifest)
    write_json(run / 'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8,
        diagnostic_gpu_hours=cfg['diagnostic_gpu_hours'], jobs=jobs, round_jobs=round_jobs, diagnostic_jobs=diagnostic_jobs,
        charged_diagnostic_gpu_seconds=diagnostic_charged, diagnostic_remaining_gpu_seconds=required,
        inherited_stage_seconds=stage_seconds, charged_prior_gpu_seconds=charged,
        charged_round_gpu_seconds=round_charged, remaining_gpu_seconds=remaining_budget(24, charged),
        round_remaining_gpu_seconds=remaining_budget(8, round_charged)))
    with tarfile.open(run / 'source_snapshot.tar.gz', 'w:gz') as archive:
        for name in sorted(spec['sources']):
            archive.add(ROOT / name, arcname=name)
    for name in ('logs', 'slurm'):
        (run / name).mkdir()
    return dict(status='initialized', run=str(run), charged_gpu_hours=charged / 3600,
                remaining_round_gpu_hours=remaining_budget(8, round_charged) / 3600)


def check_provenance(run):
    spec = read_json(Path(run) / 'run.json')
    if source_manifest() != spec['sources'] or binding_assets() != spec['assets']:
        raise ValueError('Source/assets changed; queued experiments must retain their snapshot')
    if digest(read_json(Path(run) / 'curriculum.json')) != spec['curriculum_id']:
        raise ValueError('Controlled bank changed after initialization')
    return spec


def require_stage(run, stage):
    value = read_json(Path(run) / stage / 'status.json')
    if value.get('status') != 'completed' or (stage != 'preflight' and not value.get('gate', {}).get('passed')):
        raise ValueError('The previous binding stage did not pass: ' + stage)
    return value


def previous_checkpoint(run, stage):
    """The CLI worker cannot bypass an earlier failed/incomplete gate."""
    from .binding_training import read_binding_checkpoint
    require_stage(run, 'preflight')
    if stage == 'direct_current':
        return None
    for required in STAGES[1:STAGES.index(stage)]:
        require_stage(run, required)
    prior = 'direct_current' if stage in ('direct_sanity', 'bottleneck_current') else TRAIN_STAGES[TRAIN_STAGES.index(stage) - 1]
    saved = read_binding_checkpoint(Path(run) / prior / 'best.pt')
    if not saved.get('quality_gate', {}).get('passed'):
        raise ValueError('Selected checkpoint failed its binding gate')
    return saved


def preflight(model, bank, spec, output, deadline):
    import torch
    from dataclasses import replace
    from .binding_model import fact_records
    from .binding_metrics import candidate_sanity
    from .flow_artifacts import read_checkpoint
    from .flow_model import task_losses
    from .task_teacher import TaskHistoryTeacher
    from .v3_metrics import check_deadline
    report = dict(status='running', scope='controlled_training_only', authorizes_flow=False)
    try:
        item = next(i for i in bank.items if len(i['events']) == 1)
        q, y = next(x for x in item['examples'] if x[0].kind == 'current_location')
        model.train()
        memory = model(item['context'], item['events'], item['time'])
        parts = task_losses(model.reader, memory, [(q, y)])
        parts['state'].backward()
        gradients = {name: any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                    and float(p.grad.abs().sum()) > 0 for p in getattr(model, name).parameters())
                    for name in ('adapter', 'reader', 'bottleneck')}
        model.eval()
        with torch.no_grad():
            direct = model(item['context'], item['events'], item['time'])
            before = direct.clone()
            logits = model.reader(direct, q)
            zero = model.reader(torch.zeros_like(direct), q)
            reordered = model.reader(direct, replace(q, candidates=q.candidates[::-1])).flip(-1)
            full = next(i for i in bank.items if len(i['events']) == 4)
            facts = fact_records(full['context'], full['events'], full['time'])
            a = model.encode_records(facts)
            b = model.encode_records(facts[::-1])
            query = next(x[0] for x in full['examples'] if x[0].kind == 'current_location')
            direct_delta = float((model.reader(a, query) - model.reader(b, query)).abs().max())
            model.set_compression(True)
            compressed = model.encode_records(facts)
            compressed_reordered = model.encode_records(facts[::-1])
            compressed_delta = float((compressed - compressed_reordered).abs().max())
            model.set_compression(False)
        checks = dict(single_fact_candidates_distinguishable=float(logits.std(unbiased=False)) > 1e-8,
            zero_has_no_query_path=float(zero.std(unbiased=False)) < 1e-6,
            candidate_order_invariant=float((logits - reordered).abs().max()) < 1e-5,
            direct_set_invariant=direct_delta < 1e-5, compressed_set_invariant=compressed_delta < 1e-4,
            memory_shape=list(compressed.shape) == [1, model.cfg['slots'], model.cfg['dimension']],
            read_immutable=torch.equal(direct, before), finite_loss=bool(torch.isfinite(parts['state'])),
            adapter_gradient=gradients['adapter'], reader_gradient=gradients['reader'],
            bottleneck_unused=not gradients['bottleneck'],
            frozen_text=not any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()),
            no_glm=not hasattr(model, 'llm'))
        report.update(checks=checks, differences=dict(single_fact_candidate_std=float(logits.std(unbiased=False)),
                      direct_set_max_abs=direct_delta, compressed_set_max_abs=compressed_delta),
                      parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        if not all(checks.values()):
            raise RuntimeError('Binding preflight failed: ' + str(checks))
        check_deadline(deadline)
        if file_id(spec['archived_teacher']) != spec['archived_teacher_id']:
            raise ValueError('Archived diagnostic checkpoint changed')
        if spec.get('archived_teacher_type') == 'binding':
            from .binding_model import BindingTeacher
            from .binding_training import read_binding_checkpoint
            saved = read_binding_checkpoint(spec['archived_teacher'])
            old = BindingTeacher(saved['config'], model.adapter.encoder, compressed=False)
        else:
            saved = read_checkpoint(spec['archived_teacher'], 'toy')
            old = TaskHistoryTeacher(saved['config'], model.adapter.encoder)
        old = old.to(next(model.parameters()).device)
        old.load_state_dict(saved['model'])
        old.requires_grad_(False).eval()
        sanity = candidate_sanity(old, bank, output / 'archived_candidate_sanity.json', deadline)
        report['archived_candidate_sanity'] = sanity['summary']
        report['archived_gate_is_informational'] = True
        if sanity['status'] != 'completed':
            raise TimeoutError('Archived candidate diagnosis incomplete')
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        write_json(output / 'status.json', report)
    return report


def worker(run, stage, deadline, resume=False):
    import torch
    from .binding_metrics import candidate_sanity
    from .binding_model import BindingTeacher
    from .binding_training import read_binding_checkpoint, train_binding
    from .cli import require_allocation
    from .model import TextEncoder
    from .task_curriculum import ShortHistoryBank
    from .training import seed_all
    require_allocation()
    spec = check_provenance(run)
    cfg, run = spec['config'], Path(run)
    seed_all(cfg['seed'])
    bank = ShortHistoryBank(cfg['seed'], cfg['toy_episodes'])
    if digest(bank.manifest()) != spec['curriculum_id']:
        raise ValueError('Runtime bank differs from the frozen curriculum')
    previous = None if stage == 'preflight' else previous_checkpoint(run, stage)
    encoder = TextEncoder(torch.device('cuda'), cfg['text_encoder_path'])
    model = BindingTeacher(cfg, encoder, compressed=stage in TRAIN_STAGES[1:]).to('cuda')
    warm = None
    if stage == 'direct_current' and cfg.get('rename_augmentation'):
        if file_id(spec['archived_teacher']) != spec['archived_teacher_id']:
            raise ValueError('Warm-start checkpoint changed')
        warm = read_binding_checkpoint(spec['archived_teacher'])
        if warm['compressed']:
            raise ValueError('Direct-reader repair cannot start from a compressed model')
        model.load_state_dict(warm['model'])
    if previous is not None:
        model.load_state_dict(previous['model'])
    output = run / stage
    if stage == 'preflight':
        output.mkdir(parents=True, exist_ok=True)
        return preflight(model, bank, spec, output, deadline)
    if stage == 'direct_sanity':
        output.mkdir(parents=True, exist_ok=True)
        sanity = candidate_sanity(model, bank, output / 'candidate_sanity.json', deadline,
                                  limits=cfg if cfg.get('rename_augmentation') else None)
        result = dict(status=('completed' if sanity['gate']['passed'] else 'quality_gate_failed')
                      if sanity['status'] == 'completed' else sanity['status'],
                      gate=sanity['gate'], summary=sanity['summary'], authorizes_flow=False)
        write_json(output / 'status.json', result)
        return result
    provenance = dict(curriculum_id=spec['curriculum_id'], sources=spec['sources'], assets=spec['assets'],
                      previous_model_id=previous['model_id'] if previous else None,
                      warm_start_model_id=warm['model_id'] if warm else None)
    origin = previous or warm
    cells = origin['selected_validation']['cells'] if origin else None
    return train_binding(model, bank, output, stage, deadline, provenance, cells, resume)


def write_report(run, state):
    lines = ['# 受控事实绑定诊断', '', f"状态：{state['status']}；停止阶段：{state.get('stopped_at', '无')}", '',
             '固定使用原 64 条训练 episode；以下为受控训练集验收结果，不是泛化或 SGM benchmark 结果。', '',
             '| 阶段 | 状态 | 最佳检查点各任务准确率 |', '|---|---|---|']
    for stage in STAGES:
        path = run / stage / 'status.json'
        value = read_json(path) if path.exists() else {'status': 'not_started'}
        path = run / stage / 'selected_validation.json'
        metrics = read_json(path).get('cells', {}) if path.exists() else {}
        cells = '; '.join(f'{k}: {v:.2%}' for k, v in metrics.items() if v is not None) or '—'
        lines.append(f"| {stage} | {value['status']} | {cells} |")
    lines += ['', '候选顺序与 ID 检查包含全部 24 种排列，并同步重映射监督标签。',
              '阶段门失败或评估不完整即停止。本轮不训练 Flow，不扩大场景，不加载 GLM。',
              '瓶颈插入后会重新训练；初始随机瓶颈造成的下降本身不构成失败结论。']
    for stage in TRAIN_STAGES:
        path = run / stage / 'candidate_sanity.json'
        if not path.exists():
            continue
        sanity = read_json(path)
        lines += ['', '## ' + stage + '：位置重命名', '', '| 分组（允许重叠） | 数量 | 准确率 |', '|---|---:|---:|']
        for kind, value in sanity.get('categories', {}).items():
            score = '无此类原始样本' if value['accuracy'] is None else f"{value['accuracy']:.2%}"
            lines.append(f"| {kind} | {value['count']} | {score} |")
        path = run / stage / 'latest_fact_sanity.json'
        if path.exists():
            facts = read_json(path)
            score = '不完整' if facts['accuracy'] is None else f"{facts['accuracy']:.2%}"
            lines += ['', f"仅修改最新事实的成对正确率：{score}；覆盖 {facts['pairs']}/{facts['expected_pairs']} 对。"]
        path = run / stage / 'temporal_probes.json'
        if path.exists():
            probes = read_json(path)
            score = probes['summary']['accuracy']
            lines += ['', '移动两次为独立派生诊断，未参与训练、选权重或质量门：' +
                      (f'{score:.2%}' if score is not None else '不完整') + '。']
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run, resume=False, *, stages=STAGES, worker_module='latentworld.binding_pipeline',
                 check_stage=require_stage, reporter=write_report, stage_namespace='binding'):
    from .cli import require_allocation, training_deadline
    run = Path(run).resolve()
    spec = check_provenance(run)
    cfg = spec['config']
    path = run / 'pipeline.json'
    if path.exists() and not resume:
        raise FileExistsError('Existing run requires explicit --resume')
    state = read_json(path) if path.exists() else dict(stages=[])
    allocation = require_allocation()
    job = allocation['job_id']
    ledger = read_json(run / 'budget.json')
    if job in ledger['jobs']:
        raise ValueError('Duplicate launch in this allocation')
    charges = {j: elapsed_job(j) for j in ledger['jobs']}
    charged = sum(charges.values())
    round_charged = sum(charges[j] for j in ledger['round_jobs'])
    diagnostic_charged = sum(charges[j] for j in ledger['diagnostic_jobs'])
    started = datetime.fromisoformat(re.search(r'\bStartTime=(\S+)', allocation['slurm_details'])[1]).timestamp()
    buffer = cfg['completion_buffer_minutes'] * 60
    allocation_deadline = training_deadline(allocation) - max(0, buffer - 1800)
    end = min(budget_deadline(started, allocation_deadline, cfg, charged, round_charged),
              started + remaining_budget(cfg['diagnostic_gpu_hours'], diagnostic_charged) - buffer)
    if end <= time.time():
        raise TimeoutError('Diagnostic/round/global budget exhausted; no automatic resubmission')
    for record in state['stages']:
        if 'finished' not in record:
            record.update(finished=record['allocation_start'] + charges[record['job_id']], status='interrupted')
    for key in ('jobs', 'round_jobs', 'diagnostic_jobs'):
        ledger[key].append(job)
    ledger.update(active_job=job, charged_prior_gpu_seconds=charged, charged_round_gpu_seconds=round_charged,
                  charged_diagnostic_gpu_seconds=diagnostic_charged, deadline=end, completion_buffer_seconds=buffer)
    write_json(run / 'budget.json', ledger)
    state.update(status='running', job_id=job, allocation=allocation, authorizes_flow=False)
    state.pop('error', None)
    state.pop('stopped_at', None)
    write_json(path, state)
    try:
        for stage in stages:
            status_file = run / stage / 'status.json'
            previous = read_json(status_file) if status_file.exists() else {}
            if previous.get('status') == 'completed':
                check_stage(run, stage)
                continue
            if previous.get('status') == 'quality_gate_failed':
                raise StageFailure(stage, 'quality_gate_failed', 2)
            name = stage_namespace + '/' + stage
            used = sum(max(0, r['finished'] - r['started']) for r in state['stages'] if r['name'] == name)
            deadline = min(end, time.time() + cfg['stage_minutes'][stage] * 60 - used)
            if deadline - time.time() < 30:
                raise StageFailure(stage, 'time_limit', 3)
            command = [str(ROOT / '.venv/bin/python'), '-u', '-m', worker_module,
                       'worker', '--run', str(run), '--stage', stage, '--deadline', str(deadline)]
            if (run / stage / 'checkpoint.pt').exists():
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
            round_remaining_gpu_seconds=remaining_budget(8, round_charged, elapsed),
            diagnostic_remaining_gpu_seconds=remaining_budget(cfg['diagnostic_gpu_hours'], diagnostic_charged, elapsed))
        write_json(run / 'budget.json', ledger)
        reporter(run, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/binding_diagnostic.json'))
    parser.add_argument('--parent-run', default=str(PARENT))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.parent_run))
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
