"""Real SGM current/latest Teacher validation; no automatic Flow or benchmark."""
import argparse
import copy
from pathlib import Path

from . import task_pipeline
from .binding_pipeline import file_id
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest, validate_config

STAGES = ('preflight', 'teacher')
PARENT = ROOT / 'runs/temporal_20260930_163441_seed0'


def validate_state_config(cfg):
    validate_config(cfg)
    if (cfg.get('teacher_backend') != 'state_history' or cfg.get('capability_profile') != 'current_latest'
            or cfg.get('temporal_pair_weight') != 0 or cfg.get('temporal_hard_gate') is not False
            or cfg.get('train_tasks') != ['current_location', 'last_seen']
            or cfg['slots'] != 128 or cfg['dimension'] != 512 or cfg['reference_dimension'] != 64
            or cfg['total_gpu_hours'] != 24 or cfg['round_gpu_hours'] != 8
            or cfg['train_scenes'] != 100 or cfg['validation_scenes'] != 20
            or cfg['minimum_location_accuracy'] < .20 or cfg['accuracy_margin'] < .05
            or cfg['latest_threshold'] < .8 or cfg['sanity_permutations'] < 4
            or not 0 < cfg['training_fraction'] <= .75
            or set(cfg['stage_minutes']) != set(STAGES) or set(cfg['stage_updates']) != {'teacher'}):
        raise ValueError('Current/latest mainline must retain its scope, evidence boundary and strict gates')
    minutes = sum(cfg['stage_minutes'].values())
    if (min(cfg['stage_minutes'].values()) <= 0 or cfg['stage_updates']['teacher'] < 1
            or cfg['completion_buffer_minutes'] < max(30, .2 * minutes)
            or minutes + cfg['completion_buffer_minutes'] > cfg['allocation_minutes']):
        raise ValueError('Invalid state-Teacher time limits')


def inherited_current_gate(parent):
    """Do not rewrite the failed temporal gate: derive a separately named capability check."""
    from .binding_metrics import binding_gate
    root = Path(parent) / 'bottleneck_observed_at'
    report = copy.deepcopy(read_json(root / 'selected_validation.json'))
    report['tasks'] = ['current_location', 'last_seen']
    report['cells'] = {k: v for k, v in report['cells'].items() if k == 'current_location' or k.startswith('last_seen/')}
    gate = binding_gate(report, threshold=.95, current_threshold=.98)
    gate['checks'].update(candidate_sanity=read_json(root / 'candidate_sanity.json')['gate']['passed'],
                          latest_fact_change=read_json(root / 'latest_fact_sanity.json')['passed'])
    gate['passed'] = all(gate['checks'].values())
    gate.update(capability_profile='current_latest', scope='controlled_warm_start_only', authorizes_flow=False,
                original_temporal_gate=read_json(root / 'gate.json')['passed'])
    return gate


def resolve_warm_start(parent):
    """A source repair inherits its budget parent without changing the warm target."""
    spec_path = parent / 'run.json'
    spec = read_json(spec_path) if spec_path.exists() else {}
    if spec.get('config', {}).get('teacher_backend') == 'state_history':
        warm = Path(spec['warm_start'])
        if file_id(warm) != spec['warm_start_sha256']:
            raise ValueError('Inherited warm-start bytes have changed')
        capability = read_json(parent / 'warm_start_capability.json')
        if (capability.get('capability_profile') != 'current_latest'
                or capability.get('scope') != 'controlled_warm_start_only'
                or capability.get('authorizes_flow') is not False):
            raise ValueError('Unexpected inherited warm-start qualification')
    else:
        warm = parent / 'bottleneck_observed_at/best.pt'
        capability = inherited_current_gate(parent)
    if not capability['passed']:
        raise ValueError('Compressed warm start lacks the required current/latest capability')
    return warm, capability


def initialize(run, cfg, dataset, parent_run):
    validate_state_config(cfg)
    parent = Path(parent_run).resolve()
    warm, capability = resolve_warm_start(parent)
    result = task_pipeline.initialize(run, cfg, dataset, parent, stages=STAGES, backend='state_history')
    run = Path(run)
    ledger = read_json(run / 'budget.json')
    if min(ledger['remaining_gpu_seconds'], ledger['round_remaining_gpu_seconds']) < cfg['allocation_minutes'] * 60:
        raise ValueError('Requested walltime exceeds the inherited total/round allowance')
    inherited = read_json(parent / 'budget.json')
    retired = inherited.get('retired_temporal_diagnostic', {})
    retired_jobs = list(dict.fromkeys(retired.get('jobs', inherited.get('diagnostic_jobs', []))))
    if any(j not in ledger['jobs'] for j in retired_jobs):
        raise ValueError('Retired diagnostic contains an unaccounted job')
    charges = {j: task_pipeline.elapsed_job(j) for j in retired_jobs}
    ledger['retired_temporal_diagnostic'] = dict(limit_gpu_hours=retired.get('limit_gpu_hours', inherited.get('diagnostic_gpu_hours')),
        jobs=retired_jobs, charged_gpu_seconds=sum(charges.values()), status='deferred',
        note='Current/latest real-trajectory work is charged to the existing 8h round and 24h total; the toy diagnostic allowance is not reset.')
    write_json(run / 'budget.json', ledger)
    spec = read_json(run / 'run.json')
    spec.update(warm_start=str(warm), warm_start_sha256=file_id(warm), capability_profile='current_latest',
                train_tasks=cfg['train_tasks'], auxiliary_tasks=['observed_at', 'observed_location_changed'],
                flow_started=False, scope='real_sgm_teacher_only_train_val')
    write_json(run / 'run.json', spec)
    write_json(run / 'warm_start_capability.json', capability)
    return result


def preflight(model, dataset_dir, output, deadline):
    import random
    import torch
    from .data import Trajectories
    from .flow_model import task_losses
    from .state_data import state_supervision
    from .state_teacher import state_records
    from .v3_metrics import check_deadline
    report = dict(status='running', capability_profile='current_latest', flow_started=False,
                  test_accessed=False, record_census={})
    try:
        for split in ('train', 'val'):
            data = Trajectories(dataset_dir, split)
            lengths = []
            for i in range(len(data)):
                check_deadline(deadline)
                public, labels, _ = data.load(i)
                entry = data.entries[i]
                if digest(public) != entry['observations_hash'] or digest(labels) != entry['world_hash']:
                    raise ValueError('Trajectory bytes no longer match the frozen dataset manifest')
                events = [s['observation'] for s in public['steps']]
                lengths.append(len(state_records(public['context'], events, events[-1]['time'])))
                options = {n['id'] for n in public['context']['nodes'] if n['type'] == 'furniture'}
                if any(not row['positive_locations'] or not set(row['positive_locations']) <= options for row in labels['steps']):
                    raise ValueError('Illegal current-state supervision')
            longest = max(range(len(lengths)), key=lengths.__getitem__)
            report['record_census'][split] = dict(scenes=len(data), minimum=min(lengths), maximum=max(lengths), longest_scene=longest)
            if max(lengths) > model.cfg['max_history_records']:
                raise ValueError('Real history exceeds capacity; silent truncation is forbidden')
            public, labels, _ = data.load(longest)
            events = [s['observation'] for s in public['steps']]
            model.train()
            model.zero_grad(set_to_none=True)
            memory = model(public['context'], events, events[-1]['time'])
            examples, _ = state_supervision(public, labels, len(events), random.Random(0))
            parts = task_losses(model.reader, memory, examples)
            loss = parts['state'] + parts['history']
            loss.backward()
            gradients = {name: any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.abs().sum().item() > 0
                                  for p in getattr(model, name).parameters()) for name in ('adapter', 'bottleneck', 'reader')}
            model.eval()
            with torch.no_grad():
                records = state_records(public['context'], events, events[-1]['time'])
                a = model.encode_records(records)
                b = model.encode_records(records[::-1])
                q = examples[0][0]
                original = a.clone()
                logits, permuted = model.reader(a, q), model.reader(a.flip(1), q)
                zero = model.reader(torch.zeros_like(a), q)
            checks = dict(finite_loss=bool(torch.isfinite(loss)), full_history_shape=list(a.shape) == [1, model.cfg['slots'], model.cfg['dimension']],
                record_set_invariance=bool(torch.allclose(a, b, atol=1e-4, rtol=1e-4)),
                memory_set_invariance=bool(torch.allclose(logits, permuted, atol=1e-5, rtol=1e-5)),
                zero_no_query_path=zero.std(unbiased=False).item() < 1e-6, read_immutable=torch.equal(a, original),
                gradients=all(gradients.values()), frozen_text=not any(p.grad is not None for m in model.frozen_modules() for p in m.parameters()),
                shared_clock_gradient=any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.reader.time_encoder.parameters()),
                no_glm=not hasattr(model, 'llm'))
            report[split] = dict(checks=checks, gradients=gradients, loss=float(loss.detach()),
                                peak_gpu_bytes=torch.cuda.max_memory_allocated())
            if not all(checks.values()):
                raise RuntimeError('Real-trajectory preflight failed: ' + str(checks))
        properties = torch.cuda.get_device_properties(0)
        report.update(status='completed', visible_gpus=torch.cuda.device_count(), gpu=properties.name,
                      gpu_total_bytes=properties.total_memory,
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    except BaseException as exc:
        report.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        write_json(output / 'status.json', report)
    return report


def worker(run, stage, deadline, resume=False):
    import torch
    from .binding_training import read_binding_checkpoint
    from .cli import require_allocation
    from .flow_artifacts import build_teacher
    from .state_training import train_state_teacher
    from .training import seed_all
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_state_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Queued source/assets changed')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Dataset manifest changed')
    if stage == 'teacher' and read_json(run / 'preflight/status.json').get('status') != 'completed':
        raise ValueError('Real-trajectory preflight must pass before training')
    if stage not in STAGES:
        raise ValueError('This pipeline has no Flow or SGM stage')
    if file_id(spec['warm_start']) != spec['warm_start_sha256']:
        raise ValueError('Archived temporal checkpoint changed')
    seed_all(cfg['seed'])
    model = build_teacher(cfg, torch.device('cuda'), pretrained=False)
    warm = read_binding_checkpoint(spec['warm_start'])
    if not warm['compressed']:
        raise ValueError('The mainline requires the compressed warm start')
    model.load_state_dict(warm['model'])
    if stage == 'preflight':
        output = run / stage
        output.mkdir(parents=True, exist_ok=True)
        return preflight(model, spec['dataset'], output, deadline)
    provenance = dict(dataset_id=spec['dataset_id'], asset_identity=spec['assets'], sources=spec['sources'],
                      warm_start_sha256=spec['warm_start_sha256'], warm_start_model_id=warm['model_id'])
    return train_state_teacher(model, spec['dataset'], run / stage, deadline, provenance, resume)


def write_report(run, state):
    lines = ['# 真实 SGM 轨迹：Current/latest Teacher', '', f"状态：{state['status']}", '',
             '100 train / 20 val 场景；未读取 test，未训练 Flow，未重跑 SGM。',
             '记忆仅输入公开静态布局和前缀观测；当前位置标签来自下一步模拟器真值。',
             '主线保留共享 Fourier 时间编码，训练 current_location + last_seen；时间对损失关闭。',
             'observed_at / changed 仅报告，不影响选权重、主线质量门或未来 Flow target 资格。']
    path = run / 'teacher/selected_validation.json.gz'
    if path.exists():
        report = read_json(path)
        lines += ['', '| Memory | Accuracy | NDCG | 已移动对象 Accuracy |', '|---|---:|---:|---:|']
        for name, metrics in report['summary'].items():
            moved = report['moved_objects'].get(name, {})
            pct = lambda v: '—' if v is None else f'{v:.4f}'
            lines.append(f"| {name} | {pct(metrics['location_accuracy'])} | {pct(metrics['ndcg'])} | {pct(moved.get('accuracy'))} |")
        lines += ['', '基线为训练集拟合的类别先验及“最近观察，否则类别先验”；用于验收诊断，不是额外训练方法。']
        for name, value in report['baseline_comparisons'].items():
            lines.append(f"- {name}: Accuracy={value['accuracy']:.4f}; NDCG={value['ndcg']:.4f}")
    path = run / 'teacher/gate.json'
    if path.exists():
        gate = read_json(path)
        lines += ['', f"Current/latest gate：{'通过' if gate['passed'] else '未通过'}。"]
        failed = [k for k, value in gate['checks'].items() if not value]
        if failed:
            lines.append('未通过项：' + ', '.join(failed))
    lines += ['', '本轮结束于 Teacher-only 评估；即使通过，也不会自动启动 Student。']
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run, resume=False):
    return task_pipeline.run_pipeline(run, resume, stages=STAGES, worker_module='latentworld.state_pipeline',
                                      reporter=write_report, export=False, stage_namespace='state/')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/state_teacher.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(PARENT))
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
