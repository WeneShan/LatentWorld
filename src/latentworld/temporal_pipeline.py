"""Locate and repair past-time retrieval before compression, changed or Flow."""
import argparse
from pathlib import Path

from . import binding_pipeline as binding
from .common import ROOT, digest, read_json, write_json

STAGES = ('preflight', 'direct_observed_at_probe', 'direct_observed_at',
          'bottleneck_observed_at', 'temporal_changed')
TASKS = {stage: ('current_location', 'last_seen', 'observed_at')
         + (('observed_location_changed',) if stage == 'temporal_changed' else ()) for stage in STAGES[1:]}
PARENT = ROOT / 'runs/binding_rename_20260930_143917_seed0'


def validate_temporal_config(cfg):
    if (cfg.get('method') != 'temporal_binding' or cfg['toy_episodes'] != 64
            or cfg['slots'] != 128 or cfg['dimension'] != 512 or cfg['reference_dimension'] != 64
            or cfg['total_gpu_hours'] != 24 or cfg['round_gpu_hours'] != 8
            or not 0 < cfg['diagnostic_gpu_hours'] <= 4):
        raise ValueError('Keep the existing 64 episodes, capacity, references and inherited budgets')
    if (not cfg.get('rename_augmentation') or not cfg.get('temporal_supervision')
            or not cfg.get('temporal_acceptance') or cfg.get('evaluate_length_probes') is not False
            or cfg['binding_threshold'] < .95 or cfg['temporal_threshold'] < .95
            or cfg['current_threshold'] < .98 or cfg['candidate_consistency_threshold'] < .99
            or cfg['renamed_threshold'] < .95 or cfg['moved_renamed_threshold'] < .95
            or not 0 <= cfg['maximum_task_regression'] <= .02
            or min(cfg['pair_weight'], cfg['temporal_pair_weight'], cfg['rank_weight']) <= 0
            or cfg['time_features'] < 4 or cfg['time_features'] % 2):
        raise ValueError('Temporal repair requires shared time coordinates, balanced pairs and strict gates')
    minutes = cfg['stage_minutes']
    total = sum(minutes.values()) + cfg['completion_buffer_minutes']
    if (set(minutes) != set(STAGES) or set(cfg['stage_updates']) != set(TASKS)
            or min(minutes.values()) <= 0 or min(cfg['stage_updates'].values()) <= 0
            or total > cfg['allocation_minutes'] or cfg['allocation_minutes'] > cfg['diagnostic_gpu_hours'] * 60
            or cfg['completion_buffer_minutes'] < max(30, .2 * sum(minutes.values()))):
        raise ValueError('Invalid temporal stage limits or insufficient completion buffer')


def initialize(run, cfg, parent_run):
    from .task_curriculum import ShortHistoryBank
    from .temporal_metrics import temporal_breakdown
    parent = Path(parent_run).resolve()
    checkpoint = parent / 'observed_at/best.pt'
    validation = parent / 'observed_at/selected_validation.json'
    if not checkpoint.exists() or not validation.exists():
        raise ValueError('An archived compressed observed_at result is required for comparison')
    archived = temporal_breakdown(read_json(validation), ShortHistoryBank(cfg['seed'], cfg['toy_episodes']))
    result = binding.initialize(run, cfg, parent, validator=validate_temporal_config)
    run = Path(run)
    ledger = read_json(run / 'budget.json')
    if min(ledger['diagnostic_remaining_gpu_seconds'], ledger['round_remaining_gpu_seconds'],
           ledger['remaining_gpu_seconds']) < cfg['allocation_minutes'] * 60:
        raise ValueError('Requested allocation exceeds the inherited remaining budget')
    spec = read_json(run / 'run.json')
    spec.update(archived_compressed_teacher=str(checkpoint), archived_compressed_id=binding.file_id(checkpoint),
                archived_compressed_validation=str(validation), archived_compressed_validation_id=binding.file_id(validation),
                stage_order=list(STAGES), compression_requires='direct_observed_at',
                flow_policy='Never from controlled diagnostic checkpoints; real-trajectory Teacher gates are still required')
    write_json(run / 'run.json', spec)
    write_json(run / 'archived_temporal.json', archived)
    return result


def require_stage(run, stage):
    value = read_json(Path(run) / stage / 'status.json')
    if value.get('status') != 'completed':
        raise ValueError('Temporal stage is incomplete: ' + stage)
    if stage == 'direct_observed_at_probe':
        # A measured old-recipe failure may enter repair, never compression directly.
        if value.get('diagnostic_complete') is not True or value.get('authorizes_compression') is not False:
            raise ValueError('Old-recipe probe has no complete diagnostic: ' + stage)
    elif stage != 'preflight' and not value.get('gate', {}).get('passed'):
        raise ValueError('Temporal stage failed its quality gate: ' + stage)
    return value


def previous_checkpoint(run, stage):
    from .binding_training import read_binding_checkpoint
    if stage not in TASKS:
        raise ValueError('Unknown temporal training stage')
    for required in STAGES[:STAGES.index(stage)]:
        require_stage(run, required)
    if stage == 'direct_observed_at_probe':
        return None
    prior = STAGES[STAGES.index(stage) - 1]
    saved = read_binding_checkpoint(Path(run) / prior / 'best.pt')
    if prior != 'direct_observed_at_probe' and not saved.get('quality_gate', {}).get('passed'):
        raise ValueError('Selected temporal checkpoint did not pass its gate')
    return saved


def finish_probe(output, result):
    """Separate diagnostic completion from task success; no timeout/crash bypass."""
    if result['status'] in ('completed', 'quality_gate_failed'):
        result = dict(result, status='completed', diagnostic_complete=True,
                      task_gate_passed=result['gate']['passed'], authorizes_compression=False)
        write_json(Path(output) / 'status.json', result)
    return result


def worker(run, stage, deadline, resume=False):
    import torch
    from .binding_model import BindingTeacher
    from .binding_training import read_binding_checkpoint, train_binding
    from .cli import require_allocation
    from .model import TextEncoder
    from .task_curriculum import ShortHistoryBank
    from .temporal_model import TemporalTeacher, load_temporal_warm_start
    from .training import seed_all
    allocation = require_allocation()
    spec = binding.check_provenance(run)
    validate_temporal_config(spec['config'])
    if stage not in STAGES:
        raise ValueError('Unknown temporal stage')
    cfg, run = dict(spec['config']), Path(run)
    if stage == 'direct_observed_at_probe':
        cfg['temporal_supervision'] = False  # Old representation and old training loss, strict NEW evaluation.
    seed_all(cfg['seed'])
    bank = ShortHistoryBank(cfg['seed'], cfg['toy_episodes'])
    if digest(bank.manifest()) != spec['curriculum_id']:
        raise ValueError('The controlled episodes changed')
    previous = None if stage == 'preflight' else previous_checkpoint(run, stage)
    encoder = TextEncoder(torch.device('cuda'), cfg['text_encoder_path'])
    cls = BindingTeacher if stage == 'direct_observed_at_probe' else TemporalTeacher
    model = cls(cfg, encoder, compressed=stage in ('bottleneck_observed_at', 'temporal_changed')).to('cuda')
    output = run / stage
    if stage == 'preflight':
        output.mkdir(parents=True, exist_ok=True)
        result = binding.preflight(model, bank, spec, output, deadline)
        properties = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        result['device'] = dict(job_id=allocation['job_id'], visible_gpus=torch.cuda.device_count(),
                              name=properties.name, total_bytes=total_bytes, free_bytes=free_bytes,
                              torch_version=torch.__version__)
        checks = result['checks']
        checks['shared_clock_gradient'] = any(p.grad is not None and torch.isfinite(p.grad).all().item()
            and p.grad.abs().sum().item() > 0 for p in model.reader.time_encoder.parameters())
        result.update(status='completed' if all(checks.values()) else 'failed', shared_clock=True)
        write_json(output / 'status.json', result)
        return result
    origin, initialized = previous, []
    if origin is None:
        if binding.file_id(spec['archived_teacher']) != spec['archived_teacher_id']:
            raise ValueError('Archived direct-current warm start changed')
        origin = read_binding_checkpoint(spec['archived_teacher'])
        if origin['compressed'] or not origin.get('quality_gate', {}).get('passed'):
            raise ValueError('Old-recipe probe requires a passed direct-current checkpoint')
        model.load_state_dict(origin['model'])
    else:
        initialized = load_temporal_warm_start(model, origin)
    provenance = dict(curriculum_id=spec['curriculum_id'], sources=spec['sources'], assets=spec['assets'],
                      origin_model_id=origin['model_id'], new_parameters=initialized,
                      representation='old_fact_features' if stage == 'direct_observed_at_probe' else 'shared_fourier_time')
    previous_temporal = (origin.get('temporal') or {}).get('cells') if origin.get('quality_gate', {}).get('passed') else None
    result = train_binding(model, bank, output, stage, deadline, provenance,
                           previous_cells=origin['selected_validation']['cells'], resume=resume,
                           tasks=TASKS[stage], previous_temporal=previous_temporal)
    return finish_probe(output, result) if stage == 'direct_observed_at_probe' else result


def write_report(run, state):
    lines = ['# 时间寻址诊断', '', f"状态：{state['status']}；停止阶段：{state.get('stopped_at', '无')}", '',
             '固定原 64 条受控训练 episode；128×512 slots。以下不是测试集泛化或 SGM benchmark 结果。', '',
             '| 阶段 | 状态 | Current | Last seen known/unknown | 早期时刻 | 最近时刻 | 已见对象缺席时刻 | 从未见过 | 时间对同时正确 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    def pct(value):
        return '—' if value is None else f'{value:.2%}'
    for stage in STAGES[1:]:
        path = run / stage / 'status.json'
        value = read_json(path) if path.exists() else {'status': 'not_started'}
        path = run / stage / 'selected_validation.json'
        cells = read_json(path).get('cells', {}) if path.exists() else {}
        path = run / stage / 'temporal.json'
        temporal = read_json(path) if path.exists() else {}
        tc = temporal.get('cells', {})
        status = value['status']
        if stage == 'direct_observed_at_probe' and value.get('diagnostic_complete'):
            status += ' / task ' + ('pass' if value['task_gate_passed'] else 'fail')
        scores = [cells.get('current_location'), tc.get('known_earlier_time'), tc.get('known_latest_time'),
                  tc.get('unknown_time_for_seen_object'), tc.get('object_never_seen'), tc.get('temporal_pair')]
        last_seen = '/'.join(pct(cells.get('last_seen/' + k)) for k in ('known', 'unknown'))
        lines.append(f'| {stage} | {status} | {pct(scores[0])} | {last_seen} | ' +
                     ' | '.join(map(pct, scores[1:])) + ' |')
    lines += ['', '旧配方 direct probe 只去除 Bottleneck，保留原特征和损失。其已完成的失败可进入 direct 修复，不能授权压缩。',
              'direct 修复共享 observation/query Fourier 时间编码，并在同一记忆上联合监督旧/新时刻；已知/未知平衡。',
              '所有时间分组、时间对及 24 种 ID 重命名后的时间检索均要求 ≥95%；保留 current ≥98%、候选排列一致性 ≥99% 等原检查。',
              '只有 repaired direct 通过才能训练 Bottleneck；压缩后通过才训练 changed。全程不启动 Flow。',
              '旧 compressed checkpoint 的早期时刻结果见 archived_temporal.json。历史训练路径不同，单次得分差不能证明旧事实已被不可逆抹除。',
              '受控验收通过仍需真实轨迹 Teacher 验收，才可作为 Flow target。']
    for stage in TASKS:
        path = run / stage / 'temporal_renaming.json.gz'
        if path.exists():
            report = read_json(path)
            lines += ['', f"{stage}：全 24 种 ID 重命名，{report['queries']}/{report['expected_queries']} 个历史问题；" +
                      '；'.join(k + '=' + pct(v) for k, v in report['cells'].items()) + '。']
        path = run / stage / 'gate.json'
        if path.exists():
            failed = [k for k, v in read_json(path)['checks'].items() if not v]
            if failed:
                lines += ['', stage + ' 未通过：' + ', '.join(failed)]
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run, resume=False):
    return binding.run_pipeline(run, resume, stages=STAGES, worker_module='latentworld.temporal_pipeline',
                                check_stage=require_stage, reporter=write_report, stage_namespace='temporal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/binding_temporal.json'))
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
