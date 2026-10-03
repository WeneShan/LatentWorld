"""Real Direct Current + rule imitation only; failures never launch Flow."""
import argparse
import copy
from pathlib import Path

from . import task_pipeline
from .binding_pipeline import file_id
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest, validate_config
from .state_pipeline import resolve_warm_start

STAGES = ('preflight', 'direct_current', 'rule_imitation')
PARENT = ROOT / 'runs/state_teacher_20260930_194152_seed0'


def validate_direct_config(cfg):
    validate_config(cfg)
    if (cfg.get('diagnostic') != 'real_direct_current' or cfg.get('compressed') is not False
            or cfg.get('teacher_backend') != 'state_history' or cfg.get('train_tasks') != ['current_location']
            or cfg.get('history_weight') != 0 or cfg.get('temporal_pair_weight') != 0
            or cfg.get('text_pool_max_length') != 128 or cfg['reference_dimension'] != 64
            or cfg['train_scenes'] != 100 or cfg['validation_scenes'] != 20
            or cfg['total_gpu_hours'] != 24 or cfg['round_gpu_hours'] != 8
            or set(cfg['stage_minutes']) != set(STAGES)
            or set(cfg['stage_updates']) != set(STAGES[1:])
            or not 0 < cfg['training_fraction'] <= .75):
        raise ValueError('Real-direct diagnosis scope or budget was changed')
    minutes = sum(cfg['stage_minutes'].values())
    if (min(cfg['stage_minutes'].values()) <= 0 or min(cfg['stage_updates'].values()) <= 0
            or cfg['completion_buffer_minutes'] < max(30, .2 * minutes)
            or minutes + cfg['completion_buffer_minutes'] > cfg['allocation_minutes']):
        raise ValueError('Invalid diagnostic stage limits')


def initialize(run, cfg, dataset, parent_run):
    validate_direct_config(cfg)
    parent = Path(parent_run).resolve()
    warm, capability = resolve_warm_start(parent)
    result = task_pipeline.initialize(run, cfg, dataset, parent, stages=STAGES, backend='state_history')
    run = Path(run)
    ledger = read_json(run / 'budget.json')
    if min(ledger['remaining_gpu_seconds'], ledger['round_remaining_gpu_seconds']) < cfg['allocation_minutes'] * 60:
        raise ValueError('Diagnostic allocation exceeds inherited budget')
    ledger['retired_temporal_diagnostic'] = copy.deepcopy(read_json(parent / 'budget.json')['retired_temporal_diagnostic'])
    write_json(run / 'budget.json', ledger)
    spec = read_json(run / 'run.json')
    spec.update(warm_start=str(warm), warm_start_sha256=file_id(warm), compressed=False,
        flow_started=False, scope='real_direct_current_and_rule_imitation_train_val',
        interface_version='public_categories_v1', bottleneck_reference_run=str(PARENT),
        comparison_limitation='Public category serialization and text token limit are also repaired; this is not a compression-only causal comparison.')
    write_json(run / 'run.json', spec)
    write_json(run / 'warm_start_capability.json', capability)
    original = read_json(PARENT / 'teacher/selected_validation.json.gz')
    write_json(run / 'bottleneck_reference.json', dict(run=str(PARENT),
        dataset_id=original['dataset_id'], summary=original['summary'],
        baseline_comparisons=original['baseline_comparisons'], train_metrics_available=False))
    return result


def build_model(cfg, warm, device):
    from .binding_training import read_binding_checkpoint
    from .model import TextEncoder
    from .real_direct_model import RealDirectTeacher
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=cfg['text_pool_max_length'])
    model = RealDirectTeacher(cfg, encoder).to(device)
    model.load_state_dict(read_binding_checkpoint(warm)['model'])
    return model


def preflight(model, dataset, output, deadline):
    import torch
    from .flow_model import task_losses
    from .real_direct_data import audit_dataset, real_query, real_query_records, real_records, rule_targets
    from .v3_metrics import check_deadline, fit_prior
    from .v3_training import LoadedTrajectories
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', compressed=False, flow_started=False, test_accessed=False)
    try:
        train, val = [LoadedTrajectories(dataset, split) for split in ('train', 'val')]
        prior = fit_prior(train)
        write_json(output / 'training_prior.json', prior)
        audit = audit_dataset([train, val], prior, output / 'interface_audit.json')
        texts, longest = set(), {}
        for data in (train, val):
            maximum = -1
            for index in range(len(data)):
                check_deadline(deadline)
                public, _, _ = data.load(index)
                events = [s['observation'] for s in public['steps']]
                records = real_records(public['context'], events, events[-1]['time'])
                texts.update(r['text'] for r in records)
                # The longest reference number bounds the candidate suffix in these houses.
                for p in range(len(events)):
                    texts.add(real_query_records(real_query(public, p))[-1]['text'])
                if len(records) > maximum:
                    maximum, longest[data.split] = len(records), index
            if maximum > model.cfg['max_history_records']:
                raise ValueError('Real evidence exceeds the configured record cap')
            report[data.split] = dict(scenes=len(data), maximum_records=maximum)
        tokenizer = model.adapter.encoder.tokenizer
        ordered = sorted(texts)
        largest = 0
        for start in range(0, len(ordered), 512):
            check_deadline(deadline)
            ids = tokenizer(ordered[start:start+512], padding=False, truncation=False)['input_ids']
            largest = max(largest, max(map(len, ids)))
        if largest > model.cfg['text_pool_max_length']:
            raise ValueError('Text evidence would be truncated: ' + str(largest))
        report['tokenization'] = dict(unique_evidence_and_query_examples=len(ordered), maximum_tokens=largest,
                                      limit=model.cfg['text_pool_max_length'], truncated=False)
        for data in (train, val):
            public, labels, _ = data.load(longest[data.split])
            p = len(public['steps']) - 1
            events = [s['observation'] for s in public['steps'][:p]]
            model.train()
            model.zero_grad(set_to_none=True)
            memory = model(public['context'], events, events[-1]['time'])
            q = real_query(public, p)
            loss = task_losses(model.reader, memory, [(q, tuple(labels['steps'][p]['positive_locations']))])['state']
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite direct preflight loss')
            loss.backward()
            grads = {name: any(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0
                for v in getattr(model, name).parameters()) for name in ('adapter', 'reader', 'fact_time_norm')}
            if not all(grads.values()) or any(v.grad is not None for v in model.bottleneck.parameters()):
                raise RuntimeError('Direct-only gradient contract failed')
            if any(v.grad is not None for m in model.frozen_modules() for v in m.parameters()):
                raise RuntimeError('Frozen text gradients')
            if memory.shape[1] != len(real_records(public['context'], events, events[-1]['time'])):
                raise RuntimeError('Evidence was compressed')
            model.eval()
            with torch.no_grad():
                zero = model.reader(torch.zeros_like(memory), q)
                scores = model.reader(memory, q)
                permuted = model.reader(memory.flip(1), q)
            if zero.std(unbiased=False) > 1e-6 or (scores-permuted).abs().max() > 1e-4:
                raise RuntimeError('Reader null/permutation contract failed')
            report[data.split].update(finite_loss=bool(torch.isfinite(loss)), gradients=grads,
                bottleneck_gradients=False, zero_spread=float(zero.max()-zero.min()),
                memory_permutation_max_delta=float((scores-permuted).abs().max()), records=memory.shape[1])
        # Attach actual aligned GPU logits to the ten already printed public interfaces.
        for sample in audit['samples']:
            check_deadline(deadline)
            data = train if sample['split'] == 'train' else val
            i = next(i for i, entry in enumerate(data.entries) if entry['seed'] == sample['scene'])
            public, _, _ = data.load(i)
            p = sample['prefix']
            events = [s['observation'] for s in public['steps'][:p]]
            q = real_query(public, p)
            from dataclasses import replace
            with torch.no_grad():
                memory = model(public['context'], events, events[-1]['time'] if events else 0)
                scores = model.reader(memory, q).flatten().cpu()
                reverse = model.reader(memory, replace(q, candidates=q.candidates[::-1])).flatten().cpu().flip(0)
            sample['candidate_order_max_delta'] = float((scores-reverse).abs().max())
            if sample['candidate_order_max_delta'] > 1e-4:
                raise RuntimeError('Candidate-aligned logits do not follow candidate references')
            for candidate, score in zip(sample['candidates'], scores.tolist()):
                candidate['warm_logit'] = score
        write_json(output / 'interface_audit.json', audit)
        report.update(status='completed', visible_gpus=torch.cuda.device_count(), gpu=torch.cuda.get_device_name(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    except BaseException as exc:
        report.update(status='time_limit' if isinstance(exc, TimeoutError) else 'failed', error=str(exc))
        raise
    finally:
        write_json(output / 'status.json', report)
    return report


def worker(run, stage, deadline, resume=False):
    import torch
    from .cli import require_allocation
    from .real_direct_training import train_direct
    from .training import seed_all
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_direct_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Queued diagnostic code/assets changed')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Frozen dataset manifest changed')
    if file_id(spec['warm_start']) != spec['warm_start_sha256']:
        raise ValueError('Controlled warm checkpoint changed')
    seed_all(cfg['seed'])  # Both objectives start from identical model/sampler RNG, no weight transfer.
    model = build_model(cfg, spec['warm_start'], torch.device('cuda'))
    if stage == 'preflight':
        return preflight(model, spec['dataset'], run / stage, deadline)
    if stage not in STAGES[1:] or read_json(run / 'preflight/status.json')['status'] != 'completed':
        raise ValueError('Only audited Direct Current and rule imitation are allowed')
    prior = read_json(run / 'preflight/training_prior.json')
    provenance = dict(dataset_id=spec['dataset_id'], sources=spec['sources'], assets=spec['assets'],
        prior_id=digest(prior), warm_start_sha256=spec['warm_start_sha256'], interface_version=spec['interface_version'])
    return train_direct(model, spec['dataset'], run / stage, stage, deadline, provenance, prior, resume)


def write_report(run, state):
    lines = ['# Real Direct Current / Rule Imitation', '', f"状态：{state['status']}", '',
        '无 Bottleneck，仅 current_location；100 train / 20 val。两个目标独立从相同受控 checkpoint 开始。',
        '补齐公开 object/furniture category 字段，文本上限改为 128 并检查无截断。因此不是只改变压缩的因果对照。',
        '未访问 test、未训练 Flow、未运行历史任务或新的 SGM 模型。', '',
        '| Model / split | Queries | Truth Accuracy | NDCG | Rule agreement |', '|---|---:|---:|---:|---:|']
    for objective in STAGES[1:]:
        for split in ('train', 'val'):
            path = run / objective / f'selected_{split}.json.gz'
            if not path.exists():
                continue
            report = read_json(path)
            if report['status'] != 'completed':
                lines.append(f'| {objective}/{split} | incomplete | — | — | — |')
                continue
            m = report['summary']['normal']
            lines.append(f"| {objective}/{split} | {m['state_queries']} | {m['location_accuracy']:.4f} | {m['ndcg']:.4f} | {m['rule_agreement']:.4f} |")
            if objective == 'direct_current':
                for name, baseline in report['baseline_comparisons'].items():
                    lines.append(f"| {name}/{split} | {m['state_queries']} | {baseline['accuracy']:.4f} | {baseline['ndcg']:.4f} | — |")
    reference = run / 'bottleneck_reference.json'
    if reference.exists():
        m = read_json(reference)['summary']['normal']
        lines.append(f"| Archived Bottleneck / val | {m['state_queries']} | {m['location_accuracy']:.4f} | {m['ndcg']:.4f} | — |")
    for objective in STAGES[1:]:
        gate_path = run / objective / 'gate.json'
        if gate_path.exists():
            gate = read_json(gate_path)
            failed = ', '.join(k for k, value in gate['checks'].items() if not value)
            lines += ['', f"{objective} diagnostic gate: {'通过' if gate['passed'] else '未通过'}。"]
            if failed:
                lines.append('未通过项：' + failed)
    lines += ['',
        'Rule agreement 接受规则全部并列最大值；exact agreement 另存 JSON，仍按原候选列表首选。',
        '当前真值验收采用相对基线和 memory intervention；95% 仅用于确定性规则模仿，不要求部分观测的世界真值达到 95%。',
        '候选排列按对齐 logits 验收，并另报 strict top-1、容差并列集合和分数间隔。',
        '诊断 gate 失败仍完成另一个独立实验；任何结果均不自动启动 Flow。']
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/real_direct.json'))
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
            parser.error('Worker requires stage and deadline')
        result = worker(args.run, args.stage, args.deadline, args.resume)
    else:
        result = task_pipeline.run_pipeline(args.run, args.resume, stages=STAGES,
            worker_module='latentworld.real_direct_pipeline', reporter=write_report, export=False, stage_namespace='real_direct/')
    if result['status'] != 'completed':
        raise SystemExit(3)


if __name__ == '__main__':
    main()
