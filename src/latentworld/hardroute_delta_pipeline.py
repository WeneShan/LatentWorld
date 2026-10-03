"""Hard-routing Direct Reader delta ladder.

Phase A showed that prefix hard routing fixes the prior branch but not the
observed branch.  This pipeline therefore starts from the successful
p4_layout pointer and restores the actual P4 components in order:
FeatureProjector-shaped adapter, FactReader, TemporalReader, and final
readout.  It is rule-imitation only and stops at the first failed gate.
"""

import argparse
import random
from pathlib import Path

from . import task_pipeline
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest
from .reference_data import ReferenceCorpus, mapping_audit
from .reader_delta_pipeline import _train, final_eval
from .hardroute_delta_training import train_actual, evaluate_actual, tiny_indices
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = tuple(f'd{family}_{kind}' for family in range(5)
               for kind in ('tiny', 'full'))


def validate_config(cfg):
    required = {'diagnostic', 'teacher_backend', 'train_scenes', 'validation_scenes',
                'test_access', 'bottleneck', 'flow', 'loss', 'reference_dim',
                'object_dim', 'category_dim', 'semantic_dim', 'legacy_dim',
                'comparison_dim', 'tiny_queries', 'batch_size', 'learning_rate',
                'direct_lr', 'grad_clip', 'tiny_updates', 'train_updates',
                'validation_every', 'round_gpu_hours', 'total_gpu_hours',
                'allocation_minutes', 'completion_buffer_minutes', 'stage_minutes',
                'text_encoder_path', 'fact_reader_heads'}
    missing = required - set(cfg)
    if missing:
        raise ValueError('Hard delta config missing: ' + ', '.join(sorted(missing)))
    if (cfg['diagnostic'] != 'hardroute_direct_delta_ladder'
            or cfg['teacher_backend'] != 'reference_pointer_diagnostic'
            or cfg['train_scenes'] != 100 or cfg['validation_scenes'] != 20
            or cfg['test_access'] is not False or cfg['bottleneck'] is not False
            or cfg['flow'] is not False or cfg['loss'] != 'multi_positive_listwise'
            or cfg['round_gpu_hours'] != 8 or cfg['total_gpu_hours'] != 24
            or cfg['reference_dim'] != 64 or cfg['object_dim'] != 128
            or cfg['semantic_dim'] != 512 or cfg['legacy_dim'] != 512
            or cfg['comparison_dim'] != 96 or cfg['tiny_queries'] != 64
            or set(cfg['stage_minutes']) != set(STAGES)):
        raise ValueError('Hard delta scope/configuration changed')
    if any(int(cfg[k]) <= 0 for k in ('tiny_updates', 'train_updates')):
        raise ValueError('Hard delta update budgets must be positive')
    minutes = sum(cfg['stage_minutes'].values())
    if cfg['completion_buffer_minutes'] < max(30, .2 * minutes):
        raise ValueError('Hard delta requires its completion buffer')
    if minutes + cfg['completion_buffer_minutes'] > cfg['allocation_minutes']:
        raise ValueError('Hard delta stage caps exceed allocation')


def initialize(run, cfg, dataset, parent_run):
    validate_config(cfg)
    train = LoadedTrajectories(dataset, 'train')
    val = LoadedTrajectories(dataset, 'val')
    prior = fit_prior(train)
    result = task_pipeline.initialize(run, cfg, dataset, parent_run, stages=STAGES,
                                      backend='reference_pointer_diagnostic',
                                      config_validator=validate_config)
    run = Path(run)
    write_json(run / 'prior.json', prior)
    p0 = mapping_audit([train, val], prior, run / 'p0_mapping')
    if p0['status'] != 'completed':
        raise ValueError('P0 mapping audit failed; no GPU ladder is authorized')
    spec = read_json(run / 'run.json')
    spec.update(scope='hardroute_actual_p4_delta_ladder', test_accessed=False,
                bottleneck_used=False, flow_started=False,
                architecture_note=('D0 p4_layout pointer + prefix hard route; D1 old '
                                   'FeatureProjector-shaped adapter; D2 FactReader; '
                                   'D3 TemporalReader; D4 old final readout.'))
    write_json(run / 'run.json', spec)
    write_report(run, dict(status='initialized', stages=[]))
    return result


def _check_predecessor(run, stage):
    index = STAGES.index(stage)
    for previous in STAGES[:index]:
        path = Path(run) / previous / 'status.json'
        if not path.exists():
            raise ValueError(f'{previous} has not run; {stage} is forbidden')
        status = read_json(path)
        if status.get('status') != 'completed' or not status.get('gate', {}).get('passed'):
            raise ValueError(f'{previous} did not pass; stop before {stage}')


def hard_delta_gate(result, tiny):
    """Add source gates to the shared Reader Delta metrics."""
    train = result['train']
    checks = dict(
        rule=(train['rule_agreement'] or 0.) >= (.99 if tiny else .98),
        observed=(train['sources']['last_observed']['rule_agreement'] or 0.) >= (.99 if tiny else .98),
        prior=(train['sources']['category_prior']['rule_agreement'] or 0.) >= (.99 if tiny else .98),
        candidate_scores=result['candidate_permutation']['aligned_max_abs_delta'] <= 1e-4,
        candidate_top_set=result['candidate_permutation']['top_set_consistency'] >= (1. if tiny else .99),
        id_renamed=(result['id_renamed']['rule_agreement'] or 0.) >= (.99 if tiny else .95),
    )
    if not tiny:
        val = result['val']
        checks.update(
            val_rule=(val['rule_agreement'] or 0.) >= .95,
            val_observed=(val['sources']['last_observed']['rule_agreement'] or 0.) >= .95,
            val_prior=(val['sources']['category_prior']['rule_agreement'] or 0.) >= .95,
            val_moved=(val['groups']['moved']['rule_agreement'] or 0.) >= .95,
            latest_fact_pair=result['paired'] is not None and result['paired']['both_correct'] >= .95,
            zero_dependence=(result['interventions']['zero_comparison']['observed']['agreement_gain'] or 0.) >= .20,
            other_dependence=(result['interventions']['other_scene_comparison']['observed']['agreement_gain'] or 0.) >= .20,
            shuffle_equivariance=result['interventions']['shuffle_equivariance']['aligned_max_abs_delta'] <= 1e-4,
        )
    passed = all(checks.values())
    return dict(passed=passed, checks=checks,
                authorizes_flow=False,
                first_failure='none' if passed else next(k for k, v in checks.items() if not v))


def _build_corpora(spec, cfg, device, run):
    from .model import TextEncoder
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(Path(run) / 'prior.json')
    train = LoadedTrajectories(spec['dataset'], 'train')
    val = LoadedTrajectories(spec['dataset'], 'val')
    # D0 uses the packed p4_layout pointer; D1-D4 call the real context/events
    # API and therefore use the p4_direct corpus boundary.
    return encoder, ReferenceCorpus(train, prior, cfg, 'p4_layout', encoder), ReferenceCorpus(val, prior, cfg, 'p4_layout', encoder)


def worker(run, stage, deadline, resume=False):
    import torch
    from .cli import require_allocation
    from .hardroute_delta_model import build_hard_delta_model
    from .training import seed_all
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Hard delta source/assets changed after initialization')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Hard delta dataset changed after initialization')
    _check_predecessor(run, stage)
    seed_all(cfg['seed'])
    device = torch.device('cuda')
    encoder, train, val = _build_corpora(spec, cfg, device, run)
    if stage.startswith('d0_'):
        model = build_hard_delta_model(cfg, stage).to(device)
    else:
        from .hardroute_delta_model import build_hard_delta_model as build_actual
        model_cfg = dict(cfg, direct_config=dict(cfg['direct_config']))
        model = build_actual(model_cfg, stage, encoder=encoder, prior=read_json(run / 'prior.json')).to(device)
        # The real Direct evaluator dispatches on this stage marker.
        train.stage = 'p4_direct'; val.stage = 'p4_direct'
    output = run / stage
    if stage.startswith('d0_'):
        step, best_key, metrics = _train(model, train, val, output, cfg, stage, deadline, resume)
        result = final_eval(model, train, val, stage, output, deadline)
    else:
        step, best_key, metrics = train_actual(model, train, val, output, cfg, stage, deadline, resume)
        result = evaluate_actual(model, train, val, output, stage, deadline,
                                 tiny_indices(train, cfg) if stage.endswith('_tiny') else None)
    result['gate'] = hard_delta_gate(result, stage.endswith('_tiny'))
    write_json(output / 'evaluation.json', result)
    status = dict(status='completed' if result['gate']['passed'] else 'quality_gate_failed',
                  stage=stage, updates=step, best_key=list(best_key), gate=result['gate'],
                  authorizes_flow=False, bottleneck_used=False, flow_started=False,
                  test_accessed=False, metrics=metrics)
    write_json(output / 'status.json', status)
    return status


def write_report(run, state):
    lines = ['# Hard-routing Actual P4 Reader Delta Ladder', '', f"状态：{state.get('status')}", '',
             '100 train / 20 val；rule imitation only；无 test、simulator truth、Bottleneck 或 Flow。',
             '每阶段独立初始化；只沿实际 P4 Direct 路径逐层恢复组件。', '',
             '| Stage | Train | Val | Observed | Prior | Moved | ID renamed | Gate |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for stage in STAGES:
        path = Path(run) / stage / 'evaluation.json'
        if not path.exists():
            lines.append(f'| {stage} | — | — | — | — | — | — | not run |')
            continue
        result = read_json(path)
        tr, va = result['train'], result['val']
        observed = tr['sources']['last_observed']['rule_agreement']
        prior = tr['sources']['category_prior']['rule_agreement']
        moved = va['groups']['moved']['rule_agreement'] if va.get('groups') else None
        gate = result['gate']
        val_text = '—' if va['rule_agreement'] is None else f"{va['rule_agreement']:.4f}"
        moved_text = '—' if moved is None else f"{moved:.4f}"
        gate_text = 'PASS' if gate['passed'] else 'FAIL: ' + gate.get('first_failure', 'unknown')
        lines.append(f"| {stage} | {tr['rule_agreement']:.4f} | "
                     f"{val_text} | {observed:.4f} | {prior:.4f} | "
                     f"{moved_text} | "
                     f"{result['id_renamed']['rule_agreement']:.4f} | "
                     f"{gate_text} |")
    lines += ['', 'D0 is p4_layout with an observation-prefix hard route; D1 adds the old FeatureProjector-shaped adapter; '
              'D2 adds FactReader; D3 adds TemporalReader; D4 restores the final readout.',
              'The first failed gate is the causal boundary. All artifacts set authorizes_flow=false and test_accessed=false.']
    if state.get('error'):
        lines += ['', state['error']]
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/hardroute_delta.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(ROOT / 'runs/hardroute_direct_active3_seed0'))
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
        result = task_pipeline.run_pipeline(run=args.run, resume=args.resume, stages=STAGES,
            worker_module='latentworld.hardroute_delta_pipeline', reporter=write_report,
            export=False, stage_namespace='hard_delta/')
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
