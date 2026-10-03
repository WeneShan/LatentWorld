"""Phase A: actual P4 Direct with only prefix-derived hard routing."""

import argparse
from pathlib import Path

from . import task_pipeline
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = ('phase_a_tiny', 'phase_a_full')


def validate_config(cfg):
    if (cfg.get('diagnostic') != 'p4_direct_hardroute'
            or cfg.get('teacher_backend') != 'reference_pointer_diagnostic'
            or cfg.get('train_scenes') != 100 or cfg.get('validation_scenes') != 20
            or cfg.get('test_access') is not False or cfg.get('bottleneck') is not False
            or cfg.get('flow') is not False or cfg.get('loss') != 'multi_positive_listwise'
            or cfg.get('round_gpu_hours') != 8 or cfg.get('total_gpu_hours') != 24
            or set(cfg.get('stage_minutes', {})) != set(STAGES)
            or cfg.get('tiny_queries') != 64
            or cfg['stage_minutes']['phase_a_tiny'] <= 0
            or cfg['stage_minutes']['phase_a_full'] <= 0
            or cfg['completion_buffer_minutes'] < 30):
        raise ValueError('Hard-route Phase A scope/configuration changed')
    if cfg.get('effective_observed_budget', False):
        if int(cfg.get('observed_update_target', 0)) <= 0:
            raise ValueError('effective observed budget requires a positive observed_update_target')
        if int(cfg.get('tiny_observed_update_target', cfg.get('tiny_updates', 0))) <= 0:
            raise ValueError('effective observed budget requires a positive tiny target')
    work = sum(cfg['stage_minutes'].values())
    if work + cfg['completion_buffer_minutes'] > cfg['allocation_minutes']:
        raise ValueError('Hard-route stage caps exceed allocation')


def initialize(run, cfg, dataset, parent_run):
    validate_config(cfg)
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    if len(train) != 100 or len(val) != 20:
        raise ValueError('Hard-route Phase A requires 100 train / 20 val scenes')
    result = task_pipeline.initialize(run, cfg, dataset, parent_run, stages=STAGES,
                                      backend='reference_pointer_diagnostic',
                                      config_validator=validate_config)
    run = Path(run)
    write_json(run / 'prior.json', fit_prior(train))
    spec = read_json(run / 'run.json')
    spec.update(scope='p4_direct_hardroute_rule_imitation', test_accessed=False,
                bottleneck_used=False, flow_started=False,
                route_definition='seen(subject) from observation prefix only; prior otherwise',
                parent_reader_path='FeatureProjector -> TemporalReader -> FactReader')
    write_json(run / 'run.json', spec)
    write_report(run, dict(status='initialized', stages=[]))
    return result


def _check(run, stage, cfg):
    # Tiny must pass before full; no later Phase B is silently launched in this
    # Phase-A artifact.  Phase B is a separate, post-A allocation if needed.
    if stage == 'phase_a_full':
        tiny = read_json(Path(run) / 'phase_a_tiny/status.json')
        if (tiny.get('status') != 'completed'
                or (not tiny.get('gate', {}).get('passed')
                    and not cfg.get('allow_full_after_tiny_failure', False))):
            raise ValueError('phase_a_tiny did not pass; full hard-route training is forbidden')


def worker(run, stage, deadline, resume=False):
    import torch
    from .cli import require_allocation
    from .hardroute_model import HardRouteTeacher
    from .hardroute_training import train_hard
    from .model import TextEncoder
    from .reference_data import ReferenceCorpus
    from .training import seed_all

    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Hard-route source/assets changed after initialization')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Hard-route dataset changed after initialization')
    _check(run, stage, cfg)
    seed_all(cfg['seed'])
    device = torch.device('cuda')
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    model = HardRouteTeacher(cfg['direct_config'], encoder, prior).to(device)
    train_data = LoadedTrajectories(spec['dataset'], 'train')
    val_data = LoadedTrajectories(spec['dataset'], 'val')
    train = ReferenceCorpus(train_data, prior, cfg, 'p4_direct', encoder)
    val = ReferenceCorpus(val_data, prior, cfg, 'p4_direct', encoder)
    return train_hard(model, train, val, run / stage, cfg, stage, deadline, resume)


def write_report(run, state):
    lines = ['# P4 Direct Hard Routing', '', f"状态：{state.get('status')}", '',
             '100 train / 20 val；rule imitation only；hard route uses observation prefix only.',
             'No test, simulator truth, Bottleneck or Flow. Phase B is not launched from this artifact.', '',
             '| Stage | Train | Val | Observed | Prior-only | Moved | ID renamed | Gate |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for stage in STAGES:
        path = Path(run) / stage / 'evaluation.json'
        if not path.exists():
            lines.append(f'| {stage} | — | — | — | — | — | — | not run |')
            continue
        result = read_json(path)
        train = result['train']
        val = result.get('val', {})
        obs = train.get('sources', {}).get('last_observed', {}).get('rule_agreement')
        prior = train.get('sources', {}).get('category_prior', {}).get('rule_agreement')
        moved = val.get('groups', {}).get('moved', {}).get('rule_agreement')
        gate = read_json(Path(run) / stage / 'gate.json')
        val_text = '—' if val.get('rule_agreement') is None else f"{val['rule_agreement']:.4f}"
        obs_text = '—' if obs is None else f'{obs:.4f}'
        prior_text = '—' if prior is None else f'{prior:.4f}'
        moved_text = '—' if moved is None else f'{moved:.4f}'
        lines.append(f"| {stage} | {train.get('rule_agreement', 0):.4f} | {val_text} | "
                     f"{obs_text} | {prior_text} | {moved_text} | "
                     f"{result.get('id_renamed', {}).get('rule_agreement', 0):.4f} | "
                     f"{'PASS' if gate['passed'] else 'FAIL'} |")
    lines += ['', 'The hard route is selected only from descriptions present in the prefix. '
              'It does not inspect simulator labels or future observations.',
              'A hard-route score does not authorize Flow; a separate gate is required.']
    if state.get('error'):
        lines += ['', state['error']]
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/hardroute_direct.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(ROOT / 'runs/reader_delta_active_seed0'))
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
        result = task_pipeline.run_pipeline(args.run, args.resume, stages=STAGES,
            worker_module='latentworld.hardroute_pipeline', reporter=write_report,
            export=False, stage_namespace='hardroute/')
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
