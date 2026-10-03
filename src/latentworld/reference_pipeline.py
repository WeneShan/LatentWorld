"""P0 -> P1 -> P2 -> P3 -> incremental P4 -> truth diagnostic -> STOP."""
import argparse
from pathlib import Path
import shutil
import subprocess

from . import task_pipeline
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest

STAGES = ('p0_mapping', 'p1_tiny', 'p2_reference', 'p3_latest', 'p4_category', 'p4_t5', 'p4_layout', 'p4_direct', 'truth_diagnostic')
TRAIN_STAGES = STAGES[1:-1]


def validate_config(cfg):
    if (cfg.get('diagnostic') != 'reference_pointer_ladder' or cfg.get('teacher_backend') != 'reference_pointer_diagnostic'
            or cfg.get('train_scenes') != 100 or cfg.get('validation_scenes') != 20
            or cfg.get('test_access') is not False or cfg.get('bottleneck') is not False or cfg.get('flow') is not False
            or cfg.get('train_target') != 'last_observed_then_prior' or cfg.get('loss') != 'multi_positive_listwise'
            or cfg.get('round_gpu_hours') != 8 or cfg.get('total_gpu_hours') != 24
            or set(cfg.get('stage_minutes', {})) != set(STAGES) or set(cfg.get('stage_updates', {})) != set(TRAIN_STAGES)
            or not 32 <= cfg['tiny_queries'] <= 64 or not 0 < cfg['training_fraction'] <= .65
            or cfg['reference_dim'] != 64 or cfg['object_dim'] < 64):
        raise ValueError('Reference ladder scope, identity or budget changed')
    minutes = sum(cfg['stage_minutes'].values())
    if min(cfg['stage_minutes'].values()) <= 0 or min(cfg['stage_updates'].values()) <= 0:
        raise ValueError('Positive stage caps required')
    if minutes + cfg['completion_buffer_minutes'] > cfg['allocation_minutes'] or cfg['completion_buffer_minutes'] < max(30, .2 * minutes):
        raise ValueError('Insufficient allocation buffer')


def initialize(run, cfg, dataset, parent, audit_dir=None):
    from .reference_data import mapping_audit
    from .v3_metrics import fit_prior
    from .v3_training import LoadedTrajectories
    validate_config(cfg)
    answer = task_pipeline.initialize(run, cfg, dataset, parent, stages=STAGES,
        backend='reference_pointer_diagnostic', config_validator=validate_config)
    run = Path(run)
    data = [LoadedTrajectories(dataset, s) for s in ('train', 'val')]
    prior = fit_prior(data[0])
    write_json(run / 'prior.json', prior)
    if audit_dir:
        # Reuse completed CPU artifacts only after matching exact source and data.
        audit_dir = Path(audit_dir)
        previous = read_json(audit_dir / 'audit.json')
        if read_json(audit_dir / 'prior.json') != prior or not previous['gate']['passed']:
            raise ValueError('Supplied audit prior/gate mismatch')
        evidence = read_json(audit_dir / 'provenance.json')
        if evidence['dataset_id'] != digest(data[0].manifest) or evidence['reference_data_sha256'] != source_manifest()['src/latentworld/reference_data.py']:
            raise ValueError('Supplied P0 source/data mismatch')
        shutil.copytree(audit_dir, run / 'p0_mapping')
        previous['splits']['train']['trace'] = str(run / 'p0_mapping/train_mapping.jsonl.gz')
        previous['splits']['val']['trace'] = str(run / 'p0_mapping/val_mapping.jsonl.gz')
        write_json(run / 'p0_mapping/audit.json', previous)
    else:
        mapping_audit(data, prior, run / 'p0_mapping')
    gate = read_json(run / 'p0_mapping/status.json')['gate']
    answer['p0_gate'] = gate
    write_report(run, dict(status='initialized' if gate['passed'] else 'quality_gate_failed', stages=[]))
    return answer


def require_predecessors(run, stage):
    for previous in STAGES[:STAGES.index(stage)]:
        path = run / previous / 'status.json'
        status = read_json(path) if path.exists() else {}
        if status.get('status') != 'completed' or not status.get('gate', {}).get('passed'):
            raise ValueError(f'{previous} did not pass; {stage} is forbidden')


def worker(run, stage, deadline, resume=False):
    import torch
    from .cli import require_allocation
    from .model import TextEncoder
    from .real_direct_model import RealDirectTeacher
    from .reference_data import ReferenceCorpus
    from .reference_model import ReferencePointer
    from .reference_training import train_stage
    from .training import seed_all
    from .v3_training import LoadedTrajectories
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Initialized diagnostic source/assets changed')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Frozen dataset changed')
    require_predecessors(run, stage)
    if (run / 'continuation.json').exists():
        from .reference_resume import validate_continuation
        validate_continuation(run)
    prior = read_json(run / 'prior.json')
    if digest(prior) != read_json(run / 'p0_mapping/audit.json')['prior_id']:
        raise ValueError('Frozen rule prior changed')
    if stage == 'p0_mapping':
        return read_json(run / stage / 'status.json')
    seed_all(cfg['seed'])
    output = run / stage
    output.mkdir(exist_ok=True)
    write_json(output / 'environment.json', dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
        visible_gpus=torch.cuda.device_count(), nvidia_smi=subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader'], text=True)))
    encoder = TextEncoder(torch.device('cuda'), cfg['text_encoder_path'], pool_max_length=128) if stage in ('p4_t5', 'p4_layout', 'p4_direct') else None
    datasets = [LoadedTrajectories(spec['dataset'], s) for s in ('train', 'val')]
    # Truth diagnostic consumes saved predictions, never a refit/reselected model.
    if stage == 'truth_diagnostic':
        from .reference_metrics import truth_diagnostic
        corpora = [ReferenceCorpus(d, prior, cfg, 'p4_direct') for d in datasets]
        result = truth_diagnostic(run, *corpora)
        write_json(output / 'evaluation.json', result)
        write_json(output / 'status.json', dict(status='completed', secondary_only=True, authorizes_flow=False))
        return dict(status='completed')
    corpora = [ReferenceCorpus(d, prior, cfg, stage, encoder) for d in datasets]
    if stage == 'p4_direct':
        model = RealDirectTeacher(cfg['direct_config'], encoder).cuda()
    else:
        model = ReferencePointer(cfg, stage, encoder.dimension if encoder else 512).cuda()
    # Independent seed/model/optimizer; predecessor gates only, NEVER predecessor weights.
    return train_stage(model, *corpora, output, cfg, stage, deadline, resume)


def write_report(run, state):
    lines = ['# Real SGM Reference-Pointer Ladder', '', f"Status: **{state['status']}**", '',
        '100 train / 20 val. Rule imitation only; no test, Bottleneck, Flow or historical tasks.',
        'All trained stages start independently. Canonical object key is the exact public description.',
        'P1/P2 use an explicitly oracle-selected rule reference. P3/incremental P4 learn history selection with a null/prior fallback.',
        'The last P4 restores the complete prior Direct Reader, including its feature adapter; no pointer-logit residual is added.', '',
        '| Stage | Train Rule | Val Rule | Val observed | Val moved | Candidate top-set | ID renamed | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    def pct(value):
        return '—' if value is None else f'{100 * value:.2f}%'
    for stage in TRAIN_STAGES:
        file = run / stage / 'evaluation.json'
        if not file.exists():
            lines.append(f'| {stage} | — | — | — | — | — | — | not completed |')
            continue
        r = read_json(file)
        gate = 'pass' if r['gate']['passed'] else 'FAIL'
        lines.append(f"| {stage} | {pct(r['train']['rule_agreement'])} | {pct(r['val']['rule_agreement'])} | {pct(r['val']['sources']['last_observed']['rule_agreement'])} | {pct(r['val']['groups']['moved']['rule_agreement'])} | {pct(r['candidate_permutation']['top_set_consistency'])} | {pct(r['id_renamed']['rule_agreement'])} | {gate} |")
        if not r['gate']['passed']:
            lines += ['', 'Failed checks: ' + ', '.join(k for k, v in r['gate']['checks'].items() if not v), '']
    lines += ['', 'Truth evaluation is a secondary report after all gates; missing values mean not reached, not zero.',
        'Set row shuffling must preserve answers. Zero/foreign histories must reduce observed-query rule agreement.',
        'Canonical top-1 tie breaking is arbitrary; aligned candidate scores and full top sets determine order consistency.']
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('mode', choices=('initialize', 'run', 'worker'))
    p.add_argument('--run', required=True)
    p.add_argument('--config', default=str(ROOT / 'configs/reference_pointer.json'))
    p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    p.add_argument('--parent-run', default=str(ROOT / 'runs/real_direct_20260930_214413_seed0'))
    p.add_argument('--audit-dir')
    p.add_argument('--stage', choices=STAGES)
    p.add_argument('--deadline', type=float)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset, args.parent_run, args.audit_dir))
        return
    if args.mode == 'worker':
        if args.stage is None or args.deadline is None:
            p.error('worker needs --stage and --deadline')
        result = worker(args.run, args.stage, args.deadline, args.resume)
    else:
        if not read_json(Path(args.run) / 'p0_mapping/status.json')['gate']['passed']:
            raise ValueError('P0 failed: no GPU stages allowed')
        if (Path(args.run) / 'continuation.json').exists():
            from .reference_resume import run_continuation
            result = run_continuation(args.run, args.resume)
        else:
            result = task_pipeline.run_pipeline(args.run, args.resume, stages=STAGES,
                worker_module='latentworld.reference_pipeline', reporter=write_report, export=False, stage_namespace='reference/')
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
