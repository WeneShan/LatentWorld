"""Continue only P4 Direct in a new artifact directory, preserving the original budget."""
import argparse
import hashlib
from pathlib import Path
import shutil

from . import task_pipeline
from .common import ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def validate_allowance(p4_minutes, allocation_minutes, buffer_minutes, remaining_seconds):
    work = p4_minutes + 5  # truth-only diagnostic remains conditional on P4 passing.
    if p4_minutes <= 0 or allocation_minutes < work + buffer_minutes:
        raise ValueError('Continuation allowance does not fit allocation')
    if buffer_minutes < max(30, work * .2):
        raise ValueError('Insufficient completion buffer')
    if allocation_minutes * 60 > remaining_seconds:
        raise ValueError('Continuation would exceed the inherited GPU budget')


def initialize_continuation(run, parent, p4_minutes=100, allocation_minutes=135):
    import torch
    from .reference_pipeline import STAGES, require_predecessors, validate_config, write_report
    from .v3_training import LoadedTrajectories
    parent, run = Path(parent).resolve(), Path(run).resolve()
    spec = read_json(parent / 'run.json')
    cfg = spec['config']
    validate_config(cfg)
    require_predecessors(parent, 'p4_direct')
    if read_json(parent / 'p4_direct/status.json')['status'] != 'time_limit':
        raise ValueError('This continuation is for an incomplete, time-limited P4 stage')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Parent dataset identity changed')
    if asset_identity(cfg) != spec['assets']:
        raise ValueError('Frozen encoder assets changed')
    prior = read_json(parent / 'prior.json')
    if digest(prior) != read_json(parent / 'p0_mapping/audit.json')['prior_id']:
        raise ValueError('Frozen rule prior changed')
    latest = torch.load(parent / 'p4_direct/checkpoint.pt', map_location='cpu')
    best = torch.load(parent / 'p4_direct/best.pt', map_location='cpu')
    fingerprint = digest(dict(config=cfg, stage='p4_direct',
                              data=read_json(Path(spec['dataset']) / 'manifest.json'), prior=prior))
    for saved in (latest, best):
        if saved['phase'] != 'reference_pointer_diagnostic' or saved['fingerprint'] != fingerprint or saved['config'] != cfg:
            raise ValueError('P4 checkpoint/config/data identity mismatch')
    if not latest.get('optimizer', {}).get('state') or not latest.get('rng') or not latest.get('sampler_rng'):
        raise ValueError('Optimizer/sampler/RNG state is missing')
    if latest['best_step'] != best['step'] or not 0 < latest['step'] <= cfg['stage_updates']['p4_direct']:
        raise ValueError('Invalid resume update or best checkpoint')
    # The fixed model, features, loss and gates must be the original ones.
    unchanged = ('reference_data.py', 'reference_model.py', 'real_direct_data.py', 'real_direct_model.py',
                 'binding_model.py', 'temporal_model.py', 'flow_model.py', 'model.py')
    sources = source_manifest()
    for name in unchanged:
        key = 'src/latentworld/' + name
        if sources[key] != spec['sources'][key]:
            raise ValueError('A model/data implementation changed; this is not a pure continuation: ' + key)
    for split in ('train', 'val'):
        data = LoadedTrajectories(spec['dataset'], split)
        for i, entry in enumerate(data.entries):
            public, labels, _ = data.load(i)
            if digest(public) != entry['observations_hash'] or digest(labels) != entry['world_hash']:
                raise ValueError('An immutable trajectory changed')
    answer = task_pipeline.initialize(run, cfg, spec['dataset'], parent, stages=STAGES,
        backend='reference_pointer_diagnostic', config_validator=validate_config)
    budget = read_json(run / 'budget.json')
    validate_allowance(p4_minutes, allocation_minutes, cfg['completion_buffer_minutes'],
                       min(budget['round_remaining_gpu_seconds'], budget['remaining_gpu_seconds']))
    passed = STAGES[:STAGES.index('p4_direct')]
    parent_gate_ids = {}
    for stage in passed:
        (run / stage).symlink_to(parent / stage, target_is_directory=True)
        parent_gate_ids[stage] = digest(read_json(parent / stage / 'status.json'))
    shutil.copy2(parent / 'prior.json', run / 'prior.json')
    shutil.copytree(parent / 'p4_direct', run / 'p4_direct')
    # Old metrics remain untouched in the parent. New log records distinguish resume.
    for path in ('checkpoint.pt', 'best.pt'):
        if file_hash(parent / 'p4_direct' / path) != file_hash(run / 'p4_direct' / path):
            raise ValueError('Checkpoint copy checksum mismatch')
    used = budget['inherited_stage_seconds']
    plan = dict(parent_run=str(parent), source_checkpoint=file_hash(parent / 'p4_direct/checkpoint.pt'),
        source_best=file_hash(parent / 'p4_direct/best.pt'), resume_step=latest['step'], best_step=best['step'],
        training_fingerprint=fingerprint, max_updates=cfg['stage_updates']['p4_direct'],
        additional_p4_minutes=p4_minutes, allocation_minutes=allocation_minutes,
        completion_buffer_minutes=cfg['completion_buffer_minutes'], parent_gate_ids=parent_gate_ids,
        cumulative_stage_minutes=dict(p4_direct=used.get('reference/p4_direct', 0.) / 60 + p4_minutes,
            truth_diagnostic=used.get('reference/truth_diagnostic', 0.) / 60 + 5),
        inherited_round_gpu_seconds=budget['charged_round_gpu_seconds'], test_accessed=False,
        note='Operational time extension only; original model/loss/optimizer config and 10000-update cap preserved.')
    write_json(run / 'continuation.json', plan)
    write_report(run, dict(status='initialized continuation', stages=[]))
    return dict(answer, resume_step=latest['step'], max_updates=plan['max_updates'],
                round_remaining_gpu_hours=budget['round_remaining_gpu_seconds'] / 3600)


def validate_continuation(run):
    run = Path(run)
    plan = read_json(run / 'continuation.json')
    spec, parent = read_json(run / 'run.json'), Path(plan['parent_run'])
    if spec['config'] != read_json(parent / 'run.json')['config']:
        raise ValueError('Continuation changed the frozen training configuration')
    for stage, expected in plan['parent_gate_ids'].items():
        if digest(read_json(run / stage / 'status.json')) != expected:
            raise ValueError('A previously passed stage was modified')
    if file_hash(parent / 'p4_direct/checkpoint.pt') != plan['source_checkpoint'] or file_hash(parent / 'p4_direct/best.pt') != plan['source_best']:
        raise ValueError('Original resume artifacts were modified')
    ledger = read_json(run / 'budget.json')
    used = ledger['inherited_stage_seconds']
    expected = dict(p4_direct=used.get('reference/p4_direct', 0.) / 60 + plan['additional_p4_minutes'],
                    truth_diagnostic=used.get('reference/truth_diagnostic', 0.) / 60 + 5)
    if plan['cumulative_stage_minutes'] != expected:
        raise ValueError('Operational stage caps were modified')
    validate_allowance(plan['additional_p4_minutes'], plan['allocation_minutes'], plan['completion_buffer_minutes'],
                       (8 * 3600 - plan['inherited_round_gpu_seconds']))
    return plan


def run_continuation(run, resume=False):
    from .reference_pipeline import write_report
    plan = validate_continuation(run)
    return task_pipeline.run_pipeline(run, resume, stages=('p4_direct', 'truth_diagnostic'),
        worker_module='latentworld.reference_pipeline', reporter=write_report, export=False,
        stage_namespace='reference/', stage_minutes=plan['cumulative_stage_minutes'])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--parent-run', default=str(ROOT / 'runs/reference_pointer_20261002_020146_seed0'))
    p.add_argument('--p4-minutes', type=float, default=100)
    p.add_argument('--allocation-minutes', type=float, default=135)
    a = p.parse_args()
    print(initialize_continuation(a.run, a.parent_run, a.p4_minutes, a.allocation_minutes), flush=True)


if __name__ == '__main__':
    main()
