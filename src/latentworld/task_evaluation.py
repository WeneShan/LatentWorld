"""Validation-only transfer matrix using the exact selected frozen Reader."""
from pathlib import Path

import numpy as np
import torch

from .common import read_json, write_json
from .flow_artifacts import load_student, read_checkpoint, require_flow_target, state_id
from .flow_training import TargetCache
from .task_training import compact, complete_validation, retention_gate
from .teacher_gates import paired_scene_ci
from .v3_metrics import aggregate, evaluate_memories, fit_prior
from .v3_training import LoadedTrajectories


def horizon_metrics(report, horizons=(1, 4, 8, 16, 32, 100)):
    result = {}
    for horizon in horizons:
        rows = [r for r in report['rows']['normal'] if r['prefix'] == horizon]
        errors = [r for r in report.get('memory_errors', []) if r['prefix'] == horizon]
        result[str(horizon)] = dict(tasks=aggregate(rows), memory_samples=len(errors),
            mse=float(np.mean([r['mse'] for r in errors])) if errors else (0. if report['source'] == 'teacher' else None),
            mse_over_temporal_variance=float(np.mean([r['mse_over_temporal_variance'] for r in errors])) if errors else
                (0. if report['source'] == 'teacher' else None))
    return result


def stage_matrix(run, dataset_dir, cache_dir, deadline):
    run = Path(run)
    val, train = LoadedTrajectories(dataset_dir, 'val'), LoadedTrajectories(dataset_dir, 'train')
    teacher = read_checkpoint(run / 'teacher/best.pt', 'teacher')
    require_flow_target(teacher)
    identity = teacher['target_space_id']
    reader_id = state_id({k: v for k, v in teacher['model'].items() if k.startswith('reader.')}, {})
    reports = {'teacher': read_json(run / 'teacher/selected_validation.json')}
    for phase in ('student', 'rollout'):
        saved = read_checkpoint(run / phase / 'best.pt', phase)
        own_reader = state_id({k: v for k, v in saved['model'].items() if k.startswith('reader.')}, {})
        if saved['target_space_id'] != identity or own_reader != reader_id or not saved.get('quality_gate', {}).get('passed'):
            raise ValueError('Stage matrix requires passed stages with identical target space and Reader')
        report = read_json(run / phase / 'selected_validation.json')
        if compact(report) != saved['final_validation'] or not retention_gate(reports['teacher']['summary']['normal'], report, val)['passed']:
            raise ValueError('Selected stage metrics or quality gate changed')
        reports['ode' if phase == 'student' else 'rollout'] = report
    if compact(reports['teacher']) != teacher['final_validation']:
        raise ValueError('Teacher evaluation does not match selected checkpoint')
    reports['clean'] = read_json(run / 'student/clean_validation.json')
    output = run / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    model, _ = load_student(run / 'student/best.pt', torch.device('cuda'))
    cache = TargetCache(cache_dir, val, identity)
    reports['block4'] = evaluate_memories(model, val, output / 'block4_validation.json', source='block4',
        target_cache=cache, prior=fit_prior(train), full=True, deadline=deadline)
    report = dict(status='completed', split='val', target_space_id=identity, reader_id=reader_id,
                  stages={}, horizons={}, test_accessed=False)
    for name, result in reports.items():
        if not complete_validation(result, val):
            report['status'] = 'time_limit'
        else:
            paired_scene_ci(reports['teacher']['rows']['normal'], result['rows']['normal'])
        report['stages'][name] = result['summary'].get('normal')
        report['horizons'][name] = horizon_metrics(result)
    report['notes'] = [
        'clean starts at pure noise (tau=0); ODE is conditioned on the previous Teacher target.',
        'block4 resets to Teacher memory every four steps and is diagnostic, not deployable.',
        'rollout uses only its own recurrent memory. M_100 has history labels but no invented step-101 location label.',
        'Teacher/clean/ODE/rollout reports reuse exact selected-checkpoint validation; only block4 is newly computed.']
    write_json(output / 'status.json', report)
    return report
