"""Read-only diagnosis of the archived v2 Teacher and both Student checkpoints."""
import gc
from pathlib import Path
import time

import torch

from .common import DATA, write_json
from .data import Trajectories
from .flow_artifacts import build_teacher, load_student, load_teacher_state, model_state, read_checkpoint, state_id
from .flow_evaluation import file_sha256
from .flow_training import TargetCache
from .v3_metrics import counterfactual_check, evaluate_memories, fit_prior


def stage_matrix(student_path, rollout_path, dataset_dir, cache_dir, teacher_report, output, deadline):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    val = Trajectories(dataset_dir, 'val')
    prior = fit_prior(Trajectories(dataset_dir, 'train'))
    from .common import read_json
    reference_report = read_json(teacher_report)
    if reference_report['status'] != 'completed' or not reference_report['full_prefixes']:
        raise ValueError('Stage matrix requires complete full-prefix Teacher validation')
    report = dict(status='running', stages={'teacher': reference_report['summary']['normal']})
    identity, reader_identity = None, None
    for phase, path, sources in [('student', student_path, ('clean', 'ode', 'block4')),
                                  ('rollout', rollout_path, ('rollout',))]:
        model, saved = load_student(path, torch.device('cuda'))
        own_reader = state_id({k: v for k, v in saved['model'].items() if k.startswith('reader.')}, {})
        if identity is not None and (saved['target_space_id'] != identity or own_reader != reader_identity):
            raise ValueError('Stage matrix Reader or target-space mismatch')
        identity, reader_identity = saved['target_space_id'], own_reader
        cache = TargetCache(cache_dir, val, identity)
        for source in sources:
            result = evaluate_memories(model, val, output / f'{phase}_{source}.json', source=source,
                                      target_cache=cache, prior=prior, full=True, deadline=deadline)
            report['stages'][phase + '/' + source] = result['summary'].get('normal')
            if result['status'] != 'completed':
                report['status'] = result['status']
                write_json(output / 'status.json', report)
                return report
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report.update(status='completed', target_space_id=identity, reader_id=reader_identity)
    write_json(output / 'status.json', report)
    return report


def diagnose(old_run, dataset_dir, cache_dir, output, deadline):
    old_run, output = Path(old_run), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    val = Trajectories(dataset_dir, 'val')
    prior = fit_prior(Trajectories(dataset_dir, 'train'))
    teacher_path = old_run / 'teacher/best.pt'
    saved = read_checkpoint(teacher_path, 'teacher')
    cache = TargetCache(cache_dir, val, saved['target_space_id'])
    expected_reader = state_id({k: v for k, v in saved['model'].items() if k.startswith('reader.')}, {})
    identity = state_id(saved['model'], {'config': saved['config'], 'assets': saved['asset_identity']})
    if identity != saved['target_space_id']:
        raise ValueError('Archived Teacher target-space identity mismatch')
    report = dict(status='running', teacher_sha256=file_sha256(teacher_path),
                  target_space_id=identity, reader_id=expected_reader, stages={})
    write_json(output / 'status.json', report)
    model = build_teacher(saved['config'], device, pretrained=False)
    load_teacher_state(model, saved['model'])
    model.freeze()
    # Cached val memories are exactly the same frozen Teacher; no recomputation.
    result = evaluate_memories(model, val, output / 'teacher_val.json', target_cache=cache,
                               prior=prior, perturb=True, deadline=deadline)
    report['stages']['teacher'] = result['summary'].get('normal')
    controlled = counterfactual_check(model, val, deadline=deadline)
    write_json(output / 'counterfactual.json', controlled)
    # Test labels are reported only. None enter gates, fitting or checkpoint selection.
    result = evaluate_memories(model, Trajectories(dataset_dir, 'test'), output / 'teacher_test.json',
                               prior=prior, deadline=min(deadline, time.time() + .7 * max(0, deadline - time.time())))
    report['teacher_test_status'] = result['status']
    del model
    gc.collect()
    torch.cuda.empty_cache()
    try:
        for phase, sources in [('student', ('clean', 'ode', 'block4', 'clean_tau_0.5', 'clean_tau_0.9')),
                               ('rollout', ('rollout',))]:
            model, student_saved = load_student(old_run / phase / 'best.pt', device)
            reader_id = state_id({k: v for k, v in student_saved['model'].items() if k.startswith('reader.')}, {})
            if student_saved['target_space_id'] != identity or reader_id != expected_reader:
                raise ValueError('Stage comparison mixes a different Teacher or Reader')
            for source in sources:
                if time.time() >= deadline:
                    raise TimeoutError('Diagnostic GPU time cap reached')
                result = evaluate_memories(model, val, output / f'{phase}_{source}_val.json', source=source,
                    target_cache=cache, prior=prior, full=True, perturb=source == 'rollout', deadline=deadline)
                report['stages'][phase + '/' + source] = result['summary'].get('normal')
                write_json(output / 'status.json', report)
                if result['status'] != 'completed':
                    raise TimeoutError('Stage matrix incomplete at diagnostic budget')
            del model
            gc.collect()
            torch.cuda.empty_cache()
        report['status'] = 'completed' if report['teacher_test_status'] == 'completed' else 'time_limit'
    except TimeoutError as exc:
        report.update(status='time_limit', error=str(exc))
    finally:
        write_json(output / 'status.json', report)
        lines = ['# Checkpoint diagnosis', '', 'This evaluates existing weights; no fitting uses test outcomes.', '',
                 '| Memory source | Location accuracy | NDCG | Balanced known history |', '|---|---:|---:|---:|']
        for name, values in report['stages'].items():
            if values:
                lines.append(f'| {name} | {values["location_accuracy"]} | {values["ndcg"]} | {values["macro_known"]} |')
        lines += ['', f'Status: {report["status"]}. Raw candidate logits and perturbations are in the JSON files.',
                  'Row permutation is an invariance check, not evidence that memory is unused.']
        (output / 'DIAGNOSIS.md').write_text('\n'.join(lines) + '\n')
    return report
