"""No-GLM evidence boundary, fixed target identity and strict gate contracts."""
import copy
import random
import time

import pytest
import torch

from test_flow import TinyText, cfg, sample, write_dataset
from test_v3 import v3cfg
from test_native_teacher import intervention_fixture
from latentworld.common import read_json, write_json
from latentworld.flow_artifacts import (asset_identity, build_teacher, model_state, read_checkpoint,
                                        require_flow_target, state_id, student_from_teacher)
from latentworld.flow_data import Query, prefix_records, current_query
from latentworld.flow_model import task_losses
from latentworld.flow_training import amp, cache_teacher, TargetCache
from latentworld.task_curriculum import ShortHistoryBank, evaluate_short_history, short_history_gate
from latentworld.task_teacher import TaskHistoryTeacher
from latentworld.task_training import full_teacher_gate, retention_gate, selection_key, train_task_stage
from latentworld.task_pipeline import budget_deadline, inherited_round, preflight
from latentworld.task_evaluation import horizon_metrics
from latentworld.v3_metrics import evaluate_memories
from latentworld.v3_training import LoadedTrajectories


@pytest.fixture
def taskcfg(v3cfg):
    return dict(v3cfg, teacher_backend='task_history', history_heads=4, history_depth=2,
                max_history_records=2048, toy_episodes=6, toy_validation_every=2, training_fraction=.7)


@pytest.fixture
def taskteacher(taskcfg):
    return TaskHistoryTeacher(taskcfg, TinyText())


def test_factory_never_constructs_glm(taskcfg, monkeypatch):
    import latentworld.flow_artifacts as factory
    monkeypatch.setattr(factory, 'TextEncoder', lambda *a: TinyText())
    def forbidden(*a, **k): raise AssertionError('GLM must not be loaded')
    monkeypatch.setattr(factory.FrozenGLM, 'from_local', forbidden)
    teacher = build_teacher(taskcfg, torch.device('cpu'))
    assert isinstance(teacher, TaskHistoryTeacher) and not hasattr(teacher, 'llm')


def test_task_teacher_fp32_gradients_and_set_invariance(taskteacher, sample):
    teacher = taskteacher
    teacher.cfg['bf16'] = True  # Student precision does not change Teacher training
    public, _ = sample
    events = [s['observation'] for s in public['steps'][:2]]
    q = Query('last_seen', 'red_cup', ('location 00', 'location 01', 'unknown'), 2)
    with amp(teacher):
        memory = teacher(public['context'], events, 2)
        loss = task_losses(teacher.reader, memory, [(q, ('location 01',))])['history']
    assert memory.dtype == loss.dtype == torch.float32
    loss.backward()
    for module in (teacher.adapter, teacher.history_encoder, teacher.bottleneck, teacher.reader):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in module.parameters())
    teacher.eval()
    with torch.no_grad():
        records = prefix_records(public['context'], events, 2)
        torch.testing.assert_close(memory, teacher.encode_records(records[::-1]), atol=1e-5, rtol=1e-5)
        before = memory.clone()
        a = teacher.reader(memory, q)
        teacher.reader(memory, Query('observed_at', 'red_cup', q.candidates, 2, 1))
        torch.testing.assert_close(a, teacher.reader(memory.flip(1), q), atol=1e-6, rtol=1e-6)
        assert torch.equal(before, memory)
        zero = teacher.reader(torch.zeros_like(memory), q)
        assert torch.equal(zero, zero[:, :1].expand_as(zero))
    teacher.freeze()
    assert all(not p.requires_grad for p in teacher.parameters())


def test_task_teacher_rejects_truth_future_and_truncation(taskteacher, sample):
    public, labels = sample
    events = [s['observation'] for s in public['steps'][:2]]
    before = taskteacher(public['context'], events, 2).detach()
    public['steps'][0]['query']['description'] = 'query_secret'
    labels['steps'][0]['positive_locations'] = ['truth_secret']
    public['steps'][2]['observation']['records'][0]['description'] = 'future_secret'
    assert torch.equal(before, taskteacher(public['context'], events, 2))
    with pytest.raises(ValueError): taskteacher(dict(public['context'], world={}), events, 2)
    with pytest.raises(ValueError): taskteacher(public['context'], events, 1)
    with pytest.raises(ValueError): taskteacher(public['context'], events[::-1], 2)
    taskteacher.cfg['max_history_records'] = 1
    with pytest.raises(ValueError, match='truncation'): taskteacher(public['context'], events, 2)


def test_short_bank_balance_prefixes_and_controlled_pairing(taskteacher):
    bank = ShortHistoryBank()
    assert len(bank.episodes) == 64
    assert {len(e['events']) for e in bank.episodes} == {1, 2, 4}
    assert all(len(i['events']) == i['prefix'] for i in bank.items)
    sampled = [bank.sample(u, random.Random(u))[2] for u in range(140)]
    assert all(sampled.count(key) == 20 for key in bank.keys)
    for i in range(0, 64, 2):
        a, b = bank.episodes[i:i + 2]
        assert a['context'] == b['context']
        assert all(x['location'] != y['location'] for x, y in zip(a['events'], b['events']))
    report = evaluate_short_history(taskteacher, ShortHistoryBank(count=6))
    assert report['status'] == 'completed' and report['fact_pairs'] > 0
    assert not short_history_gate(report)['passed']
    assert not short_history_gate(dict(report, status='time_limit'))['passed']


class FakeValidation:
    split = 'val'
    def __len__(self): return 4
    def load(self, index): return {'steps': [None]}, None, None


def full_report():
    return dict(intervention_fixture(), split='val', full_prefixes=True, scenes=4, source='teacher')


def test_full_gates_reject_partial_and_all_unknown_collapse():
    dataset, report = FakeValidation(), full_report()
    gate = full_teacher_gate(report, 1., dataset)
    assert gate['passed'] and gate['authorizes_flow']
    for changed in (dict(status='time_limit'), dict(full_prefixes=False), dict(scenes=3)):
        assert not full_teacher_gate(dict(report, **changed), 1., dataset)['passed']
    teacher = copy.deepcopy(report['summary']['normal'])
    assert retention_gate(teacher, report, dataset)['passed']
    report['summary']['normal']['balanced']['observed_at']['unknown']['top1'] = .1
    result = retention_gate(teacher, report, dataset)
    assert not result['passed'] and not result['checks']['observed_at/unknown']
    assert not retention_gate(teacher, dict(report, status='time_limit'), dataset)['passed']
    best = full_report()
    bad = full_report()
    bad['summary']['normal']['balanced']['last_seen']['known']['top1'] = 0.
    bad['summary']['normal']['quality'] = 1.1
    assert selection_key(best) > selection_key(bad)


def test_toy_and_pilot_cannot_create_targets(taskteacher, sample, tmp_path):
    data = tmp_path / 'data'
    write_dataset(data, sample)
    weights = model_state(taskteacher)
    assets = asset_identity(taskteacher.cfg)
    saved = dict(format_version=3, phase='teacher', config=taskteacher.cfg, model=weights,
                 asset_identity=assets, target_space_id=state_id(weights, {'config': taskteacher.cfg, 'assets': assets}))
    for gate in ({'passed': True}, {'passed': True, 'scope': 'controlled_training', 'authorizes_flow': False}):
        saved['quality_gate'] = gate
        with pytest.raises(ValueError): require_flow_target(saved)
        with pytest.raises(ValueError): cache_teacher(taskteacher, saved, data, tmp_path / 'targets')
    saved['quality_gate'] = {'passed': True, 'scope': 'full_validation', 'authorizes_flow': True}
    with torch.no_grad():
        cache_teacher(taskteacher, saved, data, tmp_path / 'targets')
    dataset = LoadedTrajectories(data, 'train')
    targets = TargetCache(tmp_path / 'targets', dataset, saved['target_space_id'])
    assert targets.load(0, sample[0], torch.device('cpu')).shape == (4, 4, 32)
    with pytest.raises(ValueError): TargetCache(tmp_path / 'targets', dataset, 'old-glm-id')
    student = student_from_teacher(saved, torch.device('cpu'), TinyText(), pretrained=False)
    memory = student.reset(sample[0]['context'])
    student.read(memory, current_query(sample[0], 0)).sum().backward()
    assert all(p.grad is None for p in student.reader.parameters())
    assert not any('glm' in k for k in student.state_dict())


def test_task_training_resume_preserves_latest_optimizer(taskteacher, sample, tmp_path, monkeypatch):
    import latentworld.task_training as training
    write_dataset(tmp_path / 'data', sample)
    probe = dict(intervention_fixture(), fact_switch_accuracy=0.)
    monkeypatch.setattr(training, 'evaluate_short_history', lambda *a, **k: copy.deepcopy(probe))
    result = train_task_stage(taskteacher, tmp_path / 'data', tmp_path / 'out', 'toy', 2, time.time() + 60)
    assert result['status'] == 'quality_gate_failed'
    checkpoint = read_checkpoint(tmp_path / 'out/checkpoint.pt')
    assert checkpoint['updates'] == 2 and checkpoint['pending_final']
    latest = copy.deepcopy(checkpoint['model'])
    result = train_task_stage(taskteacher, tmp_path / 'data', tmp_path / 'out', 'toy', 2, time.time() + 60, resume=True)
    after = read_checkpoint(tmp_path / 'out/checkpoint.pt')
    assert result['updates'] == 2
    assert all(torch.equal(v, after['model'][k]) for k, v in latest.items())
    assert not read_checkpoint(tmp_path / 'out/best.pt')['quality_gate']['authorizes_flow']
    with pytest.raises(FileExistsError):
        train_task_stage(taskteacher, tmp_path / 'data', tmp_path / 'out', 'toy', 2, time.time() + 60)


def test_interrupted_validation_resumes_before_more_updates(taskteacher, sample, tmp_path, monkeypatch):
    import latentworld.task_training as training
    write_dataset(tmp_path / 'data', sample)
    monkeypatch.setattr(training, 'evaluate_short_history', lambda *a, **k: {'status': 'time_limit'})
    result = train_task_stage(taskteacher, tmp_path / 'data', tmp_path / 'out', 'toy', 3, time.time() + 60)
    assert result['status'] == 'time_limit'
    checkpoint = read_checkpoint(tmp_path / 'out/checkpoint.pt')
    assert checkpoint['updates'] == 2 and checkpoint['pending_validation']
    result = train_task_stage(taskteacher, tmp_path / 'data', tmp_path / 'out', 'toy', 3, time.time() + 60, resume=True)
    assert result['updates'] == 2  # pending validation, not update 3, must run next


def test_budget_reuses_total_and_round_caps():
    cfg = dict(total_gpu_hours=24, round_gpu_hours=8, completion_buffer_minutes=80)
    assert budget_deadline(1000, 999999, cfg, 4 * 3600, 0) == 1000 + 8 * 3600 - 4800
    assert budget_deadline(1000, 999999, cfg, 22 * 3600, 3600) == 1000 + 2 * 3600 - 4800
    assert budget_deadline(1000, 999999, cfg, 10 * 3600, 7 * 3600) < 1000


def test_source_repair_keeps_round_and_stage_budget(tmp_path):
    budget = dict(round_gpu_hours=8, round_jobs=['job1'], inherited_stage_seconds={'preflight': 2.})
    write_json(tmp_path / 'pipeline.json', {'stages': [dict(name='preflight', job_id='job1',
        started=1005., finished=1021., allocation_start=1000.)]})
    jobs, used = inherited_round(tmp_path, budget, {'job1': 21})
    assert jobs == ['job1'] and used == {'preflight': 18.}
    cfg = dict(total_gpu_hours=24, round_gpu_hours=8, completion_buffer_minutes=80)
    assert budget_deadline(2000, 999999, cfg, 11287, 21) == 2000 + 8 * 3600 - 21 - 4800


def test_preflight_separates_mode_difference_from_permutation(taskteacher, sample, tmp_path, monkeypatch):
    sample[0]['steps'][0]['query']['description'] = 'blue_bowl'
    write_dataset(tmp_path / 'data', sample)
    encode = taskteacher.encode_records
    def mode_shift(records):
        return encode(records) + (.002 if taskteacher.training else 0.)
    monkeypatch.setattr(taskteacher, 'encode_records', mode_shift)
    report = preflight(taskteacher, tmp_path / 'data', tmp_path / 'preflight', time.time() + 60)
    assert report['status'] == 'completed'
    for split in ('train', 'val'):
        assert report[split]['checks']['records_set_invariant']
        assert report[split]['differences']['train_vs_eval_max_abs'] > .001
        assert report[split]['differences']['record_permutation_max_abs'] < 1e-4


def test_preflight_keeps_rejecting_real_order_dependence(taskteacher, sample, tmp_path, monkeypatch):
    sample[0]['steps'][0]['query']['description'] = 'blue_bowl'
    write_dataset(tmp_path / 'data', sample)
    encode = taskteacher.encode_records
    first = prefix_records(sample[0]['context'], [s['observation'] for s in sample[0]['steps']], 3)[0]
    def order_dependent(records):
        return encode(records) + (.01 if records[0] != first else 0.)
    monkeypatch.setattr(taskteacher, 'encode_records', order_dependent)
    with pytest.raises(RuntimeError, match='preflight failed'):
        preflight(taskteacher, tmp_path / 'data', tmp_path / 'preflight', time.time() + 60)
    report = read_json(tmp_path / 'preflight/status.json')
    assert report['status'] == 'failed' and not report['train']['checks']['records_set_invariant']
    assert report['train']['differences']['record_permutation_max_abs'] > .001


def test_full_evaluation_never_invents_last_state(taskteacher, sample, tmp_path):
    write_dataset(tmp_path / 'data', sample)
    val = LoadedTrajectories(tmp_path / 'data', 'val')
    report = evaluate_memories(taskteacher, val, full=True)
    state = [r for r in report['rows']['normal'] if r['bank'] == 'state']
    assert [r['prefix'] for r in state] == [0, 1, 2]
    horizon = horizon_metrics(report, horizons=(3,))['3']
    assert horizon['tasks']['location_accuracy'] is None and horizon['tasks']['state_queries'] == 0
    assert any(r['prefix'] == 3 and r['bank'] != 'state' for r in report['rows']['normal'])


def test_task_teacher_student_rollout_training_paths(taskteacher, sample, tmp_path, monkeypatch):
    """Exercise gradients/cache/new phase resume, with controlled metric fixtures."""
    import latentworld.task_training as training
    sample[0]['steps'][0]['query']['description'] = 'blue_bowl'
    data = tmp_path / 'data'
    write_dataset(data, sample)
    def evaluated(*args, **kwargs):
        result = full_report()
        result.update(scenes=1, full_prefixes=kwargs.get('full', True), source=kwargs.get('source', 'teacher'))
        result['summary']['normal']['state_queries'] = 3
        return result
    monkeypatch.setattr(training, 'evaluate_memories', evaluated)
    monkeypatch.setattr(training, 'counterfactual_check', lambda *a, **k: {'accuracy': 1.})
    result = train_task_stage(taskteacher, data, tmp_path / 'teacher', 'teacher', 2, time.time() + 60)
    assert result['status'] == 'completed'
    saved = read_checkpoint(tmp_path / 'teacher/best.pt', 'teacher')
    assert saved['quality_gate']['authorizes_flow']
    taskteacher.load_state_dict(saved['model'])
    with torch.no_grad(): cache_teacher(taskteacher, saved, data, tmp_path / 'targets')
    student = student_from_teacher(saved, torch.device('cpu'), TinyText(), pretrained=False)
    frozen = copy.deepcopy(student.reader.state_dict())
    arguments = dict(cache_dir=tmp_path / 'targets', target_space_id=saved['target_space_id'],
                     teacher_metrics=saved['final_validation']['summary']['normal'])
    for phase in ('student', 'rollout'):
        result = train_task_stage(student, data, tmp_path / phase, phase, 2, time.time() + 60, **arguments)
        assert result['status'] == 'completed' and result['gate']['passed']
        latest = read_checkpoint(tmp_path / phase / 'checkpoint.pt')
        result = train_task_stage(student, data, tmp_path / phase, phase, 2, time.time() + 60, resume=True, **arguments)
        assert result['updates'] == 2
        after = read_checkpoint(tmp_path / phase / 'checkpoint.pt')
        assert all(torch.equal(v, after['model'][k]) for k, v in latest['model'].items())
    assert all(torch.equal(v, student.reader.state_dict()[k]) for k, v in frozen.items())
