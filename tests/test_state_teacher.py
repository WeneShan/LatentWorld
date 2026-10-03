"""Real-state supervision boundaries and independent current/latest acceptance."""
import copy
from dataclasses import replace
import random
import time
from types import SimpleNamespace

import pytest
import torch

from test_flow import TinyText, cfg, sample, write_dataset
from test_v3 import v3cfg
from test_binding import FactOracle
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.flow_artifacts import (atomic_save, build_teacher, export_student, load_student, model_state,
                                       read_checkpoint, require_flow_target, student_from_teacher)
from latentworld.flow_data import Query, current_query
from latentworld.flow_model import task_losses
from latentworld.state_data import (augment_prefix, latest_pools, rename_evidence, rename_examples,
                                    replace_latest_observed_fact, seen_locations, state_supervision,
                                    world_movement_flags)
from latentworld.state_metrics import (enrich_state_report, reference_sanity, state_memory_gate,
                                      state_selection_key, state_teacher_gate)
from latentworld.state_pipeline import initialize, validate_state_config
from latentworld.state_teacher import StateHistoryTeacher, state_records
from latentworld.state_training import train_state_teacher
from latentworld.task_curriculum import ShortHistoryBank
from latentworld.v3_metrics import aggregate, fit_prior, scored_row


@pytest.fixture
def statecfg(v3cfg):
    return dict(v3cfg, teacher_backend='state_history', reader_type='fact_time_attention', time_features=8,
                max_history_records=2048, temporal_pair_weight=0, state_weight=1., history_weight=.5,
                training_fraction=.7, stage_updates={'teacher': 2}, validation_every=2,
                validation_prefix_stride=1, checkpoint_every=1, sanity_permutations=4,
                minimum_location_accuracy=.2, accuracy_margin=.05, latest_threshold=.8)


def test_real_supervision_never_uses_the_target_steps_observation(statecfg, sample):
    public, labels = copy.deepcopy(sample)
    examples, _ = state_supervision(public, labels, 1, random.Random(0))
    assert examples[0][0] == current_query(public, 1)
    assert examples[0][1] == ('location 01',)  # Next truth, not last observed location 00.
    assert next(p for q, p in examples if q.kind == 'last_seen') == ('location 00',)
    assert {q.kind for q, _ in examples} == {'current_location', 'last_seen'}
    model = StateHistoryTeacher(statecfg, TinyText()).eval()
    evidence = [s['observation'] for s in public['steps'][:1]]
    before = model(public['context'], evidence, 1)
    public['steps'][1]['observation']['location'] = 'location 00'
    labels['steps'][1]['positive_locations'] = ['location 00']
    after = model(public['context'], [s['observation'] for s in public['steps'][:1]], 1)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    changed, _ = state_supervision(public, labels, 1, random.Random(0))
    assert changed[0][1] != examples[0][1]
    assert all(q.kind == 'last_seen' for q, _ in state_supervision(public, labels, 3, random.Random(0))[0])


def test_public_layout_is_encoded_without_hidden_objects(statecfg, sample):
    public, labels = sample
    records = state_records(public['context'], [], 0)
    assert any('table' in r['text'] and 'location 00' in r['text'] for r in records)
    assert all(r['event_time'] is None for r in records)
    assert 'world' not in str(records) and 'public-test-label-only' not in str(records)
    with pytest.raises(ValueError): state_records(dict(public['context'], world=labels['steps'][0]['world']), [], 0)
    model = StateHistoryTeacher(statecfg, TinyText())
    memory = model(public['context'], [s['observation'] for s in public['steps'][:2]], 2)
    assert memory.shape == (1, statecfg['slots'], statecfg['dimension'])
    examples, _ = state_supervision(public, labels, 2, random.Random(0))
    parts = task_losses(model.reader, memory, examples)
    (parts['state'] + parts['history']).backward()
    assert model.bottleneck.queries.grad.abs().sum() > 0
    assert model.reader.time_encoder.project[0].weight.grad.abs().sum() > 0


def test_real_id_bijection_remaps_evidence_queries_and_labels(sample):
    public, labels = copy.deepcopy(sample)
    original = digest(public)
    mapping = {'location 00': 'location 01', 'location 01': 'location 00'}
    events = [s['observation'] for s in public['steps'][:2]]
    examples, _ = state_supervision(public, labels, 2, random.Random(0))
    context, altered = rename_evidence(public['context'], events, mapping)
    queries = rename_examples(examples, mapping)
    assert context['nodes'][0]['id'] == 'location 01' and context['nodes'][0]['description'] == 'table'
    assert altered[0]['location'] == 'location 01' and altered[1]['location'] == 'location 00'
    assert queries[0][1] == ('location 00',)
    assert queries[0][0].candidates == ('location 01', 'location 00')
    assert digest(public) == original
    with pytest.raises(ValueError): rename_evidence(public['context'], events, {'location 00': 'location 01'})


def test_latest_fact_change_preserves_coobserved_objects_and_earlier_events(sample):
    public, _ = copy.deepcopy(sample)
    events = [s['observation'] for s in public['steps']]
    other = dict(description='blue_book', category='book', label='book', relation='onTop')
    events[-1]['records'].append(other)
    before = digest(events)
    changed = replace_latest_observed_fact(public['context'], events, 'red_cup', 'location 00')
    assert changed[:2] == events[:2]
    assert seen_locations(changed, 'red_cup') == {1: {'location 00'}, 2: {'location 01'}, 3: {'location 00'}}
    assert seen_locations(changed, 'blue_book') == seen_locations(events, 'blue_book') == {3: {'location 01'}}
    assert max(e['time'] for e in changed) == 3 and len({e['event_id'] for e in changed}) == len(changed)
    assert digest(events) == before


def test_world_movement_is_label_only_and_requires_same_object_id(sample):
    public, labels = copy.deepcopy(sample)
    assert world_movement_flags(public, labels) == [False, True, True]
    for i, step in enumerate(labels['steps']):
        for records in step['world'].values():
            for record in records:
                record['object_id'] = f'new-object-{i}'
    assert world_movement_flags(public, labels) == [False, False, False]


def passing_report():
    rows = {k: [] for k in ('normal', 'zero', 'other_scene', 'row_permuted')}
    for scene in range(2):
        for kind in ('current_location', 'last_seen', 'observed_at', 'observed_location_changed'):
            for bucket in ('known', 'unknown') if kind != 'current_location' else ('known',):
                options = ('location 00', 'location 01', 'unknown') if kind != 'observed_location_changed' else ('changed', 'unchanged', 'unknown')
                q = Query(kind, 'red_cup', options, 2, 2 if kind.startswith('observed') else None,
                          1 if kind == 'observed_location_changed' else None)
                positive = (options[1] if bucket == 'known' else 'unknown',)
                values = torch.tensor([[8. if c in positive else -8. for c in options]])
                wrong = torch.tensor([[8., -8., -8.]])
                for variant, logits in (('normal', values), ('row_permuted', values), ('zero', torch.zeros_like(values)), ('other_scene', wrong)):
                    rows[variant].append(scored_row(logits, q, positive, scene, 1, 'state' if kind == 'current_location' else 'balanced'))
    baselines = {k: dict(accuracy=.1, ndcg=.2, ndcg_gain={'ci95': [.2, .3]}, moved_accuracy=.1)
                 for k in ('category_prior', 'last_observed_then_prior')}
    report = dict(status='completed', split='val', full_prefixes=True, scenes=2, expected_scenes=2,
                  expected_state_queries=2, rows=rows, summary={k: aggregate(v) for k, v in rows.items()},
                  baseline_comparisons=baselines, random_expectation={'accuracy': 1/3},
                  moved_objects={'normal': {'count': 2, 'accuracy': 1.}})
    sanity = dict(status='completed', summary={
        'candidate_order': dict(count=8, accuracy=1., original_accuracy=1., consistency=1., max_delta=0.),
        'location_ids': dict(count=8, accuracy=1., original_accuracy=1., consistency=1.),
        'latest_fact_pair': dict(count=4, expected=4, accuracy=1.),
        'observed_moved_latest': dict(count=2, accuracy=1.)})
    sanity['summary']['by_task'] = {kind: {variant: copy.deepcopy(sanity['summary'][variant])
        for variant in ('candidate_order', 'location_ids')} for kind in ('current_location', 'last_seen')}
    return report, sanity


def test_auxiliary_temporal_failure_cannot_block_mainline_or_select_weights(statecfg):
    report, sanity = passing_report()
    original_gate = state_teacher_gate(report, sanity, statecfg)
    assert original_gate['passed'] and original_gate['authorizes_flow']
    original_key = state_selection_key(report, original_gate)
    for variant, rows in report['rows'].items():
        for row in rows:
            if row['kind'] in ('observed_at', 'observed_location_changed'):
                row.update(hit=0., ndcg=0., logits=[0.] * len(row['candidates']))
        report['summary'][variant] = aggregate(rows)
    gate = state_teacher_gate(report, sanity, statecfg)
    assert gate['passed'] and gate['capability_profile'] == 'current_latest'
    assert state_selection_key(report, gate) == original_key
    report['summary']['normal']['location_accuracy'] = .05
    assert not state_teacher_gate(report, sanity, statecfg)['passed']


def test_partial_validation_missing_controls_or_memory_independence_block_flow(statecfg):
    report, sanity = passing_report()
    report['full_prefixes'] = False
    assert not state_teacher_gate(report, sanity, statecfg)['authorizes_flow']
    assert state_teacher_gate(report, sanity, statecfg, full_required=False)['passed']
    assert not state_teacher_gate(report, sanity, statecfg, full_required=False)['authorizes_flow']
    report['full_prefixes'] = True
    assert not state_teacher_gate(report, dict(sanity, status='time_limit'), statecfg)['passed']
    report['rows']['other_scene'] = copy.deepcopy(report['rows']['normal'])
    assert not state_memory_gate(report)['passed']
    assert not state_teacher_gate(report, sanity, statecfg)['authorizes_flow']


@pytest.mark.parametrize('kind', ['current_location', 'last_seen'])
def test_reference_aggregate_cannot_hide_a_failing_task(statecfg, kind):
    report, sanity = passing_report()
    task = sanity['summary']['by_task'][kind]
    task['location_ids'].update(consistency=.9, accuracy=.9)
    # The aggregate would pass the old gate, while this task loses 10 points.
    assert sanity['summary']['location_ids']['consistency'] == 1
    gate = state_teacher_gate(report, sanity, statecfg)
    assert not gate['authorizes_flow']
    assert not gate['checks'][kind + '/location_ids/consistency']
    assert not gate['checks'][kind + '/location_ids/accuracy_retained']
    del sanity['summary']['by_task'][kind]
    assert not state_teacher_gate(report, sanity, statecfg)['passed']


def test_reader_factory_and_deployment_keep_shared_time_without_glm(statecfg, sample, tmp_path, monkeypatch):
    import latentworld.flow_artifacts as artifacts
    monkeypatch.setattr(artifacts, 'TextEncoder', lambda *a, **k: TinyText())
    model = build_teacher(statecfg, torch.device('cpu'))
    assert isinstance(model, StateHistoryTeacher) and not hasattr(model, 'llm')
    teacher = dict(format_version=3, phase='teacher', config=statecfg, model=model_state(model), target_space_id='test',
                   quality_gate=dict(passed=True, scope='full_validation', authorizes_flow=True, capability_profile='current_latest'))
    require_flow_target(teacher)
    bad = copy.deepcopy(teacher)
    bad['quality_gate']['capability_profile'] = 'episodic'
    with pytest.raises(ValueError): require_flow_target(bad)
    student = student_from_teacher(teacher, torch.device('cpu'), TinyText(), pretrained=False)
    assert not any(p.requires_grad for p in student.reader.parameters())
    saved = dict(teacher, phase='student', model=model_state(student))
    atomic_save(tmp_path / 'student.pt', saved)
    export_student(tmp_path / 'student.pt', tmp_path / 'online.pt')
    deployed, metadata = load_student(tmp_path / 'online.pt', torch.device('cpu'), TinyText())
    assert metadata['config']['time_features'] == statecfg['time_features']
    memory = torch.randn(1, statecfg['slots'], statecfg['dimension'])
    q = current_query(sample[0], 1)
    torch.testing.assert_close(student.reader(memory, q), deployed.reader(memory, q))


def test_real_reference_checks_use_all_ids_and_preserve_label_equivalence(statecfg):
    bank = ShortHistoryBank(count=6)
    episodes = bank.episodes[4:6]
    values = []
    for episode in episodes:
        public = dict(seed=episode['seed'], context=episode['context'], steps=[
            dict(query=dict(description='red_cup', label='cup', category='cup'), observation=e) for e in episode['events']])
        labels = dict(seed=episode['seed'], steps=[dict(positive_locations=['location 00']) for e in episode['events']])
        values.append((public, labels, None))
    class Dataset:
        def __len__(self): return len(values)
        def load(self, i): return values[i]
    oracle = FactOracle()
    oracle.cfg = statecfg
    result = reference_sanity(oracle, Dataset())
    assert result['status'] == 'completed'
    assert result['summary']['candidate_order']['consistency'] == result['summary']['location_ids']['consistency'] == 1
    for task in result['summary']['by_task'].values():
        assert task['candidate_order']['consistency'] == task['location_ids']['consistency'] == 1
        assert task['candidate_order']['count'] > 0
    assert result['summary']['latest_fact_pair']['accuracy'] == 1
    assert result['summary']['observed_moved_latest']['accuracy'] == 1
    assert result['summary']['latest_fact_pair']['count'] == result['summary']['latest_fact_pair']['expected'] == 4
    assert reference_sanity(oracle, Dataset(), deadline=time.time() - 1)['status'] == 'time_limit'


def test_mainline_training_resume_preserves_sampler_and_does_not_supervise_temporal(statecfg, sample, tmp_path, monkeypatch):
    import latentworld.state_training as training
    write_dataset(tmp_path / 'data', sample)
    report, sanity = passing_report()
    report['summary']['normal']['location_accuracy'] = .1
    evaluate = lambda *a, **k: copy.deepcopy(report)
    monkeypatch.setattr(training, 'evaluate_state_teacher', evaluate)
    monkeypatch.setattr(training, 'reference_sanity', lambda *a, **k: copy.deepcopy(sanity))
    captured = []
    original = training.task_losses
    def loss(reader, memory, examples):
        captured.extend(q.kind for q, _ in examples)
        return original(reader, memory, examples)
    monkeypatch.setattr(training, 'task_losses', loss)
    provenance = dict(dataset_id='tiny', asset_identity='tiny', sources={})
    model = StateHistoryTeacher(statecfg, TinyText())
    initial = copy.deepcopy(model.state_dict())
    def run(m, dest, resume=False):
        return train_state_teacher(m, tmp_path / 'data', tmp_path / dest, time.time() + 60, provenance, resume)
    assert run(model, 'full')['status'] == 'quality_gate_failed'
    calls = []
    def interrupt(*a, **k):
        calls.append(None)
        return dict(report, status='time_limit') if len(calls) == 2 else evaluate()
    monkeypatch.setattr(training, 'evaluate_state_teacher', interrupt)
    other = StateHistoryTeacher(statecfg, TinyText())
    other.load_state_dict(initial)
    result = run(other, 'resumed')
    assert result['status'] == 'time_limit' and result['pending_validation']
    monkeypatch.setattr(training, 'evaluate_state_teacher', evaluate)
    assert run(StateHistoryTeacher(statecfg, TinyText()), 'resumed', True)['status'] == 'quality_gate_failed'
    a, b = [read_checkpoint(tmp_path / p / 'checkpoint.pt', 'teacher') for p in ('full', 'resumed')]
    assert a['updates'] == b['updates'] == 2 and a['sampler'] == b['sampler']
    assert a['supervision_rng'] == b['supervision_rng']
    assert set(captured) <= {'current_location', 'last_seen'}
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
    with pytest.raises(ValueError): require_flow_target(a)


def test_real_baselines_use_only_prefix_evidence_and_movement_is_scored_separately(sample):
    public, labels = sample
    class Dataset:
        entries = [{'seed': 0}]
        def __len__(self): return 1
        def load(self, i): return public, labels, None
    rows = [scored_row(torch.tensor([[0., 1.]]), current_query(public, p), tuple(labels['steps'][p]['positive_locations']), 0, p, 'state')
            for p in range(len(public['steps']))]
    report = dict(rows={'normal': rows}, summary={'normal': aggregate(rows)}, status='completed')
    enriched = enrich_state_report(report, Dataset(), {})
    assert enriched['moved_objects']['normal']['count'] == 2
    # Empty/category tie chooses location 00 at t=1; latest observation still says 00 at t=2.
    # Using the target-step observation illegally would score all 3 instead of 2.
    assert enriched['baseline_comparisons']['last_observed_then_prior']['accuracy'] == pytest.approx(2/3)


def test_mainline_budget_inherits_temporal_spend_without_resetting_round(tmp_path, monkeypatch):
    import latentworld.state_pipeline as state
    import latentworld.task_pipeline as task
    config = read_json(ROOT / 'configs/state_teacher.json')
    validate_state_config(config)
    parent = tmp_path / 'parent'
    write_json(parent / 'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8, diagnostic_gpu_hours=4,
        jobs=['earlier', 'round_before', 'temporal'], round_jobs=['round_before', 'temporal'],
        diagnostic_jobs=['temporal'], inherited_stage_seconds={}))
    (parent / 'bottleneck_observed_at').mkdir()
    (parent / 'bottleneck_observed_at/best.pt').write_bytes(b'identity-only')
    data = tmp_path / 'data'
    write_json(data / 'manifest.json', dict(steps=100, splits={
        'train': [dict(prefix=f'train/{i}', seed=i) for i in range(100)],
        'val': [dict(prefix=f'val/{i}', seed=10000+i) for i in range(20)], 'test': []}))
    charges = {'earlier': 11266, 'round_before': 2995, 'temporal': 3762}
    monkeypatch.setattr(task, 'elapsed_job', lambda j: charges[j])
    monkeypatch.setattr(task, 'source_manifest', lambda: {})
    monkeypatch.setattr(state, 'inherited_current_gate', lambda p: dict(passed=True, authorizes_flow=False,
        capability_profile='current_latest', scope='controlled_warm_start_only'))
    initialize(tmp_path / 'run', config, data, parent)
    ledger = read_json(tmp_path / 'run/budget.json')
    assert ledger['charged_prior_gpu_seconds'] == 18023
    assert ledger['charged_round_gpu_seconds'] == 6757
    assert ledger['round_remaining_gpu_seconds'] == 22043
    assert ledger['retired_temporal_diagnostic']['charged_gpu_seconds'] == 3762
    assert read_json(tmp_path / 'run/run.json')['flow_started'] is False
    # Repaired source inherits the interrupted mainline's time, warm origin and retired ledger.
    ledger['jobs'].append('interrupted')
    ledger['round_jobs'].append('interrupted')
    charges['interrupted'] = 214
    write_json(tmp_path / 'run/budget.json', ledger)
    initialize(tmp_path / 'repair', config, data, tmp_path / 'run')
    repaired = read_json(tmp_path / 'repair/budget.json')
    assert repaired['charged_prior_gpu_seconds'] == 18237
    assert repaired['charged_round_gpu_seconds'] == 6971
    assert repaired['round_remaining_gpu_seconds'] == 21829
    assert repaired['retired_temporal_diagnostic'] == ledger['retired_temporal_diagnostic']
    old = read_json(tmp_path / 'run/run.json')
    new = read_json(tmp_path / 'repair/run.json')
    assert new['warm_start'] == old['warm_start']
    assert new['warm_start_sha256'] == old['warm_start_sha256']
    (parent / 'bottleneck_observed_at/best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='bytes have changed'):
        state.resolve_warm_start(tmp_path / 'run')
    for key, value in [('temporal_hard_gate', True), ('temporal_pair_weight', 1), ('minimum_location_accuracy', .1)]:
        with pytest.raises(ValueError): validate_state_config(dict(config, **{key: value}))
