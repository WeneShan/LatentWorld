"""Past-time binding, same-memory supervision and fail-closed stage transitions."""
import copy
from dataclasses import replace
import time

import pytest
import torch

from test_flow import TinyText, cfg
from test_v3 import v3cfg
from test_binding import FactOracle, bindingcfg
from latentworld.binding_metrics import candidate_sanity, evaluate_binding, latest_fact_sanity
from latentworld.binding_model import BindingTeacher, fact_records
from latentworld.binding_losses import temporal_pair_loss
from latentworld.binding_training import read_binding_checkpoint, train_binding
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.flow_data import Query
from latentworld.task_curriculum import OPTIONS, ShortHistoryBank
from latentworld.temporal_data import TemporalBindingSampler
from latentworld.temporal_metrics import BUCKETS, temporal_breakdown, temporal_renaming_sanity
from latentworld.temporal_model import TemporalTeacher, load_temporal_warm_start
from latentworld.temporal_pipeline import (TASKS, finish_probe, initialize, previous_checkpoint,
                                          validate_temporal_config)


@pytest.fixture
def temporalcfg(bindingcfg):
    return dict(bindingcfg, time_features=8, temporal_supervision=True, temporal_acceptance=True,
                temporal_pair_weight=1., temporal_threshold=.95, rename_augmentation=True,
                pair_weight=1., current_threshold=.98, candidate_consistency_threshold=.99,
                renamed_threshold=.95, moved_renamed_threshold=.95, evaluate_length_probes=False,
                stage_updates={stage: 2 for stage in TASKS})


def test_evidence_and_query_use_the_same_clock_with_gradients(temporalcfg):
    model = TemporalTeacher(temporalcfg, TinyText()).eval()
    item = ShortHistoryBank(count=6).items[-1]
    records = fact_records(item['context'], item['events'], item['time'])
    clock = model.reader.time_encoder
    assert [name for name, module in model.named_modules() if module is clock] == ['reader.time_encoder']
    assert not torch.allclose(clock([1]), clock([2]))
    expected = model.fact_time_norm(model.adapter(records) + clock([r['event_time'] for r in records])[None])
    torch.testing.assert_close(model.fact_values(records), expected)
    model.fact_values(records)[..., 0].sum().backward()
    assert clock.project[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    q = next(q for q, _ in item['examples'] if q.kind == 'observed_at')
    model.reader.query_values(q)[..., 0].sum().backward()
    assert clock.project[0].weight.grad.abs().sum() > 0
    empty = fact_records(item['context'], [], 0)
    torch.testing.assert_close(model.fact_values(empty), model.fact_time_norm(model.adapter(empty)))
    with pytest.raises(ValueError): clock([-1])
    with pytest.raises(ValueError): clock([float('nan')])


def test_temporal_reads_preserve_memory_only_and_set_contracts(temporalcfg):
    model = TemporalTeacher(temporalcfg, TinyText()).eval()
    item = ShortHistoryBank(count=6).items[-1]
    records = fact_records(item['context'], item['events'], item['time'])
    for compressed in (False, True):
        model.set_compression(compressed)
        memory = model.encode_records(records)
        reversed_memory = model.encode_records(records[::-1])
        before = memory.clone()
        for q, _ in item['examples']:
            result = model.reader(memory, q)
            torch.testing.assert_close(result, model.reader(reversed_memory, q), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(result, model.reader(memory.flip(1), q), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(result, model.reader(memory, replace(q, candidates=q.candidates[::-1])).flip(-1))
            zero = model.reader(torch.zeros_like(memory), q)
            assert torch.equal(zero, zero[:, :1].expand_as(zero))
        assert torch.equal(memory, before)


def test_legacy_upgrade_only_initializes_named_time_modules(temporalcfg):
    old = BindingTeacher(temporalcfg, TinyText())
    saved = {'model': copy.deepcopy(old.state_dict())}
    model = TemporalTeacher(temporalcfg, TinyText())
    initialized = load_temporal_warm_start(model, saved)
    assert 'reader.time_encoder.project.0.weight' in initialized
    for key, value in saved['model'].items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)
    assert load_temporal_warm_start(model, {'model': model.state_dict()}) == []
    saved['model'].pop('reader.keys.weight')
    with pytest.raises(ValueError): load_temporal_warm_start(model, saved)


def test_same_memory_time_pairs_are_observed_conflicts_and_balance_unknowns():
    bank = ShortHistoryBank(count=6)
    before = digest(bank.manifest())
    sampler = TemporalBindingSampler(bank, TASKS['direct_observed_at'], 0)
    for _ in range(24):
        item, _, q, _, _, _ = sampler.moving_pair()
        known, unknown = sampler.temporal_batch(item, q.subject)
        (a, pa), (b, pb) = known
        assert replace(a, at_time=b.at_time) == b and a.at_time < b.at_time
        assert pa != pb and pa != ('unknown',) and pb != ('unknown',)
        for query, target in known:
            assert any(e['time'] == query.at_time and e['location'] == target[0]
                       and any(o['description'] == query.subject for o in e['records']) for e in item['events'])
        assert len(unknown) == 2 and all(p == ('unknown',) for _, p in unknown)
        assert all((q, p) in item['examples'] for q, p in known + unknown)
    assert sampler.temporal_counts == dict(earlier_known=24, latest_known=24, unknown=48)
    assert digest(bank.manifest()) == before
    saved = copy.deepcopy(sampler.state_dict())
    other = TemporalBindingSampler(bank, TASKS['direct_observed_at'], 33)
    other.load_state_dict(saved)
    def batch(s):
        base = s.next()
        item, _, q, _, _, _ = s.moving_pair()
        return base, s.temporal_batch(item, q.subject)
    assert [batch(sampler) for _ in range(30)] == [batch(other) for _ in range(30)]
    assert sampler.temporal_counts == other.temporal_counts
    saved.pop('temporal_version')
    with pytest.raises(ValueError): other.load_state_dict(saved)


def test_temporal_pair_gradients_select_old_and_new_answers():
    a = Query('observed_at', 'red_cup', OPTIONS + ('unknown',), 4, 1)
    b = replace(a, at_time=3)
    x, y = [torch.zeros(1, 5, requires_grad=True) for _ in range(2)]
    loss = temporal_pair_loss(x, y, a, b, (OPTIONS[0],), (OPTIONS[2],))
    loss.backward()
    assert x.grad[0, 0] < 0 < x.grad[0, 2]
    assert y.grad[0, 2] < 0 < y.grad[0, 0]
    for bad in (replace(b, subject='blue_book'), replace(b, time=5), replace(b, at_time=1),
                replace(b, candidates=b.candidates[::-1])):
        with pytest.raises(ValueError): temporal_pair_loss(x, y, a, bad, (OPTIONS[0],), (OPTIONS[2],))


def test_temporal_metrics_reject_latest_only_retrieval_and_missing_strata():
    bank = ShortHistoryBank(count=6)
    report = evaluate_binding(FactOracle(), bank, TASKS['direct_observed_at'])
    exact = temporal_breakdown(report, bank)
    assert exact['gate']['passed'] and exact['pair_accuracy'] == 1
    assert all(exact['buckets'][key]['count'] > 0 for key in BUCKETS)
    class LatestOnly(FactOracle):
        def reader(self, memory, q):
            if q.kind == 'observed_at':
                q = replace(q, kind='last_seen', at_time=None)
            return super().reader(memory, q)
    latest = evaluate_binding(LatestOnly(), bank, TASKS['direct_observed_at'])
    temporal = temporal_breakdown(latest, bank)
    assert latest['cells']['current_location'] == latest['cells']['last_seen/known'] == 1
    assert not temporal['gate']['passed'] and temporal['cells']['known_earlier_time'] < .95
    assert temporal['known_errors'] == temporal['known_errors_returned_latest'] > 0
    incomplete = copy.deepcopy(report)
    incomplete['rows']['normal'] = [r for r in incomplete['rows']['normal'] if r['at_time'] != 1]
    assert not temporal_breakdown(incomplete, bank)['gate']['passed']


def test_all_temporal_id_renamings_remap_labels_and_incomplete_never_passes():
    bank = ShortHistoryBank(count=6)
    result = temporal_renaming_sanity(FactOracle(), bank)
    assert result['gate']['passed'] and not result['gate']['authorizes_flow']
    assert result['queries'] == result['expected_queries']
    assert result['pairs'] == result['expected_pairs'] > 0
    assert set(r['transform'] for r in result['rows']) == set(range(24))
    partial = temporal_renaming_sanity(FactOracle(), bank, deadline=time.time() - 1)
    assert partial['status'] == 'time_limit' and not partial['gate']['passed']


def test_temporal_training_and_interrupted_resume_are_identical(temporalcfg, tmp_path, monkeypatch):
    import latentworld.binding_training as training
    import latentworld.temporal_metrics as temporal_metrics
    bank = ShortHistoryBank(count=6)
    phase = 'direct_observed_at'
    fixture = evaluate_binding(FactOracle(), bank, TASKS[phase])
    fixture['cells']['current_location'] = .2  # Do not terminate training from the test oracle.
    sanity = candidate_sanity(FactOracle(), bank, limits=temporalcfg)
    facts = latest_fact_sanity(FactOracle(), bank)
    time_ids = temporal_renaming_sanity(FactOracle(), bank)
    monkeypatch.setattr(training, 'gradient_probe', lambda *a, **k: {'status': 'test_not_run'})
    monkeypatch.setattr(training, 'candidate_sanity', lambda *a, **k: copy.deepcopy(sanity))
    monkeypatch.setattr(training, 'latest_fact_sanity', lambda *a, **k: copy.deepcopy(facts))
    monkeypatch.setattr(temporal_metrics, 'temporal_renaming_sanity', lambda *a, **k: copy.deepcopy(time_ids))
    evaluate = lambda *a, **k: copy.deepcopy(fixture)
    monkeypatch.setattr(training, 'evaluate_binding', evaluate)
    torch.manual_seed(19)
    model = TemporalTeacher(temporalcfg, TinyText())
    initial = copy.deepcopy(model.state_dict())
    def run(m, dest, resume=False):
        return train_binding(m, bank, tmp_path / dest, phase, time.time() + 60, {'bank': 'tiny'},
                             tasks=TASKS[phase], resume=resume)
    assert run(model, 'full')['status'] == 'quality_gate_failed'
    calls = []
    def interrupt(*a, **k):
        calls.append(None)
        return {'status': 'time_limit'} if len(calls) == 2 else evaluate()
    monkeypatch.setattr(training, 'evaluate_binding', interrupt)
    model = TemporalTeacher(temporalcfg, TinyText())
    model.load_state_dict(initial)
    result = run(model, 'resumed')
    assert result['status'] == 'time_limit' and result['pending_validation']
    monkeypatch.setattr(training, 'evaluate_binding', evaluate)
    assert run(TemporalTeacher(temporalcfg, TinyText()), 'resumed', True)['status'] == 'quality_gate_failed'
    a, b = [read_binding_checkpoint(tmp_path / p / 'checkpoint.pt') for p in ('full', 'resumed')]
    assert a['updates'] == b['updates'] == 2
    assert a['sampler'] == b['sampler']
    assert a['sampler']['temporal_counts'] == dict(earlier_known=2, latest_known=2, unknown=4)
    assert a['metrics']['temporal_pair_loss'] > 0
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
    clock = 'reader.time_encoder.project.0.weight'
    assert not torch.equal(initial[clock], a['model'][clock])


def test_failed_probe_only_allows_repair_not_compression(tmp_path):
    write_json(tmp_path / 'preflight/status.json', {'status': 'completed'})
    probe = finish_probe(tmp_path / 'direct_observed_at_probe',
                         dict(status='quality_gate_failed', gate={'passed': False}, authorizes_flow=False))
    assert probe['status'] == 'completed' and not probe['task_gate_passed'] and not probe['authorizes_compression']
    write_json(tmp_path / 'direct_observed_at/status.json', dict(status='quality_gate_failed', gate={'passed': False}))
    with pytest.raises(ValueError, match='direct_observed_at'):
        previous_checkpoint(tmp_path, 'bottleneck_observed_at')
    write_json(tmp_path / 'direct_observed_at/status.json', dict(status='completed', gate={'passed': True}))
    write_json(tmp_path / 'bottleneck_observed_at/status.json', dict(status='quality_gate_failed', gate={'passed': False}))
    with pytest.raises(ValueError, match='bottleneck_observed_at'):
        previous_checkpoint(tmp_path, 'temporal_changed')
    timed = finish_probe(tmp_path / 'timeout', {'status': 'time_limit'})
    assert timed == {'status': 'time_limit'}


def test_temporal_initialize_keeps_all_three_budget_ledgers(tmp_path, monkeypatch):
    import latentworld.binding_pipeline as binding
    config = read_json(ROOT / 'configs/binding_temporal.json')
    validate_temporal_config(config)
    parent = tmp_path / 'parent'
    bank = ShortHistoryBank()
    write_json(parent / 'curriculum.json', bank.manifest())
    (parent / 'direct_current').mkdir()
    (parent / 'direct_current/best.pt').write_bytes(b'old-direct-identity-only')
    write_json(parent / 'observed_at/selected_validation.json',
               evaluate_binding(FactOracle(), bank, TASKS['direct_observed_at']))
    (parent / 'observed_at/best.pt').write_bytes(b'old-compressed-identity-only')
    charges = {'old': 11266, 'preflight': 21, 'toy': 321, 'binding': 181, 'rename': 2472}
    write_json(parent / 'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8,
               jobs=list(charges), round_jobs=['preflight', 'toy', 'binding', 'rename'],
               diagnostic_jobs=['binding', 'rename'], inherited_stage_seconds={}))
    monkeypatch.setattr(binding, 'elapsed_job', lambda job: charges[job])
    monkeypatch.setattr(binding, 'source_manifest', lambda: {})
    monkeypatch.setattr(binding, 'binding_assets', lambda: 'test-assets')
    initialize(tmp_path / 'run', config, parent)
    ledger = read_json(tmp_path / 'run/budget.json')
    assert ledger['charged_prior_gpu_seconds'] == 14261
    assert ledger['charged_round_gpu_seconds'] == 2995
    assert ledger['charged_diagnostic_gpu_seconds'] == 2653
    assert ledger['diagnostic_remaining_gpu_seconds'] == 11747
    assert read_json(tmp_path / 'run/archived_temporal.json')['gate']['passed']
    assert read_json(tmp_path / 'run/run.json')['authorizes_flow'] is False
    for key, bad in [('temporal_threshold', .9), ('rename_augmentation', False), ('slots', 256),
                     ('completion_buffer_minutes', 20), ('temporal_pair_weight', 0)]:
        with pytest.raises(ValueError): validate_temporal_config(dict(config, **{key: bad}))
