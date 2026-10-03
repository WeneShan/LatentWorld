"""Bound facts, equivalent reference changes, memory-only reads and stage stops."""
import copy
from dataclasses import replace
import time

import pytest
import torch

from test_flow import TinyText, cfg, sample
from test_v3 import v3cfg
from latentworld.binding_data import BalancedBindingSampler, STAGE_TASKS, rename_item
from latentworld.binding_metrics import binding_gate, candidate_sanity, evaluate_binding
from latentworld.binding_model import BindingTeacher, FactReader, fact_records
from latentworld.binding_pipeline import initialize, previous_checkpoint, validate_binding_config
from latentworld.binding_training import read_binding_checkpoint, train_binding
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.flow_artifacts import read_checkpoint, require_flow_target
from latentworld.flow_data import Query
from latentworld.flow_model import MemoryReader, task_losses
from latentworld.task_curriculum import OPTIONS, SUBJECTS, ShortHistoryBank


@pytest.fixture
def bindingcfg(v3cfg):
    return dict(v3cfg, method='binding_diagnostic', seed=0, max_history_records=2048,
                stage_updates={s: 2 for s in STAGE_TASKS if s != 'direct_sanity'},
                binding_threshold=.95, maximum_task_regression=.02, validation_every=2,
                checkpoint_every=1)


def test_joint_facts_and_evidence_boundary(sample):
    public, _ = sample
    events = [s['observation'] for s in public['steps']]
    rows = fact_records(public['context'], events, 3)
    assert len(rows) == len(events)
    assert rows[0]['fact'] == dict(subject='red_cup', relation='onTop', location='location 00',
                                  time=1, reliability=.75, exhaustive=False)
    assert all(word in rows[0]['text'] for word in ('red cup', 'onTop', 'location 00', 'time 1', '0.75'))
    changed = copy.deepcopy(events)
    changed[0]['time'] = .5
    changed[0]['detection_probability'] = .5
    assert fact_records(public['context'], changed, 3)[0] != rows[0]
    with pytest.raises(ValueError): fact_records(dict(public['context'], world={}), events, 3)
    with pytest.raises(ValueError): fact_records(public['context'], events, 2)
    with pytest.raises(ValueError): fact_records(public['context'], events[:1] * 2, 3)
    assert fact_records(public['context'], [], 0)[0]['fact'] is None


def test_location_renaming_is_reversible_and_remaps_labels():
    item = ShortHistoryBank(count=6).items[-1]
    before = copy.deepcopy(item)
    mapping = dict(zip(OPTIONS, OPTIONS[1:] + OPTIONS[:1]))
    result = rename_item(item, mapping)
    assert item == before
    assert result['events'][0]['location'] == mapping[item['events'][0]['location']]
    for (q, y), (new_q, new_y) in zip(item['examples'], result['examples']):
        assert q.subject == new_q.subject and q.time == new_q.time
        assert [c in y for c in q.candidates] == [c in new_y for c in new_q.candidates]
        assert new_y == tuple(mapping.get(c, c) for c in y)
    assert rename_item(result, {v: k for k, v in mapping.items()}) == item
    with pytest.raises(ValueError): rename_item(item, {k: OPTIONS[0] for k in OPTIONS})


def test_single_fact_null_option_fixes_degeneracy_without_query_shortcut(bindingcfg):
    q = Query('current_location', 'red_cup', OPTIONS, 1)
    memory = torch.randn(1, 1, bindingcfg['dimension'], requires_grad=True)
    old = MemoryReader(bindingcfg, TinyText()).eval()
    fixed = FactReader(bindingcfg, TinyText()).eval()
    a, b = old(memory, q), fixed(memory, q)
    assert a.std(unbiased=False) < 1e-7
    assert b.std(unbiased=False) > 1e-7
    zero = fixed(torch.zeros_like(memory), q)
    assert torch.equal(zero, zero[:, :1].expand_as(zero))
    b.sum().backward()
    assert memory.grad.isfinite().all() and memory.grad.abs().sum() > 0
    assert fixed.adapter.project[0].weight.grad.abs().sum() > 0


def test_compression_is_only_stage_architecture_change(bindingcfg):
    bank = ShortHistoryBank(count=6)
    item = bank.items[-1]
    model = BindingTeacher(bindingcfg, TinyText()).eval()
    q, y = next(x for x in item['examples'] if x[0].kind == 'current_location')
    m = model(item['context'], item['events'], item['time'])
    assert m.shape[1] == len(item['events'])
    task_losses(model.reader, m, [(q, y)])['state'].backward()
    assert all(p.grad is None for p in model.bottleneck.parameters())
    assert any(p.grad is not None for p in model.adapter.parameters())
    adapter_ids = [id(p) for p in model.adapter.parameters()]
    reader_ids = [id(p) for p in model.reader.parameters()]
    model.zero_grad(set_to_none=True)
    model.set_compression(True)
    memory = model(item['context'], item['events'], item['time'])
    assert memory.shape == (1, bindingcfg['slots'], bindingcfg['dimension'])
    task_losses(model.reader, memory, [(q, y)])['state'].backward()
    assert model.bottleneck.queries.grad.abs().sum() > 0
    assert adapter_ids == [id(p) for p in model.adapter.parameters()]
    assert reader_ids == [id(p) for p in model.reader.parameters()]
    with torch.no_grad():
        records = fact_records(item['context'], item['events'], item['time'])
        a = model.encode_records(records)
        b = model.encode_records(records[::-1])
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        before = a.clone()
        logits = model.reader(a, q)
        torch.testing.assert_close(logits, model.reader(a.flip(1), q), atol=1e-6, rtol=1e-6)
        reversed_query = replace(q, candidates=q.candidates[::-1])
        torch.testing.assert_close(logits, model.reader(a, reversed_query).flip(-1), atol=1e-6, rtol=1e-6)
        assert torch.equal(before, a)
    assert not hasattr(model, 'llm') and not hasattr(model, 'history_encoder')


def test_balanced_updates_and_exact_sampler_resume():
    bank = ShortHistoryBank(count=6)
    sampler = BalancedBindingSampler(bank, STAGE_TASKS['observed_at'], 19)
    for _ in range(7):
        batch = sampler.next()
        assert len(batch) == 5
        assert {key for _, _, key in batch} == {
            'current_location/known', 'last_seen/known', 'last_seen/unknown',
            'observed_at/known', 'observed_at/unknown'}
        for index, qi, key in batch:
            q, y = bank.items[index]['examples'][qi]
            assert key == q.kind + ('/unknown' if y == ('unknown',) else '/known')
    saved = copy.deepcopy(sampler.state_dict())
    resumed = BalancedBindingSampler(bank, STAGE_TASKS['observed_at'], 99)
    resumed.load_state_dict(saved)
    assert [sampler.next() for _ in range(10)] == [resumed.next() for _ in range(10)]
    with pytest.raises(ValueError):
        BalancedBindingSampler(bank, STAGE_TASKS['direct_current'], 0).load_state_dict(saved)


class FactOracle(torch.nn.Module):
    """Test-only evidence oracle validates the metric/remapping machinery."""
    def forward(self, context, events, now):
        rows = [[SUBJECTS.index(o['description']) + 1, OPTIONS.index(e['location']) + 1, e['time']]
                for e in events for o in e['records']]
        return torch.tensor([rows or [[0, 0, -1]]], dtype=torch.float32)

    def reader(self, memory, q):
        seen = {int(row[2]): OPTIONS[int(row[1]) - 1] for row in memory[0]
                if int(row[0]) == SUBJECTS.index(q.subject) + 1}
        if not memory.any():
            return torch.zeros(1, len(q.candidates))
        if q.kind in ('current_location', 'last_seen'):
            answer = seen[max(seen)] if seen else 'unknown'
        elif q.kind == 'observed_at':
            answer = seen.get(q.at_time, 'unknown')
        else:
            answer = ('unchanged' if seen[q.at_time] == seen[q.from_time] else 'changed') if q.at_time in seen and q.from_time in seen else 'unknown'
        return torch.tensor([[8. if c == answer else -8. for c in q.candidates]])


def test_sanity_metrics_distinguish_position_and_id_bias():
    bank = ShortHistoryBank(count=6)
    result = candidate_sanity(FactOracle(), bank)
    expected = len(bank.pools['current_location/known']) * 24
    assert result['gate']['passed'] and not result['gate']['authorizes_flow']
    assert all(x['accuracy'] == 1 and x['queries'] == expected for x in result['summary'].values())
    assert len(result['summary']['candidate_order']['top1_positions']) == 4

    class PositionBias(FactOracle):
        def reader(self, memory, q): return torch.tensor([[1., 0., 0., 0.]])
    position = candidate_sanity(PositionBias(), bank)
    assert not position['gate']['passed']
    assert position['summary']['candidate_order']['top1_positions'] == {0: expected}
    assert position['summary']['candidate_order']['max_aligned_logit_delta'] == 1

    class IdBias(FactOracle):
        def reader(self, memory, q): return torch.tensor([[float(c == OPTIONS[0]) for c in q.candidates]])
    biased = candidate_sanity(IdBias(), bank)
    assert biased['summary']['candidate_order']['max_aligned_logit_delta'] == 0
    assert biased['summary']['location_ids']['top1_ids'] == {OPTIONS[0]: expected}
    assert not biased['gate']['passed']


def test_gates_reject_incomplete_forgotten_and_missing_strata():
    bank = ShortHistoryBank(count=6)
    report = evaluate_binding(FactOracle(), bank, STAGE_TASKS['changed'])
    gate = binding_gate(report)
    assert gate['passed'] and not gate['authorizes_flow']
    assert not binding_gate(dict(report, status='time_limit'))['passed']
    incomplete = copy.deepcopy(report)
    del incomplete['cells']['observed_at/known']
    assert not binding_gate(incomplete)['passed']
    regressed = copy.deepcopy(report)
    regressed['cells']['current_location'] = .96
    assert not binding_gate(regressed, {'current_location': 1.})['passed']
    report['cells']['observed_at/known'] = 0
    assert not binding_gate(report)['passed']


def test_partial_metric_banks_never_pass():
    bank = ShortHistoryBank(count=6)
    result = candidate_sanity(FactOracle(), bank, deadline=time.time() - 1)
    assert result['status'] == 'time_limit' and not result['gate']['passed']
    result = evaluate_binding(FactOracle(), bank, STAGE_TASKS['direct_current'], deadline=time.time() - 1)
    assert result['status'] == 'time_limit' and not binding_gate(result)['passed']


def test_interrupted_validation_resume_preserves_optimizer_and_sampler(bindingcfg, tmp_path, monkeypatch):
    import latentworld.binding_training as training
    bank = ShortHistoryBank(count=6)
    fixture = evaluate_binding(FactOracle(), bank, STAGE_TASKS['direct_current'])
    fixture['cells']['current_location'] = .2  # Cannot authorize a downstream stage.
    def evaluate(*args, **kwargs): return copy.deepcopy(fixture)
    monkeypatch.setattr(training, 'evaluate_binding', evaluate)
    monkeypatch.setattr(training, 'gradient_probe', lambda *a, **k: {'status': 'test_not_run'})
    monkeypatch.setattr(training, 'candidate_sanity', lambda *a, **k: {'status': 'completed', 'gate': {'passed': False}})
    torch.manual_seed(7)
    complete_model = BindingTeacher(bindingcfg, TinyText())
    initial = copy.deepcopy(complete_model.state_dict())
    result = train_binding(complete_model, bank, tmp_path / 'full', 'direct_current', time.time() + 60, {'bank': 'tiny'})
    assert result['status'] == 'quality_gate_failed'
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(None)
        return {'status': 'time_limit'} if len(calls) == 2 else evaluate()
    monkeypatch.setattr(training, 'evaluate_binding', interrupt)
    interrupted = BindingTeacher(bindingcfg, TinyText())
    interrupted.load_state_dict(initial)
    result = train_binding(interrupted, bank, tmp_path / 'resumed', 'direct_current', time.time() + 60, {'bank': 'tiny'})
    assert result['status'] == 'time_limit' and result['pending_validation']
    monkeypatch.setattr(training, 'evaluate_binding', evaluate)
    restored = BindingTeacher(bindingcfg, TinyText())
    result = train_binding(restored, bank, tmp_path / 'resumed', 'direct_current', time.time() + 60, {'bank': 'tiny'}, resume=True)
    assert result['status'] == 'quality_gate_failed'
    a = read_binding_checkpoint(tmp_path / 'full/checkpoint.pt')
    b = read_binding_checkpoint(tmp_path / 'resumed/checkpoint.pt')
    assert a['updates'] == b['updates'] == 2 and a['sampler'] == b['sampler']
    for name in a['model']: torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    with pytest.raises(ValueError): read_checkpoint(tmp_path / 'full/best.pt')
    with pytest.raises(ValueError): require_flow_target(a)


def test_failed_sanity_blocks_bottleneck_worker(tmp_path):
    write_json(tmp_path / 'preflight/status.json', {'status': 'completed'})
    write_json(tmp_path / 'direct_current/status.json', {'status': 'completed', 'gate': {'passed': True}})
    write_json(tmp_path / 'direct_sanity/status.json', {'status': 'quality_gate_failed', 'gate': {'passed': False}})
    with pytest.raises(ValueError, match='direct_sanity'):
        previous_checkpoint(tmp_path, 'bottleneck_current')


def test_initialize_inherits_8h_round_and_24h_total(tmp_path, monkeypatch):
    import latentworld.binding_pipeline as pipeline
    config = read_json(ROOT / 'configs/binding_diagnostic.json')
    validate_binding_config(config)
    parent = tmp_path / 'parent'
    write_json(parent / 'toy/curriculum.json', ShortHistoryBank().manifest())
    (parent / 'toy/best.pt').write_bytes(b'checkpoint-identity-only')
    write_json(parent / 'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8,
        jobs=['old', 'preflight', 'toy'], round_jobs=['preflight', 'toy'], inherited_stage_seconds={}))
    charges = {'old': 11266, 'preflight': 21, 'toy': 321}
    monkeypatch.setattr(pipeline, 'elapsed_job', lambda job: charges[job])
    monkeypatch.setattr(pipeline, 'source_manifest', lambda: {})
    result = initialize(tmp_path / 'run', config, parent)
    ledger = read_json(tmp_path / 'run/budget.json')
    assert result['status'] == 'initialized'
    assert ledger['charged_prior_gpu_seconds'] == 11608
    assert ledger['charged_round_gpu_seconds'] == 342
    assert ledger['diagnostic_jobs'] == []
    assert ledger['round_remaining_gpu_seconds'] == 28458
    assert digest(read_json(tmp_path / 'run/curriculum.json')) == digest(ShortHistoryBank().manifest())
    config['toy_episodes'] = 128
    with pytest.raises(ValueError): validate_binding_config(config)
