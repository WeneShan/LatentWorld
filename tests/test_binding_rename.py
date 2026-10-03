"""ID equivariance training, minimal fact edits and ordered stage acceptance."""
import copy
from collections import Counter
import time

import pytest
import torch

from test_flow import cfg
from test_v3 import v3cfg
from test_binding import bindingcfg, FactOracle
from latentworld.binding_data import (RenamingBindingSampler, STAGE_TASKS, binding_categories,
                                      moved_twice_probes, sightings)
from latentworld.binding_losses import paired_fact_change_loss
from latentworld.binding_metrics import (binding_gate, candidate_sanity, evaluate_binding,
                                         evaluate_temporal_probes, latest_fact_sanity)
from latentworld.binding_model import BindingTeacher, fact_records
from latentworld.binding_training import read_binding_checkpoint, train_binding
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.flow_data import Query
from latentworld.task_curriculum import OPTIONS, SUBJECTS, ShortHistoryBank
from test_flow import TinyText


def test_balanced_transitions_and_minimal_latest_fact_change():
    bank = ShortHistoryBank()
    before = digest(bank.manifest())
    sampler = RenamingBindingSampler(bank, STAGE_TASKS['direct_current'], 0)
    counts = Counter()
    for _ in range(96):
        a, b, q, pa, pb, transition = sampler.moving_pair()
        counts[transition] += 1
        assert a['context'] == b['context'] and a['time'] == b['time']
        different = [(x, y) for x, y in zip(a['events'], b['events']) if x != y]
        assert len(different) == 1
        x, y = different[0]
        assert {k:v for k,v in x.items() if k != 'location'} == {k:v for k,v in y.items() if k != 'location'}
        assert x['records'][0]['description'] == q.subject
        assert x['location'] == pa[0] and y['location'] == pb[0]
        assert sightings(a, q.subject)[-2][1] == pb[0]
        assert next(p for query,p in b['examples'] if query == q) == pb
        assert set(q.candidates) == set(OPTIONS)
        for index, qi, _ in sampler.next():
            item = sampler.augment(bank.items[index])
            subject = item['examples'][qi][0].subject
            assert 'same_object_moved_once' not in binding_categories(item, subject)
    assert len(counts) == 12 and set(counts.values()) == {8}
    assert sampler.subject_counts == {s:48 for s in SUBJECTS}
    assert digest(bank.manifest()) == before


def test_augmentation_rng_schedule_and_counter_resume():
    bank = ShortHistoryBank(count=6)
    sampler = RenamingBindingSampler(bank, STAGE_TASKS['last_seen'], 31)
    def batch(s):
        base = s.next()
        augmented = [s.augment(bank.items[i]) for i, _, _ in base]
        return base, augmented, s.moving_pair()
    for _ in range(7): batch(sampler)
    saved = copy.deepcopy(sampler.state_dict())
    restored = RenamingBindingSampler(bank, STAGE_TASKS['last_seen'], 1)
    restored.load_state_dict(saved)
    assert [batch(sampler) for _ in range(29)] == [batch(restored) for _ in range(29)]
    assert sampler.transition_counts == restored.transition_counts
    saved.pop('augmentation_version')
    with pytest.raises(ValueError): restored.load_state_dict(saved)


def test_pair_loss_pushes_opposite_answers_in_each_world():
    q = Query('current_location', 'red_cup', OPTIONS, 2)
    a = torch.zeros(1, 4, requires_grad=True)
    b = torch.zeros(1, 4, requires_grad=True)
    loss = paired_fact_change_loss(a, b, q, (OPTIONS[0],), (OPTIONS[3],))
    loss.backward()
    assert a.grad[0, 0] < 0 and a.grad[0, 3] > 0
    assert b.grad[0, 3] < 0 and b.grad[0, 0] > 0
    assert torch.equal(a.grad[0, 1:3], torch.zeros(2))
    with pytest.raises(ValueError): paired_fact_change_loss(a, b, q, (OPTIONS[0],), (OPTIONS[0],))


def test_derived_twice_moving_probes_are_separate_evidence_only():
    bank = ShortHistoryBank(count=6)
    before = digest(bank.manifest())
    assert all('same_object_moved_twice' not in binding_categories(i, s) for i in bank.items for s in SUBJECTS)
    probes = moved_twice_probes(bank)
    assert probes
    for item in probes:
        assert len(item['events']) == 5 and item['events'][-1]['time'] == item['time'] == 5
        assert 'same_object_moved_twice' in binding_categories(item, item['probe_subject'])
        fact_records(item['context'], item['events'], item['time'])
    assert digest(bank.manifest()) == before
    result = evaluate_temporal_probes(FactOracle(), bank)
    assert result['status'] == 'completed' and result['summary']['accuracy'] == 1
    assert result['summary']['count'] == len(probes) * 24
    assert not result['used_for_training'] and not result['used_for_selection'] and not result['used_for_gate']


def test_temporal_and_minimal_fact_metrics_with_exact_oracle():
    bank = ShortHistoryBank(count=6)
    limits = read_json(ROOT / 'configs/binding_rename.json')
    result = candidate_sanity(FactOracle(), bank, limits=limits)
    assert result['gate']['passed']
    assert result['categories']['same_object_moved_once']['accuracy'] == 1
    assert result['categories']['same_object_moved_twice']['count'] == 0
    assert result['categories']['two_objects_one_moves']['count'] > 0
    pairs = latest_fact_sanity(FactOracle(), bank)
    assert pairs['passed'] and pairs['pairs'] == len(bank.pools['current_location/known']) * 3

    class StaleOracle(FactOracle):
        def reader(self, memory, q):
            rows = memory[0][memory[0, :, 0] == SUBJECTS.index(q.subject) + 1]
            if len(rows):
                answer = OPTIONS[int(rows[rows[:, 2].argmin(), 1]) - 1]
                return torch.tensor([[8. if c == answer else -8. for c in q.candidates]])
            return super().reader(memory, q)
    stale = candidate_sanity(StaleOracle(), bank, limits=limits)
    assert not stale['gate']['checks']['moving_location_ids/accuracy']
    assert not latest_fact_sanity(StaleOracle(), bank)['passed']
    assert not latest_fact_sanity(FactOracle(), bank, deadline=time.time()-1)['passed']


def test_strict_original_gate_requires_98_percent():
    bank = ShortHistoryBank(count=6)
    report = evaluate_binding(FactOracle(), bank, STAGE_TASKS['direct_current'])
    report['cells']['current_location'] = .97
    assert binding_gate(report)['passed']
    assert not binding_gate(report, current_threshold=.98)['passed']


def test_failed_rename_does_not_stop_training_at_already_good_original_score(bindingcfg, tmp_path, monkeypatch):
    import latentworld.binding_training as training
    cfg = dict(bindingcfg, rename_augmentation=True, current_threshold=.98, pair_weight=1.,
               candidate_consistency_threshold=.99, renamed_threshold=.95, moved_renamed_threshold=.95)
    bank = ShortHistoryBank(count=6)
    ordinary = evaluate_binding(FactOracle(), bank, STAGE_TASKS['direct_current'])
    renamed = candidate_sanity(FactOracle(), bank, limits=cfg)
    renamed['summary']['location_ids']['accuracy'] = .6
    renamed['categories']['same_object_moved_once']['accuracy'] = .5
    renamed['gate']['passed'] = False
    facts = latest_fact_sanity(FactOracle(), bank)
    monkeypatch.setattr(training, 'evaluate_binding', lambda *a, **k: copy.deepcopy(ordinary))
    monkeypatch.setattr(training, 'candidate_sanity', lambda *a, **k: copy.deepcopy(renamed))
    monkeypatch.setattr(training, 'latest_fact_sanity', lambda *a, **k: copy.deepcopy(facts))
    monkeypatch.setattr(training, 'evaluate_temporal_probes', lambda *a, **k: {'status':'completed'})
    monkeypatch.setattr(training, 'gradient_probe', lambda *a, **k: {'status':'test_not_run'})
    model = BindingTeacher(cfg, TinyText())
    result = train_binding(model, bank, tmp_path/'train', 'direct_current', time.time()+60, {'tiny':True})
    assert result['updates'] == 2 and result['status'] == 'quality_gate_failed'
    saved = read_binding_checkpoint(tmp_path/'train/checkpoint.pt')
    assert sum(saved['sampler']['transition_counts'].values()) == 2
    assert 'pair_loss' in saved['metrics'] and not saved['authorizes_flow']


def test_new_run_inherits_prior_binding_job_and_4h_subbudget(tmp_path, monkeypatch):
    import latentworld.binding_pipeline as pipeline
    cfg = read_json(ROOT / 'configs/binding_rename.json')
    parent = tmp_path/'parent'
    write_json(parent/'curriculum.json', ShortHistoryBank().manifest())
    (parent/'direct_current').mkdir()
    (parent/'direct_current/best.pt').write_bytes(b'test-identity-only')
    write_json(parent/'budget.json', dict(limit_gpu_hours=24, round_gpu_hours=8, diagnostic_gpu_hours=4,
        jobs=['earlier','task','binding'], round_jobs=['task','binding'], diagnostic_jobs=['binding']))
    charges = {'earlier':11266, 'task':342, 'binding':181}
    monkeypatch.setattr(pipeline, 'elapsed_job', lambda job: charges[job])
    monkeypatch.setattr(pipeline, 'source_manifest', lambda: {})
    pipeline.initialize(tmp_path/'run', cfg, parent)
    ledger = read_json(tmp_path/'run/budget.json')
    assert ledger['charged_prior_gpu_seconds'] == 11789
    assert ledger['charged_round_gpu_seconds'] == 523
    assert ledger['diagnostic_jobs'] == ['binding']
    assert ledger['charged_diagnostic_gpu_seconds'] == 181
    assert ledger['diagnostic_remaining_gpu_seconds'] == 4*3600-181
    cfg['reference_dimension'] = 0
    with pytest.raises(ValueError): pipeline.validate_binding_config(cfg)
