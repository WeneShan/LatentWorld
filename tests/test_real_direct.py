"""Real-current interfaces, rule targets, variable evidence and honest diagnosis."""
import copy
from dataclasses import replace
import time

import pytest
import torch

from test_flow import TinyText, cfg, sample, write_dataset
from test_v3 import v3cfg
from test_state_teacher import statecfg
from latentworld.common import ROOT, digest, read_json, write_json
from latentworld.flow_artifacts import read_checkpoint, require_flow_target
from latentworld.flow_model import location_reference_code, task_losses
from latentworld.real_direct_data import audit_dataset, real_query, real_query_records, real_records, rule_targets
from latentworld.real_direct_metrics import diagnostic_gate, evaluate_direct, top_set
from latentworld.real_direct_model import RealDirectTeacher
from latentworld.real_direct_pipeline import validate_direct_config
from latentworld.real_direct_training import train_direct
from latentworld.state_data import rename_evidence, rename_examples
from latentworld.v3_metrics import fit_prior
from latentworld.v3_training import LoadedTrajectories


@pytest.fixture
def directcfg(statecfg):
    return dict(statecfg, stage_updates=dict(direct_current=2, rule_imitation=2), history_weight=0,
                validation_every=2, checkpoint_every=1)


def two_scene_data(path, sample):
    write_dataset(path, sample)
    manifest = read_json(path / 'manifest.json')
    for split in ('train', 'val'):
        p, y = copy.deepcopy(sample)
        p['seed'] = y['seed'] = 1
        for step in p['steps']:
            step['observation']['location'] = 'location 01' if step['observation']['location'] == 'location 00' else 'location 00'
        for truth in y['steps']:
            truth['world'] = {'location 01': truth['world']['location 00'], 'location 00': truth['world']['location 01']}
            truth['positive_locations'] = ['location 01' if c == 'location 00' else 'location 00' for c in truth['positive_locations']]
        prefix = f'{split}/scene_000001'
        write_json(path / (prefix + '.public.json.gz'), p)
        write_json(path / (prefix + '.labels.json.gz'), y)
        manifest['splits'][split].append(dict(seed=1, prefix=prefix, world_hash=digest(y), observations_hash=digest(p)))
    write_json(path / 'manifest.json', manifest)
    return [LoadedTrajectories(path, split) for split in ('train', 'val')]


def test_public_categories_are_preserved_without_world_or_future_input(directcfg, sample):
    public, labels = copy.deepcopy(sample)
    q = real_query(public, 1)
    assert q.subject_category == 'cup'
    assert all('category cup' in r['text'] for r in real_query_records(q))
    events = [public['steps'][0]['observation']]
    records = real_records(public['context'], events, 1)
    assert any('category table' in r['text'] for r in records)
    assert any('category cup' in r['text'] for r in records)
    assert all('public-test-label-only' not in str(r) for r in records)
    model = RealDirectTeacher(directcfg, TinyText()).eval()
    before = model(public['context'], events, 1)
    public['steps'][1]['observation']['location'] = 'location 00'
    labels['steps'][1]['positive_locations'] = ['location 00']
    torch.testing.assert_close(before, model(public['context'], events, 1), atol=0, rtol=0)
    with pytest.raises(ValueError): real_records(dict(public['context'], world={}), events, 1)


def test_rule_imitation_uses_only_prior_and_actual_prefix_and_preserves_ties(sample):
    public, labels = copy.deepcopy(sample)
    prior = {'cup': {'table': 5, 'cabinet': 5}}
    assert rule_targets(public, 0, prior)['positives'] == ('location 00', 'location 01')
    answer = rule_targets(public, 1, prior)
    assert answer['positives'] == ('location 00',)  # Truth has already moved to 01.
    public['steps'][1]['observation']['location'] = 'location 00'
    labels['steps'][1]['world'] = {}
    assert rule_targets(public, 1, prior)['positives'] == answer['positives']
    mapping = {'location 00': 'location 01', 'location 01': 'location 00'}
    altered = copy.deepcopy(public)
    context, events = rename_evidence(public['context'], [public['steps'][0]['observation']], mapping)
    altered['context'] = context
    altered['steps'][0]['observation'] = events[0]
    assert rule_targets(altered, 1, prior)['positives'] == ('location 01',)
    transformed = rename_examples([(real_query(public, 1), answer['positives'])], mapping)[0]
    assert transformed[0].subject_category == 'cup' and transformed[1] == ('location 01',)


def test_uncompressed_reader_handles_variable_candidate_and_history_counts(directcfg, sample, monkeypatch):
    public, _ = sample
    model = RealDirectTeacher(directcfg, TinyText()).eval()
    def forbidden(*args, **kwargs): raise AssertionError('Bottleneck entered direct path')
    monkeypatch.setattr(model.bottleneck, 'forward', forbidden)
    q = real_query(public, 2)
    for count in (0, 1, 2):
        events = [s['observation'] for s in public['steps'][:count]]
        memory = model(public['context'], events, count)
        assert memory.shape[1] == len(real_records(public['context'], events, count))
        scores = model.reader(memory, q)
        permuted = model.reader(memory, replace(q, candidates=q.candidates[::-1]))
        torch.testing.assert_close(scores, permuted.flip(1), atol=1e-6, rtol=1e-6)
        single = model.reader(memory, replace(q, candidates=q.candidates[:1]))
        torch.testing.assert_close(scores[:, :1], single, atol=1e-6, rtol=1e-6)
        zero = model.reader(torch.zeros_like(memory), q)
        assert float(zero.max()-zero.min()) < 1e-7
    model.zero_grad()
    task_losses(model.reader, memory, [(q, ('location 01',))])['state'].backward()
    assert all(p.grad is None for p in model.bottleneck.parameters())
    assert model.adapter.project[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError): model.set_compression(True)


def test_real_dataset_audit_checks_hashes_multilabel_identity_and_reference_encoding(sample, tmp_path):
    train, val = two_scene_data(tmp_path, sample)
    report = audit_dataset([train, val], fit_prior(train))
    assert report['status'] == 'completed'
    assert report['splits']['val']['counts']['current_queries'] == 6
    torch.testing.assert_close(location_reference_code('candidate location 001',64), location_reference_code('location 01',64))
    assert not torch.equal(location_reference_code('location 01',64), location_reference_code('location 02',64))
    val.loaded[0][1]['steps'][0]['positive_locations'] = ['location 01']
    with pytest.raises(ValueError, match='hash'): audit_dataset([val], fit_prior(train))


def test_complete_evaluation_supports_variable_memory_swaps_and_tie_reporting(directcfg, sample, tmp_path):
    train, val = two_scene_data(tmp_path, sample)
    model = RealDirectTeacher(directcfg, TinyText()).eval()
    report = evaluate_direct(model, val, fit_prior(train), controls=True)
    assert report['status'] == 'completed' and report['scenes'] == 2
    assert report['summary']['normal']['state_queries'] == report['expected_queries'] == 6
    assert set(report['rows']) == {'normal', 'zero', 'other_scene', 'random', 'row_permuted'}
    assert report['summary']['zero']['tied_top_fraction'] == 1
    assert report['reference_summary']['candidate_order']['max_delta'] < 1e-5
    assert report['reference_summary']['candidate_order']['count'] > 0
    assert top_set([2., 2., -3.], ['a', 'b', 'c']) == {'a', 'b'}
    stopped = evaluate_direct(model, val, {}, deadline=time.time()-1)
    assert stopped['status'] == 'time_limit'


def test_rule_gate_and_current_gate_cannot_authorize_flow(directcfg, sample, tmp_path):
    train, val = two_scene_data(tmp_path, sample)
    model = RealDirectTeacher(directcfg, TinyText())
    report = evaluate_direct(model, val, fit_prior(train), controls=True)
    high = copy.deepcopy(report)
    high['summary']['normal']['rule_agreement'] = 1.
    gate = diagnostic_gate(high, high, 'rule_imitation')
    assert gate['passed'] and not gate['authorizes_flow']
    assert not diagnostic_gate(dict(high, full_prefixes=False), high, 'rule_imitation')['passed']
    current = diagnostic_gate(report, report, 'direct_current')
    assert not current['authorizes_flow']
    high['reference_summary']['candidate_order']['top1_consistency'] = 0
    assert diagnostic_gate(high, high, 'rule_imitation')['passed']


@pytest.mark.parametrize('objective', ['direct_current','rule_imitation'])
def test_direct_training_complete_negative_diagnosis_and_exact_resume(directcfg, sample, tmp_path, monkeypatch, objective):
    import latentworld.real_direct_training as training
    train, val = two_scene_data(tmp_path / 'data', sample)
    model = RealDirectTeacher(directcfg, TinyText())
    initial = copy.deepcopy(model.state_dict())
    prior = fit_prior(train)
    seen = []
    original_loss = training.task_losses
    def loss(reader, memory, examples):
        seen.extend(q.kind for q, _ in examples)
        return original_loss(reader, memory, examples)
    monkeypatch.setattr(training, 'task_losses', loss)
    provenance = dict(test='stable')
    def run(m, dest, resume=False):
        return train_direct(m,tmp_path/'data',tmp_path/dest,objective,time.time()+60,provenance,prior,resume)
    result = run(model, 'full')
    assert result['status'] == 'completed' and result['updates'] == 2 and not result['flow_started']
    original_eval = training.evaluate_direct
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(None)
        report = original_eval(*args, **kwargs)
        if len(calls) == 3: report['status'] = 'time_limit'
        return report
    monkeypatch.setattr(training,'evaluate_direct',interrupt)
    other = RealDirectTeacher(directcfg,TinyText())
    other.load_state_dict(initial)
    assert run(other,'resumed')['status'] == 'time_limit'
    monkeypatch.setattr(training,'evaluate_direct',original_eval)
    assert run(RealDirectTeacher(directcfg,TinyText()),'resumed',True)['status'] == 'completed'
    a,b = [read_checkpoint(tmp_path/p/'checkpoint.pt','direct_diagnostic') for p in ('full','resumed')]
    assert a['sampler'] == b['sampler'] and a['supervision_rng'] == b['supervision_rng']
    assert set(seen) == {'current_location'}
    for key in a['model']: torch.testing.assert_close(a['model'][key],b['model'][key],atol=0,rtol=0)
    with pytest.raises(ValueError): require_flow_target(a)


def test_diagnostic_config_keeps_scope_and_buffer():
    config = read_json(ROOT/'configs/real_direct.json')
    validate_direct_config(config)
    for key,value in [('compressed',True),('history_weight',.5),('completion_buffer_minutes',20),('train_tasks',['last_seen'])]:
        with pytest.raises(ValueError): validate_direct_config(dict(config,**{key:value}))
