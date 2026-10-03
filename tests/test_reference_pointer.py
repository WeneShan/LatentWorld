"""Reference identity, multi-positive masks, no answer leakage and sequential gates."""
import copy
from dataclasses import replace
import random
import time

import pytest
import torch

from test_flow import TinyText, sample
from test_real_direct import two_scene_data
from latentworld.common import ROOT, read_json, write_json, digest
from latentworld.real_direct_model import RealDirectTeacher
from latentworld.reference_data import (ReferenceCorpus, canonical_location, collate, identity_code,
    mapping_audit, positive_indices)
from latentworld.reference_metrics import evaluate, equivariance, gate_report, summary
from latentworld.reference_model import ReferencePointer, listwise_loss
from latentworld.reference_pipeline import STAGES, require_predecessors, validate_config
from latentworld.reference_training import train_stage
from latentworld.v3_metrics import fit_prior


@pytest.fixture
def pointercfg():
    cfg = read_json(ROOT / 'configs/reference_pointer.json')
    return dict(cfg, batch_size=4, tiny_queries=32, validation_every=1, checkpoint_every=1,
                stage_updates={s: 2 for s in cfg['stage_updates']})


def test_canonical_namespace_and_multi_positive_padding():
    assert canonical_location('location 0007') == 'location 07'
    assert positive_indices(['location 08','location 007','location 07'], ['location 7']) == [1, 2]
    assert torch.equal(identity_code('location','location 7',64), identity_code('location','location 007',64))
    assert not torch.equal(identity_code('object','red_cup',64), identity_code('object','red cup',64))
    s = torch.tensor([[1., 2., 10000.], [3., 3., 0.]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    positives = torch.tensor([[True, True, False], [True, True, False]])
    loss = listwise_loss(s, positives, valid)
    expected = (torch.logsumexp(s[1],0) - torch.logsumexp(s[1,:2],0)) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert s.grad[0,2] == 0 and (s.grad[0] == 0).all()
    with pytest.raises(ValueError):
        listwise_loss(s, torch.zeros_like(positives), valid)
    with pytest.raises(ValueError):
        listwise_loss(s, ~positives, valid)


def test_p0_cpu_audit_and_missing_event_mapping(tmp_path, sample):
    data = two_scene_data(tmp_path/'data', sample)
    prior = fit_prior(data[0])
    report = mapping_audit(data, prior, tmp_path/'audit')
    assert report['gate']['passed']
    assert report['splits']['val']['target_present_rate'] == 1
    # A corrupt event can make the original rule silently fall back to candidates.
    # P0 must catch it independently instead of auditing its own argmax tautologically.
    public, labels, graphs = data[0].load(0)
    public['steps'][0]['observation']['location'] = 'location 999'
    data[0].entries[0]['observations_hash'] = digest(public)
    bad = mapping_audit(data, prior, tmp_path/'bad')
    assert not bad['gate']['passed']
    assert not bad['gate']['checks']['train/event_mapping']


def test_tiny_pointer_copy_padding_and_renaming(pointercfg, tmp_path, sample):
    datasets = two_scene_data(tmp_path/'data', sample)
    corpus = ReferenceCorpus(datasets[0], fit_prior(datasets[0]), pointercfg, 'p1_tiny')
    torch.manual_seed(4)
    model = ReferencePointer(pointercfg, 'p1_tiny')
    rows = evaluate(model, corpus)
    changed = evaluate(model, corpus, rename=True, permutation=True)
    assert summary(rows)['rule_agreement'] == summary(changed)['rule_agreement'] == 1
    assert equivariance(rows, evaluate(model,corpus,permutation=True))['aligned_max_abs_delta'] < 1e-5
    items = [corpus.item(1), corpus.item(2)]
    # Valid positions alone form the denominator even in a genuinely ragged batch.
    a, target, meta = items[1]
    positive = target.nonzero()[0,0].item()
    items[1] = (dict(a, candidates=a['candidates'][positive:positive+1], prior=a['prior'][positive:positive+1],
                    candidate_mask=torch.ones(1,dtype=torch.bool)), torch.ones(1,dtype=torch.bool), meta)
    batch, labels, _ = collate(items, torch.device('cpu'))
    logits = model(batch)
    assert torch.isneginf(logits[1,1])
    listwise_loss(logits, labels, batch['candidate_mask']).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_p3_no_oracle_future_or_truth_and_set_invariance(pointercfg, tmp_path, sample):
    data = two_scene_data(tmp_path/'data', sample)
    prior = fit_prior(data[0])
    corpus = ReferenceCorpus(data[0], prior, pointercfg, 'p3_latest')
    example = corpus.item(2)
    assert 'oracle' not in example[0] and len(example[0]['event_mask']) == 2
    changed = copy.deepcopy(sample[0])
    # Current step is a TARGET time; its observation must not enter the inputs.
    corpus.scenes[0]['public']['steps'][2]['observation']['location'] = 'location 909'
    later = corpus.item(2)
    for k in example[0]:
        torch.testing.assert_close(example[0][k], later[0][k], atol=0, rtol=0)
    model = ReferencePointer(pointercfg, 'p3_latest').eval()
    normal = evaluate(model, corpus)
    shuffled = evaluate(model, corpus, intervention='shuffle')
    assert equivariance(normal, shuffled)['aligned_max_abs_delta'] < 1e-5
    paired = corpus.item(2, intervention='paired')
    assert not torch.equal(example[1], paired[1])
    assert not torch.equal(example[0]['event_locations'], paired[0]['event_locations'])
    torch.testing.assert_close(example[0]['query'], paired[0]['query'])
    batch, labels, _ = collate([corpus.item(0), corpus.item(2)], torch.device('cpu'))
    assert not batch['event_mask'][0].any()
    scores = model(batch)
    assert torch.isfinite(scores).all()
    listwise_loss(scores, labels, batch['candidate_mask']).backward()
    assert model.recency_scale.grad is not None
    batch['oracle'] = torch.zeros(2,pointercfg['reference_dim'])
    with pytest.raises(ValueError, match='forbidden'):
        model(batch)


@pytest.mark.parametrize('stage', ['p4_category', 'p4_t5', 'p4_layout', 'p4_direct'])
def test_incremental_features_and_full_direct_boundary(stage, pointercfg, tmp_path, sample):
    data = two_scene_data(tmp_path/'data', sample)
    encoder = TinyText()
    corpus = ReferenceCorpus(data[0], fit_prior(data[0]), pointercfg, stage, encoder)
    model = RealDirectTeacher(pointercfg['direct_config'], encoder) if stage=='p4_direct' else ReferencePointer(pointercfg,stage,encoder.dimension)
    rows = evaluate(model, corpus)
    reordered = evaluate(model, corpus, permutation=True)
    assert equivariance(rows,reordered)['aligned_max_abs_delta'] < 1e-4
    if stage == 'p4_direct':
        assert not model.compressed and not any(p.requires_grad for p in model.bottleneck.parameters())
    else:
        batch, positives, _ = collate([corpus.item(1),corpus.item(2)],torch.device('cpu'))
        listwise_loss(model(batch),positives,batch['candidate_mask']).backward()
        assert model.location.linear.weight.grad is not None


def test_failed_stage_stops_every_downstream_and_flow_forbidden(pointercfg, tmp_path):
    validate_config(pointercfg)
    for stage in STAGES[:3]:
        write_json(tmp_path/stage/'status.json',dict(status='completed',gate=dict(passed=True)))
    require_predecessors(tmp_path,'p3_latest')
    write_json(tmp_path/'p2_reference/status.json',dict(status='quality_gate_failed',gate=dict(passed=False)))
    for stage in STAGES[3:]:
        with pytest.raises(ValueError,match='forbidden'):
            require_predecessors(tmp_path,stage)
    with pytest.raises(ValueError):
        validate_config(dict(pointercfg,flow=True))
    # A candidate-only shortcut cannot pass P3 even with perfect aggregate accuracy.
    fake = dict(rule_agreement=1.,groups=dict(moved=dict(rule_agreement=1.)))
    equiv = dict(aligned_max_abs_delta=0.,top_set_consistency=1.)
    interventions = dict(shuffle_equivariance=equiv,zero_comparison=dict(observed=dict(agreement_gain=0.,paired_scene_ci95=[0,0])),
                        other_scene_comparison=dict(observed=dict(agreement_gain=0.,paired_scene_ci95=[0,0])))
    gate = gate_report('p3_latest',fake,fake,equiv,fake,interventions,dict(both_correct=1.))
    assert not gate['passed'] and gate['authorizes_flow'] is False


def test_tiny_training_and_resume_keeps_stage_identity(pointercfg,tmp_path,sample):
    data=two_scene_data(tmp_path/'data',sample)
    prior=fit_prior(data[0])
    train,val=[ReferenceCorpus(d,prior,pointercfg,'p1_tiny') for d in data]
    model=ReferencePointer(pointercfg,'p1_tiny')
    out=tmp_path/'stage'
    result=train_stage(model,train,val,out,pointercfg,'p1_tiny',time.time()+60)
    assert result['status']=='completed' and result['gate']['passed']
    ckpt=torch.load(out/'checkpoint.pt')
    assert ckpt['phase']=='reference_pointer_diagnostic' and not ckpt['authorizes_flow']
    restored=ReferencePointer(pointercfg,'p1_tiny')
    result=train_stage(restored,train,val,out,pointercfg,'p1_tiny',time.time()+60,resume=True)
    assert result['gate']['passed']


def test_direct_evaluation_chunks_resume_without_changing_permutation_rng(pointercfg, tmp_path, sample, monkeypatch):
    import latentworld.reference_metrics as metrics
    data = two_scene_data(tmp_path/'data', sample)
    encoder = TinyText()
    corpus = ReferenceCorpus(data[0], fit_prior(data[0]), pointercfg, 'p4_direct', encoder)
    corpus.examples = corpus.examples * 12  # 72 distinct query indices spanning three RNG blocks.
    model = RealDirectTeacher(pointercfg['direct_config'], encoder)
    expected = metrics.evaluate(model, corpus, rename=True, permutation=True, seed=73)
    original = metrics.evaluate
    def interrupted(model, corpus, indices, **kwargs):
        if indices[0] >= 32:
            raise TimeoutError('Interrupted after one saved block')
        return original(model, corpus, indices, **kwargs)
    monkeypatch.setattr(metrics, 'evaluate', interrupted)
    cache = tmp_path/'output/evaluation_cache'
    with pytest.raises(TimeoutError):
        metrics.cached_direct_evaluation(model, corpus, None, cache, 'same-weights', name='rename',
            chunk_size=32, seed=73, rename=True, permutation=True)
    completed = list(cache.glob('*/000000.json.gz'))
    assert len(completed) == 1
    calls = []
    def resumed(model, corpus, indices, **kwargs):
        calls.append(indices[0])
        return original(model, corpus, indices, **kwargs)
    monkeypatch.setattr(metrics, 'evaluate', resumed)
    rows = metrics.cached_direct_evaluation(model, corpus, None, cache, 'same-weights', name='rename',
            chunk_size=32, seed=73, rename=True, permutation=True)
    assert calls == [32, 64] and rows == expected
    # A changed checkpoint must not reuse predictions produced by the old weights.
    calls.clear()
    metrics.cached_direct_evaluation(model, corpus, None, cache, 'different-weights', name='rename',
            chunk_size=32, seed=73, rename=True, permutation=True)
    assert calls == [0, 32, 64]
    bad = read_json(completed[0])
    bad['rows'][0]['logits'][0] += 1
    write_json(completed[0], bad)
    with pytest.raises(ValueError, match='Corrupt'):
        metrics.cached_direct_evaluation(model, corpus, None, cache, 'same-weights', name='rename',
            chunk_size=32, seed=73, rename=True, permutation=True)


def test_resume_training_restores_optimizer_sampler_and_rng(pointercfg, tmp_path, sample, monkeypatch):
    import latentworld.reference_training as training
    cfg = dict(pointercfg, stage_updates=dict(pointercfg['stage_updates'], p1_tiny=4))
    data = two_scene_data(tmp_path/'data', sample)
    prior = fit_prior(data[0])
    train, val = [ReferenceCorpus(d, prior, cfg, 'p1_tiny') for d in data]
    torch.manual_seed(19)
    baseline = ReferencePointer(cfg, 'p1_tiny')
    training.train_stage(baseline, train, val, tmp_path/'whole', cfg, 'p1_tiny', time.time()+60)
    torch.manual_seed(19)
    stopped = ReferencePointer(cfg, 'p1_tiny')
    original = training.check_deadline
    count = [0]
    def interrupt(deadline):
        count[0] += 1
        if count[0] == 2:
            raise TimeoutError('Stop after first optimizer step')
        original(deadline)
    monkeypatch.setattr(training, 'check_deadline', interrupt)
    result = training.train_stage(stopped, train, val, tmp_path/'resumed', cfg, 'p1_tiny', time.time()+60)
    assert result['status']=='time_limit' and result['updates']==1
    monkeypatch.setattr(training, 'check_deadline', original)
    fresh = ReferencePointer(cfg, 'p1_tiny')
    training.train_stage(fresh, train, val, tmp_path/'resumed', cfg, 'p1_tiny', time.time()+60, resume=True)
    a = torch.load(tmp_path/'whole/checkpoint.pt')
    b = torch.load(tmp_path/'resumed/checkpoint.pt')
    assert a['step']==b['step']==4 and a['cursor']==b['cursor'] and a['sampler_rng']==b['sampler_rng']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
    for key, state in a['optimizer']['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, b['optimizer']['state'][key][name], atol=0, rtol=0)


def test_continuation_allowance_inherits_remaining_budget():
    from latentworld.reference_resume import validate_allowance
    validate_allowance(100, 135, 30, 8515)
    with pytest.raises(ValueError, match='budget'):
        validate_allowance(100, 135, 30, 8000)
    with pytest.raises(ValueError, match='buffer'):
        validate_allowance(100, 135, 10, 8515)
    with pytest.raises(ValueError, match='allocation'):
        validate_allowance(100, 100, 30, 8515)
