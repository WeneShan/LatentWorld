"""Native observation boundaries, frozen features and intervention gates."""
import copy
import hashlib
import random
import time

import pytest
import torch

from test_flow import TinyText, sample, write_dataset
from test_v3 import v3cfg, cfg
from latentworld.flow_artifacts import (load_teacher_state, model_state, read_checkpoint,
                                        student_from_teacher)
from latentworld.flow_data import Query
from latentworld.flow_model import task_losses
from latentworld.flow_training import amp
from latentworld.glm_teacher import FrozenGLM
from latentworld.native_teacher import NativeTextTeacher, canonical_history
from latentworld.teacher_gates import memory_gate, pilot_gate
from latentworld.v3_data import supervision
from latentworld.v3_metrics import aggregate, scored_row


class NativeTokenizer:
    eos_token_id = 2
    def get_prefix_tokens(self): return [4, 5]
    def encode(self, text, add_special_tokens=False):
        return [10 + int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 90 for s in text.split()]


@pytest.fixture
def native(v3cfg):
    config = dict(v3cfg, teacher_input='native_text', native_hidden_cache_bytes=1 << 20,
                  pilot_updates=2, train_scenes=1, validation_scenes=1, validation_every=2,
                  memory_gate_delta=.001, early_stop_after=1000, controlled_every=4)
    return NativeTextTeacher(config, TinyText(), FrozenGLM.tiny(), NativeTokenizer())


def test_canonical_evidence_has_no_query_or_truth(sample):
    public, labels = sample
    events = [s['observation'] for s in public['steps'][:2]]
    text = canonical_history(public['context'], events, 2)
    public['steps'][0]['query']['description'] = 'query_must_not_enter_memory'
    labels['steps'][0]['positive_locations'] = ['hidden_truth']
    public['steps'][2]['observation']['records'][0]['description'] = 'future_must_not_enter_memory'
    assert canonical_history(public['context'], events, 2) == text
    assert 'query_must_not' not in text and 'future_must_not' not in text and 'hidden_truth' not in text
    assert 'detection probability=0.75' in text and 'exhaustive=false' in text
    assert 'Time 1:' in text and 'Time 2:' in text
    with pytest.raises(ValueError, match='prefix'):
        canonical_history(public['context'], events, 1)
    unsafe = dict(public['context'], world=labels['steps'][0]['world'])
    with pytest.raises(ValueError): canonical_history(unsafe, events, 2)


def test_native_serialization_permutation_and_actual_time(sample):
    public, _ = sample
    events = [s['observation'] for s in public['steps'][:2]]
    source = canonical_history(public['context'], events, 2)
    context = copy.deepcopy(public['context'])
    context['nodes'].reverse()
    assert canonical_history(context, events, 2) == source
    changed = copy.deepcopy(events)
    changed[0]['time'] = .5
    assert canonical_history(context, changed, 2) != source
    with pytest.raises(ValueError): canonical_history(context, events[::-1], 2)


@pytest.mark.parametrize('bf16', [False, True])
def test_native_teacher_frozen_glm_and_trainable_memory(native, sample, bf16):
    native.cfg['bf16'] = bf16
    public, labels = sample
    examples, _ = supervision(public, labels, 2, random.Random(0))
    with amp(native):
        memory = native(public['context'], [s['observation'] for s in public['steps'][:2]], 2)
        loss = sum(task_losses(native.reader, memory, examples).values())
    assert memory.dtype == torch.float32
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in native.llm.parameters())
    for module in (native.bottleneck, native.reader):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in module.parameters())
    assert not hasattr(native, 'adapter')
    assert native.encode_history(public['context'], [], 0)[:2] == [4, 5]


def test_frozen_feature_cache_is_exact_and_does_not_cache_memory(native, sample, monkeypatch):
    public, _ = sample
    events = [s['observation'] for s in public['steps'][:1]]
    calls = []
    original = native.llm.forward
    def forward(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(native.llm, 'forward', forward)
    first = native.encode_evidence(public['context'], events, 1)
    second = native.encode_evidence(public['context'], events, 1)
    assert torch.equal(first, second) and len(calls) == 1
    with torch.no_grad():
        before = native(public['context'], events, 1)
        native.bottleneck.output[0].weight.add_(.3 * torch.randn_like(native.bottleneck.output[0].weight))
        after = native(public['context'], events, 1)
    assert not torch.allclose(before, after) and len(calls) == 1
    assert native.cached_bytes <= native.max_cached_bytes
    native.llm.max_length = 5
    with pytest.raises(ValueError, match='Truncation is forbidden'):
        native.encode_history(public['context'], events, 1)


def intervention_fixture():
    rows = {v: [] for v in ('normal', 'zero', 'other_scene', 'row_permuted')}
    for scene in range(4):
        qs = [('state', Query('current_location', 'cup', ('A', 'B'), 2), ('A' if scene % 2 else 'B',))]
        for kind in ('last_seen', 'observed_at', 'observed_location_changed'):
            candidates = ('changed', 'unchanged', 'unknown') if kind == 'observed_location_changed' else ('A', 'B', 'unknown')
            for known in (True, False):
                q = Query(kind, 'cup', candidates, 2, at_time=1 if kind != 'last_seen' else None,
                          from_time=0 if kind == 'observed_location_changed' else None)
                qs.append(('balanced', q, (candidates[0] if known else 'unknown',)))
        for bank, q, positives in qs:
            normal = torch.tensor([[3. if c in positives else -3. for c in q.candidates]])
            for variant, logits in dict(normal=normal, zero=torch.zeros_like(normal),
                                        other_scene=-normal, row_permuted=normal + 1e-7).items():
                rows[variant].append(scored_row(logits, q, positives, scene, 1, bank))
    return dict(status='completed', rows=rows, summary={k: aggregate(v) for k, v in rows.items()},
                prior={'location_accuracy': .01, 'paired_ndcg_improvement_ci95': [.1, .2]})


def test_memory_gate_rejects_global_bias_and_requires_quality():
    report = intervention_fixture()
    assert memory_gate(report)['passed']
    assert pilot_gate(report, 1., {})['passed']
    assert pilot_gate(report, 1., {})['authorizes_flow'] is False
    # Huge raw score changes with no candidate-relative changes are not reading.
    altered = copy.deepcopy(report)
    for a, b in zip(altered['rows']['normal'], altered['rows']['other_scene']):
        b['logits'] = [v + 100 for v in a['logits']]
    result = memory_gate(altered)
    assert not result['passed'] and not result['checks']['other_scene_logits_depend_on_memory']
    altered['rows']['row_permuted'][0]['logits'][0] += 1.
    assert not memory_gate(altered)['checks']['set_invariance']
    report['status'] = 'time_limit'
    assert not memory_gate(report)['passed']


def test_native_checkpoint_is_not_a_production_flow_teacher(native):
    saved = dict(phase='teacher', config=native.cfg, target_space_id='pilot',
                 model=model_state(native), quality_gate={'passed': True, 'authorizes_flow': False})
    assert not any(k.startswith('llm.') for k in saved['model'])
    load_teacher_state(native, saved['model'])
    with pytest.raises(ValueError, match='do not authorize Flow'):
        student_from_teacher(saved, torch.device('cpu'), TinyText(), pretrained=False)


def test_teacher_pilot_resume_and_gate_stop(native, sample, tmp_path, monkeypatch):
    import latentworld.teacher_pilot as pilot
    write_dataset(tmp_path / 'data', sample)
    monkeypatch.setattr(pilot, 'preflight', lambda *args: {'status': 'passed'})
    monkeypatch.setattr(pilot, 'evaluate_memories', lambda *args, **kwargs: intervention_fixture())
    monkeypatch.setattr(pilot, 'counterfactual_check', lambda *args, **kwargs: {'accuracy': 0., 'rows': []})
    result = pilot.train_pilot(native, tmp_path / 'data', tmp_path / 'out', time.time() + 120)
    assert result['status'] == 'quality_gate_failed' and not result['followup_flow']
    checkpoint = read_checkpoint(tmp_path / 'out/checkpoint.pt')
    assert checkpoint['updates'] == 2 and checkpoint['sampler']['position'] == 2
    best = read_checkpoint(tmp_path / 'out/best.pt')
    assert not best['quality_gate']['passed'] and best['quality_gate']['authorizes_flow'] is False
    with pytest.raises(FileExistsError):
        pilot.train_pilot(native, tmp_path / 'data', tmp_path / 'out', time.time() + 120)
    result = pilot.train_pilot(native, tmp_path / 'data', tmp_path / 'out', time.time() + 120, resume=True)
    assert result['updates'] == 2
