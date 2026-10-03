"""Small bridge contracts; no real trajectory loads or pretrained encoders."""

import copy
from types import SimpleNamespace

import pytest
import torch

from test_flow import TinyText, sample
from latentworld.bridge_anatomy import _stage_model
from latentworld.observed_factorial import FactorTeacher, factor_logits, reference_margin
from latentworld.real_direct_data import rule_targets


KINDS = (
    'none', 'value_ln', 'shared_projection', 'shared_ln_projection',
    'old_asymmetric', 'shared_semantic',
)


@pytest.fixture
def bridge_fixture(sample):
    """One observed query with a moved object and a same-time distractor."""
    public, _ = copy.deepcopy(sample)
    public['context']['nodes'].append(dict(
        id='location 02', type='furniture', description='shelf',
        label='shelf', category='shelf'))
    public['steps'][1]['observation']['records'].append(dict(
        description='blue_book', label='book', category='book', relation='onTop'))
    prior = {'cup': {'table': 1, 'cabinet': 3, 'shelf': 1}}
    corpus = SimpleNamespace(
        examples=[dict(scene=0, prefix=2, rule=rule_targets(public, 2, prior),
                       groups=dict(moved=True, moved_once=True))],
        scenes=[dict(public=public,
                     events=[s['observation'] for s in public['steps']])],
    )
    cfg = dict(reference_dimension=8, reference_dim=8, object_dim=16,
               category_dim=8, dimension=32, semantic_dim=32, reader_hidden=16)
    return cfg, corpus


@pytest.mark.parametrize('kind', KINDS)
def test_bridge_shapes_permutation_and_zero_intervention_reset(kind, bridge_fixture):
    cfg, corpus = bridge_fixture
    torch.manual_seed(13)
    model = FactorTeacher(cfg, TinyText(), 'old', 'old', bridge_kind=kind).eval()

    normal, meta, memory = factor_logits(model, corpus, 0, rename=True, seed=19)
    expected_width = cfg['dimension'] if kind in ('none', 'value_ln') else cfg['reader_hidden']
    assert memory.shape == (1, 3, cfg['dimension'])
    assert model.reader.bridge_values(memory).shape == (1, 3, expected_width)
    assert model.reader.candidate_values(model.reader.reader_query).shape == (1, 3, expected_width)
    assert normal.shape == (3,) and torch.isfinite(normal).all()

    permuted, perm_meta, perm_memory = factor_logits(
        model, corpus, 0, rename=True, permutation=True, seed=19)
    assert perm_meta['candidates'] != meta['candidates']
    torch.testing.assert_close(memory, perm_memory, atol=0, rtol=0)
    reordered = torch.stack([permuted[perm_meta['candidates'].index(c)]
                             for c in meta['candidates']])
    torch.testing.assert_close(normal, reordered, atol=1e-6, rtol=1e-6)
    assert set(meta['positives']) == set(perm_meta['positives'])

    # B5's explicit identity residual must be included in this intervention;
    # otherwise the old fact location can survive despite zero latent values.
    zero, zero_meta, zero_memory = factor_logits(
        model, corpus, 0, rename=True, seed=19, intervention='zero')
    assert zero_meta['candidates'] == meta['candidates']
    assert torch.count_nonzero(zero_memory) == 0
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=0, rtol=0)
    assert model.reader.zero_intervention is False

    reset, reset_meta, _ = factor_logits(model, corpus, 0, rename=True, seed=19)
    assert reset_meta == meta
    torch.testing.assert_close(reset, normal, atol=0, rtol=0)
    assert model.reader.zero_intervention is False


def test_event_probe_rejects_wrong_object_at_the_correct_time(bridge_fixture, monkeypatch):
    cfg, corpus = bridge_fixture
    model = FactorTeacher(cfg, TinyText(), 'old', 'old').eval()
    factor_logits(model, corpus, 0)
    reader = model.reader
    query = reader.reader_query
    # Facts are cup@1, cup@2, book@2. Time equality alone is insufficient.
    assert [f['description'] for f in reader.facts] == ['red_cup', 'red_cup', 'blue_book']
    monkeypatch.setattr(reader, 'event_attention', lambda _: torch.tensor([[0., 0., 1.]]))
    wrong_object = reader.probe_event(query)
    assert wrong_object['selected_time'] == wrong_object['target_time'] == 2
    assert wrong_object['correct'] is False

    monkeypatch.setattr(reader, 'event_attention', lambda _: torch.tensor([[0., 1., 0.]]))
    assert reader.probe_event(query)['correct'] is True
    monkeypatch.setattr(reader, 'event_attention', lambda _: torch.tensor([[1., 0., 0.]]))
    assert reader.probe_event(query)['correct'] is False


def test_reference_margin_is_signed_and_none_without_negatives():
    candidates = ('location 00', 'location 01', 'location 02')
    positive = reference_margin(torch.tensor([.8, .2, .5]), candidates, {'location 00'})
    negative = reference_margin(torch.tensor([.2, .8, .5]), candidates, {'location 00'})
    assert positive == pytest.approx(.3)
    assert negative == pytest.approx(-.6)
    assert reference_margin(torch.tensor([.2, .8, .5]), candidates,
                             set(candidates)) is None
    with pytest.raises(ValueError, match='no positive'):
        reference_margin(torch.tensor([.2, .8, .5]), candidates, set())


def test_stage_model_preserves_o3_weights_and_b4_only_unfreezes_legacy_bridge(
        bridge_fixture, tmp_path):
    cfg, _ = bridge_fixture
    torch.manual_seed(17)
    base = FactorTeacher(cfg, TinyText(), 'old', 'old', bridge_kind='none')
    checkpoint = tmp_path / 'o3.pt'
    torch.save({'stage': 'o3_old_old', 'model': base.state_dict()}, checkpoint)

    base_state = base.state_dict()
    for stage in ('b0_raw', 'b1_value_ln', 'b2_shared_projection',
                  'b3_shared_ln_projection', 'b4_old_asymmetric',
                  'b5_shared_semantic'):
        model, load_info, trainable = _stage_model(
            cfg, TinyText(), stage, torch.device('cpu'), checkpoint)
        assert load_info['base']['source_stage'] == 'o3_old_old'
        assert load_info['base']['loaded'] == len(base_state)
        for name, value in model.state_dict().items():
            if name in base_state:
                torch.testing.assert_close(value, base_state[name], atol=0, rtol=0)

        trainable_names = {name for name, parameter in model.named_parameters()
                           if parameter.requires_grad}
        if stage == 'b4_old_asymmetric':
            expected = {'reader.value_bridge.weight'}
            expected.update('reader.query_projector.' + name
                            for name, _ in model.reader.query_projector.named_parameters())
            assert trainable_names == expected
        else:
            assert stage not in ('b0_raw', 'b1_value_ln') or not trainable_names


@pytest.mark.parametrize('kind', ('shared_projection', 'shared_ln_projection'))
def test_shared_bridge_uses_one_value_module_for_value_and_candidate(bridge_fixture, kind):
    cfg, corpus = bridge_fixture
    model = FactorTeacher(cfg, TinyText(), 'old', 'old', bridge_kind=kind).eval()
    calls = []
    handle = model.reader.value_bridge.register_forward_hook(
        lambda _module, inputs, _output: calls.append(inputs[0].detach().clone()))
    try:
        factor_logits(model, corpus, 0, rename=True, seed=29)
    finally:
        handle.remove()
    # The same module is called once on fact values and once on candidate values;
    # there must not be a separately parameterized candidate projection.
    assert len(calls) == 2
    assert model.reader.value_bridge is not None
    assert not hasattr(model.reader, 'candidate_bridge')
    assert calls[0].shape[-1] == calls[1].shape[-1] == cfg['dimension']
