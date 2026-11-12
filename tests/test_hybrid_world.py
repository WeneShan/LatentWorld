import copy
import hashlib

import pytest
import torch

from latentworld.flow_data import Query
from latentworld.hybrid_flow import HybridConditionalFlow, HybridWorldModel
from latentworld.hybrid_world import (HybridPrivilegedTeacher, HybridQueryDecoder,
                                      hybrid_location_loss)


class TinyText:
    dimension = 32

    def pool(self, texts):
        return torch.stack([
            torch.randn(self.dimension, generator=torch.Generator().manual_seed(
                int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)))
            for text in texts
        ])


def cfg():
    return dict(format_version=5, method='hybrid_continuous_belief', h_dim=32, z_dim=48,
                observation_dim=32, target_record_dim=40, dimension=32, decoder_width=16,
                reference_dimension=8, record_heads=4, decoder_heads=4, relation_count=2,
                particles=4, flow_hidden=64, flow_ode_steps=2, noise_sigma=1.,
                binding_weight=.1)


@pytest.fixture
def scene():
    context = {'nodes': [
        {'id': 'location 00', 'type': 'furniture', 'description': 'table',
         'label': 'table', 'category': 'table'},
        {'id': 'location 01', 'type': 'furniture', 'description': 'cabinet',
         'label': 'cabinet', 'category': 'cabinet'},
    ], 'edges': []}
    world = {
        'location 00': [{'description': 'red_cup', 'label': 'cup',
                         'category': 'cup', 'relation': 'under'}],
        'location 01': [],
    }
    public = {'context': context, 'steps': [
        {'observation': {'event_id': '0', 'time': 1, 'location': 'location 00',
                         'exhaustive': False, 'detection_probability': .75, 'records': []},
         'query': {'description': 'red_cup', 'label': 'cup', 'category': 'cup'}},
    ]}
    labels = {'steps': [{'time': 1, 'world': world,
                         'positive_locations': ['location 00']}]}
    return context, world, public, labels


def test_teacher_target_and_query_decoder_are_differentiable(scene):
    _, _, public, labels = scene
    teacher = HybridPrivilegedTeacher(cfg(), TinyText()).train()
    h, z = teacher.target_for(public, labels, 0)
    query = Query('current_location', 'red_cup', ('location 00', 'location 01'), 1)
    loss, parts = hybrid_location_loss(teacher.decoder, h, z,
                                      [(query, ('location 00',))])
    loss.backward()
    assert h.shape == (1, 32) and z.shape == (1, 48)
    assert torch.isfinite(loss) and parts['binding'] >= 0
    # Index zero has no previous observation, so the GRU update is not called;
    # the initial public-context path is the differentiable history path here.
    assert teacher.history.initial[0].weight.grad is not None
    assert teacher.target.output[0].weight.grad is not None


def test_flow_objective_and_state_api_do_not_use_labels(scene):
    context, _, public, labels = scene
    teacher = HybridPrivilegedTeacher(cfg(), TinyText()).eval()
    flow = HybridConditionalFlow(cfg(), teacher.history, TinyText()).train()
    h, target = teacher.target_for(public, labels, 0)
    evidence = teacher.history.context_embedding(context, 1)
    old = torch.zeros(1, 4, 48)
    loss, predicted = flow.flow_objective(old, h, evidence, target, tau=torch.tensor([.4]))
    loss.backward()
    assert torch.isfinite(loss) and predicted.shape == old.shape
    assert flow.net[-1].weight.grad is not None


def test_hybrid_deployable_state_has_no_privileged_input(scene):
    context, _, _, _ = scene
    text = TinyText()
    teacher = HybridPrivilegedTeacher(cfg(), text)
    decoder = teacher.decoder
    model = HybridWorldModel(cfg(), text, history=teacher.history,
                             flow=HybridConditionalFlow(cfg(), teacher.history, text),
                             decoder=decoder).eval()
    state = model.initialize(context, generator=torch.Generator().manual_seed(2))
    query = Query('current_location', 'red_cup', ('location 00', 'location 01'), 1)
    probabilities = model.read(state, query)
    assert state.h.shape == (1, 32)
    assert state.z.shape == (1, 4, 48)
    assert probabilities.shape == (1, 4, 2)
    with pytest.raises(TypeError):
        model.read(state, {'subject': 'red_cup'})
