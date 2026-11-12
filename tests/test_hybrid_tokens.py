import hashlib

import pytest
import torch

from latentworld.flow_data import Query
from latentworld.hybrid_token_flow import TokenConditionalFlow, TokenWorldModel
from latentworld.hybrid_tokens import TokenPrivilegedTeacher, token_location_loss


class TinyText:
    dimension = 32

    def pool(self, texts):
        return torch.stack([
            torch.randn(self.dimension, generator=torch.Generator().manual_seed(
                int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)))
            for text in texts
        ])


def cfg():
    return dict(format_version=6, method='hybrid_query_addressable_tokens',
                h_tokens=4, h_dim=16, z_tokens=8, z_dim=32, dimension=32,
                decoder_width=16, reference_dimension=8, record_heads=4,
                token_heads=4, decoder_heads=4, flow_heads=4, flow_hidden=32,
                relation_count=2, relation_labels=('under', 'contains'), particles=2,
                flow_ode_steps=2, noise_sigma=1., binding_weight=.1)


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
    return context, public, labels


def test_token_teacher_is_differentiable_and_query_addressable(scene):
    _, public, labels = scene
    teacher = TokenPrivilegedTeacher(cfg(), TinyText()).train()
    h, z = teacher.target_for(public, labels, 0)
    query = Query('current_location', 'red_cup', ('location 00', 'location 01'), 1)
    loss, _ = token_location_loss(teacher.decoder, h, z, [(query, ('location 00',))])
    loss.backward()
    assert h.shape == (1, 4, 16)
    assert z.shape == (1, 8, 32)
    assert teacher.target.encoder.read_queries.grad is not None
    assert teacher.decoder.attention.in_proj_weight.grad is not None


def test_decoder_is_invariant_to_latent_row_permutation(scene):
    _, public, labels = scene
    teacher = TokenPrivilegedTeacher(cfg(), TinyText()).eval()
    h, z = teacher.target_for(public, labels, 0)
    query = Query('current_location', 'red_cup', ('location 00', 'location 01'), 1)
    original = teacher.decoder.logits(h, z, query)
    h_perm = h[:, torch.tensor([2, 0, 3, 1])]
    z_perm = z[:, torch.tensor([6, 2, 0, 7, 3, 1, 5, 4])]
    permuted = teacher.decoder.logits(h_perm, z_perm, query)
    assert torch.allclose(original, permuted, atol=1e-5, rtol=1e-5)


def test_token_flow_shapes_and_deployable_api(scene):
    context, public, labels = scene
    teacher = TokenPrivilegedTeacher(cfg(), TinyText()).eval()
    flow = TokenConditionalFlow(cfg(), teacher.history).train()
    h, target = teacher.target_for(public, labels, 0)
    evidence = teacher.history.evidence_tokens(context, public['steps'][0]['observation'])
    old = torch.zeros(1, 2, 8, 32)
    loss, predicted = flow.flow_objective(old, h, evidence, target, tau=torch.tensor([.4]))
    loss.backward()
    assert torch.isfinite(loss)
    assert predicted.shape == old.shape
    assert flow.velocity[-1].weight.grad is not None
    model = TokenWorldModel(cfg(), TinyText(), history=teacher.history, flow=flow,
                            decoder=teacher.decoder).eval()
    state = model.initialize(context, generator=torch.Generator().manual_seed(2))
    query = Query('current_location', 'red_cup', ('location 00', 'location 01'), 1)
    values = model.read(state, query)
    assert state.h.shape == (1, 4, 16)
    assert state.z.shape == (1, 2, 8, 32)
    assert values.shape == (1, 2, 2)
    with pytest.raises(TypeError):
        model.read(state, {'subject': 'red_cup'})
