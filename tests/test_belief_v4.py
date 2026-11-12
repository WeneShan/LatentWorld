"""Contracts for the privileged-state / four-particle v4 path."""
import copy
import hashlib

import pytest
import torch

from latentworld.belief_flow import BeliefWorld
from latentworld.belief_evaluation import FixedTapeAdapter, load_student
from latentworld.belief_artifacts import LatentNormalizer, student_payload, read_checkpoint
from latentworld.data import Trajectories
from latentworld.flow_data import Query
from latentworld.privileged_state import (
    DirectFullStateDecoder, PrivilegedStateTeacher, WorldStateDecoder, privileged_state_records,
    listwise_state_loss, state_loss,
)
from latentworld.belief_training import privileged_teacher_gate
from latentworld.belief_training import rollout_example_loss, teacher_example_loss


class TinyText:
    dimension = 32

    def pool(self, texts):
        return torch.stack([
            torch.randn(self.dimension, generator=torch.Generator().manual_seed(
                int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)))
            for text in texts
        ])


def cfg():
    return dict(format_version=4, method='privileged_state_flow_belief', slots=4, dimension=32, hidden=64, depth=2, heads=4,
                set_max_length=64, reference_dimension=8, bottleneck_heads=4,
                bottleneck_depth=1, decoder_width=16, decoder_heads=4,
                particles=4, gradient_checkpointing=False, ode_steps=2,
                noise_sigma=1., self_condition_probability=0.)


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
                         'category': 'cup', 'relation': 'onTop'}],
        'location 01': [],
    }
    query = Query('current_location', 'red_cup',
                  ('location 00', 'location 01'), 1)
    return context, world, query


def test_privileged_records_drop_hidden_object_ids(scene):
    context, world, _ = scene
    records = privileged_state_records(context, world, 1)
    assert any(record['record_kind'] == 'world' for record in records)
    assert all('object_id' not in record['text'] for record in records)
    hidden = copy.deepcopy(world)
    hidden['location 00'][0]['object_id'] = 'secret'
    assert privileged_state_records(context, hidden, 1) == records


def test_teacher_decoder_is_memory_only_and_trainable(scene):
    context, world, query = scene
    model = PrivilegedStateTeacher(cfg(), TinyText()).train()
    memory = model.encode_full(context, world, 1)
    loss, parts = state_loss(model.decoder, memory, query, ('location 00',))
    loss.backward()
    assert memory.shape == (1, 4, 32)
    assert torch.isfinite(loss) and parts['logits'].shape == (1, 2)
    assert model.bottleneck.queries.grad is not None
    assert model.decoder.memory.weight.grad is not None
    with pytest.raises(TypeError):
        model.decoder(memory, {'subject': 'red_cup'})


def test_direct_full_state_decoder_shares_latent_decoder_contract(scene):
    context, world, query = scene
    decoder = DirectFullStateDecoder(cfg(), TinyText()).train()
    records = privileged_state_records(context, world, 1)
    logits = decoder(records, query)
    loss, parts = state_loss(decoder, records, query, ('location 00',))
    loss.backward()
    assert logits.shape == (1, 2)
    assert parts['logits'].shape == (1, 2)
    assert torch.isfinite(loss)
    # P1 now uses the same neural record-to-memory projection as P2.  There is
    # no Python subject-equality/oracle path; the shared pointer/readout and
    # memory projection must both receive gradient.
    assert decoder.memory.weight.grad is not None
    assert decoder.read[1].weight.grad is not None
    assert decoder.adapter.locations.projection[0].weight.grad is not None
    pointer_loss, pointer_parts = listwise_state_loss(decoder, records,
                                                      [(query, ('location 00',))])
    assert torch.isfinite(pointer_loss) and pointer_parts['logits'].shape == (1, 2)


def test_direct_decoder_world_only_filters_public_layout(scene):
    context, world, query = scene
    decoder = DirectFullStateDecoder(cfg(), TinyText()).eval()
    records = privileged_state_records(context, world, 1, include_layout=False)
    assert records and all(record['record_kind'] == 'world' for record in records)
    logits = decoder(records, query)
    assert logits.shape == (1, 2)


def test_direct_decoder_uses_neural_subject_attention_not_record_order(scene):
    context, world, query = scene
    world = copy.deepcopy(world)
    world['location 01'].append({'description': 'blue_book', 'label': 'book',
                                 'category': 'book', 'relation': 'in'})
    red = query
    blue = Query('current_location', 'blue_book', query.candidates, query.time)
    records = privileged_state_records(context, world, 1, include_layout=False)
    decoder = DirectFullStateDecoder(cfg(), TinyText()).eval()
    red_logits = decoder(records, red)
    blue_logits = decoder(records, blue)
    reversed_records = list(reversed(records))
    torch.testing.assert_close(red_logits, decoder(reversed_records, red), atol=2e-5, rtol=2e-5)
    assert not torch.allclose(red_logits, blue_logits)


def test_decoder_candidate_and_slot_permutation_invariance(scene):
    context, world, query = scene
    model = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    memory = model.encode_full(context, world, 1)
    original = model.decoder(memory, query)
    reversed_query = Query(query.kind, query.subject, query.candidates[::-1], query.time)
    torch.testing.assert_close(original.flip(1), model.decoder(memory, reversed_query),
                               atol=2e-5, rtol=2e-5)
    permutation = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(original, model.decoder(memory[:, permutation], query),
                               atol=2e-5, rtol=2e-5)
    zero = model.decoder(torch.zeros_like(memory), query)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-6, rtol=1e-6)


def test_four_particle_predict_update_and_read_contract(scene):
    context, world, query = scene
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    model = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach()).eval()
    generator = torch.Generator().manual_seed(7)
    bank = model.initialize(context, generator=generator, steps=1)
    assert bank.tensor.shape == (4, 4, 32) and bank.phase == 'prior'
    posterior0 = model.update(bank, context, {
        'event_id': '0', 'time': 1, 'location': 'location 00', 'exhaustive': False,
        'detection_probability': .75, 'records': []}, generator=generator, steps=1)
    predicted = model.predict(posterior0, context, generator=generator, steps=1)
    posterior = model.update(predicted, context, {
        'event_id': '1', 'time': 2, 'location': 'location 00',
        'exhaustive': False, 'detection_probability': .75,
        'records': [{'description': 'red_cup', 'label': 'cup',
                     'category': 'cup', 'relation': 'onTop'}]},
        generator=generator, steps=1)
    from latentworld.flow_data import Query
    probabilities, logits = model.read(posterior, Query(query.kind, query.subject,
                                                        query.candidates, 2))
    assert probabilities.shape == (1, 4, 2) and posterior.phase == 'posterior'
    assert logits.shape == probabilities.shape
    assert torch.isfinite(probabilities).all()


def test_flow_loss_reaches_velocity_field(scene):
    context, world, query = scene
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    model = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach()).train()
    target = teacher.encode_full(context, world, 1).detach()
    old = torch.zeros_like(target)
    evidence = model.flow.evidence(context, time=1, dt=0)
    loss, predicted = model.flow.flow_objective(old, evidence, target, mode=0,
                                                tau=torch.tensor([.4]))
    loss.backward()
    assert torch.isfinite(loss) and predicted.shape == target.shape
    assert model.flow.head.weight.grad is not None


def test_teacher_gate_requires_memory_dependence():
    report = dict(status='completed', accuracy=.98, ndcg=.97,
                  interventions={'normal': .98, 'zero': .80, 'foreign': .90})
    gate = privileged_teacher_gate(report, {'teacher_accuracy_gate': .95,
                                            'teacher_ndcg_gate': .95,
                                            'memory_gap_gate': .20,
                                            'foreign_gap_gate': .05})
    assert not gate['passed']
    assert not gate['checks']['memory_zero_gap']


def test_comparator_adapter_preserves_predict_then_update_order(scene):
    context, world, query = scene
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    model = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach()).eval()
    adapter = FixedTapeAdapter(model)
    bank = adapter.reset(context, generator=torch.Generator().manual_seed(3))
    before = bank.tensor.clone()
    logits = adapter.read(bank, query)
    after = adapter.write(bank, {
        'event_id': '1', 'time': 1, 'location': 'location 00',
        'exhaustive': False, 'detection_probability': .75, 'records': []},
        generator=torch.Generator().manual_seed(4))
    assert logits.shape == (1, 2)
    assert torch.equal(bank.tensor, before)  # read is read-only
    assert after.tensor.shape == bank.tensor.shape and not torch.equal(after.tensor, bank.tensor)


def test_latent_normalizer_round_trip_and_decoder_boundary(scene):
    context, world, query = scene
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    raw = teacher.encode_full(context, world, 1)
    normalizer = LatentNormalizer(raw.mean((0, 1)), raw.std((0, 1), unbiased=False) + 1.)
    model = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach(),
                        normalizer=normalizer).eval()
    normalized = normalizer.normalize(raw)
    torch.testing.assert_close(normalizer.denormalize(normalized), raw)
    from latentworld.belief_flow import BeliefState
    probabilities, _ = model.read(BeliefState(normalized.repeat(4, 1, 1), 1, 'prior'), query)
    assert probabilities.shape == (1, 4, 2)


def test_teacher_multi_query_loss_and_rollout_are_differentiable(scene):
    context, world, query = scene
    public = {
        'seed': 0,
        'context': context,
        'steps': [
            {'observation': {'event_id': '0', 'time': 1, 'location': 'location 00',
                             'exhaustive': False, 'detection_probability': .75, 'records': []},
             'query': {'description': 'red_cup', 'label': 'cup', 'category': 'cup'}},
            {'observation': {'event_id': '1', 'time': 2, 'location': 'location 00',
                             'exhaustive': False, 'detection_probability': .75,
                             'records': [{'description': 'red_cup', 'label': 'cup',
                                          'category': 'cup', 'relation': 'onTop'}]},
             'query': {'description': 'red_cup', 'label': 'cup', 'category': 'cup'}},
        ],
    }
    labels = {'steps': [
        {'time': 1, 'world': world, 'positive_locations': ['location 00']},
        {'time': 2, 'world': world, 'positive_locations': ['location 00']},
    ]}
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).train()
    loss, _ = teacher_example_loss(teacher, public, labels, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert teacher.bottleneck.queries.grad is not None

    teacher.eval().freeze_target()
    student = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach()).train()
    student.decoder.load_state_dict(teacher.decoder.state_dict())
    student.decoder.requires_grad_(False)
    rollout_loss, answer, kd = rollout_example_loss(student, teacher, public, labels, 2)
    assert torch.isfinite(rollout_loss) and torch.isfinite(answer) and torch.isfinite(kd)
    rollout_loss.backward()
    assert any(parameter.grad is not None for parameter in student.flow.parameters()
               if parameter.requires_grad)


def test_flow_artifact_round_trip_binds_coordinates_and_normalizer(scene, tmp_path):
    context, world, query = scene
    teacher = PrivilegedStateTeacher(cfg(), TinyText()).eval()
    model = BeliefWorld(cfg(), TinyText(), teacher.bottleneck.queries.detach(),
                        normalizer=LatentNormalizer(torch.zeros(32), torch.ones(32))).eval()
    model.decoder.load_state_dict(teacher.decoder.state_dict())
    model.decoder.requires_grad_(False)
    gate = dict(passed=True, scope='full_validation', authorizes_rollout=True,
                checks={'completed': True})
    saved = student_payload(model, 'flow',
                            {'target_space_id': 'target', 'assets': {}}, 'dataset',
                            {'status': 'completed'}, gate, {})
    path = tmp_path / 'student.pt'
    torch.save(saved, path)
    assert read_checkpoint(path, 'flow')['phase'] == 'flow'
    restored, metadata = load_student(path, cfg(), TinyText(), torch.device('cpu'))
    assert metadata['target_space_id'] == 'target'
    assert restored.flow.coordinates.shape == (1, 4, 32)
