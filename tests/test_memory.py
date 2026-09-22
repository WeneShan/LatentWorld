"""Behavioral contracts, with small dimensions so CPU checks are cheap."""
import copy
import hashlib
import pytest
import torch
from latentworld.model import LatentWorld
from latentworld.data import history_example, state_queries, factual_score


class FakeText:
    dimension, vocab_size = 32, 67
    def pool(self, texts):
        rows = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            rows.append(torch.randn(self.dimension, generator=torch.Generator().manual_seed(seed)))
        return torch.stack(rows)
    def tokens(self, text, length=8):
        ids = torch.tensor([[ord(c) % self.vocab_size for c in text[:length].ljust(length)]])
        values = torch.sin(ids.unsqueeze(-1) * torch.arange(1, self.dimension + 1).float())
        return values, ids, torch.ones_like(ids).bool()
    def decode(self, ids): return str(ids)


@pytest.fixture
def model():
    torch.set_num_threads(1); torch.manual_seed(123)
    cfg = {'slots': 4, 'dimension': 32, 'hidden': 64, 'depth': 2, 'heads': 4,
           'gradient_checkpointing': False, 'question_tokens': 8, 'answer_tokens': 8,
           'ode_steps': 2, 'cfg_scale': 2., 'reference_dimension': 64}
    m = LatentWorld(cfg, FakeText()).eval()
    # Production loads a nonzero pretrained flow head; reflect that in this fixture.
    torch.nn.init.normal_(m.backbone.final_layer.linear.weight, std=.02)
    return m


@pytest.fixture
def observation():
    return {'event_id': '1', 'time': 1, 'location': 'location 00', 'exhaustive': False,
            'detection_probability': .75, 'records': [
                {'description': 'red_cup', 'label': 'cup', 'category': 'cup', 'relation': 'onTop'},
                {'description': 'book', 'label': 'book', 'category': 'book', 'relation': 'onTop'}]}


def queries(): return state_queries({'description': 'red_cup'}, ['location 00', 'location 01'], 2)


def test_memory_permutation_equivariance_and_read_invariance(model, observation):
    m = model.initial_memory
    permutation = torch.tensor([2, 0, 3, 1])
    left = model.write(m, observation)
    right = model.write(m[:, permutation], observation)
    torch.testing.assert_close(left[:, permutation], right, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(model.read_graph(left, queries(), 2), model.read_graph(right, queries(), 2), atol=2e-6, rtol=2e-5)


def test_observation_and_candidate_permutation(model, observation):
    shuffled = copy.deepcopy(observation); shuffled['records'].reverse()
    a, b = model.write(model.initial_memory, observation), model.write(model.initial_memory, shuffled)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(model.read_graph(a, queries(), 2).flip(1), model.read_graph(a, queries()[::-1], 2), atol=2e-6, rtol=2e-5)


def test_reads_do_not_mutate_memory(model, observation):
    m = model.write(model.initial_memory, observation)
    old = m.detach().clone()
    model.read_graph(m, queries(), 2)
    model.answer(m, 'where?', 2, seed=5)
    assert torch.equal(m, old)


@pytest.mark.parametrize('branch', ['state', 'history', 'decoder', 'flow'])
def test_all_losses_reach_writer(model, observation, branch):
    m = model.write(model.initial_memory, observation)
    if branch in ['state', 'history']:
        q = queries()
        for item in q: item['history'] = branch == 'history'
        loss = model.read_graph(m, q, 2).square().mean()
    else:
        loss = model.language_loss(m, 'where?', 'location 00', force_branch=branch)
    loss.backward()
    for parameter in [model.gate.weight, model.write_projection[0].weight, model.backbone.blocks[0].attn.qkv.weight]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_unsafe_fields_are_rejected(model, observation):
    observation['world'] = {'secret': 'truth'}
    with pytest.raises(ValueError): model.write(model.initial_memory, observation)


def test_history_rejects_future_and_uses_only_observed_records(observation):
    q = {'description': 'unseen_object'}
    h = history_example([observation], q, ['location 00', 'location 01'], 1, kind='last')
    assert h['positives'] == ['unknown']
    with pytest.raises(AssertionError): history_example([observation], q, ['location 00'], 0)


def test_answer_scoring():
    example = {'kind': 'current', 'positives': ['location 00', 'location 01']}
    assert factual_score('I estimate it is at location 0.', example)['correct']
    assert not factual_score('It is at location 02.', example)['correct']
    assert not factual_score('Something somewhere.', example)['correct']


def test_clean_conditions_and_position_layout(model):
    m = model.initial_memory
    cond = model.language_inputs(m, 'a question')
    old = cond[0].detach().clone()
    assert (cond[2][:, :m.shape[1]] == -1).all()
    assert cond[2][0, m.shape[1]:].tolist() == list(range(8))
    model.language_forward(cond, torch.randn(1, 8, 32), torch.tensor([.3]), decode=False)
    model.language_forward(cond, torch.randn(1, 8, 32), torch.ones(1), decode=True)
    assert torch.equal(cond[0], old)


def test_query_time_enters_adapter(model):
    q1, q2 = queries(), queries()
    a = model.read_graph(model.initial_memory, q1, 2)
    b = model.read_graph(model.initial_memory, q2, 52)
    assert not torch.allclose(a, b)
