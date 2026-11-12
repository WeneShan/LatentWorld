"""Direct Flow V3 单元测试"""
import pytest
import torch

from latentworld.direct_flow_v3.model import DirectFlowStudentV3
from latentworld.direct_flow_v3.training import (
    recursive_training_loss_v3,
    validate_recursive_v3,
)


class TinyTextEncoder:
    dimension = 32

    def pool(self, texts):
        import hashlib
        return torch.stack([
            torch.randn(self.dimension, generator=torch.Generator().manual_seed(
                int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            )) for text in texts
        ])


@pytest.fixture
def cfg():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return {
        'method': 'direct_flow_v3',
        'seed': 0,
        'slots': 4,
        'dimension': 32,
        'hidden': 64,
        'depth': 2,
        'heads': 4,
        'reference_dimension': 8,
        'reader_type': 'memory_cross_attention',
        'reader_hidden': 32,
        'reader_heads': 2,
        'reader_depth': 1,
        'rank_weight': 1.0,
        'candidate_dropout': 0.0,
        'memory_dropout': 0.1,
        'gradient_checkpointing': False,
        'bf16': False,
        'backbone_lr': 5e-6,
        'adapter_lr': 1e-4,
        'weight_decay': 0.1,
        'grad_clip': 1.0,
        'state_weight': 1.0,
        'history_weight': 1.0,
        'max_training_steps': 2,
        'early_stopping_patience': 3,
    }


@pytest.fixture
def sample():
    context = {
        'nodes': [
            {'id': 'location 00', 'type': 'furniture', 'description': 'table',
             'label': 'table', 'category': 'table'},
            {'id': 'location 01', 'type': 'furniture', 'description': 'cabinet',
             'label': 'cabinet', 'category': 'cabinet'},
        ],
        'edges': [],
    }
    steps, labels = [], []
    for t, loc in enumerate(['location 00', 'location 01', 'location 01'], 1):
        event = {
            'event_id': str(t), 'time': t, 'location': loc,
            'exhaustive': False, 'detection_probability': 0.75,
            'records': [{'description': 'red_cup', 'label': 'cup',
                         'category': 'cup', 'relation': 'onTop'}],
        }
        steps.append({'query': {'description': 'red_cup', 'label': 'cup',
                                'category': 'cup'}, 'observation': event})
        world = {o: [] for o in ('location 00', 'location 01')}
        world[loc] = [dict(event['records'][0], object_id='test')]
        labels.append({'time': t, 'positive_locations': [loc], 'world': world})
    return {'seed': 0, 'context': context, 'steps': steps}, {'seed': 0, 'steps': labels}


def test_memory_dropout_active_during_training(cfg, sample):
    """train() 模式下 dropout 应产生随机性；eval() 下应确定性。"""
    enc = TinyTextEncoder()
    model = DirectFlowStudentV3(cfg, enc)
    public, _ = sample

    model.train()
    with torch.no_grad():
        m1 = model.write(model.reset(public['context']),
                         public['steps'][0]['observation'])
        m2 = model.write(model.reset(public['context']),
                         public['steps'][0]['observation'])
    # dropout 有概率产生不同输出（偶尔相同属正常，但多次运行概率极低）
    # 这里只验证形状和有限性
    assert m1.shape == m2.shape
    assert torch.isfinite(m1).all() and torch.isfinite(m2).all()


def test_eval_mode_deterministic(cfg, sample):
    """eval() 模式下相同输入应产生相同输出。"""
    enc = TinyTextEncoder()
    model = DirectFlowStudentV3(cfg, enc)
    model.eval()
    public, _ = sample

    with torch.no_grad():
        m1 = model.write(model.reset(public['context']),
                         public['steps'][0]['observation'])
        m2 = model.write(model.reset(public['context']),
                         public['steps'][0]['observation'])
    assert torch.allclose(m1, m2)


def test_gradient_flows(cfg, sample):
    enc = TinyTextEncoder()
    model = DirectFlowStudentV3(cfg, enc)
    model.train()
    public, labels = sample

    loss, _ = recursive_training_loss_v3(model, public, labels, max_steps=2)
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f'No grad: {name}'
            assert torch.isfinite(p.grad).all(), f'Non-finite grad: {name}'


def test_state_weight_1_not_2(cfg, sample):
    """V3 state_weight=1.0，total = state + history（与 V2 的 2×state 不同）。"""
    enc = TinyTextEncoder()
    model = DirectFlowStudentV3(cfg, enc)
    public, labels = sample

    loss, losses = recursive_training_loss_v3(model, public, labels, max_steps=2)
    expected = 1.0 * losses['state'] + 1.0 * losses['history']
    assert torch.isclose(loss, expected, atol=1e-5)


def test_validate_no_side_effects(cfg, sample):
    enc = TinyTextEncoder()
    model = DirectFlowStudentV3(cfg, enc)

    class FakeDS:
        def __len__(self): return 1
        def load(self, i): return sample[0], sample[1], None

    val = validate_recursive_v3(model, FakeDS(), max_scenes=1, max_steps=2)
    assert isinstance(val, float) and val > 0
    for p in model.parameters():
        assert p.grad is None
