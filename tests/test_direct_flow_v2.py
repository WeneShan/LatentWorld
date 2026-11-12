"""Direct Flow V2 单元测试"""
import json
import math
import pytest
import torch

from latentworld.direct_flow_v2.model import DirectFlowStudentV2
from latentworld.direct_flow_v2.training import (
    recursive_training_loss_v2,
    validate_recursive_v2,
    _make_scheduler,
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
        'method': 'direct_flow_v2',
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
        'gradient_checkpointing': False,
        'bf16': False,
        'backbone_lr': 5e-6,
        'adapter_lr': 1e-4,
        'weight_decay': 0.01,
        'grad_clip': 0.5,
        'state_weight': 2.0,
        'history_weight': 1.0,
        'lr_warmup_steps': 10,
        'lr_schedule': 'cosine',
        'min_lr_ratio': 0.05,
        'validation_every': 4,
        'validation_scenes': 1,
        'checkpoint_every': 2,
        'max_training_steps': 2,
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


def test_model_forward(cfg, sample):
    enc = TinyTextEncoder()
    model = DirectFlowStudentV2(cfg, enc)
    public, labels = sample
    memory = model.reset(public['context'])
    assert memory.shape == (1, cfg['slots'], cfg['dimension'])
    new_memory = model.write(memory, public['steps'][0]['observation'])
    assert new_memory.shape == memory.shape
    assert not torch.allclose(memory, new_memory, atol=1e-6)


def test_state_weight_applied(cfg, sample):
    """state_weight=2.0 应使 state loss 贡献加倍。"""
    enc = TinyTextEncoder()
    model = DirectFlowStudentV2(cfg, enc)
    public, labels = sample
    loss, losses = recursive_training_loss_v2(model, public, labels, max_steps=2)
    expected = 2.0 * losses['state'] + 1.0 * losses['history']
    assert torch.isclose(loss, expected, atol=1e-5)


def test_gradient_flows_everywhere(cfg, sample):
    enc = TinyTextEncoder()
    model = DirectFlowStudentV2(cfg, enc)
    model.train()
    public, labels = sample
    loss, _ = recursive_training_loss_v2(model, public, labels, max_steps=2)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f'No grad: {name}'
            assert torch.isfinite(p.grad).all(), f'Non-finite grad: {name}'


def test_lr_warmup_cosine():
    """warmup 期线性增长，之后 cosine 衰减，最终收敛到 min_lr_ratio。"""
    cfg = {'lr_warmup_steps': 10, 'lr_schedule': 'cosine', 'min_lr_ratio': 0.05}
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = _make_scheduler(opt, cfg, total_updates=100)

    # warmup 期：lr 线性增长
    lrs = []
    for _ in range(10):
        sched.step()
        lrs.append(opt.param_groups[0]['lr'])
    assert lrs[0] < lrs[-1], 'warmup should increase lr'

    # cosine 期：lr 应该在降
    for _ in range(90):
        sched.step()
    final_lr = opt.param_groups[0]['lr']
    assert final_lr <= 0.05 + 1e-4, f'final lr {final_lr:.4f} should approach min_lr_ratio 0.05'


def test_validate_no_grad(cfg, sample):
    enc = TinyTextEncoder()
    model = DirectFlowStudentV2(cfg, enc)

    class FakeDS:
        def __len__(self): return 1
        def load(self, i): return sample[0], sample[1], None

    val = validate_recursive_v2(model, FakeDS(), max_scenes=1, max_steps=2)
    assert isinstance(val, float) and val > 0
    # 验证后模型不应有梯度
    for p in model.parameters():
        assert p.grad is None
