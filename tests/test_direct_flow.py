"""Direct Flow 单元测试"""
import json
import pytest
import torch

from latentworld.common import ROOT
from latentworld.data import Trajectories
from latentworld.direct_flow.model import DirectFlowWriter, DirectFlowStudent
from latentworld.direct_flow.training import recursive_training_loss, validate_recursive


class TinyTextEncoder:
    """测试用的简单文本编码器"""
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
    """测试配置"""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return {
        'method': 'direct_flow',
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
        'backbone_lr': 1e-4,
        'adapter_lr': 1e-3,
        'weight_decay': 0.01,
        'grad_clip': 1.0,
        'state_weight': 1.0,
        'history_weight': 1.0,
        'validation_every': 2,
        'validation_scenes': 1,
        'checkpoint_every': 1,
        'max_training_steps': 3
    }


@pytest.fixture
def sample():
    """简单的测试场景"""
    context = {
        'nodes': [
            {'id': 'location 00', 'type': 'furniture', 'description': 'table',
             'label': 'table', 'category': 'table'},
            {'id': 'location 01', 'type': 'furniture', 'description': 'cabinet',
             'label': 'cabinet', 'category': 'cabinet'}
        ],
        'edges': []
    }

    steps, labels = [], []
    for t, loc in enumerate(['location 00', 'location 01', 'location 01'], 1):
        event = {
            'event_id': str(t),
            'time': t,
            'location': loc,
            'exhaustive': False,
            'detection_probability': 0.75,
            'records': [{
                'description': 'red_cup',
                'label': 'cup',
                'category': 'cup',
                'relation': 'onTop'
            }]
        }
        steps.append({
            'query': {'description': 'red_cup', 'label': 'cup', 'category': 'cup'},
            'observation': event
        })
        world = {option: [] for option in ('location 00', 'location 01')}
        world[loc] = [dict(event['records'][0], object_id='test-object')]
        labels.append({'time': t, 'positive_locations': [loc], 'world': world})

    return {'seed': 0, 'context': context, 'steps': steps}, {'seed': 0, 'steps': labels}


def test_direct_flow_writer_forward(cfg):
    """测试 DirectFlowWriter 的前向传播"""
    coordinates = torch.randn(1, cfg['slots'], cfg['dimension']) * 0.02
    writer = DirectFlowWriter(cfg, coordinates)

    batch_size = 2
    old_memory = torch.randn(batch_size, cfg['slots'], cfg['dimension'])
    obs_features = torch.randn(batch_size, 5, cfg['dimension'])

    # 前向传播
    new_memory = writer(old_memory, obs_features, initialize=False)

    assert new_memory.shape == old_memory.shape
    assert torch.isfinite(new_memory).all()

    # 初始化模式
    init_memory = writer(old_memory, obs_features, initialize=True)
    assert init_memory.shape == old_memory.shape
    assert torch.isfinite(init_memory).all()


def test_direct_flow_student_reset_write_read(cfg, sample):
    """测试 DirectFlowStudent 的 reset/write/read 接口"""
    encoder = TinyTextEncoder()
    model = DirectFlowStudent(cfg, encoder)

    public, labels = sample

    # 测试 reset
    memory = model.reset(public['context'])
    assert memory.shape == (1, cfg['slots'], cfg['dimension'])
    assert torch.isfinite(memory).all()

    # 测试 write
    observation = public['steps'][0]['observation']
    new_memory = model.write(memory, observation)
    assert new_memory.shape == memory.shape
    assert torch.isfinite(new_memory).all()

    # 确保记忆发生了变化
    assert not torch.allclose(memory, new_memory, atol=1e-6)

    # 测试 read
    from latentworld.flow_data import current_query
    query = current_query(public, 0)
    logits = model.read(new_memory, query)
    assert logits.shape == (1, len(query.candidates))
    assert torch.isfinite(logits).all()


def test_recursive_training_loss(cfg, sample):
    """测试递归训练损失计算"""
    encoder = TinyTextEncoder()
    model = DirectFlowStudent(cfg, encoder)
    model.train()

    public, labels = sample

    # 计算损失
    loss, losses = recursive_training_loss(model, public, labels, max_steps=2)

    assert torch.isfinite(loss)
    assert loss.requires_grad
    assert 'state' in losses
    assert 'history' in losses
    assert torch.isfinite(losses['state'])
    assert torch.isfinite(losses['history'])

    # 测试反向传播
    loss.backward()

    # 检查梯度
    has_grad = False
    for param in model.parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            assert torch.isfinite(param.grad).all()

    assert has_grad, "No gradients found"


def test_validate_recursive(cfg, sample):
    """测试验证函数"""
    encoder = TinyTextEncoder()
    model = DirectFlowStudent(cfg, encoder)

    # 创建假的数据集
    class FakeDataset:
        def __init__(self, sample):
            self.sample = sample

        def __len__(self):
            return 1

        def load(self, idx):
            return self.sample[0], self.sample[1], None

    dataset = FakeDataset(sample)

    # 验证
    val_loss = validate_recursive(model, dataset, max_scenes=1, max_steps=2)

    assert isinstance(val_loss, float)
    assert val_loss > 0
    assert torch.isfinite(torch.tensor(val_loss))


def test_model_saves_and_loads(cfg, tmp_path):
    """测试模型保存和加载"""
    encoder = TinyTextEncoder()
    model = DirectFlowStudent(cfg, encoder)

    # 保存
    checkpoint_path = tmp_path / 'test_checkpoint.pt'
    torch.save({
        'model': model.state_dict(),
        'config': cfg
    }, checkpoint_path)

    # 加载
    checkpoint = torch.load(checkpoint_path)
    model_new = DirectFlowStudent(checkpoint['config'], encoder)
    model_new.load_state_dict(checkpoint['model'])

    # 验证参数一致
    for p1, p2 in zip(model.parameters(), model_new.parameters()):
        assert torch.allclose(p1, p2)


def test_gradient_flow(cfg, sample):
    """测试梯度能否正确流通所有组件"""
    encoder = TinyTextEncoder()
    model = DirectFlowStudent(cfg, encoder)
    model.train()

    public, labels = sample

    # 计算损失并反向传播
    loss, _ = recursive_training_loss(model, public, labels, max_steps=2)
    loss.backward()

    # 检查各个组件是否有梯度
    components = {
        'adapter': model.adapter,
        'writer.backbone': model.writer.backbone,
        'writer.memory_head': model.writer.memory_head,
        'reader': model.reader
    }

    for name, component in components.items():
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in component.parameters()
        )
        assert has_grad, f"No gradient in {name}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
