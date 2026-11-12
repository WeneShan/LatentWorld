"""Direct Flow Training: 端到端递归训练"""
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from ..data import Trajectories
from ..flow_data import prefix_supervision
from ..flow_model import task_losses


def recursive_training_loss(model, public, labels, max_steps=None, accumulate_grad=1):
    """
    递归训练：与推理时使用相同的更新方式

    Args:
        model: DirectFlowStudent
        public: 场景数据（布局 + 观测序列）
        labels: 标签数据（位置真值）
        max_steps: 最多训练几步（None = 全部）
        accumulate_grad: 梯度累积步数

    Returns:
        total_loss: 平均损失
        losses_dict: 各类损失的字典
    """
    device = model.device
    max_steps = max_steps or len(public['steps'])
    max_steps = min(max_steps, len(public['steps']))

    # 初始化记忆（从布局）
    memory = model.reset(public['context'])

    # 递归更新并累积损失
    state_losses, history_losses = [], []

    for step_idx in range(max_steps + 1):  # +1 因为最后一步也要预测
        # 在观测前预测（与推理一致）
        examples = prefix_supervision(public, labels, step_idx)
        if examples:  # 确保有任务
            task_loss = task_losses(model.reader, memory, examples)
            state_losses.append(task_loss['state'])
            history_losses.append(task_loss['history'])

        # 观测后更新记忆
        if step_idx < max_steps:
            observation = public['steps'][step_idx]['observation']
            memory = model.write(memory, observation)

    # 平均所有步骤的损失
    zero = memory.sum() * 0  # 保证梯度连接
    losses_dict = {
        'state': torch.stack(state_losses).mean() if state_losses else zero,
        'history': torch.stack(history_losses).mean() if history_losses else zero
    }

    # 加权总损失
    state_weight = model.cfg.get('state_weight', 1.0)
    history_weight = model.cfg.get('history_weight', 1.0)
    total_loss = state_weight * losses_dict['state'] + history_weight * losses_dict['history']

    return total_loss, losses_dict


@torch.no_grad()
def validate_recursive(model, dataset, max_scenes=None, max_steps=None):
    """
    验证：在验证集上递归评估

    Args:
        model: DirectFlowStudent
        dataset: Trajectories 验证集
        max_scenes: 最多验证几个场景
        max_steps: 每个场景最多验证几步

    Returns:
        avg_loss: 平均验证损失
    """
    was_training = model.training
    model.eval()

    try:
        losses = []
        max_scenes = max_scenes or len(dataset)
        max_scenes = min(max_scenes, len(dataset))

        for scene_idx in range(max_scenes):
            public, labels, _ = dataset.load(scene_idx)
            loss, _ = recursive_training_loss(model, public, labels, max_steps)
            losses.append(float(loss))

        avg_loss = sum(losses) / len(losses) if losses else float('inf')

        if not torch.isfinite(torch.tensor(avg_loss)):
            raise FloatingPointError('Non-finite validation loss')

        return avg_loss

    finally:
        model.train(was_training)


def train_direct_flow(cfg, dataset_dir, output, updates, resume=False, deadline=None):
    """
    训练新的 Direct Flow 模型

    特点：
    - 无需 GLM Teacher
    - 无需预先缓存 target
    - 端到端训练
    - 训练和推理一致

    Args:
        cfg: 配置字典
        dataset_dir: 数据集目录
        output: 输出目录
        updates: 训练更新次数
        resume: 是否恢复训练
        deadline: 截止时间（用于 Slurm 时间管理）

    Returns:
        status_dict: 训练状态字典
    """
    from ..model import TextEncoder

    output = Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Output directory already exists: {output}')

    if resume and not (output / 'checkpoint.pt').exists():
        raise FileNotFoundError('Resume requires checkpoint.pt')

    output.mkdir(parents=True, exist_ok=True)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 创建数据集
    train_data = Trajectories(dataset_dir, 'train')
    val_data = Trajectories(dataset_dir, 'val')

    if not len(train_data) or not len(val_data):
        raise ValueError('Training and validation splits must be nonempty')

    print(f'Train scenes: {len(train_data)}, Val scenes: {len(val_data)}')

    # 加载 T5 文本编码器
    encoder_path = cfg.get('text_encoder_path')
    print(f'Loading text encoder from: {encoder_path}')
    encoder = TextEncoder(device, path=encoder_path)

    # 创建模型
    from .model import DirectFlowStudent
    model = DirectFlowStudent(cfg, encoder).to(device)

    # 加载预训练的 ELF backbone
    print('Loading pretrained ELF backbone...')
    elf_info = model.writer.backbone.load_pretrained()
    print(f"  Loaded from: {elf_info['source']}")
    print(f"  New keys: {elf_info['new_keys']}")

    # 创建优化器
    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if '.backbone.' in name:
                backbone_params.append(param)
            else:
                other_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': cfg['backbone_lr']},
        {'params': other_params, 'lr': cfg['adapter_lr']}
    ], weight_decay=cfg['weight_decay'])

    # 恢复状态
    completed = 0
    best_val_loss = float('inf')
    start_time = time.time()

    if resume:
        checkpoint = torch.load(output / 'checkpoint.pt', map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        completed = checkpoint['updates']
        best_val_loss = checkpoint['best_validation']
        print(f'Resumed from update {completed}')

    # 保存配置
    (output / 'config.json').write_text(json.dumps(cfg, indent=2))

    # 训练循环
    model.train()
    status = 'running'

    try:
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while completed < updates:
                # 检查时间限制
                if deadline is not None and time.time() >= deadline:
                    status = 'time_limit'
                    print('Reached time limit')
                    break

                # 随机采样一个场景
                scene_idx = random.randrange(len(train_data))
                public, labels, _ = train_data.load(scene_idx)

                # 计算损失（递归方式）
                max_steps = cfg.get('max_training_steps', None)
                loss, losses = recursive_training_loss(model, public, labels, max_steps)

                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at update {completed+1}')

                # 反向传播
                optimizer.zero_grad()
                loss.backward()

                # 梯度裁剪
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    cfg['grad_clip'],
                    error_if_nonfinite=True
                )

                optimizer.step()
                completed += 1

                # 记录指标
                metrics = {
                    'update': completed,
                    'loss': float(loss),
                    'state': float(losses['state']),
                    'history': float(losses['history']),
                    'grad_norm': float(grad_norm),
                    'seconds': time.time() - start_time
                }

                # 验证和保存
                if completed % cfg.get('validation_every', 200) == 0 or completed == updates:
                    val_scenes = cfg.get('validation_scenes', 2)
                    val_loss = validate_recursive(model, val_data, max_scenes=val_scenes)
                    metrics['validation'] = val_loss

                    print(f"Update {completed}/{updates}, Loss: {loss:.4f}, "
                          f"Val: {val_loss:.4f}, State: {losses['state']:.4f}, "
                          f"History: {losses['history']:.4f}")

                    # 保存最佳模型
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save({
                            'model': model.state_dict(),
                            'config': cfg,
                            'updates': completed,
                            'validation': val_loss
                        }, output / 'best.pt')
                        print(f'  → New best: {val_loss:.4f}')

                else:
                    if completed % 10 == 0:
                        print(f"Update {completed}/{updates}, Loss: {loss:.4f}")

                # 定期保存检查点
                if completed % cfg.get('checkpoint_every', 100) == 0 or completed == updates:
                    torch.save({
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'config': cfg,
                        'updates': completed,
                        'best_validation': best_val_loss
                    }, output / 'checkpoint.pt')

                # 写日志
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()

        if completed >= updates:
            status = 'completed'
            print(f'Training completed: {completed} updates')

    except Exception as e:
        status = 'failed'
        print(f'Training failed: {e}')
        raise

    finally:
        # 保存最终状态
        (output / 'status.json').write_text(json.dumps({
            'status': status,
            'updates': completed,
            'best_validation': best_val_loss,
            'seconds': time.time() - start_time
        }, indent=2))

    return {
        'status': status,
        'updates': completed,
        'best_validation': best_val_loss
    }
