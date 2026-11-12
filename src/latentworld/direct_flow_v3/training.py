"""Direct Flow V3 Training: 增加 early stopping，其余与 V2 相同"""
import json
import math
import random
import time
from pathlib import Path

import torch

from ..data import Trajectories
from ..flow_data import prefix_supervision
from ..flow_model import task_losses


def recursive_training_loss_v3(model, public, labels, max_steps=None):
    max_steps = max_steps or len(public['steps'])
    max_steps = min(max_steps, len(public['steps']))

    memory = model.reset(public['context'])
    state_losses, history_losses = [], []

    for step_idx in range(max_steps + 1):
        examples = prefix_supervision(public, labels, step_idx)
        if examples:
            tl = task_losses(model.reader, memory, examples)
            state_losses.append(tl['state'])
            history_losses.append(tl['history'])
        if step_idx < max_steps:
            memory = model.write(memory, public['steps'][step_idx]['observation'])

    zero = memory.sum() * 0
    state_weight = model.cfg.get('state_weight', 1.0)
    history_weight = model.cfg.get('history_weight', 1.0)
    losses_dict = {
        'state': torch.stack(state_losses).mean() if state_losses else zero,
        'history': torch.stack(history_losses).mean() if history_losses else zero,
    }
    total = state_weight * losses_dict['state'] + history_weight * losses_dict['history']
    return total, losses_dict


@torch.no_grad()
def validate_recursive_v3(model, dataset, max_scenes=None, max_steps=None):
    was_training = model.training
    model.eval()
    try:
        losses = []
        n = min(max_scenes or len(dataset), len(dataset))
        for i in range(n):
            public, labels, _ = dataset.load(i)
            loss, _ = recursive_training_loss_v3(model, public, labels, max_steps)
            losses.append(float(loss))
        avg = sum(losses) / len(losses) if losses else float('inf')
        if not torch.isfinite(torch.tensor(avg)):
            raise FloatingPointError('Non-finite validation loss')
        return avg
    finally:
        model.train(was_training)


def _make_scheduler(optimizer, cfg, total_updates):
    warmup = cfg.get('lr_warmup_steps', 0)
    schedule = cfg.get('lr_schedule', 'constant')
    min_r = cfg.get('min_lr_ratio', 0.0)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        if schedule == 'cosine':
            progress = (step - warmup) / max(1, total_updates - warmup)
            return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_direct_flow_v3(cfg, dataset_dir, output, updates, resume=False, deadline=None):
    """
    V3 改进：
    - Early stopping（cfg['early_stopping_patience'] 次验证不降则停止）
    - memory_dropout 在 model 层已加入
    - weight_decay 增大（在 cfg 里设）
    - max_training_steps 恢复到 8，state_weight 降回 1.0
    - 验证更频繁（validation_every=200），验证场景更多（10）
    """
    from ..model import TextEncoder
    from .model import DirectFlowStudentV3

    output = Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f'Output already exists: {output}')
    if resume and not (output / 'checkpoint.pt').exists():
        raise FileNotFoundError('Resume requires checkpoint.pt')
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    train_data = Trajectories(dataset_dir, 'train')
    val_data = Trajectories(dataset_dir, 'val')
    if not len(train_data) or not len(val_data):
        raise ValueError('Empty split')
    print(f'Train: {len(train_data)}  Val: {len(val_data)}')

    encoder = TextEncoder(device, path=cfg.get('text_encoder_path'))
    model = DirectFlowStudentV3(cfg, encoder).to(device)

    print('Loading pretrained ELF backbone...')
    info = model.writer.backbone.load_pretrained()
    print(f"  source: {info['source']}")

    backbone_params, other_params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone_params if '.backbone.' in name else other_params).append(p)

    optimizer = torch.optim.AdamW(
        [{'params': backbone_params, 'lr': cfg['backbone_lr']},
         {'params': other_params, 'lr': cfg['adapter_lr']}],
        weight_decay=cfg['weight_decay'],
    )
    scheduler = _make_scheduler(optimizer, cfg, updates)

    completed = 0
    best_val = float('inf')
    # early stopping 状态
    patience = cfg.get('early_stopping_patience', 5)
    no_improve_count = 0
    t0 = time.time()

    if resume:
        ckpt = torch.load(output / 'checkpoint.pt', map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        completed = ckpt['updates']
        best_val = ckpt['best_validation']
        no_improve_count = ckpt.get('no_improve_count', 0)
        print(f'Resumed from update {completed}, no_improve={no_improve_count}')

    (output / 'config.json').write_text(json.dumps(cfg, indent=2))
    model.train()
    status = 'running'

    try:
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while completed < updates:
                if deadline is not None and time.time() >= deadline:
                    status = 'time_limit'
                    break

                scene_idx = random.randrange(len(train_data))
                public, labels, _ = train_data.load(scene_idx)

                max_steps = cfg.get('max_training_steps', None)
                loss, losses = recursive_training_loss_v3(model, public, labels, max_steps)

                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at update {completed+1}')

                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                completed += 1

                cur_lr = optimizer.param_groups[1]['lr']

                metrics = {
                    'update': completed,
                    'loss': float(loss),
                    'state': float(losses['state']),
                    'history': float(losses['history']),
                    'grad_norm': float(grad_norm),
                    'lr': cur_lr,
                    'seconds': time.time() - t0,
                }

                if completed % cfg.get('validation_every', 200) == 0 or completed == updates:
                    val_scenes = cfg.get('validation_scenes', 10)
                    val_loss = validate_recursive_v3(model, val_data, max_scenes=val_scenes)
                    metrics['validation'] = val_loss
                    metrics['no_improve_count'] = no_improve_count

                    print(f"Update {completed}/{updates}  loss={loss:.4f}  val={val_loss:.4f}"
                          f"  state={losses['state']:.4f}  hist={losses['history']:.4f}"
                          f"  gnorm={grad_norm:.2f}  lr={cur_lr:.2e}"
                          f"  no_improve={no_improve_count}/{patience}")

                    if val_loss < best_val:
                        best_val = val_loss
                        no_improve_count = 0
                        torch.save({'model': model.state_dict(), 'config': cfg,
                                    'updates': completed, 'validation': val_loss},
                                   output / 'best.pt')
                        print(f'  → new best {val_loss:.4f}')
                    else:
                        no_improve_count += 1
                        if no_improve_count >= patience:
                            print(f'Early stopping: val not improved for {patience} checks')
                            status = 'early_stopped'
                            break

                elif completed % 10 == 0:
                    print(f"Update {completed}/{updates}  loss={loss:.4f}"
                          f"  gnorm={grad_norm:.2f}  lr={cur_lr:.2e}")

                if completed % cfg.get('checkpoint_every', 200) == 0 or completed == updates:
                    torch.save({'model': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'scheduler': scheduler.state_dict(),
                                'config': cfg, 'updates': completed,
                                'best_validation': best_val,
                                'no_improve_count': no_improve_count},
                               output / 'checkpoint.pt')

                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()

        if completed >= updates:
            status = 'completed'

        print(f'Done: {completed} updates, best_val={best_val:.4f}, status={status}')

    except Exception as e:
        status = 'failed'
        print(f'Failed: {e}')
        raise
    finally:
        (output / 'status.json').write_text(json.dumps({
            'status': status, 'updates': completed,
            'best_validation': best_val, 'seconds': time.time() - t0,
        }, indent=2))

    return {'status': status, 'updates': completed, 'best_validation': best_val}
