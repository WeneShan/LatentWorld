"""快速测试 Direct Flow 模型性能"""
import torch
from pathlib import Path

from latentworld.model import TextEncoder
from latentworld.data import Trajectories
from latentworld.direct_flow.model import DirectFlowStudent
from latentworld.direct_flow.training import validate_recursive

# 加载配置和模型
checkpoint_path = Path('runs/direct_flow_20261011_163239/best.pt')
checkpoint = torch.load(checkpoint_path, map_location='cpu')
cfg = checkpoint['config']

print("=" * 60)
print("Direct Flow 模型测试")
print("=" * 60)

# 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

encoder = TextEncoder(device, path=cfg['text_encoder_path'])
model = DirectFlowStudent(cfg, encoder).to(device)
model.load_state_dict(checkpoint['model'])
model.eval()

print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

# 加载验证集
val_data = Trajectories('../dataset/latentworld/trajectories/pilot_v1', 'val')
print(f"验证场景数: {len(val_data)}")

# 测试验证损失
print("\n测试验证损失...")
val_loss = validate_recursive(model, val_data, max_scenes=5, max_steps=10)
print(f"验证损失 (5 scenes, 10 steps): {val_loss:.4f}")

# 测试记忆使用情况
print("\n" + "=" * 60)
print("记忆依赖性测试")
print("=" * 60)

from latentworld.flow_data import prefix_supervision
from latentworld.flow_model import task_losses

# 加载一个场景
public, labels, _ = val_data.load(0)

# 正常记忆
with torch.no_grad():
    memory_normal = model.reset(public['context'])
    for i in range(min(5, len(public['steps']))):
        examples = prefix_supervision(public, labels, i)
        if examples:
            losses_normal = task_losses(model.reader, memory_normal, examples)
        memory_normal = model.write(memory_normal, public['steps'][i]['observation'])

# Zero 记忆
with torch.no_grad():
    memory_zero = torch.zeros_like(memory_normal)
    examples = prefix_supervision(public, labels, 5)
    if examples:
        losses_zero = task_losses(model.reader, memory_zero, examples)

print(f"\n正常记忆损失:")
print(f"  State: {float(losses_normal['state']):.4f}")
print(f"  History: {float(losses_normal['history']):.4f}")

print(f"\nZero 记忆损失:")
print(f"  State: {float(losses_zero['state']):.4f}")
print(f"  History: {float(losses_zero['history']):.4f}")

print(f"\n差异:")
print(f"  State 差异: {float(losses_zero['state'] - losses_normal['state']):.4f}")
print(f"  History 差异: {float(losses_zero['history'] - losses_normal['history']):.4f}")

if float(losses_zero['state']) > float(losses_normal['state']):
    print("✅ 记忆被有效使用！")
else:
    print("❌ 记忆未被使用")

print("\n" + "=" * 60)
