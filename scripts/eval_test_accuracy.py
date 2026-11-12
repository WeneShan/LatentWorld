"""评估 Direct Flow 在测试集上的准确率"""
import torch
from pathlib import Path
from collections import defaultdict

from latentworld.model import TextEncoder
from latentworld.data import Trajectories
from latentworld.direct_flow.model import DirectFlowStudent
from latentworld.flow_data import prefix_supervision, current_query

# 加载模型
checkpoint_path = Path('runs/direct_flow_20261011_163239/best.pt')
checkpoint = torch.load(checkpoint_path, map_location='cpu')
cfg = checkpoint['config']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
encoder = TextEncoder(device, path=cfg['text_encoder_path'])
model = DirectFlowStudent(cfg, encoder).to(device)
model.load_state_dict(checkpoint['model'])
model.eval()

print("=" * 80)
print("Direct Flow 测试集评估")
print("=" * 80)

# 加载测试集
test_data = Trajectories('../dataset/latentworld/trajectories/pilot_v1', 'test')
print(f"测试场景数: {len(test_data)}")

# 评估
total_predictions = 0
correct_predictions = 0
results_by_scene = []

with torch.no_grad():
    for scene_idx in range(min(20, len(test_data))):  # 先测试 20 个场景
        public, labels, _ = test_data.load(scene_idx)

        # 重置记忆
        memory = model.reset(public['context'])

        scene_correct = 0
        scene_total = 0

        # 递归评估
        for step_idx in range(len(public['steps'])):
            # 预测当前位置
            query = current_query(public, step_idx)
            logits = model.read(memory, query)

            # 获取预测和真值
            pred_idx = torch.argmax(logits, dim=-1).item()
            predicted_location = query.candidates[pred_idx]
            true_locations = labels['steps'][step_idx]['positive_locations']

            # 检查是否正确
            is_correct = predicted_location in true_locations

            if is_correct:
                correct_predictions += 1
                scene_correct += 1
            total_predictions += 1
            scene_total += 1

            # 更新记忆
            memory = model.write(memory, public['steps'][step_idx]['observation'])

        scene_accuracy = scene_correct / scene_total if scene_total > 0 else 0
        results_by_scene.append({
            'scene': scene_idx,
            'accuracy': scene_accuracy,
            'correct': scene_correct,
            'total': scene_total
        })

        if (scene_idx + 1) % 5 == 0:
            print(f"完成 {scene_idx + 1} 个场景...")

# 总结
overall_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0

print("\n" + "=" * 80)
print("评估结果")
print("=" * 80)
print(f"总预测次数: {total_predictions}")
print(f"正确预测: {correct_predictions}")
print(f"总体准确率: {overall_accuracy * 100:.2f}%")
print()

# 与基线对比
print("与基线对比:")
print(f"  Random baseline:           2.69%")
print(f"  旧版本 (pilot_v1):         5.51%")
print(f"  Last-observed rule:       34.15%")
print(f"  SGM-HEAT:                 31.02%")
print(f"  Direct Flow (新版本):     {overall_accuracy * 100:.2f}%")
print()

# 分析
if overall_accuracy > 0.15:
    print("✅ 超过最低目标 (15%)")
if overall_accuracy > 0.25:
    print("✅ 超过合格目标 (25%)")
if overall_accuracy > 0.30:
    print("✅ 接近理想目标 (30%)")

if overall_accuracy > 0.055:
    improvement = (overall_accuracy - 0.0551) / 0.0551 * 100
    print(f"\n🎉 比旧版本提升: {improvement:.1f}%")
else:
    print(f"\n⚠️ 低于旧版本")

print("\n" + "=" * 80)

# 保存结果
import json
output_path = Path('runs/direct_flow_20261011_163239/test_results.json')
with open(output_path, 'w') as f:
    json.dump({
        'overall_accuracy': overall_accuracy,
        'total_predictions': total_predictions,
        'correct_predictions': correct_predictions,
        'scenes_evaluated': len(results_by_scene),
        'results_by_scene': results_by_scene
    }, f, indent=2)

print(f"结果已保存到: {output_path}")
