"""深度诊断：为什么准确率这么低"""
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

from latentworld.model import TextEncoder
from latentworld.data import Trajectories
from latentworld.direct_flow.model import DirectFlowStudent
from latentworld.flow_data import current_query

# 加载模型
checkpoint_path = Path('runs/direct_flow_20261011_163239/best.pt')
checkpoint = torch.load(checkpoint_path, map_location='cpu')
cfg = checkpoint['config']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
encoder = TextEncoder(device, path=cfg['text_encoder_path'])
model = DirectFlowStudent(cfg, encoder).to(device)
model.load_state_dict(checkpoint['model'])
model.eval()

# 加载测试集
test_data = Trajectories('../dataset/latentworld/trajectories/pilot_v1', 'test')

print("=" * 80)
print("深度诊断：为什么准确率低")
print("=" * 80)

# 1. 检查预测分布
print("\n【1】预测分布分析")
print("-" * 80)

predictions_counter = Counter()
true_labels_counter = Counter()
prediction_confidence = []

with torch.no_grad():
    for scene_idx in range(min(10, len(test_data))):
        public, labels, _ = test_data.load(scene_idx)
        memory = model.reset(public['context'])

        for step_idx in range(len(public['steps'])):
            query = current_query(public, step_idx)
            logits = model.read(memory, query)
            probs = torch.softmax(logits, dim=-1)

            # 记录预测
            pred_idx = torch.argmax(logits, dim=-1).item()
            predicted_location = query.candidates[pred_idx]
            predictions_counter[predicted_location] += 1

            # 记录真值
            true_locations = labels['steps'][step_idx]['positive_locations']
            for loc in true_locations:
                true_labels_counter[loc] += 1

            # 记录置信度
            max_prob = probs.max().item()
            prediction_confidence.append(max_prob)

            memory = model.write(memory, public['steps'][step_idx]['observation'])

print("\n预测位置分布:")
for loc, count in predictions_counter.most_common():
    print(f"  {loc}: {count} ({count/sum(predictions_counter.values())*100:.1f}%)")

print("\n真实位置分布:")
for loc, count in true_labels_counter.most_common():
    print(f"  {loc}: {count} ({count/sum(true_labels_counter.values())*100:.1f}%)")

print(f"\n预测置信度:")
print(f"  平均: {np.mean(prediction_confidence):.3f}")
print(f"  中位数: {np.median(prediction_confidence):.3f}")
print(f"  最小: {np.min(prediction_confidence):.3f}")
print(f"  最大: {np.max(prediction_confidence):.3f}")

# 2. 分析：模型是否总是预测相同位置？
print("\n" + "=" * 80)
print("【2】模型行为分析")
print("-" * 80)

most_common_pred = predictions_counter.most_common(1)[0]
print(f"\n最常见预测: {most_common_pred[0]} ({most_common_pred[1]/sum(predictions_counter.values())*100:.1f}%)")

if most_common_pred[1] / sum(predictions_counter.values()) > 0.8:
    print("⚠️ 模型几乎总是预测同一个位置（过度偏向）")
else:
    print("✓ 模型的预测有多样性")

# 3. 对比：简单规则能达到什么准确率？
print("\n" + "=" * 80)
print("【3】简单规则基线对比")
print("-" * 80)

# 规则1：总是预测最常见的位置
always_most_common = 0
# 规则2：随机猜测
random_baseline = 0
# 规则3：Last observed
last_observed_correct = 0

last_observed_memory = {}  # object -> last seen location

with torch.no_grad():
    for scene_idx in range(min(10, len(test_data))):
        public, labels, _ = test_data.load(scene_idx)
        last_observed_memory.clear()

        for step_idx in range(len(public['steps'])):
            step = public['steps'][step_idx]
            true_locations = labels['steps'][step_idx]['positive_locations']

            # 规则1：总是预测 location_00
            if 'location_00' in true_locations:
                always_most_common += 1

            # 规则2：随机 (1/4)
            random_baseline += 0.25

            # 规则3：Last observed
            # 更新观测
            for fact_dict in step['observation']['facts']:
                obj = fact_dict['subject']
                loc = fact_dict['location']
                last_observed_memory[obj] = loc

            # 假设查询第一个对象（简化）
            query_obj = public['context']['object_names'][0] if public['context']['object_names'] else None
            if query_obj and query_obj in last_observed_memory:
                if last_observed_memory[query_obj] in true_locations:
                    last_observed_correct += 1

total = sum(predictions_counter.values())
print(f"\n规则准确率 (前10个场景):")
print(f"  总是预测 location_00: {always_most_common/total*100:.2f}%")
print(f"  随机猜测: {random_baseline/total*100:.2f}%")
print(f"  Last observed (简化): {last_observed_correct/total*100:.2f}%")
print(f"  Direct Flow 模型: 5.60%")

# 4. 检查记忆更新
print("\n" + "=" * 80)
print("【4】记忆更新分析")
print("-" * 80)

with torch.no_grad():
    public, labels, _ = test_data.load(0)
    memory = model.reset(public['context'])

    print("\n初始记忆统计:")
    print(f"  形状: {memory.shape}")
    print(f"  均值: {memory.mean().item():.4f}")
    print(f"  标准差: {memory.std().item():.4f}")
    print(f"  范数: {memory.norm().item():.2f}")

    # 更新几步后
    for i in range(5):
        memory = model.write(memory, public['steps'][i]['observation'])

    print("\n5步更新后:")
    print(f"  均值: {memory.mean().item():.4f}")
    print(f"  标准差: {memory.std().item():.4f}")
    print(f"  范数: {memory.norm().item():.2f}")

    # 检查更新幅度
    memory_before = model.reset(public['context'])
    memory_after = model.write(memory_before, public['steps'][0]['observation'])
    delta = (memory_after - memory_before).abs()

    print(f"\n单步更新幅度:")
    print(f"  平均变化: {delta.mean().item():.6f}")
    print(f"  最大变化: {delta.max().item():.6f}")
    print(f"  变化比例: {delta.mean().item() / memory_before.abs().mean().item() * 100:.2f}%")

# 5. 检查 Reader 输出
print("\n" + "=" * 80)
print("【5】Reader 输出分析")
print("-" * 80)

with torch.no_grad():
    public, labels, _ = test_data.load(0)
    memory = model.reset(public['context'])

    # 测试几个不同的查询
    for i in range(min(3, len(public['steps']))):
        query = current_query(public, i)
        logits = model.read(memory, query)
        probs = torch.softmax(logits, dim=-1)

        print(f"\n步骤 {i}:")
        print(f"  Logits: {logits.cpu().numpy()}")
        print(f"  Probs: {probs.cpu().numpy()}")
        print(f"  Candidates: {query.candidates}")
        print(f"  Predicted: {query.candidates[logits.argmax().item()]}")

        true_locs = labels['steps'][i]['positive_locations']
        print(f"  True: {true_locs}")
        print(f"  Correct: {query.candidates[logits.argmax().item()] in true_locs}")

        memory = model.write(memory, public['steps'][i]['observation'])

print("\n" + "=" * 80)
