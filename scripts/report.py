"""Build a standalone, evidence-linked report, without assuming an improvement."""
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
rows = []
for variant in ['latent', 'explicit', 'no_language']:
    for task in ['fixed', 'predict_location', 'find_object']:
        data = json.loads((run / variant / (task + '.json')).read_text())
        assert data['status'] == 'completed' and len(data['scenes']) == 100
        for metric, value in data['summary'].items():
            rows.append({'method': variant, 'task': task, 'metric': metric, **value})
for method in ['random', 'bayesian', 'heat']:
    for task in ['predict_location', 'find_object']:
        data = json.loads((run / 'baselines' / (method + '_' + task + '.json')).read_text())
        assert data['status'] == 'completed' and len(data['scenes']) == 100
        for metric, value in data['summary'].items():
            rows.append({'method': method, 'task': task, 'metric': metric, **value})
(run / 'metrics.json').write_text(json.dumps(rows, indent=2) + '\n')
with (run / 'metrics.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
lines = ['# LatentWorld 首轮实验', '',
         '单训练种子；100 个独立测试场景。区间为按场景 bootstrap 的 95% 置信区间，不代表多训练种子的变异。', '',
         '| 方法 | 协议 | 指标 | 均值 | 95% 区间 |', '|---|---|---|---:|---|']
for row in rows:
    lines.append('| {method} | {task} | {metric} | {mean:.4f} | [{low:.4f}, {high:.4f}] |'.format(**row, low=row['ci95'][0], high=row['ci95'][1]))
lines += ['', '固定轨迹共享全部观测；在线任务共享环境演化与查询，但观测取决于方法自己的动作。',
          '显式图对照与潜在记忆使用相同的 ELF-B 初始化和共同训练更新次数；SGM-HEAT 在同一轨迹上重新训练。',
          '语言事实评分来自受控问题的解析与标签比对，不作为开放域问答能力评价。无法解析的回答算事实错误，并单列无法解析率；矛盾率只对可解析回答统计。',
          '当前任务按对象描述匹配，允许同描述对象出现于多个位置；报告位置关系，不宣称完成对象实例识别。',
          '未将上游 upper_bound 当作论文 Oracle，也未使用旧复现数值冒充同协议对照。',
          '去记忆是推理时诊断；no_language 是独立训练消融。集合置换不等于时间到达顺序无关。', '',
          '完整配置：config.json；计算预算：budget.json；原始文本与各场景结果：各方法目录的 JSON；运行状态：status.json。']
lines += ['', '## 计算量与缓存文字条件下的推理耗时', '',
          '| 方法 | 主干参数 | 探测上下文 tokens | 读图 ms | 写入 ms | 校准峰值显存 GiB |',
          '|---|---:|---:|---:|---:|---:|']
for variant in ['latent', 'explicit', 'no_language']:
    measured = json.loads((run / ('calibration_' + variant + '.json')).read_text())
    latency = measured['cached_text_inference_latency']
    lines.append('| %s | %d | %d | %.2f | %s | %.2f |' % (
        variant, measured['backbone_parameters'], measured['context_tokens_at_probe'],
        latency['read_graph_milliseconds'],
        '不适用' if 'write_milliseconds' not in latency else '%.2f' % latency['write_milliseconds'],
        measured['peak_gpu_bytes'] / 1024 ** 3))
lines += ['', '耗时使用校准场景、文字编码缓存和五次同步测量；不代表所有场景长度下的端到端延迟。显式图的符号更新耗时未计入该 GPU 写入列。']
(run / 'RESULTS_zh.md').write_text('\n'.join(lines) + '\n')
for task, metric in [('predict_location', 'accuracy'), ('find_object', 'attempts'), ('fixed', 'language_accuracy')]:
    selected = [r for r in rows if r['task'] == task and r['metric'] == metric]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([r['method'] for r in selected], [r['mean'] for r in selected])
    ax.set_ylabel(metric); ax.set_title(task + ' (one training seed)')
    fig.tight_layout(); fig.savefig(run / (task + '.png'), dpi=160); plt.close(fig)
