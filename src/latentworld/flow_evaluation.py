"""Two-method evaluation: LatentWorld Flow and original SGM + NEP-HEAT."""
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .bridge import SGMBridge
from .common import digest, read_json, sensor, write_json
from .data import locations
from .flow_data import Query, current_query, history_queries
from .flow_training import amp


class EvaluationDeadline(TimeoutError):
    """Stop at a recoverable scene boundary; discard the unfinished scene."""


def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def ndcg(scores, relevance):
    """Binary relevance, full candidate list, average gain within tied scores."""
    scores, relevance = np.asarray(scores, dtype=float), np.asarray(relevance, dtype=float)
    if not len(scores) or len(scores) != len(relevance) or not np.isfinite(scores).all():
        raise ValueError('Invalid ranking scores')
    discount = 1 / np.log2(np.arange(len(scores)) + 2)
    ideal = float((np.sort(relevance)[::-1] * discount).sum())
    if ideal == 0:
        return 0.
    order = np.argsort(-scores, kind='stable')
    gain, start = 0., 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        gain += relevance[order[start:end]].mean() * discount[start:end].sum()
        start = end
    return float(gain / ideal)


def summarize(rows):
    keys = ('accuracy', 'ndcg', 'success', 'attempts', 'write_milliseconds', 'memory_bytes')
    result = {}
    for key in keys:
        values = np.asarray([r[key] for r in rows if key in r], dtype=float)
        if len(values):
            rng = np.random.default_rng(0)
            means = values[rng.integers(0, len(values), (1000, len(values)))].mean(1)
            result[key] = {'mean': float(values.mean()), 'scene_sd': float(values.std()),
                           'ci95': [float(v) for v in np.quantile(means, [.025, .975])], 'scenes': len(values)}
    return result


def synchronize(model):
    if model is not None and model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)


@torch.no_grad()
def evaluate(model, dataset, output, task='fixed', heat_dir=None, scene_limit=None,
             resume=False, deadline=None, checkpoint_id=None):
    if task not in ('fixed', 'predict_location', 'find_object'):
        raise ValueError('Unsupported primary task')
    output = Path(output)
    if output.exists() and not resume:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if model is None and heat_dir is None:
        raise ValueError('SGM evaluation requires a NEP-HEAT checkpoint')
    if scene_limit is not None and scene_limit < 1:
        raise ValueError('Scene limit must be positive')
    if model is not None:
        model.eval()
    method = 'latentworld_flow' if model is not None else 'sgm_nep_heat'
    count = min(len(dataset), scene_limit or len(dataset))
    if count < 1:
        raise ValueError('Evaluation split is empty')
    if model is not None and checkpoint_id is None:
        from .flow_artifacts import state_id
        checkpoint_id = state_id(model.state_dict(), model.cfg)
    if model is None:
        checkpoint_id = file_sha256(Path(heat_dir) / 'heat.pt')
    bridge = None
    rows, histories = [], []
    previous_seconds = 0.
    started = time.monotonic()
    result = {'format_version': 2, 'status': 'running', 'method': method, 'task': task,
              'dataset_id': digest(dataset.manifest), 'split': getattr(dataset, 'split', 'unknown'),
              'checkpoint_sha256': checkpoint_id, 'scene_count': count,
              'config_id': digest(model.cfg) if model is not None else 'original_sgm_heat',
              'evaluation_seed': model.cfg['seed'] if model is not None else 0,
              'protocol': 'shared_observation_tape' if task == 'fixed' else 'shared_world_tape_agent_selected_observations',
              'prediction_before_observation': True, 'write_latency_includes_feature_encoding_or_rpc': True,
              'memory_bytes_definition': 'fp32_persistent_tensor' if model else 'serialized_sgm_graph_pickle4',
              'scenes': rows, 'history': histories}
    if model is None:
        result['sgm_checkpoint_sha256'] = checkpoint_id
        result['sgm_original_priors'] = True
    if output.exists():
        previous = read_json(output)
        for key in set(result) - {'status', 'scenes', 'history'}:
            if previous.get(key) != result[key]:
                raise ValueError('Evaluation resume mismatch: ' + key)
        rows, histories = previous['scenes'], previous['history']
        if len(rows) > count:
            raise ValueError('Too many saved evaluation scenes')
        for row, entry in zip(rows, dataset.entries):
            expected = {'scene_seed': entry['seed'], 'world_hash': entry['world_hash'],
                        'observations_hash': entry['observations_hash'] if task == 'fixed' else None,
                        'steps': dataset.manifest['steps']}
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError('Evaluation resume scenes do not match the dataset')
        completed_seeds = {r['scene_seed'] for r in rows}
        if any(r['scene_seed'] not in completed_seeds for r in histories):
            raise ValueError('Saved history includes an incomplete scene')
        if previous['status'] == 'completed':
            if len(rows) != count:
                raise ValueError('Completed evaluation is missing scenes')
            return previous
        previous_seconds = previous.get('seconds', 0.)
        result.update(scenes=rows, history=histories)
    write_json(output, result)
    try:
        if model is None:
            bridge = SGMBridge(output.with_suffix('.worker.log'), heat_dir)
        for i in range(len(rows), count):
            if deadline is not None and time.time() >= deadline:
                raise EvaluationDeadline('Evaluation saved completed scenes for resume')
            public, labels, _ = dataset.load(i)
            scene_history = []
            options = locations(public['context'])
            hits, rankings, costs, successes, latencies, sizes, events = [], [], [], [], [], [], []
            generator = torch.Generator(device=model.device).manual_seed(public['seed'] + model.cfg['seed']) if model else None
            if bridge:
                bridge.request('reset', context=public['context'], seed=public['seed'])
                memory = None
            else:
                with amp(model):
                    memory = model.reset(public['context'], generator=generator)
            for index, (item, truth) in enumerate(zip(public['steps'], labels['steps'])):
                if deadline is not None and time.time() >= deadline:
                    raise EvaluationDeadline('Evaluation will restart the unfinished scene')
                t, visited, found = item['observation']['time'], [], False
                limit = min(10 if task == 'find_object' else 1, len(options))
                for attempt in range(limit):
                    if bridge:
                        prediction = bridge.request('predict_scores', query=item['query'], ignore=visited)
                        chosen = prediction['location']
                        scores = [prediction['scores'].get(option, 0.) for option in options]
                    else:
                        with amp(model):
                            scores = model.read(memory, current_query(public, index)).sigmoid()[0].float().cpu().tolist()
                        available = [j for j, option in enumerate(options) if option not in visited]
                        chosen = options[max(available, key=lambda j: scores[j])]
                    if chosen not in options or chosen in visited:
                        raise ValueError('Method selected an invalid/excluded candidate')
                    if attempt == 0:
                        hits.append(float(chosen in truth['positive_locations']))
                        rankings.append(ndcg(scores, [float(c in truth['positive_locations']) for c in options]))
                    event = item['observation'] if task == 'fixed' else sensor(
                        truth['world'], chosen, public['seed'], t, probability=dataset.manifest['probability'])
                    synchronize(model)
                    began = time.monotonic()
                    if bridge:
                        bridge.request('observe', event=event)
                    else:
                        with amp(model):
                            memory = model.write(memory, event, generator=generator)
                    synchronize(model)
                    latencies.append((time.monotonic() - began) * 1000)
                    events.append(event)
                    visited.append(chosen)
                    found = chosen in truth['positive_locations']
                    if found or task == 'fixed':
                        break
                successes.append(float(found))
                costs.append(len(visited) if found else limit + 1)
                if bridge:
                    sizes.append(bridge.request('memory_stats')['serialized_bytes'])
                    bridge.request('advance')
                else:
                    sizes.append(memory.numel() * memory.element_size())
                    if index in {len(public['steps']) // 2, len(public['steps']) - 1}:
                        for query, positive in history_queries(events, item['query']['description'], options, t):
                            with amp(model):
                                probabilities = model.read(memory, query).sigmoid()[0].float().cpu()
                            predicted = query.candidates[int(probabilities.argmax())]
                            retrieved = {c for c, p in zip(query.candidates, probabilities) if p >= .5}
                            scene_history.append({'scene_seed': public['seed'], 'time': t, 'kind': query.kind,
                                'known': 'unknown' not in positive, 'top1': float(predicted in positive),
                                'recall': len(retrieved.intersection(positive)) / len(positive)})
            row = {'scene_seed': public['seed'], 'world_hash': dataset.entries[i]['world_hash'],
                   'observations_hash': dataset.entries[i]['observations_hash'] if task == 'fixed' else None,
                   'accuracy': float(np.mean(hits)), 'ndcg': float(np.mean(rankings)),
                   'write_milliseconds': float(np.mean(latencies)), 'memory_bytes': float(np.mean(sizes)),
                   'steps': len(hits)}
            if task != 'fixed':
                row.update(success=float(np.mean(successes)), attempts=float(np.mean(costs)))
            rows.append(row)
            histories.extend(scene_history)
            write_json(output, result)
            print('EVALUATE', method, task, row, flush=True)
        grouped = defaultdict(list)
        for record in histories:
            grouped[record['kind'] + ('/known' if record['known'] else '/unknown')].append(record)
        result['history_summary'] = {key: {'samples': len(values),
            'top1': float(np.mean([r['top1'] for r in values])), 'recall': float(np.mean([r['recall'] for r in values]))}
            for key, values in grouped.items()}
        result.update(status='completed', summary=summarize(rows))
    except EvaluationDeadline as exc:
        result.update(status='time_limit', error=str(exc))
    except BaseException as exc:
        result.update(status='failed', error=str(exc))
        raise
    finally:
        if bridge:
            bridge.close()
        result['seconds'] = previous_seconds + time.monotonic() - started
        write_json(output, result)
    return result


def comparison_report(results, output, resume=False):
    methods = {r['method'] for r in results}
    if methods != {'latentworld_flow', 'sgm_nep_heat'} or any(r['status'] != 'completed' for r in results):
        raise ValueError('Comparison requires completed results from both primary methods')
    grouped = defaultdict(list)
    for result in results:
        grouped[result['task']].append(result)
    lines = ['# LatentWorld 与 SGM 主方法比较', '', '| Task | Method | Accuracy | NDCG | Success | Actions |',
             '|---|---|---:|---:|---:|---:|']
    def metric(summary, key):
        value = summary.get(key)
        if value is None:
            return '—'
        lo, hi = value['ci95']
        return '%.4f [%.4f, %.4f]' % (value['mean'], lo, hi)
    for task, pair in grouped.items():
        if len(pair) != 2 or {r['method'] for r in pair} != methods:
            raise ValueError('Each task must have exactly the two methods')
        left, right = pair
        for key in ('dataset_id', 'split', 'protocol'):
            if left[key] != right[key]:
                raise ValueError('Comparison mismatch: ' + key)
        fields = ('scene_seed', 'world_hash', 'steps', 'observations_hash')
        if [[row.get(k) for k in fields] for row in left['scenes']] != [[row.get(k) for k in fields] for row in right['scenes']]:
            raise ValueError('Methods were evaluated on different scenes/worlds')
        for result in pair:
            values = [metric(result['summary'], k) for k in ('accuracy', 'ndcg', 'success', 'attempts')]
            lines.append('| %s | %s | %s |' % (task, result['method'], ' | '.join(values)))
    lines.extend(['', '数值为场景均值；方括号为按场景 bootstrap 的 95% 置信区间。', '',
                  '| Task | Method | Write latency (ms) | Memory (bytes) |', '|---|---|---:|---:|'])
    for result in results:
        lines.append('| %s | %s | %s | %s |' % (result['task'], result['method'],
                     metric(result['summary'], 'write_milliseconds'), metric(result['summary'], 'memory_bytes')))
    lines.extend(['', '内存记录：LatentWorld 为持久张量字节数；SGM 为序列化图大小，均不含模型参数，二者口径已单独标注。',
                  '写入延迟包含各自特征处理或 RPC 开销。历史查询仅报告 LatentWorld 的功能表现。',
                  '结果只比较两种完整方法，不用于单独归因某一模块的收益。', ''])
    output = Path(output)
    content = '\n'.join(lines)
    if output.exists():
        if resume and output.read_text() == content:
            return
        raise FileExistsError(output)
    output.write_text(content)
