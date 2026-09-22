"""Held-out trajectory and online-search evaluation on shared world tapes."""
import time
from pathlib import Path

import numpy as np
import torch

from .bridge import SGMBridge
from .common import read_json, sensor, write_json
from .data import Trajectories, current_example, history_example, locations, state_queries, factual_score
from .training import build_model


def load_model(checkpoint_path):
    saved = torch.load(checkpoint_path, map_location='cpu')
    model, _ = build_model(saved['config'], saved['variant'], torch.device('cuda'), pretrained=False)
    model.load_state_dict(saved['model']); model.eval()
    return model


def scene_summary(rows):
    result = {}
    for key in ['accuracy', 'brier', 'attempts', 'success', 'history_accuracy', 'language_accuracy', 'contradiction_rate', 'unparseable_rate', 'unknown_accuracy']:
        values = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
        if not len(values): continue
        rng = np.random.default_rng(0)
        means = values[rng.integers(0, len(values), size=(1000, len(values)))].mean(1)
        result[key] = {'mean': float(values.mean()), 'scene_sd': float(values.std()),
                       'ci95': [float(x) for x in np.quantile(means, [.025, .975])], 'scenes': len(values)}
    return result


@torch.no_grad()
def evaluate_fixed(model, dataset, output, scene_limit=None, language=True, reset_memory=False, missed_tail=0):
    rows, answers = [], []
    started = time.monotonic()
    for i in range(min(len(dataset), scene_limit or len(dataset))):
        public, labels, graphs = dataset.load(i, with_graph=model.variant == 'explicit')
        options = locations(public['context'])
        events, hits, briers, history_hits, text_hits, contradictions, unknown_hits, parse_errors = [], [], [], [], [], [], [], []
        memory = model.reset(public['context'])
        for index, (item, truth) in enumerate(zip(public['steps'], labels['steps'])):
            t = item['observation']['time']
            before = graphs[index]['before'] if graphs is not None else None
            logits = model.read_graph(memory, state_queries(item['query'], options, t), t, before)
            probs = logits.float().sigmoid()[0].cpu().numpy()
            predicted = options[int(probs.argmax())]
            hits.append(float(predicted in truth['positive_locations']))
            target = np.array([float(c in truth['positive_locations']) for c in options])
            briers.append(float(np.mean((probs - target) ** 2)))
            if index < len(public['steps']) - missed_tail:
                if reset_memory: memory = model.reset(public['context'])
                memory = model.write(memory, item['observation'])
                events.append(item['observation'])
            if t in [len(public['steps']) // 2, len(public['steps'])]:
                graph = graphs[index]['after'] if graphs is not None else None
                examples = [current_example(item['query'], truth['positive_locations'], t)]
                structured = []
                current_prob = model.read_graph(memory, state_queries(item['query'], options, t), t, graph).sigmoid()[0]
                structured.append({options[int(current_prob.argmax())]})
                for kind in ['last', 'at', 'change']:
                    example = history_example(events, item['query'], options, t, kind)
                    h_logits = model.read_graph(memory, example['queries'], t, graph)[0]
                    choice = example['candidates'][int(h_logits.argmax())]
                    history_hits.append(float(choice in example['positives']))
                    examples.append(example); structured.append({choice})
                if language:
                    for example, graph_fact in zip(examples, structured):
                        response = model.answer(memory, example['question'], t, seed=public['seed'] * 1000 + t, graph=graph)
                        scored = factual_score(response, example)
                        text_hits.append(float(scored['correct']))
                        if example['positives'] == ['unknown']: unknown_hits.append(float(scored['correct']))
                        parse_errors.append(float(not scored['parseable']))
                        if scored['parseable']:
                            contradictions.append(float(not set(scored['parsed']).intersection(graph_fact)))
                        answers.append({'scene_seed': public['seed'], 'time': t, 'question': example['question'],
                                        'kind': example['kind'], 'answer': response, 'reference': example['answer'],
                                        'structured_readout': sorted(graph_fact), **scored})
        row = {'scene_seed': public['seed'], 'accuracy': float(np.mean(hits)), 'brier': float(np.mean(briers)),
               'history_accuracy': float(np.mean(history_hits)), 'steps': len(hits)}
        if language:
            row.update(language_accuracy=float(np.mean(text_hits)), contradiction_rate=float(np.mean(contradictions)) if contradictions else None,
                       unparseable_rate=float(np.mean(parse_errors)),
                       unknown_accuracy=float(np.mean(unknown_hits)) if unknown_hits else None)
        rows.append(row)
        print('FIXED', model.variant, i, row, flush=True)
        write_json(output, {'status': 'running', 'scenes': rows, 'answers': answers})
    result = {'status': 'completed', 'protocol': 'shared_observation_tape', 'scenes': rows, 'answers': answers,
              'summary': scene_summary(rows), 'seconds': time.monotonic() - started,
              'reset_memory_each_observation': reset_memory, 'missed_tail_steps': missed_tail}
    write_json(output, result)
    return result


@torch.no_grad()
def evaluate_online(model, dataset, output, task='find_object', agent=None, heat_dir=None, scene_limit=None):
    output = Path(output)
    rows = []
    started = time.monotonic()
    need_bridge = model is None or model.variant == 'explicit'
    bridge = SGMBridge(output.with_suffix('.worker.log'), heat_dir) if need_bridge else None
    try:
        for i in range(min(len(dataset), scene_limit or len(dataset))):
            public, labels, _ = dataset.load(i)
            options = locations(public['context'])
            if bridge: bridge.request('reset', context=public['context'], seed=public['seed'])
            memory = model.reset(public['context']) if model is not None else None
            costs, successes, event_ids = [], [], set()
            for item, truth in zip(public['steps'], labels['steps']):
                t, visited, found = truth['time'], [], False
                limit = min(10 if task == 'find_object' else 1, len(options))
                for attempt in range(limit):
                    if model is None:
                        chosen = bridge.request('predict', agent=agent, query=item['query'], ignore=visited)['location']
                    else:
                        graph = bridge.request('graph', query=item['query'])['records'] if bridge else None
                        logits = model.read_graph(memory, state_queries(item['query'], options, t), t, graph)[0]
                        logits = logits.clone()
                        for k, option in enumerate(options):
                            if option in visited: logits[k] = -torch.inf
                        chosen = options[int(logits.argmax())]
                    assert chosen in options and chosen not in visited
                    event = sensor(truth['world'], chosen, public['seed'], t, probability=dataset.manifest['probability'])
                    assert event['event_id'] not in event_ids
                    event_ids.add(event['event_id'])
                    if model is not None: memory = model.write(memory, event)
                    if bridge: bridge.request('observe', event=event)
                    visited.append(chosen)
                    found = chosen in truth['positive_locations']
                    if found: break
                successes.append(float(found))
                costs.append(len(visited) if found else limit + 1)
                if bridge: bridge.request('advance')
            row = {'scene_seed': public['seed'], 'success': float(np.mean(successes)), 'attempts': float(np.mean(costs)),
                   'steps': len(costs), 'world_hash': dataset.entries[i]['world_hash']}
            if task == 'predict_location': row['accuracy'] = row['success']
            rows.append(row)
            print('ONLINE', task, agent or model.variant, i, row, flush=True)
            write_json(output, {'status': 'running', 'scenes': rows})
    finally:
        if bridge: bridge.close()
    result = {'status': 'completed', 'task': task, 'protocol': 'shared_world_tape_agent_selected_observations',
              'failure_attempt_score': 11 if task == 'find_object' else 2,
              'scenes': rows, 'summary': scene_summary(rows), 'seconds': time.monotonic() - started}
    write_json(output, result)
    return result


@torch.no_grad()
def permutation_diagnostic(model, dataset, output):
    if model.variant == 'explicit': return
    public, _, _ = dataset.load(0)
    memory = model.reset(public['context'])
    for item in public['steps'][:8]: memory = model.write(memory, item['observation'])
    queries = state_queries(item['query'], locations(public['context']), 9)
    base = model.read_graph(memory, queries, 9).float()
    permutation = torch.randperm(memory.shape[1], device=model.device)
    other = model.read_graph(memory[:, permutation], queries, 9).float()
    write_json(output, {'max_logit_difference': float((base - other).abs().max()),
                       'same_top_candidate': bool(base.argmax() == other.argmax()),
                       'arrival_order_invariance_claimed': False})
