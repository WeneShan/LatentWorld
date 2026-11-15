#!/usr/bin/env python
"""Two explicit validations: evidence encode/decode, then conditional online Flow.

Uses only public-observation-derived SGM memory snapshots. Flow metrics remain
diagnostic if the evidence codec fails its gate; no success is inferred from loss.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'.deps/lg_vae')]
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from latentworld.common import write_json
from latentworld.relation_evidence import annotate_trace, evidence_score, SCHEMA
from latentworld.lg_evidence import (tensorize, EvidenceCodec, StateNormalizer, NodeEvidenceFlow,
                                    transition_inputs, reorder_state)
from latentworld.lg_vae_sgm import GraphMetrics, targets
from train_official_lg_vae import official_revision

STOP = False


def stop(*_):
    global STOP
    STOP = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def log(out, value):
    value = dict(value, elapsed_seconds=round(time.monotonic()-START, 2))
    line = json.dumps(value, allow_nan=False)
    print(line, flush=True)
    with (out/'progress.jsonl').open('a') as stream:
        stream.write(line+'\n')


class Metrics:
    def __init__(self):
        self.graph = GraphMetrics()
        self.n = self.joint = self.attribute_exact = self.evidence_graphs = 0
        self.log_error = torch.zeros(3, dtype=torch.float64)
        self.raw_error = torch.zeros(3, dtype=torch.float64)
        self.last_correct = self.raw_exact = self.q_relative = self.samples = 0
        self.memory_exact = 0
        self.last_groups = {'supported': [0, 0], 'contradicted': [0, 0]}

    @torch.no_grad()
    def add(self, codec, z, q, data):
        logits, node_logits, _, _ = codec.decode(z, data.batch, q)
        predicted, truth = logits[0].argmax(-1), targets(data)[0]
        types = data.x[:, 0].long()
        previous_exact = self.graph.exact
        self.graph.add(predicted, truth, node_logits.argmax(-1), types)
        structure_exact = self.graph.exact > previous_exact
        self.samples += 1
        self.q_relative += float(((q-data.q).abs()/data.q).mean())
        keep = data.history_valid
        if not keep.any():
            self.memory_exact += int(structure_exact)
            return
        source, target = data.edge_index[:, keep]
        attr = codec.attributes(z, data.batch, source, target, data.edge_labels[keep])
        actual = data.history[keep]
        errors = (attr[:, :3]-actual[:, :3]).abs()
        raw = torch.expm1(attr[:, :3].clamp(max=15))
        raw_error = (raw-torch.expm1(actual[:, :3])).abs()
        last = (attr[:, 3] >= 0) == (actual[:, 3] > .5)
        exact = (raw_error <= raw_error.new_tensor([.5, .5, 1.])).all(-1) & last
        edge_correct = predicted[source, target] == data.edge_labels[keep]+1
        self.n += int(keep.sum())
        self.log_error += errors.sum(0).cpu().double()
        self.raw_error += raw_error.sum(0).cpu().double()
        self.last_correct += int(last.sum())
        self.raw_exact += int(exact.sum())
        self.joint += int((exact & edge_correct).sum())
        self.evidence_graphs += 1
        self.attribute_exact += int(exact.all())
        self.memory_exact += int(structure_exact and bool(exact.all()))
        for name, select in [('supported', actual[:, 3] > .5), ('contradicted', actual[:, 3] <= .5)]:
            self.last_groups[name][0] += int(last[select].sum())
            self.last_groups[name][1] += int(select.sum())

    def result(self):
        n = max(self.n, 1)
        return {'structure': self.graph.result(), 'evidence_records': self.n,
                'whole_memory_accuracy': self.memory_exact/max(self.samples, 1),
                'evidence_log_mae': (self.log_error/n).tolist(),
                'evidence_raw_mae': (self.raw_error/n).tolist(),
                'last_supported_accuracy': self.last_correct/n,
                'attribute_tolerance_accuracy': self.raw_exact/n,
                'joint_edge_attribute_recall': self.joint/n,
                'all_attributes_within_tolerance_graph_rate': self.attribute_exact/max(self.evidence_graphs, 1),
                'q_relative_mae': self.q_relative/max(self.samples, 1),
                'last_state_subsets': {k: {'correct': v[0], 'count': v[1],
                    'accuracy': v[0]/v[1] if v[1] else None} for k, v in self.last_groups.items()},
                'attribute_metric_scope': 'query all GT evidence records; joint metric additionally requires correctly decoded edge'}


def make_batch(records, device):
    return Batch.from_data_list([r['data'] for r in records]).to(device)


@torch.no_grad()
def codec_evaluate(codec, traces, device):
    codec.eval()
    metric = Metrics()
    for trace in traces:
        for row in trace[1:]:
            data = make_batch([row], device)
            z, _ = codec.encode(data)
            metric.add(codec, z, data.q, data)
    return metric.result()


@torch.no_grad()
def saved_latent_evaluate(codec, traces, device):
    """Decode reloaded archives, with no encoder call and no history bypass."""
    metric = Metrics()
    for trace in traces:
        for row in trace[1:]:
            metric.add(codec, row['z'].to(device), row['q'].to(device), make_batch([row], device))
    return metric.result()


@torch.no_grad()
def export_decoded(codec, z, q, keys):
    """Standalone decoding: the signature deliberately excludes target records."""
    batch = torch.zeros(len(keys), device=z.device, dtype=torch.long)
    logits, types, mask, _ = codec.decode(z, batch, q)
    predictions = logits[0].argmax(-1)
    source, target = ((predictions > 0) & mask[0]).nonzero(as_tuple=True)
    relation = predictions[source, target]-1
    attrs = codec.attributes(z, batch, source, target, relation)
    values = torch.expm1(attrs[:, :3].clamp(max=15)).cpu().tolist()
    edges = []
    for index, (s, t, r) in enumerate(zip(source.tolist(), target.tolist(), relation.tolist())):
        support, contradict, age = values[index]
        edges.append({'source': keys[s], 'target': keys[t], 'relation': codec.relations[r],
                      'support': support, 'contradict': contradict, 'age': age,
                      'last_supported': bool(attrs[index, 3] >= 0),
                      'evidence_score': evidence_score(support, contradict)})
    from latentworld.lg_vae_sgm import NODE_TYPES
    return {'nodes': [{'key': key, 'type': NODE_TYPES[i]} for key, i in zip(keys, types.argmax(-1).tolist())],
            'edges': edges, 'q': float(q.reshape(())),
            'score_semantics': 'smoothed historical support, not calibrated current-world probability'}


@torch.no_grad()
def score_update_groups(codec, z, q, data, previous, current, totals):
    old_data = previous['data']
    old_values = {(previous['keys'][s], previous['keys'][t], int(r)): old_data.history[i]
                  for i, (s, t, r) in enumerate(zip(*old_data.edge_index.tolist(), old_data.edge_labels.tolist()))
                  if old_data.history_valid[i]}
    keep = data.history_valid
    if not keep.any():
        return
    source, target = data.edge_index[:, keep]
    relations = data.edge_labels[keep]
    attrs = codec.attributes(z, data.batch, source, target, relations)
    truth = data.history[keep]
    raw_error = (torch.expm1(attrs[:, :3].clamp(max=15))-torch.expm1(truth[:, :3])).abs()
    last = (attrs[:, 3] >= 0) == (truth[:, 3] > .5)
    logits, _, _, _ = codec.decode(z, data.batch, q)
    correct_edge = logits[0].argmax(-1)[source, target] == relations+1
    for i, (s, t, r) in enumerate(zip(source.tolist(), target.tolist(), relations.tolist())):
        key = (current['keys'][s], current['keys'][t], r)
        old = old_values.get(key)
        # Age advances even for retained facts; only counts/last state define this grouping.
        group = ('new' if old is None else 'retained' if torch.equal(old[[0, 1, 3]], truth[i, [0, 1, 3]].cpu()) else 'changed')
        entry = totals.setdefault(group, {'records': 0, 'counts_correct': 0, 'joint_correct': 0, 'age_abs_error': 0.})
        ok = bool((raw_error[i, :2] <= .5).all() and last[i])
        entry['records'] += 1
        entry['counts_correct'] += int(ok)
        entry['joint_correct'] += int(ok and bool(correct_edge[i]))
        entry['age_abs_error'] += float(raw_error[i, 2])


@torch.no_grad()
def encode_traces(codec, traces, normalizer, device):
    codec.eval()
    for trace in traces:
        for row in trace:
            batch = make_batch([row], device)
            z, _ = codec.encode(batch)
            row['z'], row['q'] = z.cpu(), batch.q.cpu()
    if normalizer is not None:
        for trace in traces:
            for row in trace:
                row['state'] = normalizer.pack(row['z'], row['q']).cpu()


@torch.no_grad()
def same_topology_probe(codec, traces, device, limit=20):
    codec.eval()
    records = []
    for trace in traces:
        for row in trace[1:]:
            if len(records) >= limit:
                return {'scope': 'controlled attribute perturbation, not an extra simulator trajectory', 'records': records}
            indices = row['data'].history_valid.nonzero().flatten()
            if not len(indices):
                continue
            edge = int(indices[0])
            predictions = []
            for support in (1., 10.):
                d = row['data'].clone()
                d.history[edge, 0] = torch.log1p(torch.tensor(support))
                d.edge_attr[edge, len(codec.relations)] = d.history[edge, 0]
                data = Batch.from_data_list([d]).to(device)
                z, _ = codec.encode(data)
                a, b = data.edge_index[:, edge:edge+1]
                pred = codec.attributes(z, data.batch, a, b, data.edge_labels[edge:edge+1])
                predictions.append(float(torch.expm1(pred[0, 0].clamp(max=15))))
            records.append({'scene': row['scene'], 'step': row['step'],
                            'target_support': [1., 10.], 'predicted_support': predictions,
                            'ordered': predictions[1] > predictions[0],
                            'within_one': abs(predictions[0]-1) <= 1 and abs(predictions[1]-10) <= 1})
    return {'scope': 'controlled attribute perturbation, not an extra simulator trajectory', 'records': records}


@torch.no_grad()
def codec_interventions(codec, traces, device):
    result = {}
    donor = traces[-1][-1]
    for mode in ('normal', 'zero', 'foreign'):
        metric = Metrics()
        for trace in traces[:-1] if len(traces) > 1 else traces:
            for row in trace[1:]:
                data = make_batch([row], device)
                z = row['z'].to(device)
                if mode == 'zero':
                    z = torch.zeros_like(z)
                elif mode == 'foreign':
                    other = donor['z'].to(device)
                    z = other[torch.arange(len(z), device=device) % len(other)]
                metric.add(codec, z, row['q'].to(device), data)
        result[mode] = metric.result()
    result['scope'] = 'same q/registry; foreign rows cyclically resized; donor scene excluded when possible'
    return result


@torch.no_grad()
def flow_evaluate(flow, codec, norm, traces, device, ode_steps, seed):
    flow.eval()
    result = {}
    per_step = []
    for mode in ('teacher_forced_ode', 'online_rollout'):
        torch.manual_seed(seed)
        metric = Metrics()
        horizons = {}
        mse, frames = 0., 0
        updates = {}
        for trace in traces:
            old = trace[0]['state'].to(device)  # initial public layout only
            for previous, current in zip(trace, trace[1:]):
                if mode == 'teacher_forced_ode':
                    old = previous['state'].to(device)
                keys, condition, ids, observation = transition_inputs(previous['keys'], current['observation'], old,
                    current['time']-previous['time'], codec.relations)
                prediction = flow.sample(condition, ids, observation, steps=ode_steps)
                prediction = reorder_state(prediction, keys, current['keys'])
                z, q = norm.unpack(prediction)
                data = make_batch([current], device)
                metric.add(codec, z, q, data)
                score_update_groups(codec, z, q, data, previous, current, updates)
                horizons.setdefault(current['step'], Metrics()).add(codec, z, q, data)
                error = float((prediction-current['state'].to(device)).square().mean())
                mse += error
                frames += 1
                per_step.append({'mode': mode, 'scene': current['scene'], 'step': current['step'],
                                 'new_nodes': len(keys)-len(previous['keys']), 'latent_mse': error})
                old = prediction
            if mode == 'online_rollout':
                trace[-1]['online_state'] = old.cpu()
        result[mode] = {**metric.result(), 'latent_mse': mse/max(frames, 1),
                        'update_groups': {k: {**v, 'counts_accuracy': v['counts_correct']/v['records'],
                            'joint_accuracy': v['joint_correct']/v['records'],
                            'age_mae': v['age_abs_error']/v['records']} for k, v in updates.items()},
                        'by_horizon': {str(k): v.result() for k, v in horizons.items()}}
    return result, per_step


@torch.no_grad()
def flow_interventions(flow, codec, norm, traces, device, ode_steps, seed):
    """Matched-noise one-step probes. Registry/birth information is kept fixed."""
    result = {}
    cases = [(t[i-1], t[i]) for t in traces for i in range(1, len(t), max(1, (len(t)-1)//5))]
    for mode in ('normal', 'zero_old_latent', 'masked_observation'):
        metric = Metrics()
        for case, (previous, current) in enumerate(cases):
            old = previous['state'].to(device)
            if mode == 'zero_old_latent':
                old_z, old_q = norm.unpack(old)
                old = norm.pack(torch.zeros_like(old_z), old_q)
            keys, condition, ids, obs = transition_inputs(previous['keys'], current['observation'], old,
                current['time']-previous['time'], codec.relations)
            if mode == 'masked_observation':
                obs = torch.zeros_like(obs)
            torch.manual_seed(seed+case)
            prediction = reorder_state(flow.sample(condition, ids, obs, steps=ode_steps), keys, current['keys'])
            z, q = norm.unpack(prediction)
            metric.add(codec, z, q, make_batch([current], device))
        result[mode] = metric.result()
    result['scope'] = 'same noise, same prefix registry/new-node identities; masked observation is an intervention, not an empty inspection'
    return result


def prepare(args, cfg, base_cfg, relations, codec, device):
    traces = {}
    audit = {'test_accessed': False, 'schema': SCHEMA, 'files': {}, 'splits': {}}
    scene_sets = {}
    for split, count in [('train', cfg['train_scenes']), ('val', cfg['val_scenes'])]:
        paths = sorted((args.dataset/'graphs'/split).glob('scene_*.pt'))[:count]
        if len(paths) != count:
            raise ValueError(f'Insufficient {split} scenes')
        cache = {}
        traces[split] = []
        n_negative = n_positive = 0
        max_support = max_contradict = 0
        scene_sets[split] = set()
        for path in paths:
            rows = torch.load(path, map_location='cpu', weights_only=False)[:cfg['steps']]
            if len(rows) != cfg['steps']:
                raise ValueError('Incomplete source trajectory')
            annotated = annotate_trace(rows)
            trace = [tensorize(r, relations, base_cfg, cache) for r in annotated]
            scene_sets[split].add(rows[0]['scene'])
            for row in trace:
                d = make_batch([row], device)
                row['data'].base_z = codec.topology_code(d).cpu()
            for edge in annotated[-1]['evidence']['edges'].values():
                n_positive += int(edge[0])
                n_negative += int(edge[1])
                max_support = max(max_support, edge[0])
                max_contradict = max(max_contradict, edge[1])
            traces[split].append(trace)
            audit['files'][str(path)] = sha(path)
            log(args.output, {'stage': 'prepare', 'split': split, 'scene': rows[0]['scene'], 'snapshots': len(trace)})
        audit['splits'][split] = {'scenes': len(paths), 'snapshots': sum(len(t)-1 for t in traces[split]),
                                  'unique_topologies': len(cache), 'support_events': n_positive,
                                  'contradiction_events': n_negative,
                                  'max_support': max_support, 'max_contradict': max_contradict,
                                  'full_negative_validation_available': n_negative > 0}
    if scene_sets['train'] & scene_sets['val']:
        raise ValueError('Scene split leakage')
    write_json(args.output/'data_audit.json', audit)
    return traces


def run(args):
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg.update(train_scenes=2, val_scenes=2, steps=8, ae_updates=4, flow_updates=4,
                   evaluate_every=2, unroll=2, ode_steps=2, flow_warmup=0)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Refusing to overwrite an experiment')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU training requires a Slurm allocation')
    source = json.loads((args.source/'protocol.json').read_text())
    base_cfg, relations = source['config'], source['relations']
    base_state = torch.load(args.source/'best.pt', map_location='cpu', weights_only=False)['model']
    codec = EvidenceCodec(base_cfg, relations, base_state).to(device)
    protocol = {'schema': 'lg_node_relation_evidence_flow_v1', 'config': cfg, 'source': str(args.source),
                'source_checkpoint_sha256': sha(args.source/'best.pt'), 'dataset': str(args.dataset),
                'base_config': base_cfg, 'relations': relations, 'official_commit': official_revision(),
                'code_sha256': {name: sha(ROOT/name) for name in [
                    'src/latentworld/relation_evidence.py', 'src/latentworld/lg_evidence.py',
                    'scripts/train_lg_evidence_flow.py', 'scripts/collect_relation_evidence.py']},
                'test_accessed': False, 'smoke_only': args.smoke,
                'representation': {'topology_dim': codec.struct_dim, 'evidence_dim': codec.struct_dim,
                    'total_dim_per_node': codec.latent_dim, 'global_state': 'predicted log magnetic charge q'},
                'evidence_policy': 'deduplicated events; negative only at exhaustive locally observed location; no decay',
                'deterministic_encoder_policy': 'eval posterior mean; modulation disabled; cached spectra',
                'decoder_boundary': 'latent + query pair/relation + batch + q; no raw evidence',
                'flow_boundary': 'previous predicted state + public registry + current observation + delta time',
                'flow_stage_policy': 'bounded diagnostic runs even if codec gate fails; such results are not claimed as a valid memory updater',
                'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'slurm_step_id': os.environ.get('SLURM_STEP_ID')}
    write_json(args.output/'protocol.json', protocol)
    write_json(args.output/'status.json', {'stage': 'preparing', 'flow_started': False})
    traces = prepare(args, cfg, base_cfg, relations, codec, device)
    pool = [row for trace in traces['train'] for row in trace[1:]]
    optim = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=cfg['ae_lr'])
    best = float('inf')
    for step in range(1, cfg['ae_updates']+1):
        if STOP or time.monotonic()-START > args.max_seconds:
            raise TimeoutError('AE stage interrupted or time budget reached')
        codec.train()
        data = make_batch(rng.sample(pool, min(cfg['batch_graphs'], len(pool))), device)
        loss, details = codec.loss(data)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite evidence loss')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.)
        optim.step()
        if step == 1 or step % 100 == 0:
            log(args.output, {'stage': 'codec_train', 'update': step, 'loss': float(loss.detach()), **details})
        if step % cfg['evaluate_every'] == 0 or step == cfg['ae_updates']:
            metrics = codec_evaluate(codec, traces['val'], device)
            score = sum(metrics['evidence_log_mae'])/3 + .25*(1-metrics['last_supported_accuracy'])
            log(args.output, {'stage': 'codec_val', 'update': step, 'metrics': metrics})
            payload = {'model': codec.state_dict(), 'update': step, 'metrics': metrics, 'protocol': protocol,
                       'optimizer': optim.state_dict()}
            save(args.output/'codec_last.pt', payload)
            if score < best:
                best = score
                save(args.output/'codec_best.pt', payload)
    selected = torch.load(args.output/'codec_best.pt', map_location=device, weights_only=False)
    codec.load_state_dict(selected['model'])
    codec.eval().requires_grad_(False)
    for split in ('train', 'val'):
        encode_traces(codec, traces[split], None, device)
    norm = StateNormalizer(codec.latent_dim)
    norm.fit([row for trace in traces['train'] for row in trace])
    for split in ('train', 'val'):
        for trace in traces[split]:
            for row in trace:
                row['state'] = norm.pack(row['z'], row['q'])
    # Export contains only latents, q and registry, never evidence tables/adjacency.
    archive = {split: [[{k: row[k] for k in ('scene', 'step', 'keys', 'z', 'q')} for row in trace]
                       for trace in traces[split]] for split in ('train', 'val')}
    save(args.output/'latents_only.pt', archive)
    reloaded = torch.load(args.output/'latents_only.pt', map_location='cpu', weights_only=False)
    for split in ('train', 'val'):
        for trace, exported in zip(traces[split], reloaded[split]):
            for row, item in zip(trace, exported):
                if not torch.equal(row['z'], item['z']) or row['keys'] != item['keys']:
                    raise ValueError('Latent export roundtrip failed')
                row['z'], row['q'] = item['z'], item['q']
    probe = same_topology_probe(codec, traces['val'], device)
    probe_rate = sum(r['within_one'] for r in probe['records'])/max(len(probe['records']), 1)
    reconstruction = {split: saved_latent_evaluate(codec, traces[split], device) for split in ('train', 'val')}
    preserved = all(torch.equal(value.detach().cpu(), base_state[key]) for key, value in codec.base.state_dict().items())
    if not preserved:
        raise ValueError('Frozen original topology encoder/decoder changed')
    reconstruction['base_parameters_and_buffers_unchanged'] = preserved
    reconstruction['decoded_from_reloaded_latents_only'] = True
    reconstruction['interventions'] = codec_interventions(codec, traces['val'], device)
    reconstruction['same_topology_probe'] = probe
    reconstruction['codec_update'] = selected['update']
    negative = reconstruction['val']['last_state_subsets']['contradicted']
    reconstruction['codec_gate_passed'] = (reconstruction['val']['attribute_tolerance_accuracy'] >= .9 and
                                            probe_rate >= .9 and negative['count'] > 0 and negative['accuracy'] >= .9)
    reconstruction['gate_scope'] = 'attribute recoverability only; structural errors reported independently'
    write_json(args.output/'reconstruction.json', reconstruction)
    write_json(args.output/'decoded_examples.json', [
        {'scene': trace[-1]['scene'], 'step': trace[-1]['step'],
         'graph': export_decoded(codec, trace[-1]['z'].to(device), trace[-1]['q'].to(device), trace[-1]['keys'])}
        for trace in traces['val']])
    log(args.output, {'stage': 'codec_finished', 'gate_passed': reconstruction['codec_gate_passed']})
    norm = norm.to(device)
    flow = NodeEvidenceFlow(codec.latent_dim, len(relations), cfg['flow_width'], cfg['flow_depth']).to(device)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=cfg['flow_lr'], weight_decay=1e-4)
    write_json(args.output/'status.json', {'stage': 'flow_training', 'flow_started': True,
                'codec_gate_passed': reconstruction['codec_gate_passed'], 'diagnostic': True})
    for step in range(1, cfg['flow_updates']+1):
        if STOP or time.monotonic()-START > args.max_seconds:
            save(args.output/'flow_interrupted.pt', {'model': flow.state_dict(), 'normalizer': norm.state_dict(),
                                                   'update': step-1, 'optimizer': optimizer.state_dict()})
            raise TimeoutError('Flow interrupted or time budget reached')
        flow.train()
        trace = rng.choice(traces['train'])
        start = rng.randrange(max(1, len(trace)-cfg['unroll']))
        old = trace[start]['state'].to(device)
        losses = []
        rate = min(.5, step / max(cfg['flow_updates'], 1)) if step > cfg['flow_warmup'] else 0.
        for index in range(start+1, min(len(trace), start+1+cfg['unroll'])):
            previous, current = trace[index-1], trace[index]
            keys, condition, ids, obs = transition_inputs(previous['keys'], current['observation'], old,
                current['time']-previous['time'], relations)
            target = reorder_state(current['state'].to(device), current['keys'], keys)
            loss, clean = flow.loss(target, condition, ids, obs)
            if step > cfg['flow_warmup'] and cfg['decode_weight']:
                clean = reorder_state(clean, keys, current['keys'])
                z, q = norm.unpack(clean)
                data = make_batch([current], device)
                logits, _, mask, _ = codec.decode(z, data.batch, q)
                loss = loss + cfg['decode_weight'] * (
                    F.cross_entropy(logits[mask], targets(data)[mask]) + codec.attribute_loss(z, data))
            losses.append(loss)
            if rng.random() < rate:
                with torch.no_grad():
                    sampled = flow.sample(condition, ids, obs, steps=cfg['training_ode_steps'])
                    old = reorder_state(sampled, keys, current['keys']).detach()
            else:
                old = current['state'].to(device)
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite conditional Flow loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            log(args.output, {'stage': 'flow_train', 'update': step, 'loss': float(loss.detach()),
                             'gradient_norm': float(grad), 'predicted_condition_probability': rate})
        if step % cfg['evaluate_every'] == 0 or step == cfg['flow_updates']:
            save(args.output/'flow_last.pt', {'model': flow.state_dict(), 'normalizer': norm.state_dict(),
                 'update': step, 'optimizer': optimizer.state_dict(), 'protocol': protocol})
    online, steps = flow_evaluate(flow, codec, norm, traces['val'], device, cfg['ode_steps'], cfg['seed']+100)
    online['interventions'] = flow_interventions(flow, codec, norm, traces['val'], device,
                                                cfg['ode_steps'], cfg['seed']+200)
    write_json(args.output/'online_decoded_examples.json', [
        {'scene': trace[-1]['scene'], 'step': trace[-1]['step'],
         'graph': export_decoded(codec, *norm.unpack(trace[-1]['online_state'].to(device)), trace[-1]['keys'])}
        for trace in traces['val']])
    write_json(args.output/'online.json', online)
    write_json(args.output/'rollout_steps.json', steps)
    # Honest criteria: evidence accuracy plus bounded additional loss of structure.
    teacher = reconstruction['val']
    rollout = online['online_rollout']
    passed = (reconstruction['codec_gate_passed'] and rollout['attribute_tolerance_accuracy'] >= .85 and
              rollout['structure']['all']['f1'] >= teacher['structure']['all']['f1']-.02)
    results = {'reconstruction': reconstruction, 'online': online, 'flow_started': True,
               'codec_gate_passed': reconstruction['codec_gate_passed'], 'online_gate_passed': passed,
               'test_accessed': False, 'smoke_only': args.smoke,
               'limitations': ['N x 48 node representation, not fixed capacity',
                   'evidence score, not calibrated current-world probability',
                   'perfect local detection pilot; negative inference not generalized to missed detections',
                   'Flow metrics are diagnostic when codec gate fails']}
    results['gate_scope'] = ('codec gate checks attribute recoverability; online gate checks attributes and '
                            'additional structural F1 loss. Neither gate asserts lossless whole-memory reconstruction; '
                            'whole_memory_accuracy measures that explicitly.')
    write_json(args.output/'results.json', results)
    write_json(args.output/'status.json', {'stage': 'completed', 'flow_started': True,
               'codec_gate_passed': reconstruction['codec_gate_passed'], 'online_gate_passed': passed,
               'smoke_only': args.smoke, 'test_accessed': False})
    log(args.output, {'stage': 'completed', 'codec_passed': reconstruction['codec_gate_passed'], 'online_passed': passed})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-seconds', type=int, default=14400)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    START = time.monotonic()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        run(args)
    except Exception as error:
        if args.output.exists():
            write_json(args.output/'failure.json', {'error': type(error).__name__, 'message': str(error)})
        raise
