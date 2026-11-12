"""Causal ladder for the privileged full-state Teacher.

The v4 Flow target is only meaningful if the full simulator state can first be
read through the proposed latent interface.  This module therefore separates
three checks:

P0  deterministic state/query/candidate mapping;
P1  full-state records directly read by the structured decoder;
P2  the same decoder after a frozen 128x512 latent bottleneck;
P3  scene, zero-memory, foreign-memory, and paired-fact interventions.

The module intentionally does not import or start any Flow training.  P1 and
P2 share the decoder implementation from ``privileged_state.py`` so a P1
checkpoint can initialize P2 without changing the query/candidate contract.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .belief_data import (SCHEMA_ID, PrivilegedState, PrivilegedTrajectories,
                          positive_locations, state_queries)
from .common import DATA, digest, read_json, write_json
from .model import TextEncoder
from .privileged_state import (DirectFullStateDecoder, PrivilegedStateTeacher,
                               READER_CONTRACT,
                               full_state_query, many_state_loss,
                               listwise_state_loss, privileged_state_records)

# v2 P1 used a Python subject-equality oracle.  Bump the artifact contract so
# those checkpoints cannot silently seed the corrected neural reader.
LADDER_VERSION = 3


class GateRejected(ValueError):
    """A diagnostic prerequisite failed; do not launch the next stage."""


def _seed(cfg):
    seed = int(cfg.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _new_output(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite ladder artifacts: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    return output


def _contract(cfg):
    keys = ('seed', 'dimension', 'hidden', 'depth', 'heads', 'slots',
            'set_max_length', 'reference_dimension', 'decoder_width', 'decoder_heads',
            'bottleneck_depth', 'bottleneck_heads', 'text_encoder_path', 'teacher_lr',
            'weight_decay', 'grad_clip', 'queries_per_state', 'ladder_loss',
            'ladder_world_only', 'all_state_queries', 'binding_weight')
    return {key: cfg.get(key) for key in keys}


def _require_gate(payload, phase, dataset_id, cfg, permission):
    gate = payload.get('quality_gate', payload.get('gate', {}))
    if (payload.get('ladder_version') != LADDER_VERSION or
            payload.get('phase') != phase or payload.get('dataset_id') != dataset_id or
            payload.get('contract') != _contract(cfg) or
            gate.get('passed') is not True or gate.get(permission) is not True or
            not gate.get('checks') or not all(gate['checks'].values())):
        raise GateRejected('Prerequisite gate failed or mismatched: ' + phase)


def _loss(decoder, memory, examples, cfg):
    kind = cfg.get('ladder_loss', 'listwise')
    if kind == 'listwise':
        return listwise_state_loss(decoder, memory, examples)
    if kind == 'bce_rank':
        return many_state_loss(decoder, memory, examples)
    raise ValueError('Unknown ladder loss: ' + kind)


def _freeze_pointer_head(decoder):
    """Freeze the P1 candidate coordinate while allowing P2 latent reading."""
    frozen = []
    for name, parameter in decoder.named_parameters():
        keep = (name.startswith('adapter.locations.') or
                name.startswith('read.') or name.startswith('offset.'))
        parameter.requires_grad_(not keep)
        if keep:
            frozen.append(name)
    decoder.eval()
    return frozen


def _rows(dataset: PrivilegedTrajectories, scene_limit: int | None = None,
          sample_limit: int | None = None):
    count = min(len(dataset), scene_limit or len(dataset))
    seen = 0
    for scene_index in range(count):
        public, labels, _ = dataset.load(scene_index)
        for index in range(len(public['steps'])):
            yield scene_index, index, public, labels
            seen += 1
            if sample_limit is not None and seen >= sample_limit:
                return


def _score(logits: torch.Tensor, query, positives):
    """Return top-1 hit and NDCG for a single candidate list."""
    scores = logits.detach().float().reshape(-1)
    order = scores.argsort(descending=True).tolist()
    relevance = [float(c in positives) for c in query.candidates]
    hit = float(query.candidates[order[0]] in positives)
    discount = torch.tensor([1. / np.log2(i + 2) for i in range(len(order))])
    ideal = float((torch.tensor(sorted(relevance, reverse=True)) * discount).sum())
    gain = float((torch.tensor([relevance[i] for i in order]) * discount).sum())
    return hit, gain / ideal if ideal else 0.0, order


def oracle_audit(dataset_dir, split='val', scene_limit=None):
    """Audit labels and candidate mapping without constructing a neural model."""
    dataset = PrivilegedTrajectories(dataset_dir, split)
    rows = failures = truth_matches = target_present = multi_positive = 0
    examples = []
    for scene_index, index, public, labels in _rows(dataset, scene_limit):
        query, declared, _ = full_state_query(public, labels, index)
        recomputed = positive_locations(labels['steps'][index]['world'], query.subject)
        rows += 1
        truth_matches += int(set(declared) == set(recomputed))
        present = set(declared).issubset(set(query.candidates))
        target_present += int(present)
        multi_positive += int(len(declared) > 1)
        if set(declared) != set(recomputed) or not present:
            failures += 1
            if len(examples) < 10:
                examples.append(dict(scene=public['seed'], index=index,
                                      subject=query.subject, candidates=query.candidates,
                                      declared=declared, recomputed=recomputed))
    report = dict(status='completed', split=split, scenes=min(len(dataset), scene_limit or len(dataset)),
                  rows=rows, truth_match_rate=truth_matches / max(1, rows),
                  target_present_rate=target_present / max(1, rows),
                  multi_positive_rows=multi_positive, failures=failures,
                  examples=examples)
    report['passed'] = report['truth_match_rate'] == 1.0 and report['target_present_rate'] == 1.0
    return report


def _direct_loss(model, public, labels, index, query_count):
    query, _, time_value = full_state_query(public, labels, index)
    state = PrivilegedState(time_value, labels['steps'][index]['world'])
    records = privileged_state_records(
        public['context'], state.world, time_value,
        include_layout=not model.cfg.get('ladder_world_only', True))
    # A fixed latent must answer every object query from the same state.  The
    # old default truncated this supervision to eight subjects, which allowed
    # the encoder to drop facts for the remaining objects.  ``0`` means all
    # subjects and keeps the setting explicit in the config/metadata.
    count = (None if model.cfg.get('all_state_queries', False) or
             query_count is None or query_count <= 0 else query_count)
    examples = state_queries(public['context'], state, query.subject, count=count)
    return _loss(model, records, examples, model.cfg)


def _bottleneck_loss(model, public, labels, index, query_count):
    query, _, time_value = full_state_query(public, labels, index)
    state = PrivilegedState(time_value, labels['steps'][index]['world'])
    memory = model.encode_full(public['context'], state.world, time_value,
                               include_layout=not model.cfg.get('ladder_world_only', True))
    count = (None if model.cfg.get('all_state_queries', False) or
             query_count is None or query_count <= 0 else query_count)
    examples = state_queries(public['context'], state, query.subject, count=count)
    return _loss(model.decoder, memory, examples, model.cfg)


@torch.no_grad()
def evaluate_direct(model, dataset, scene_limit=None, sample_limit=None):
    model.eval()
    rows = []
    for scene_index, index, public, labels in _rows(dataset, scene_limit, sample_limit):
        query, positives, time_value = full_state_query(public, labels, index)
        records = privileged_state_records(
            public['context'], labels['steps'][index]['world'], time_value,
            include_layout=not model.cfg.get('ladder_world_only', True))
        logits = model(records, query)[0]
        hit, ndcg, order = _score(logits, query, positives)
        rows.append(dict(scene=public['seed'], index=index, hit=hit, ndcg=ndcg,
                         predicted=query.candidates[order[0]], positives=positives))
    if not rows:
        raise ValueError('Cannot evaluate an empty privileged split')
    return dict(status='completed', scenes=len(set(row['scene'] for row in rows)), rows=len(rows),
                accuracy=float(np.mean([row['hit'] for row in rows])),
                ndcg=float(np.mean([row['ndcg'] for row in rows])))


def _checkpoint_payload(phase, cfg, model_state, dataset, report, gate, **extra):
    return dict(format_version=4, schema_id=SCHEMA_ID, phase=phase, config=cfg,
                model={key: value.detach().cpu() for key, value in model_state.items()},
                dataset_id=digest(dataset.manifest), validation=report, quality_gate=gate,
                reader_contract=READER_CONTRACT,
                test_accessed=False, flow_started=False, **extra)


def direct_gate(train_report, val_report, cfg, *, train_gate=None, val_gate=None, ndcg_gate=None):
    train_gate = cfg.get('ladder_train_gate', .99) if train_gate is None else train_gate
    val_gate = cfg.get('ladder_val_gate', .95) if val_gate is None else val_gate
    ndcg_gate = cfg.get('ladder_ndcg_gate', .95) if ndcg_gate is None else ndcg_gate
    checks = {
        'train_accuracy': train_report['accuracy'] >= train_gate,
        'val_accuracy': val_report['accuracy'] >= val_gate,
        'val_ndcg': val_report['ndcg'] >= ndcg_gate,
    }
    return dict(passed=all(checks.values()), checks=checks,
                authorizes_bottleneck=all(checks.values()))


def train_direct(cfg, dataset_dir, output, device, updates=None,
                 train_scenes=None, val_scenes=None, query_count=None,
                 sample_limit=None):
    """Train P1, where full-state records go straight to the decoder."""
    _seed(cfg)
    output = _new_output(output)
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    model = DirectFullStateDecoder(cfg, encoder).to(device)
    updates = int(updates or cfg.get('ladder_direct_updates', 5000))
    query_count = int(query_count or cfg.get('queries_per_state', 8))
    rng = random.Random(cfg.get('seed', 0) + 8711)
    pool = list(_rows(train, train_scenes, sample_limit))
    if not pool:
        raise ValueError('P1 training pool is empty')
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('teacher_lr', 1e-4),
                                  weight_decay=cfg.get('weight_decay', .01))
    model.train()
    log_path = output / 'training.jsonl'
    with log_path.open('w') as stream:
        for step in range(updates):
            scene_index, index, public, labels = rng.choice(pool)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _direct_loss(model, public, labels, index, query_count)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite P1 loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
            optimizer.step()
            stream.write(json.dumps(dict(update=step + 1, scene=public['seed'], index=index,
                                        loss=float(loss.detach()),
                                        **{key: value for key, value in parts.items()
                                           if isinstance(value, (float, int))})) + '\n')
            stream.flush()
    train_report = evaluate_direct(model, train, train_scenes, sample_limit)
    val_report = evaluate_direct(model, val, val_scenes)
    gate = direct_gate(train_report, val_report, cfg,
                       val_gate=0.0 if sample_limit is not None else None,
                       ndcg_gate=0.0 if sample_limit is not None else None)
    gate['scope'] = 'tiny_overfit' if sample_limit is not None else 'full_split'
    if sample_limit is not None:
        gate['authorizes_bottleneck'] = False
    report = dict(status='completed', phase='p1_direct', train=train_report, validation=val_report,
                  updates=updates, query_count=query_count)
    payload = _checkpoint_payload('p1_direct', cfg, model.state_dict(), train, val_report, gate,
                                  decoder_state={k: v.detach().cpu() for k, v in model.state_dict().items()})
    payload.update(ladder_version=LADDER_VERSION, contract=_contract(cfg), train=train_report,
                   query_count=query_count, loss=cfg.get('ladder_loss', 'listwise'))
    torch.save(payload, output / 'p1_direct.pt')
    write_json(output / 'validation.json', report)
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='p1_direct', updates=updates, flow_started=False,
                                            test_accessed=False, gate=gate))
    return report | {'gate': gate}


def _load_payload(path, phase):
    payload = torch.load(path, map_location='cpu')
    if (payload.get('schema_id') != SCHEMA_ID or payload.get('phase') != phase or
            payload.get('reader_contract') != READER_CONTRACT):
        raise ValueError(f'Expected {phase} checkpoint with schema {SCHEMA_ID}')
    return payload


def train_bottleneck(cfg, dataset_dir, direct_checkpoint, output, device, updates=None,
                     train_scenes=None, val_scenes=None, query_count=None,
                     sample_limit=None):
    """Train P2 with P1's candidate pointer frozen to isolate bottleneck loss.

    The latent read path remains trainable: only the shared location encoder,
    pointer projection, and offset are frozen. This lets the bottleneck learn
    to emit a representation that the validated P1 candidate space can decode
    without changing the candidate identity contract.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite existing ladder run: ' + str(output))
    output.mkdir(parents=True, exist_ok=True)
    direct = _load_payload(direct_checkpoint, 'p1_direct')
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    if direct.get('dataset_id') != digest(train.manifest):
        raise GateRejected('P1 checkpoint was made from a different dataset')
    if direct.get('contract') != _contract(cfg):
        raise GateRejected('P1 checkpoint contract does not match P2 config')
    if direct.get('quality_gate', {}).get('authorizes_bottleneck') is not True:
        raise GateRejected('P1 quality gate does not authorize the bottleneck stage')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    # Stage A is deliberately independent of ELF.  The ELF checkpoint is only
    # a Flow-transition asset and must not change the privileged target-space
    # contract or make P2 depend on a language backbone.
    teacher = PrivilegedStateTeacher(cfg, encoder, pretrained=False).to(device)
    decoder_state = direct.get('decoder_state', direct['model'])
    teacher.decoder.load_state_dict(decoder_state, strict=True)
    frozen_pointer = _freeze_pointer_head(teacher.decoder)
    updates = int(updates or cfg.get('ladder_bottleneck_updates', 5000))
    query_count = int(query_count or cfg.get('queries_per_state', 8))
    rng = random.Random(cfg.get('seed', 0) + 8712)
    pool = list(_rows(train, train_scenes, sample_limit))
    if not pool:
        raise ValueError('P2 training pool is empty')
    trainable = [p for p in teacher.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('P2 has no trainable encoder/bottleneck parameters')
    optimizer = torch.optim.AdamW(trainable, lr=cfg.get('teacher_lr', 1e-4),
                                  weight_decay=cfg.get('weight_decay', .01))
    teacher.train()
    teacher.decoder.eval()
    log_path = output / 'training.jsonl'
    with log_path.open('w') as stream:
        for step in range(updates):
            scene_index, index, public, labels = rng.choice(pool)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _bottleneck_loss(teacher, public, labels, index, query_count)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite P2 loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.get('grad_clip', 1.0))
            optimizer.step()
            stream.write(json.dumps(dict(update=step + 1, scene=public['seed'], index=index,
                                        loss=float(loss.detach()),
                                        **{key: value for key, value in parts.items()
                                           if isinstance(value, (float, int))})) + '\n')
            stream.flush()
    train_report = _evaluate_teacher_normal(teacher, train, train_scenes, sample_limit)
    val_report = _evaluate_teacher_normal(teacher, val, val_scenes)
    gate = direct_gate(train_report, val_report, cfg,
                       val_gate=0.0 if sample_limit is not None else None,
                       ndcg_gate=0.0 if sample_limit is not None else None)
    gate['scope'] = 'tiny_overfit' if sample_limit is not None else 'full_split'
    gate['authorizes_p3'] = gate['passed']
    report = dict(status='completed', phase='p2_bottleneck', train=train_report,
                  validation=val_report, updates=updates,
                  pointer_head_frozen=frozen_pointer)
    payload = _checkpoint_payload('p2_bottleneck', cfg, teacher.state_dict(), train, val_report, gate,
                                  decoder_state={k: v.detach().cpu() for k, v in teacher.decoder.state_dict().items()})
    payload.update(ladder_version=LADDER_VERSION, contract=_contract(cfg), train=train_report,
                   query_count=query_count, loss=cfg.get('ladder_loss', 'listwise'))
    torch.save(payload, output / 'p2_bottleneck.pt')
    write_json(output / 'validation.json', report)
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='p2_bottleneck', updates=updates,
                                            flow_started=False, test_accessed=False, gate=gate))
    return report | {'gate': gate}


@torch.no_grad()
def _evaluate_teacher_normal(model, dataset, scene_limit=None, sample_limit=None):
    model.eval()
    rows = []
    for _, index, public, labels in _rows(dataset, scene_limit, sample_limit):
        query, positives, time_value = full_state_query(public, labels, index)
        memory = model.encode_full(public['context'], labels['steps'][index]['world'], time_value,
                                   include_layout=not model.cfg.get('ladder_world_only', True))
        hit, ndcg, order = _score(model.decoder(memory, query)[0], query, positives)
        rows.append(dict(scene=public['seed'], index=index, hit=hit, ndcg=ndcg,
                         predicted=query.candidates[order[0]], positives=positives))
    if not rows:
        raise ValueError('Cannot evaluate an empty split')
    return dict(status='completed', scenes=len(set(r['scene'] for r in rows)), rows=len(rows),
                accuracy=float(np.mean([r['hit'] for r in rows])),
                ndcg=float(np.mean([r['ndcg'] for r in rows])))


@torch.no_grad()
def evaluate_interventions(cfg, dataset_dir, checkpoint, output, device, scene_limit=None,
                           max_pairs=256):
    """P3: verify that a trained latent changes with the privileged world."""
    payload = _load_payload(checkpoint, 'p2_bottleneck')
    dataset_manifest = read_json(Path(dataset_dir) / 'manifest.json')
    if payload.get('dataset_id') != digest(dataset_manifest):
        raise GateRejected('P2 checkpoint was made from a different dataset')
    if payload.get('contract') != _contract(cfg):
        raise GateRejected('P2 checkpoint contract does not match P3 config')
    if payload.get('quality_gate', {}).get('authorizes_p3') is not True:
        raise GateRejected('P2 quality gate has not passed')
    dataset = PrivilegedTrajectories(dataset_dir, 'val')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    model = PrivilegedStateTeacher(cfg, encoder, pretrained=False).to(device)
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    normal, zero, foreign = [], [], []
    grouped = {}
    for scene_index in range(count):
        public, labels, _ = dataset.load(scene_index)
        other_public, other_labels, _ = dataset.load((scene_index + 1) % count)
        for index in range(len(public['steps'])):
            query, positives, time_value = full_state_query(public, labels, index)
            memory = model.encode_full(public['context'], labels['steps'][index]['world'], time_value,
                                       include_layout=not model.cfg.get('ladder_world_only', True))
            other_time = other_labels['steps'][index]['time']
            foreign_memory = model.encode_full(other_public['context'],
                                               other_labels['steps'][index]['world'], other_time,
                                               include_layout=not model.cfg.get('ladder_world_only', True))
            scores = model.decoder(memory, query)[0]
            zero_scores = model.decoder(torch.zeros_like(memory), query)[0]
            foreign_scores = model.decoder(foreign_memory, query)[0]
            normal.append(_score(scores, query, positives)[0])
            zero.append(_score(zero_scores, query, positives)[0])
            foreign.append(_score(foreign_scores, query, positives)[0])
            key = (query.subject, query.candidates)
            grouped.setdefault(key, []).append((set(positives), scores.detach(), query.candidates))
    pair_total = pair_correct = 0
    for values in grouped.values():
        for left in range(len(values)):
            for right in range(left + 1, len(values)):
                if values[left][0] == values[right][0]:
                    continue
                for positives, scores, candidates in (values[left], values[right]):
                    pair_total += 1
                    if candidates[scores.argmax().item()] in positives:
                        pair_correct += 1
                if pair_total >= max_pairs:
                    break
            if pair_total >= max_pairs:
                break
        if pair_total >= max_pairs:
            break
    report = dict(status='completed', scenes=count, rows=len(normal),
                  normal_accuracy=float(np.mean(normal)), zero_accuracy=float(np.mean(zero)),
                  foreign_accuracy=float(np.mean(foreign)),
                  zero_gap=float(np.mean(normal) - np.mean(zero)),
                  foreign_gap=float(np.mean(normal) - np.mean(foreign)),
                  paired_fact_accuracy=(pair_correct / pair_total if pair_total else None),
                  paired_fact_rows=pair_total)
    cfg_checks = {
        'normal': report['normal_accuracy'] >= cfg.get('ladder_val_gate', .95),
        'zero_gap': report['zero_gap'] >= cfg.get('ladder_zero_gap', .20),
        'foreign_gap': report['foreign_gap'] >= cfg.get('ladder_foreign_gap', .05),
        'paired_fact': (report['paired_fact_accuracy'] is not None and
                        report['paired_fact_accuracy'] >= cfg.get('ladder_paired_gate', .95)),
    }
    gate = dict(passed=all(cfg_checks.values()), checks=cfg_checks, authorizes_flow=all(cfg_checks.values()))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'p3_interventions.json', report)
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='p3_interventions', flow_started=False,
                                            test_accessed=False, gate=gate))
    return report | {'gate': gate}


def _device(value):
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Privileged-state P0-P3 ladder; never starts Flow')
    parser.add_argument('--stage', choices=('p0', 'p1', 'p2', 'p3'), required=True)
    parser.add_argument('--split', choices=('train', 'val'), default='val')
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--train-scenes', type=int)
    parser.add_argument('--val-scenes', type=int)
    parser.add_argument('--query-count', type=int)
    parser.add_argument('--sample-limit', type=int)
    args = parser.parse_args(argv)
    cfg = read_json(args.config)
    device = _device(args.device)
    if args.stage == 'p0':
        report = oracle_audit(args.dataset, split=args.split, scene_limit=args.val_scenes)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        write_json(Path(args.output) / 'p0_oracle.json', report)
    elif args.stage == 'p1':
        report = train_direct(cfg, args.dataset, args.output, device, args.updates,
                              args.train_scenes, args.val_scenes, args.query_count,
                              args.sample_limit)
    elif args.stage == 'p2':
        if not args.checkpoint:
            raise SystemExit('--checkpoint is required for p2')
        report = train_bottleneck(cfg, args.dataset, args.checkpoint, args.output, device,
                                  args.updates, args.train_scenes, args.val_scenes, args.query_count,
                                  args.sample_limit)
    else:
        if not args.checkpoint:
            raise SystemExit('--checkpoint is required for p3')
        report = evaluate_interventions(cfg, args.dataset, args.checkpoint, args.output, device,
                                        args.val_scenes)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get('passed', report.get('gate', {}).get('passed', False)) else 2


if __name__ == '__main__':
    raise SystemExit(main())
