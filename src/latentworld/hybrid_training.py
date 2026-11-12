"""Teacher-only and Flow stages for the hybrid continuous world state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from .belief_data import PrivilegedTrajectories
from .common import DATA, read_json, write_json
from .hybrid_flow import HybridConditionalFlow, HybridWorldModel
from .hybrid_world import (HybridPrivilegedTeacher, build_query_examples,
                           hybrid_location_loss)
from .model import TextEncoder


def teacher_example_loss(model, public, labels, index):
    h, z = model.target_for(public, labels, index)
    examples = build_query_examples(public, labels, index)
    location, parts = hybrid_location_loss(model.decoder, h, z, examples)
    auxiliary, aux_parts = hybrid_auxiliary_loss(model.decoder, h, z, examples,
                                                  labels['steps'][index]['world'])
    total = location + model.cfg.get('relation_weight', 0.1) * auxiliary
    parts.update(aux_parts)
    parts['location'] = float(location.detach())
    return total, parts


def hybrid_auxiliary_loss(decoder, h, z, examples, world):
    """Task-sufficient relation/presence supervision for the latent target."""
    relation_labels = tuple(decoder.cfg.get('relation_labels', ('under', 'contains')))
    relation_terms, presence_terms = [], []
    for query, _ in examples:
        read = decoder._read(h, z, query)
        objects = [obj for values in world.values() for obj in values
                   if obj['description'] == query.subject]
        observed_relations = {obj['relation'] for obj in objects}
        relation_target = read.new_tensor([[float(label in observed_relations)
                                             for label in relation_labels]])
        presence_target = read.new_tensor([[float(bool(objects))]])
        relation_terms.append(torch.nn.functional.binary_cross_entropy_with_logits(
            decoder.relation_head(read), relation_target))
        presence_terms.append(torch.nn.functional.binary_cross_entropy_with_logits(
            decoder.presence_head(read), presence_target))
    relation = torch.stack(relation_terms).mean() if relation_terms else h.sum() * 0.
    presence = torch.stack(presence_terms).mean() if presence_terms else h.sum() * 0.
    return relation + presence, {
        'relation': float(relation.detach()), 'presence': float(presence.detach())}


@torch.no_grad()
def evaluate_teacher(model, dataset, scene_limit=None):
    model.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    rows = []
    for scene in range(count):
        public, labels, _ = dataset.load(scene)
        for index in range(len(public['steps'])):
            h, z = model.target_for(public, labels, index)
            query, positives = build_query_examples(public, labels, index)[0]
            logits = model.decoder.logits(h, z, query)[0]
            order = logits.argsort(descending=True).tolist()
            hit = float(query.candidates[order[0]] in positives)
            relevance = torch.tensor([float(c in positives) for c in query.candidates])
            discount = 1. / torch.log2(torch.arange(len(order), dtype=torch.float32) + 2.)
            ideal = float(torch.sort(relevance, descending=True).values @ discount)
            gain = float(relevance[order] @ discount)
            rows.append(dict(scene=public['seed'], index=index, hit=hit,
                             ndcg=gain / ideal if ideal else 0.))
    accuracy = float(np.mean([r['hit'] for r in rows])) if rows else 0.
    return dict(status='completed', rows=len(rows), scenes=count, accuracy=accuracy,
                ndcg=float(np.mean([r['ndcg'] for r in rows])) if rows else 0.)


@torch.no_grad()
def _rank_report(decoder, h, z, examples):
    """Evaluate a set of query/candidate answers, marginalising particles."""
    rows = []
    for query, positives in examples:
        logits = decoder.particle_logits(h, z, query).mean(1)[0]
        order = logits.argsort(descending=True).tolist()
        relevance = torch.tensor([float(c in positives) for c in query.candidates],
                                 device=logits.device)
        hit = float(query.candidates[order[0]] in positives)
        discount = 1. / torch.log2(torch.arange(len(order), device=logits.device,
                                                 dtype=torch.float32) + 2.)
        ideal = float(torch.sort(relevance, descending=True).values @ discount)
        gain = float(relevance[order] @ discount)
        rows.append((hit, gain / ideal if ideal else 0.))
    return rows


@torch.no_grad()
def evaluate_flow(flow, teacher, dataset, scene_limit=None, ode_steps=None):
    """Evaluate one-step generated z against the frozen Teacher decoder."""
    flow.eval()
    teacher.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    rows = []
    for scene in range(count):
        public, labels, _ = dataset.load(scene)
        for index in range(len(public['steps'])):
            h, target = teacher.target_for(public, labels, index)
            observation = public['steps'][index]['observation']
            evidence = teacher.history.evidence_embedding(public['context'], observation)
            if index:
                _, old_target = teacher.target_for(public, labels, index - 1)
                old = old_target[:, None, :].expand(-1, flow.cfg.get('particles', 4), -1)
            else:
                old = target.new_zeros(target.shape[0], flow.cfg.get('particles', 4),
                                       target.shape[-1])
            generated = flow.sample(old, h, evidence, steps=ode_steps)
            examples = build_query_examples(public, labels, index)
            rows.extend(_rank_report(teacher.decoder, h, generated, examples))
    accuracy = float(np.mean([x[0] for x in rows])) if rows else 0.
    ndcg = float(np.mean([x[1] for x in rows])) if rows else 0.
    return dict(status='completed', rows=len(rows), scenes=count, accuracy=accuracy, ndcg=ndcg,
                ode_steps=int(ode_steps or flow.cfg.get('flow_ode_steps', 8)))


def train_teacher(cfg, dataset_dir, output, device, updates=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite hybrid Teacher output')
    output.mkdir(parents=True, exist_ok=True)
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    model = HybridPrivilegedTeacher(cfg, encoder).to(device)
    updates = int(updates or cfg.get('teacher_updates', 5000))
    rng = random.Random(cfg.get('seed', 0) + 8117)
    pool = [(s, i) for s in range(len(train)) for i in range(len(train.load(s)[0]['steps']))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('teacher_lr', 1e-4),
                                  weight_decay=cfg.get('weight_decay', .01))
    with (output / 'training.jsonl').open('w') as log:
        model.train()
        for step in range(updates):
            scene, index = rng.choice(pool)
            public, labels, _ = train.load(scene)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = teacher_example_loss(model, public, labels, index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=step + 1, scene=scene, index=index,
                                      loss=float(loss.detach()), **parts)) + '\n')
    train_report = evaluate_teacher(model, train)
    val_report = evaluate_teacher(model, val)
    passed = (train_report['accuracy'] >= cfg.get('hybrid_train_gate', .95) and
              val_report['accuracy'] >= cfg.get('hybrid_val_gate', .90) and
              val_report['ndcg'] >= cfg.get('hybrid_ndcg_gate', .90))
    gate = dict(passed=passed,
                checks={'train_accuracy': train_report['accuracy'] >= cfg.get('hybrid_train_gate', .95),
                        'val_accuracy': val_report['accuracy'] >= cfg.get('hybrid_val_gate', .90),
                        'val_ndcg': val_report['ndcg'] >= cfg.get('hybrid_ndcg_gate', .90)},
                authorizes_flow=passed)
    payload = dict(format_version=5, method='hybrid_continuous_belief', phase='hybrid_teacher',
                   config=cfg, model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   train=train_report, validation=val_report, quality_gate=gate,
                   test_accessed=False, flow_started=False)
    torch.save(payload, output / 'teacher.pt')
    write_json(output / 'validation.json', dict(train=train_report, validation=val_report))
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='hybrid_teacher', flow_started=False,
                                            test_accessed=False, gate=gate))
    return payload


def _load_teacher_checkpoint(cfg, dataset_dir, checkpoint, device):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    gate = payload.get('quality_gate', {})
    if payload.get('phase') != 'hybrid_teacher' or not gate.get('passed', False):
        raise RuntimeError('Flow is gated: a passed hybrid Teacher checkpoint is required')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    teacher = HybridPrivilegedTeacher(cfg, encoder).to(device)
    teacher.load_state_dict(payload['model'], strict=True)
    teacher.freeze_target()
    return teacher, payload


def _flow_example(model, teacher, public, labels, index):
    """Build one causal CFM example: previous target -> current full-state target."""
    h, target = teacher.target_for(public, labels, index)
    observation = public['steps'][index]['observation']
    evidence = teacher.history.evidence_embedding(public['context'], observation)
    particles = int(model.cfg.get('particles', 4))
    if index:
        _, old_target = teacher.target_for(public, labels, index - 1)
        old = old_target[:, None, :].expand(-1, particles, -1).detach()
    else:
        old = target.new_zeros(target.shape[0], particles, target.shape[-1])
    return old, h.detach(), evidence.detach(), target.detach()


def train_flow(cfg, dataset_dir, teacher_checkpoint, output, device, updates=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite hybrid Flow output')
    output.mkdir(parents=True, exist_ok=True)
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    teacher, teacher_payload = _load_teacher_checkpoint(cfg, dataset_dir, teacher_checkpoint, device)
    flow = HybridConditionalFlow(cfg, teacher.history, None).to(device)
    # The target encoder, history encoder, and decoder define the coordinate
    # system.  Only the conditional vector field is optimized in this stage.
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    for parameter in flow.history.parameters():
        parameter.requires_grad_(False)
    trainable = [parameter for parameter in flow.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError('Hybrid Flow has no trainable parameters')
    optimizer = torch.optim.AdamW(trainable, lr=cfg.get('flow_lr', 1e-5),
                                  weight_decay=cfg.get('weight_decay', .01))
    updates = int(updates or cfg.get('flow_updates', 5000))
    rng = random.Random(cfg.get('seed', 0) + 9233)
    pool = [(s, i) for s in range(len(train)) for i in range(len(train.load(s)[0]['steps']))]
    with (output / 'training.jsonl').open('w') as log:
        flow.train()
        for step in range(updates):
            scene, index = rng.choice(pool)
            public, labels, _ = train.load(scene)
            old, h, evidence, target = _flow_example(flow, teacher, public, labels, index)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = flow.flow_objective(old, h, evidence, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.get('grad_clip', 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=step + 1, scene=scene, index=index,
                                      loss=float(loss.detach()))) + '\n')
    train_report = evaluate_flow(flow, teacher, train)
    val_report = evaluate_flow(flow, teacher, val)
    gate = dict(passed=(val_report['accuracy'] >= cfg.get('hybrid_flow_val_gate', .90) and
                        val_report['ndcg'] >= cfg.get('hybrid_flow_ndcg_gate', .90)),
                checks={'val_accuracy': val_report['accuracy'] >= cfg.get('hybrid_flow_val_gate', .90),
                        'val_ndcg': val_report['ndcg'] >= cfg.get('hybrid_flow_ndcg_gate', .90)},
                teacher_checkpoint=str(Path(teacher_checkpoint).resolve()))
    payload = dict(format_version=5, method='hybrid_continuous_belief', phase='hybrid_flow',
                   config=cfg, teacher_checkpoint=str(Path(teacher_checkpoint).resolve()),
                   teacher_gate=teacher_payload.get('quality_gate', {}),
                   flow={k: v.detach().cpu() for k, v in flow.state_dict().items()},
                   train=train_report, validation=val_report, quality_gate=gate,
                   test_accessed=False, flow_started=True)
    torch.save(payload, output / 'flow.pt')
    write_json(output / 'validation.json', dict(train=train_report, validation=val_report))
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if gate['passed'] else 'quality_gate_failed',
                                            phase='hybrid_flow', flow_started=True,
                                            test_accessed=False, gate=gate))
    return payload


def _device(value):
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Hybrid world-state training')
    parser.add_argument('--phase', choices=('teacher', 'flow'), default='teacher')
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--teacher-checkpoint')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--updates', type=int)
    args = parser.parse_args(argv)
    cfg = read_json(args.config)
    device = _device(args.device)
    if args.phase == 'teacher':
        result = train_teacher(cfg, args.dataset, args.output, device, args.updates)
        return 0 if result['quality_gate']['passed'] else 2
    if not args.teacher_checkpoint:
        parser.error('--teacher-checkpoint is required for --phase flow')
    result = train_flow(cfg, args.dataset, args.teacher_checkpoint, args.output, device, args.updates)
    return 0 if result['quality_gate']['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
