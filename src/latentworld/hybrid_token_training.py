"""Two-stage Teacher and Flow training for the tokenized world state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .belief_data import PrivilegedTrajectories
from .common import DATA, read_json, write_json
from .hybrid_token_flow import TokenConditionalFlow
from .hybrid_tokens import (TokenPrivilegedTeacher, build_token_query_examples,
                            token_location_loss)
from .model import TextEncoder


def token_auxiliary_loss(decoder, h, z, examples, world):
    relation_labels = tuple(decoder.cfg.get('relation_labels', ('under', 'contains')))
    relation_terms, presence_terms = [], []
    for query, _ in examples:
        read = decoder.read(h, z, query)
        objects = [obj for values in world.values() for obj in values
                   if obj['description'] == query.subject]
        relations = {obj['relation'] for obj in objects}
        rel_target = read.new_tensor([[float(label in relations) for label in relation_labels]])
        present_target = read.new_tensor([[float(bool(objects))]])
        relation_terms.append(F.binary_cross_entropy_with_logits(
            decoder.relation_head(read), rel_target))
        presence_terms.append(F.binary_cross_entropy_with_logits(
            decoder.presence_head(read), present_target))
    relation = torch.stack(relation_terms).mean()
    presence = torch.stack(presence_terms).mean()
    return relation + presence, {'relation': float(relation.detach()),
                                 'presence': float(presence.detach())}


def teacher_loss(model, public, labels, index):
    h, z = model.target_for(public, labels, index)
    examples = build_token_query_examples(public, labels, index)
    location, values = token_location_loss(model.decoder, h, z, examples)
    auxiliary, aux_values = token_auxiliary_loss(model.decoder, h, z, examples,
                                                  labels['steps'][index]['world'])
    total = location + model.cfg.get('relation_weight', .1) * auxiliary
    values.update(aux_values)
    values['location'] = float(location.detach())
    return total, values


@torch.no_grad()
def _rows(decoder, h, z, examples):
    result = []
    for query, positives in examples:
        scores = decoder.particle_logits(h, z, query).mean(1)[0]
        order = scores.argsort(descending=True).tolist()
        relevance = torch.tensor([float(c in positives) for c in query.candidates],
                                  device=scores.device)
        hit = float(query.candidates[order[0]] in positives)
        discount = 1. / torch.log2(torch.arange(len(order), device=scores.device,
                                                 dtype=torch.float32) + 2.)
        ideal = float(torch.sort(relevance, descending=True).values @ discount)
        gain = float(relevance[order] @ discount)
        result.append((hit, gain / ideal if ideal else 0.))
    return result


@torch.no_grad()
def evaluate_teacher(model, dataset, scene_limit=None):
    model.eval()
    count = min(len(dataset), scene_limit or len(dataset))
    rows = []
    for scene in range(count):
        public, labels, _ = dataset.load(scene)
        for index in range(len(public['steps'])):
            h, z = model.target_for(public, labels, index)
            rows.extend(_rows(model.decoder, h, z,
                              build_token_query_examples(public, labels, index)))
    return dict(status='completed', scenes=count, rows=len(rows),
                accuracy=float(np.mean([x[0] for x in rows])) if rows else 0.,
                ndcg=float(np.mean([x[1] for x in rows])) if rows else 0.)


@torch.no_grad()
def evaluate_interventions(model, dataset, scene_limit=2):
    """Check that foreign and zero token sets do not behave like normal state."""
    model.eval()
    normal, zero, foreign, normal_scores, foreign_scores = [], [], [], [], []
    scenes = min(len(dataset), scene_limit)
    cached = []
    for scene in range(scenes):
        public, labels, _ = dataset.load(scene)
        for index in range(len(public['steps'])):
            h, z = model.target_for(public, labels, index)
            examples = build_token_query_examples(public, labels, index)
            cached.append((h, z, examples))
    for i, (h, z, examples) in enumerate(cached):
        foreign_z = cached[(i + 1) % len(cached)][1]
        for target, bucket, score_bucket in ((z, normal, normal_scores),
                                              (torch.zeros_like(z), zero, None),
                                              (foreign_z, foreign, foreign_scores)):
            rows = _rows(model.decoder, h, target, examples)
            bucket.extend(x[0] for x in rows)
            if score_bucket is not None:
                score_bucket.extend(model.decoder.logits(h, target, examples[0][0])[0].tolist())
    return dict(normal_accuracy=float(np.mean(normal)) if normal else 0.,
                zero_accuracy=float(np.mean(zero)) if zero else 0.,
                foreign_accuracy=float(np.mean(foreign)) if foreign else 0.,
                normal_foreign_logit_rms=float(np.mean((np.asarray(normal_scores) -
                                                        np.asarray(foreign_scores)) ** 2) ** .5)
                if normal_scores else 0.)


def train_teacher(cfg, dataset_dir, output, device, updates=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite token Teacher output')
    output.mkdir(parents=True, exist_ok=True)
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    model = TokenPrivilegedTeacher(cfg, encoder).to(device)
    updates = int(updates or cfg.get('teacher_updates', 20000))
    rng = random.Random(cfg.get('seed', 0) + 11291)
    pool = [(scene, index) for scene in range(len(train))
            for index in range(len(train.load(scene)[0]['steps']))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('teacher_lr', 1e-4),
                                  weight_decay=cfg.get('weight_decay', .01))
    with (output / 'training.jsonl').open('w') as log:
        model.train()
        for update in range(updates):
            scene, index = rng.choice(pool)
            public, labels, _ = train.load(scene)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = teacher_loss(model, public, labels, index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=update + 1, scene=scene, index=index,
                                      loss=float(loss.detach()), **parts)) + '\n')
    train_report = evaluate_teacher(model, train)
    val_report = evaluate_teacher(model, val)
    interventions = evaluate_interventions(model, val)
    passed = (train_report['accuracy'] >= cfg.get('token_train_gate', .95) and
              val_report['accuracy'] >= cfg.get('token_val_gate', .90) and
              val_report['ndcg'] >= cfg.get('token_ndcg_gate', .90) and
              interventions['normal_accuracy'] > interventions['foreign_accuracy'] +
              cfg.get('token_intervention_margin', .05))
    gate = dict(passed=passed, authorizes_flow=passed,
                checks={'train_accuracy': train_report['accuracy'] >= cfg.get('token_train_gate', .95),
                        'val_accuracy': val_report['accuracy'] >= cfg.get('token_val_gate', .90),
                        'val_ndcg': val_report['ndcg'] >= cfg.get('token_ndcg_gate', .90),
                        'foreign_intervention': interventions['normal_accuracy'] >
                        interventions['foreign_accuracy'] + cfg.get('token_intervention_margin', .05)})
    payload = dict(format_version=6, method='hybrid_query_addressable_tokens',
                   phase='token_teacher', config=cfg,
                   model={k: value.detach().cpu() for k, value in model.state_dict().items()},
                   train=train_report, validation=val_report, interventions=interventions,
                   quality_gate=gate, test_accessed=False, flow_started=False)
    torch.save(payload, output / 'teacher.pt')
    write_json(output / 'validation.json', dict(train=train_report, validation=val_report,
                                                interventions=interventions))
    write_json(output / 'gate.json', gate)
    write_json(output / 'status.json', dict(status='completed' if passed else 'quality_gate_failed',
                                            phase='token_teacher', flow_started=False,
                                            test_accessed=False, gate=gate))
    return payload


def _load_teacher(cfg, checkpoint, device):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get('phase') != 'token_teacher' or not payload.get('quality_gate', {}).get('passed'):
        raise RuntimeError('Token Flow is gated: a passed token Teacher checkpoint is required')
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    teacher = TokenPrivilegedTeacher(cfg, encoder).to(device)
    teacher.load_state_dict(payload['model'], strict=True)
    return teacher.freeze(), payload


def train_flow(cfg, dataset_dir, teacher_checkpoint, output, device, updates=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing to overwrite token Flow output')
    output.mkdir(parents=True, exist_ok=True)
    train = PrivilegedTrajectories(dataset_dir, 'train')
    val = PrivilegedTrajectories(dataset_dir, 'val')
    teacher, teacher_payload = _load_teacher(cfg, teacher_checkpoint, device)
    flow = TokenConditionalFlow(cfg, teacher.history).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    trainable = list(flow.condition_attention.parameters()) + list(flow.velocity.parameters()) + \
        list(flow.h_projection.parameters()) + list(flow.context_projection.parameters()) + \
        list(flow.time_projection.parameters()) + list(flow.norm.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=cfg.get('flow_lr', 1e-5),
                                  weight_decay=cfg.get('weight_decay', .01))
    updates = int(updates or cfg.get('flow_updates', 10000))
    rng = random.Random(cfg.get('seed', 0) + 16127)
    pool = [(scene, index) for scene in range(len(train))
            for index in range(len(train.load(scene)[0]['steps']))]
    with (output / 'training.jsonl').open('w') as log:
        flow.train()
        for update in range(updates):
            scene, index = rng.choice(pool)
            public, labels, _ = train.load(scene)
            with torch.no_grad():
                h, target = teacher.target_for(public, labels, index)
                context = teacher.history.evidence_tokens(public['context'],
                                                           public['steps'][index]['observation'])
                if index:
                    _, old_target = teacher.target_for(public, labels, index - 1)
                    old = old_target[:, None].expand(-1, cfg.get('particles', 4), -1, -1)
                else:
                    old = target.new_zeros(1, cfg.get('particles', 4),
                                           cfg.get('z_tokens', 64), cfg.get('z_dim', 512))
            optimizer.zero_grad(set_to_none=True)
            loss, _ = flow.flow_objective(old, h, context, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg.get('grad_clip', 1.))
            optimizer.step()
            log.write(json.dumps(dict(update=update + 1, scene=scene, index=index,
                                      loss=float(loss.detach()))) + '\n')
    payload = dict(format_version=6, method='hybrid_query_addressable_tokens', phase='token_flow',
                   config=cfg, teacher_checkpoint=str(Path(teacher_checkpoint).resolve()),
                   teacher_gate=teacher_payload.get('quality_gate', {}),
                   flow={k: value.detach().cpu() for k, value in flow.state_dict().items()},
                   test_accessed=False, flow_started=True)
    torch.save(payload, output / 'flow.pt')
    write_json(output / 'status.json', dict(status='completed', phase='token_flow',
                                            flow_started=True, test_accessed=False,
                                            teacher_checkpoint=str(Path(teacher_checkpoint).resolve())))
    return payload


def _device(value):
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Query-addressable token world training')
    parser.add_argument('--phase', choices=('teacher', 'flow'), default='teacher')
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/hybrid_token_v2_200'))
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
    else:
        if not args.teacher_checkpoint:
            parser.error('--teacher-checkpoint is required for --phase flow')
        result = train_flow(cfg, args.dataset, args.teacher_checkpoint, args.output, device,
                            args.updates)
    return 0 if result.get('quality_gate', {}).get('passed', True) else 2


if __name__ == '__main__':
    raise SystemExit(main())
