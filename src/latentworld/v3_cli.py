"""Bounded v3 commands. GPU work always requires a verified Slurm allocation."""
import argparse
import copy
import gc
from pathlib import Path
import sys
import time

from .common import DATA, ROOT, read_json, write_json


def preflight(cfg, dataset_dir, output, deadline):
    import torch
    from .alignment import alignment_loss, greedy_answer
    from .data import Trajectories
    from .flow_artifacts import build_teacher, student_from_teacher, model_state
    from .flow_model import task_losses
    from .flow_training import amp
    from .glm_teacher import local_tokenizer
    from .v3_data import alignment_examples, supervision
    import random
    device = torch.device('cuda')
    model = build_teacher(cfg, device)
    tokenizer = local_tokenizer(cfg['glm_path'])
    if tokenizer.get_prefix_tokens() != cfg['glm_prefix_ids']:
        raise ValueError('Configured GLM prefix does not match its native tokenizer')
    public, labels, _ = Trajectories(dataset_dir, 'train').load(0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    before = model.adapter.project[0].weight.detach().clone()
    for p in (2, len(public['steps'])):
        optimizer.zero_grad(set_to_none=True)
        events = [s['observation'] for s in public['steps'][:p]]
        with amp(model):
            memory = model(public['context'], events, events[-1]['time'])
            examples, _ = supervision(public, labels, p, random.Random(0))
            losses = task_losses(model.reader, memory, examples)
            aligned = alignment_loss(model, tokenizer, alignment_examples(public['context'], events[-1])[0])
            loss = losses['state'] + losses['history'] + .1 * aligned
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
        for module in (model.adapter, model.bottleneck, model.reader):
            if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()):
                raise RuntimeError('Preflight missing gradients')
        if any(p.grad is not None for p in model.llm.parameters()):
            raise RuntimeError('Frozen GLM was trained')
        optimizer.step()
    query = examples[0][0]
    model.eval()
    with torch.no_grad():
        zero = model.reader(torch.zeros_like(memory), query)
        permuted = model.reader(memory[:, torch.randperm(memory.shape[1], device=device)], query)
        normal = model.reader(memory, query)
        if zero.std(unbiased=False) > 1e-7 or not torch.allclose(permuted, normal, atol=2e-5, rtol=2e-5):
            raise RuntimeError('Memory-only / set invariance contract failed')
        answer = greedy_answer(model, tokenizer, alignment_examples(public['context'], events[-1])[0], max_new_tokens=8, deadline=deadline)
    result = dict(status='running', glm_input_gradient=True, alignment_finite=float(aligned), generated_probe=answer,
                  reader_parameters=sum(p.numel() for p in model.reader.parameters()),
                  teacher_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  native_embedding_rms=float(model.adapter.native_rms), projector_updated=not torch.equal(before, model.adapter.project[0].weight))
    package = dict(format_version=3, phase='teacher', config=cfg, model=model_state(model),
                   target_space_id='preflight-only', quality_gate={'passed': True, 'scope': 'gradient_probe_only'})
    encoder = model.adapter.encoder
    del optimizer, model, memory, loss, losses, aligned
    gc.collect()
    torch.cuda.empty_cache()
    student = student_from_teacher(package, device, encoder=encoder)
    student.train()
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-4)
    from .flow_data import observation_records
    evidence = student.adapter(observation_records(public['steps'][0]['observation']))
    old = torch.zeros_like(student.writer.coordinates)
    target = torch.randn_like(old)
    with amp(student):
        loss, predicted = student.writer.flow_loss(old, evidence, target)
        # Repeated no_grad + differentiable BF16/checkpoint forwards are deliberate.
        loss = loss + student.reader(predicted, query).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
    optimizer.step()
    result.update(status='passed', student_loss=float(loss.detach()),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name())
    write_json(output, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['preflight', 'diagnose', 'align', 'toy', 'teacher', 'student', 'rollout', 'evaluate-teacher', 'stage-matrix'])
    p.add_argument('--config', default=str(ROOT / 'configs/flow_v3.json'))
    p.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    p.add_argument('--output', required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--student-checkpoint')
    p.add_argument('--cache')
    p.add_argument('--old-run')
    p.add_argument('--teacher-metrics')
    p.add_argument('--updates', type=int)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--deadline', type=float)
    args = p.parse_args(argv)
    from .cli import require_allocation, training_deadline
    allocation = require_allocation()
    deadline = training_deadline(allocation, args.deadline)
    import torch
    from .training import seed_all
    from .flow_artifacts import build_teacher, load_teacher_state, read_checkpoint, load_student, student_from_teacher
    from .v3_training import train_v3
    cfg = read_json(args.config)
    seed_all(cfg['seed'])
    if args.command == 'preflight':
        return preflight(cfg, args.dataset, args.output, deadline)
    if args.command == 'diagnose':
        from .v3_diagnostics import diagnose
        return diagnose(args.old_run, args.dataset, args.cache, args.output, deadline)
    if args.command == 'stage-matrix':
        from .v3_diagnostics import stage_matrix
        return stage_matrix(args.student_checkpoint, args.checkpoint, args.dataset, args.cache,
                            args.teacher_metrics, args.output, deadline)
    device = torch.device('cuda')
    if args.command == 'evaluate-teacher':
        from .data import Trajectories
        from .v3_metrics import evaluate_memories, fit_prior
        saved = read_checkpoint(args.checkpoint, 'teacher')
        model = build_teacher(saved['config'], device, pretrained=False)
        load_teacher_state(model, saved['model'])
        return evaluate_memories(model, Trajectories(args.dataset, args.split), args.output,
                                 prior=fit_prior(Trajectories(args.dataset, 'train')), full=True, deadline=deadline)
    if args.command in ('align', 'toy', 'teacher'):
        model = build_teacher(cfg, device)
        if args.checkpoint:
            saved = read_checkpoint(args.checkpoint)
            if saved['config'] != cfg or saved['format_version'] != 3:
                raise ValueError('v3 initialization config mismatch')
            if not saved.get('quality_gate', {}).get('passed'):
                raise ValueError('Previous stage did not pass its quality gate')
            load_teacher_state(model, saved['model'])
        identity = None
    elif args.command == 'student':
        saved = read_checkpoint(args.checkpoint, 'teacher')
        if saved['config'] != cfg or not saved.get('quality_gate', {}).get('passed'):
            raise ValueError('Teacher config or quality gate mismatch')
        model = student_from_teacher(saved, device)
        identity = saved['target_space_id']
    else:
        model, saved = load_student(args.checkpoint, device)
        if saved['config'] != cfg or not saved.get('quality_gate', {}).get('passed'):
            raise ValueError('Student config or quality gate mismatch')
        identity = saved['target_space_id']
    teacher_metrics = read_json(args.teacher_metrics)['summary']['normal'] if args.teacher_metrics else None
    return train_v3(model, args.dataset, args.output, args.command,
                    args.updates or cfg['stage_updates'][args.command], deadline,
                    resume=args.resume, cache_dir=args.cache, target_space_id=identity, teacher_metrics=teacher_metrics)


if __name__ == '__main__':
    result = main()
    if result.get('status') not in ('passed', 'completed'):
        sys.exit(2 if result.get('status') == 'quality_gate_failed' else 3)
