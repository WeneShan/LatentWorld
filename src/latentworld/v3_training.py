"""Task-selected v3 checkpoints, explicit quality gates, bounded stage training."""
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .alignment import alignment_loss, answer_score, greedy_answer
from .common import digest, write_json
from .data import Trajectories
from .flow_artifacts import (asset_identity, atomic_save, load_teacher_state, model_state,
                             read_checkpoint, restore_rng, rng_state, source_manifest, state_id)
from .flow_data import layout_records, observation_records
from .flow_model import task_losses
from .flow_training import TargetCache, amp, optimizer_for, weighted
from .glm_teacher import local_tokenizer
from .v3_data import PrefixSampler, alignment_examples, balanced_history, supervision
from .v3_metrics import (check_deadline, counterfactual_check, counterfactual_examples, evaluate_memories,
                         fit_prior, student_gate, teacher_gate)


class LoadedTrajectories(Trajectories):
    """Small public/label JSONs stay in CPU RAM; never cache GLM graphs."""
    def __init__(self, directory, split, limit=None):
        super().__init__(directory, split)
        if limit:
            self.entries = self.entries[:limit]
        self.loaded = {}

    def load(self, index, with_graph=False):
        if with_graph:
            return super().load(index, True)
        if index not in self.loaded:
            self.loaded[index] = super().load(index)
        return self.loaded[index]


@torch.no_grad()
def validate_alignment(model, tokenizer, dataset, deadline=None):
    was_training = model.training
    model.eval()
    rows = []
    try:
        for i in range(len(dataset)):
            public, _, _ = dataset.load(i)
            # Fixed, public validation event independent of training updates.
            index = (i * 17 + 13) % len(public['steps'])
            for example in alignment_examples(public['context'], public['steps'][index]['observation']):
                check_deadline(deadline)
                answer = greedy_answer(model, tokenizer, example, deadline=deadline)
                rows.append(dict(scene=public['seed'], kind=example['kind'], answer=example['answer'],
                                 predicted=answer, score=answer_score(example['kind'], answer, example['answer'])))
    finally:
        model.train(was_training)
    scores = {kind: sum(r['score'] for r in rows if r['kind'] == kind) / sum(r['kind'] == kind for r in rows)
              for kind in ('location', 'time', 'objects', 'relations')}
    checks = {key: score >= (.8 if key == 'objects' else .9) for key, score in scores.items()}
    return dict(scores=scores, rows=rows, quality=sum(scores.values()) / 4,
                gate={'passed': all(checks.values()), 'checks': checks})


def train_v3(model, dataset_dir, output, phase, updates, deadline, *, resume=False,
             cache_dir=None, target_space_id=None, teacher_metrics=None):
    if phase not in ('align', 'toy', 'teacher', 'student', 'rollout') or model.cfg['format_version'] != 3:
        raise ValueError('v3 training phase/config mismatch')
    if model.cfg.get('teacher_input') == 'native_text':
        raise ValueError('Use latentworld.teacher_pilot for native-text Teacher-only training')
    cfg, output = model.cfg, Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    teacher_phase = phase in ('align', 'toy', 'teacher')
    device = next(model.parameters()).device
    train = LoadedTrajectories(dataset_dir, 'train', 10 if phase == 'toy' else None)
    val = LoadedTrajectories(dataset_dir, 'val')
    prior = fit_prior(train)
    tokenizer = local_tokenizer(cfg['glm_path']) if teacher_phase else None
    if phase == 'align':
        model.requires_grad_(False)
        model.adapter.requires_grad_(True)
    elif teacher_phase:
        model.adapter.requires_grad_(True)
        model.bottleneck.requires_grad_(True)
        model.reader.requires_grad_(True)
    optimizer = optimizer_for(model)
    sampler = PrefixSampler([len(train.load(i)[0]['steps']) for i in range(len(train))], cfg['seed'])
    cache = TargetCache(cache_dir, train, target_space_id) if not teacher_phase else None
    val_cache = TargetCache(cache_dir, val, target_space_id) if not teacher_phase else None
    if cache is not None and cache.manifest['format_version'] != 3:
        raise ValueError('v3 cannot use a v2 target cache')
    rng = random.Random(cfg['seed'] + 421)
    completed, best_quality, stale, last_improvement = 0, -1., 0, -1.
    position, memory, pending, validation = {'scene': 0, 'prefix': 0}, None, False, None
    provenance = dict(dataset_id=digest(train.manifest), asset_identity=asset_identity(), sources=source_manifest())
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', phase)
        if saved['format_version'] != 3 or saved['config'] != cfg or saved['dataset_id'] != provenance['dataset_id']:
            raise ValueError('v3 resume config/dataset/version mismatch')
        if not teacher_phase and saved['target_space_id'] != target_space_id:
            raise ValueError('v3 resume target space mismatch')
        (load_teacher_state(model, saved['model']) if teacher_phase else model.load_state_dict(saved['model']))
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rng.setstate(saved['supervision_rng'])
        restore_rng(saved['rng'])
        completed, best_quality = saved['updates'], saved['best_quality']
        stale, last_improvement = saved['stale'], saved['last_improvement']
        position, memory, pending = saved['position'], saved['memory'], saved['pending_validation']
        if memory is not None:
            memory = memory.to(device)
        validation = saved['validation']
    write_json(output / 'run.json', dict(phase=phase, config=cfg, **provenance))
    # A legal companion pool supplies missing history types at early prefixes.
    # Its own memory is recomputed; labels are never attached to another prefix.
    companions = []
    if phase in ('teacher', 'toy'):
        for i in range(len(train)):
            public, _, _ = train.load(i)
            for p in (len(public['steps']) // 2, len(public['steps'])):
                examples, _ = balanced_history(public, p, random.Random(0))
                if len(examples) == 6:
                    companions.append((i, p))
    model.train()
    began, status, metrics, gate = time.time(), 'running', {}, None
    selection_started = False
    # Reserve 20% of the stage for final full validation and durable checkpoints.
    training_end = began + .8 * max(0, deadline - began)

    def save(best=False):
        state = model_state(model)
        identity = state_id(state, {'config': cfg, 'assets': provenance['asset_identity']}) if teacher_phase else target_space_id
        payload = dict(format_version=3, phase=phase, config=cfg, model=state, target_space_id=identity,
                       optimizer=optimizer.state_dict(), updates=completed, sampler=sampler.state_dict(),
                       supervision_rng=rng.getstate(), rng=rng_state(device), best_quality=best_quality,
                       stale=stale, last_improvement=last_improvement, position=position.copy(),
                       memory=memory.detach().cpu() if memory is not None else None,
                       pending_validation=pending, validation=validation, **provenance)
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), payload)

    def validate_now():
        nonlocal validation, pending, best_quality, stale, last_improvement
        pending = True
        if phase == 'align':
            validation = validate_alignment(model, tokenizer, val, deadline)
            score = validation['quality']
        else:
            validation = evaluate_memories(model, train if phase == 'toy' else val, source='teacher' if teacher_phase else ('ode' if phase == 'student' else 'rollout'),
                target_cache=val_cache, prior=prior, full=phase == 'rollout', deadline=deadline)
            if validation['status'] != 'completed':
                raise TimeoutError('Incomplete validation cannot select a checkpoint')
            score = validation['summary']['normal']['quality']
            if score is None:
                raise ValueError('Balanced validation bank lacks a required history stratum')
        pending = False
        if score > best_quality:
            best_quality = score
            save(best=True)
        if completed >= 2000:
            if score >= last_improvement + .005:
                last_improvement, stale = score, 0
            else:
                stale += 1
        write_json(output / f'validation_{completed:06d}.json', validation)
        return score

    try:
        if phase == 'toy' and not resume:
            probe = evaluate_memories(model, train, output / 'toy_before.json', source='teacher',
                                      prior=prior, full=False, deadline=deadline)
            if probe['status'] != 'completed':
                raise TimeoutError('Initial toy task probe did not finish')
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            if pending:
                validate_now()
            while completed < updates and time.time() < training_end:
                optimizer.zero_grad(set_to_none=True)
                availability = {}
                if phase == 'rollout':
                    i, p = position['scene'] % len(train), position['prefix']
                else:
                    i, p = sampler.next()
                public, labels, _ = train.load(i)
                with amp(model):
                    if phase == 'align':
                        example = alignment_examples(public['context'], public['steps'][max(0, p - 1)]['observation'])[completed % 4]
                        losses = {'alignment': alignment_loss(model, tokenizer, example)}
                        loss = losses['alignment']
                    elif teacher_phase:
                        if phase == 'toy' and completed % 2 == 0:
                            context, events, query, positives = list(counterfactual_examples(public))[completed // 2 % 2]
                            latent = model(context, events, 1)
                            examples = [(query, positives)]
                        else:
                            events = [s['observation'] for s in public['steps'][:p]]
                            latent = model(public['context'], events, events[-1]['time'] if events else 0)
                            examples, availability = supervision(public, labels, p, rng)
                        losses = task_losses(model.reader, latent, examples)
                        losses.pop('kd')
                        missing = set(('last_seen', 'observed_at', 'observed_location_changed')) - {q.kind for q, _ in examples}
                        if missing and companions and phase == 'teacher':
                            ci, cp = rng.choice(companions)
                            companion, _, _ = train.load(ci)
                            c_events = [s['observation'] for s in companion['steps'][:cp]]
                            c_memory = model(companion['context'], c_events, c_events[-1]['time'])
                            c_examples, _ = balanced_history(companion, cp, rng)
                            extra = task_losses(model.reader, c_memory, [(q, y) for q, y in c_examples if q.kind in missing])
                            losses['history'] = (losses['history'] + extra['history']) / 2
                        loss = weighted(losses, cfg)
                        if completed % 4 == 0:
                            example = alignment_examples(public['context'], public['steps'][max(0, p - 1)]['observation'])[rng.randrange(4)]
                            losses['alignment'] = alignment_loss(model, tokenizer, example)
                            loss = loss + .1 * losses['alignment']
                    elif phase == 'student':
                        targets = cache.load(i, public, device)
                        old = targets[p - 1:p] if p else torch.zeros_like(targets[:1])
                        records = observation_records(public['steps'][p - 1]['observation']) if p else layout_records(public['context'])
                        flow, latent = model.writer.flow_loss(old, model.adapter(records), targets[p:p + 1], initialize=p == 0)
                        examples, availability = supervision(public, labels, p, rng)
                        losses = task_losses(model.reader, latent, examples, targets[p:p + 1])
                        losses['flow'] = flow
                        loss = weighted(losses, cfg)
                    else:
                        targets = cache.load(i, public, device)
                        terms = []
                        if p == 0:
                            memory = model.reset(public['context'])
                            examples, _ = supervision(public, labels, 0, rng)
                            item_losses = task_losses(model.reader, memory, examples)
                            item_losses.pop('kd')
                            item_losses['rollout'] = F.mse_loss(memory, targets[:1])
                            terms.append(item_losses)
                        end = min(p + cfg['unroll'], len(public['steps']))
                        for t in range(p, end):
                            memory = model.write(memory, public['steps'][t]['observation'])
                            examples, availability = supervision(public, labels, t + 1, rng)
                            item_losses = task_losses(model.reader, memory, examples)
                            item_losses.pop('kd')
                            item_losses['rollout'] = F.mse_loss(memory, targets[t + 1:t + 2])
                            terms.append(item_losses)
                        losses = {key: torch.stack([v[key] for v in terms]).mean() for key in terms[0]}
                        loss = weighted(losses, cfg)
                        position = {'scene': position['scene'] + int(end == len(public['steps'])),
                                    'prefix': 0 if end == len(public['steps']) else end}
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite v3 loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['grad_clip'], error_if_nonfinite=True)
                if teacher_phase and any(p.grad is not None for p in model.llm.parameters()):
                    raise RuntimeError('Frozen GLM received gradients')
                optimizer.step()
                if memory is not None:
                    memory = memory.detach() if position['prefix'] else None
                completed += 1
                metrics = dict(update=completed, total=float(loss.detach()), grad_norm=float(norm),
                               seconds=time.time() - began, scene=i, prefix=p, availability=availability,
                               **{k: float(v.detach()) for k, v in losses.items()})
                frequency = 250 if phase == 'align' else cfg.get('validation_every', 500)
                if completed % frequency == 0 or completed == updates:
                    metrics['validation_quality'] = validate_now()
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                if completed % 25 == 0:
                    save()
                    print('V3', phase, completed, metrics['total'], flush=True)
                write_json(output / 'status.json', dict(status='running', phase=phase, updates=completed, metrics=metrics))
                if phase == 'align' and validation and validation['gate']['passed']:
                    break
                if stale >= 3:
                    break
            save()
            if not (output / 'best.pt').exists():
                validate_now()
            # Persist the optimizer-matched latest state before temporarily
            # loading the selected checkpoint for the final full evaluation.
            save()
            selection_started = True
            selected = read_checkpoint(output / 'best.pt', phase)
            (load_teacher_state(model, selected['model']) if teacher_phase else model.load_state_dict(selected['model']))
            model.eval()
            if phase == 'align':
                validation = selected['validation']
                gate = validation['gate']
            else:
                evaluation_data = train if phase == 'toy' else val
                validation = evaluate_memories(model, evaluation_data, output / 'selected_validation.json', source='teacher' if teacher_phase else ('ode' if phase == 'student' else 'rollout'),
                    target_cache=val_cache, prior=prior, full=True, perturb=teacher_phase, deadline=deadline)
                if validation['status'] != 'completed':
                    raise TimeoutError('Final full validation did not finish')
                if teacher_phase:
                    controlled = counterfactual_check(model, train if phase == 'toy' else val, deadline=deadline)
                    write_json(output / 'counterfactual.json', controlled)
                    if phase == 'toy':
                        normal, other = validation['summary']['normal'], validation['summary']['other_scene']
                        from .common import read_json
                        before = read_json(output / 'toy_before.json')['summary']['normal']['quality']
                        after_report = evaluate_memories(model, train, output / 'toy_after.json', source='teacher',
                                                         prior=prior, full=False, deadline=deadline)
                        if after_report['status'] != 'completed':
                            raise TimeoutError('Final toy task probe did not finish')
                        after = after_report['summary']['normal']['quality']
                        checks = dict(controlled=controlled['accuracy'] >= .95,
                                      finite_gradient=metrics.get('grad_norm', 0) > 0,
                                      improving_tasks=before is not None and after is not None and after > before,
                                      memory_dependence=(normal['macro_known'] or 0) > (other['macro_known'] or 0))
                        gate = dict(passed=all(checks.values()), checks=checks)
                    else:
                        gate = teacher_gate(validation, controlled['accuracy'])
                elif phase == 'student':
                    gate = student_gate(teacher_metrics, validation['summary']['normal'])
                else:
                    gate = {'passed': True, 'checks': {'full_rollout_validation_completed': True}}
            status = 'completed' if gate['passed'] else 'quality_gate_failed'
            write_json(output / 'gate.json', gate)
            # Selected Teacher is frozen only after its gate passes. Mark that
            # exact artifact so a cache/Student cannot silently bypass the gate.
            selected['quality_gate'] = gate
            selected['final_validation'] = {k: v for k, v in validation.items() if k != 'rows'}
            atomic_save(output / 'best.pt', selected)
    except TimeoutError as exc:
        status = 'time_limit'
        if not selection_started:
            save()
        write_json(output / 'failure.json', {'error': str(exc)})
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', {'error': str(exc)})
        raise
    finally:
        result = dict(status=status, phase=phase, updates=completed, best_quality=best_quality,
                      pending_validation=pending, gate=gate, seconds=time.time() - began, metrics=metrics)
        write_json(output / 'status.json', result)
    return result
