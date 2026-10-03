"""Native-text Teacher-only experiment. This entry point never launches Flow/SGM."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import re
import subprocess
import tarfile
import time

import torch

from .alignment import answer_score
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import (asset_identity, atomic_save, build_teacher, load_teacher_state, model_state,
                             read_checkpoint, restore_rng, rng_state, source_manifest, state_id)
from .flow_model import task_losses
from .flow_training import amp, optimizer_for, weighted
from .native_teacher import SERIALIZER_VERSION, native_answer
from .teacher_gates import pilot_gate, memory_gate
from .training import seed_all
from .v3_data import PrefixSampler, alignment_examples, balanced_history, supervision
from .v3_metrics import (check_deadline, counterfactual_check, counterfactual_examples,
                         evaluate_memories, fit_prior)
from .v3_pipeline import elapsed_job, remaining_budget
from .v3_training import LoadedTrajectories


def initialize(run, cfg, dataset, parent_run):
    if cfg.get('teacher_input') != 'native_text' or cfg.get('serializer_version') != SERIALIZER_VERSION:
        raise ValueError('This pilot requires native text and the pinned serializer')
    if not 2 <= cfg['train_scenes'] <= 20 or not 2 <= cfg['validation_scenes'] <= 20:
        raise ValueError('Teacher pilot must use a small, explicit scene subset')
    run, parent_run = Path(run).resolve(), Path(parent_run).resolve()
    budget = read_json(parent_run / 'budget.json')
    # The old allocation ledger, not a fresh 24-hour allowance, is inherited.
    jobs = list(dict.fromkeys(budget['jobs']))
    charged = sum(elapsed_job(job) for job in jobs)
    if cfg['pilot_wall_hours'] * 3600 > remaining_budget(budget['limit_gpu_hours'], charged):
        raise ValueError('Pilot walltime would exceed the remaining approved GPU budget')
    run.mkdir(parents=True, exist_ok=False)
    train = LoadedTrajectories(dataset, 'train', cfg['train_scenes'])
    val = LoadedTrajectories(dataset, 'val', cfg['validation_scenes'])
    if len(train) != cfg['train_scenes'] or len(val) != cfg['validation_scenes']:
        raise ValueError('Dataset has fewer scenes than the requested pilot')
    spec = dict(config=cfg, dataset=str(Path(dataset).resolve()), dataset_id=digest(train.manifest),
                train_entries=train.entries, validation_entries=val.entries, sources=source_manifest(),
                parent_run=str(parent_run), created=datetime.now().isoformat(),
                training_scope='teacher_only', followup_flow=False, inherited_jobs=jobs,
                code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write_json(run / 'run.json', spec)
    write_json(run / 'config.json', cfg)
    write_json(run / 'budget.json', dict(limit_gpu_hours=budget['limit_gpu_hours'], jobs=jobs,
               charged_prior_gpu_seconds=charged, remaining_gpu_seconds=remaining_budget(budget['limit_gpu_hours'], charged)))
    with tarfile.open(run / 'source_snapshot.tar.gz', 'w:gz') as archive:
        for name in sorted(spec['sources']):
            archive.add(ROOT / name, arcname=name)
    (run / 'slurm').mkdir()
    return {'status': 'initialized', 'run': str(run)}


def set_gate_scope(gate):
    # A small subset cannot authorize production distillation, even if it fits.
    return dict(gate, scope='teacher_only_pilot', authorizes_flow=False)


def preflight(model, train, val, output, deadline):
    """Native token lengths, real GLM gradients, and direct fact read sanity."""
    lengths = []
    for split, data in [('train', train), ('val', val)]:
        for i in range(len(data)):
            public, _, _ = data.load(i)
            events = [s['observation'] for s in public['steps']]
            ids = model.encode_history(public['context'], events, events[-1]['time'])
            lengths.append({'split': split, 'scene': public['seed'], 'tokens': len(ids)})
    longest_training_index = max(range(len(train)), key=lambda i: lengths[i]['tokens'])
    public, labels, _ = train.load(longest_training_index)
    events = [s['observation'] for s in public['steps']]
    model.train()
    with amp(model):
        memory = model(public['context'], events, events[-1]['time'])
        examples, _ = supervision(public, labels, len(events), random.Random(0))
        loss = weighted(task_losses(model.reader, memory, examples), model.cfg)
    loss.backward()
    checks = dict(native_prefix_ids=model.tokenizer.get_prefix_tokens() == model.cfg['glm_prefix_ids'],
                  finite_loss=bool(torch.isfinite(loss)), memory_fp32=memory.dtype == torch.float32,
                  frozen_glm=all(not p.requires_grad and p.grad is None for p in model.llm.parameters()))
    for name in ('bottleneck', 'reader'):
        params = list(getattr(model, name).parameters())
        checks[name + '_gradient'] = (any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
                                      and all(p.grad is None or torch.isfinite(p.grad).all() for p in params))
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        q = examples[0][0]
        normal = model.reader(memory, q)
        zero = model.reader(torch.zeros_like(memory), q)
        permuted = model.reader(memory.flip(1), q)
        checks['zero_candidate_constant'] = bool(zero.std(unbiased=False) < 1e-7)
        checks['slot_permutation_invariant'] = bool(torch.allclose(normal, permuted, atol=2e-5, rtol=2e-5))
    result = dict(status='passed' if all(checks.values()) else 'failed',
                  checks={k: bool(v) for k, v in checks.items()}, native_lengths=lengths,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if model.device.type == 'cuda' else None)
    if model.device.type == 'cuda':
        result['gpu'] = dict(name=torch.cuda.get_device_name(), visible_count=torch.cuda.device_count(),
                            total_bytes=torch.cuda.get_device_properties(model.device).total_memory)
    write_json(output / 'preflight.json', result)
    if result['status'] != 'passed':
        raise RuntimeError('Native Teacher preflight failed')
    print('NATIVE_PREFLIGHT', json.dumps(result), flush=True)
    # These language answers are diagnostic, not the structured Reader task.
    # Native text has no learned alignment stage to bypass. Gate B/C still apply.
    rows = []
    for i in range(len(val)):
        public, _, _ = val.load(i)
        event = public['steps'][(i * 17 + 13) % len(public['steps'])]['observation']
        for example in alignment_examples(public['context'], event):
            check_deadline(deadline)
            maximum = 20 if example['kind'] in ('location', 'time') else 256
            prediction = native_answer(model, public['context'], [event], event['time'],
                                       example['question'], max_new_tokens=maximum, deadline=deadline)
            rows.append(dict(scene=public['seed'], kind=example['kind'], answer=example['answer'],
                             predicted=prediction, score=answer_score(example['kind'], prediction, example['answer'])))
    scores = {kind: sum(r['score'] for r in rows if r['kind'] == kind) / sum(r['kind'] == kind for r in rows)
              for kind in ('location', 'time', 'objects', 'relations')}
    write_json(output / 'native_text_probe.json', dict(status='completed', scores=scores, rows=rows,
               scope='frozen_GLM_direct_generation_diagnostic', selects_checkpoint=False))
    print('NATIVE_TEXT_PROBE', json.dumps(scores), flush=True)
    return result


def train_pilot(model, dataset_dir, output, deadline, *, resume=False):
    cfg, output = model.cfg, Path(output)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError('Existing pilot artifacts require --resume: ' + str(output))
    train = LoadedTrajectories(dataset_dir, 'train', cfg['train_scenes'])
    val = LoadedTrajectories(dataset_dir, 'val', cfg['validation_scenes'])
    prior = fit_prior(train)
    optimizer = optimizer_for(model)
    sampler = PrefixSampler([len(train.load(i)[0]['steps']) for i in range(len(train))], cfg['seed'])
    rng = random.Random(cfg['seed'] + 421)
    completed, best_quality, stale, last_gain, pending = 0, -1., 0, -1., False
    report, gate, metrics, selection = None, None, {}, False
    identity = dict(dataset_id=digest(train.manifest), asset_identity=asset_identity(), sources=source_manifest(),
                    subset_id=digest({'train': train.entries, 'val': val.entries}))
    if resume:
        saved = read_checkpoint(output / 'checkpoint.pt', 'teacher')
        if saved['config'] != cfg or saved['subset_id'] != identity['subset_id'] or saved['dataset_id'] != identity['dataset_id']:
            raise ValueError('Teacher pilot resume config/dataset/subset mismatch')
        load_teacher_state(model, saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rng.setstate(saved['supervision_rng'])
        restore_rng(saved['rng'])
        completed, best_quality, stale, last_gain = saved['updates'], saved['best_quality'], saved['stale'], saved['last_gain']
        pending, report = saved['pending_validation'], saved['validation']
    began = time.time()
    train_until = began + .7 * max(0., deadline - began)  # full final diagnostics get 30%
    status = 'running'
    output.mkdir(parents=True, exist_ok=True)

    def save(best=False):
        state = model_state(model)
        payload = dict(format_version=3, phase='teacher', config=cfg, model=state,
            target_space_id=state_id(state, {'config': cfg, 'assets': identity['asset_identity']}),
            optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), supervision_rng=rng.getstate(),
            rng=rng_state(model.device), updates=completed, best_quality=best_quality, stale=stale, last_gain=last_gain,
            pending_validation=pending, validation=report,
            quality_gate=set_gate_scope({'passed': False, 'reason': 'awaiting full validation'}), **identity)
        atomic_save(output / ('best.pt' if best else 'checkpoint.pt'), payload)

    def validate():
        nonlocal report, pending, best_quality, stale, last_gain
        pending = True
        report = evaluate_memories(model, val, output / f'validation_{completed:06d}.json',
                                  prior=prior, full=False, perturb=True, deadline=deadline)
        if report['status'] != 'completed':
            raise TimeoutError('Pilot validation incomplete; resume before another update')
        pending = False
        quality = report['summary']['normal']['quality']
        if quality is None:
            raise ValueError('Required balanced validation strata are missing')
        dependence = memory_gate(report, cfg.get('memory_gate_delta', 1e-3))
        write_json(output / f'memory_gate_{completed:06d}.json', dependence)
        if quality > best_quality:
            best_quality = quality
            save(best=True)
        if completed >= cfg.get('early_stop_after', 1000):
            if quality >= last_gain + .005:
                last_gain, stale = quality, 0
            else:
                stale += 1
        return quality

    companions = []
    for i in range(len(train)):
        public, _, _ = train.load(i)
        for prefix in (len(public['steps']) // 2, len(public['steps'])):
            examples, _ = balanced_history(public, prefix, random.Random(0))
            if len(examples) == 6:
                companions.append((i, prefix))
    try:
        if not resume:
            preflight(model, train, val, output, deadline)
            validate()  # initial memory-dependence result; random task accuracy may fail
            write_json(output / 'initial_gate.json', memory_gate(report, cfg.get('memory_gate_delta', 1e-3)))
            initial_controlled = counterfactual_check(model, train, deadline=deadline)
            write_json(output / 'counterfactual_before.json', initial_controlled)
            save()
        elif pending:
            validate()
        model.train()
        with (output / 'training.jsonl').open('a' if resume else 'w') as log:
            while completed < cfg['pilot_updates'] and time.time() < train_until:
                optimizer.zero_grad(set_to_none=True)
                index, prefix = sampler.next()
                public, labels, _ = train.load(index)
                events = [s['observation'] for s in public['steps'][:prefix]]
                examples, availability = supervision(public, labels, prefix, rng)
                with amp(model):
                    memory = model(public['context'], events, events[-1]['time'] if events else 0)
                    losses = task_losses(model.reader, memory, examples)
                    losses.pop('kd')
                    missing = set(('last_seen', 'observed_at', 'observed_location_changed')) - {q.kind for q, _ in examples}
                    if missing and companions:
                        ci, cp = rng.choice(companions)
                        companion, _, _ = train.load(ci)
                        cevents = [s['observation'] for s in companion['steps'][:cp]]
                        cmemory = model(companion['context'], cevents, cevents[-1]['time'])
                        cexamples, _ = balanced_history(companion, cp, rng)
                        extra = task_losses(model.reader, cmemory, [(q, y) for q, y in cexamples if q.kind in missing])
                        losses['history'] = (losses['history'] + extra['history']) / 2
                    # Keep a small same-query/different-observation training check
                    # alongside actual trajectories, using train scenes only.
                    if completed % cfg.get('controlled_every', 4) == 0:
                        controlled_losses = []
                        for context, observed, query, positive in counterfactual_examples(public):
                            cmemory = model(context, observed, 1)
                            controlled_losses.append(task_losses(model.reader, cmemory, [(query, positive)])['history'])
                        losses['controlled'] = torch.stack(controlled_losses).mean()
                    loss = weighted(losses, cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite Teacher-only loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['grad_clip'], error_if_nonfinite=True)
                if any(p.grad is not None for p in model.llm.parameters()):
                    raise RuntimeError('Native GLM unexpectedly trained')
                optimizer.step()
                completed += 1
                metrics = dict(update=completed, scene=index, prefix=prefix, total=float(loss.detach()),
                               grad_norm=float(norm), availability=availability, seconds=time.time() - began,
                               **{k: float(v.detach()) for k, v in losses.items()})
                if completed % cfg['validation_every'] == 0 or completed == cfg['pilot_updates']:
                    metrics['validation_quality'] = validate()
                log.write(json.dumps(metrics, allow_nan=False) + '\n')
                log.flush()
                if completed % cfg.get('checkpoint_every', 25) == 0:
                    save()
                    print('NATIVE_TEACHER', completed, metrics['total'], flush=True)
                write_json(output / 'training_status.json', dict(status='running', updates=completed, metrics=metrics))
                if stale >= 3:
                    break
            save()
            # Evaluate the latest update if the stage cap lands between validations.
            if completed and completed % cfg['validation_every'] and time.time() < deadline - 60:
                validate()
                save()
            selection = True
            selected = read_checkpoint(output / 'best.pt', 'teacher')
            load_teacher_state(model, selected['model'])
            report = evaluate_memories(model, val, output / 'selected_validation.json', prior=prior,
                                      full=True, perturb=True, deadline=deadline)
            if report['status'] != 'completed':
                raise TimeoutError('Full pilot validation incomplete')
            controlled = counterfactual_check(model, val, deadline=deadline)
            write_json(output / 'counterfactual_after.json', controlled)
            gate = pilot_gate(report, controlled['accuracy'], cfg)
            selected.update(quality_gate=set_gate_scope(gate), final_validation_summary=report['summary'],
                            selected_for='teacher_only_pilot')
            atomic_save(output / 'best.pt', selected)
            write_json(output / 'gate.json', gate)
            status = 'completed' if gate['passed'] else 'quality_gate_failed'
    except TimeoutError as exc:
        status = 'time_limit'
        if not selection:
            save()
        write_json(output / 'failure.json', {'error': str(exc)})
    except BaseException as exc:
        status = 'failed'
        write_json(output / 'failure.json', {'error': str(exc)})
        raise
    finally:
        result = dict(status=status, updates=completed, best_quality=best_quality, pending_validation=pending,
                      gate=gate, seconds=time.time() - began, metrics=metrics, followup_flow=False)
        write_json(output / 'training_status.json', result)
    return result


def run_job(run, resume=False):
    from .cli import require_allocation, training_deadline
    run = Path(run).resolve()
    spec = read_json(run / 'run.json')
    if (run / 'status.json').exists() and not resume:
        raise FileExistsError('Existing pilot run requires --resume')
    if source_manifest() != spec['sources']:
        raise ValueError('Source files changed after initialization; do not silently change the queued experiment')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Pilot dataset changed after initialization')
    allocation = require_allocation()
    budget = read_json(run / 'budget.json')
    if allocation['job_id'] in budget['jobs']:
        raise ValueError('Duplicate launch inside this allocation')
    charged = sum(elapsed_job(job) for job in budget['jobs'])
    started = datetime.fromisoformat(re.search(r'\bStartTime=(\S+)', allocation['slurm_details'])[1]).timestamp()
    # Four hours allow at most 3h20m of planned work and 40m for completion:
    # buffer >= max(30 minutes, 20% of estimated useful runtime).
    pilot_seconds = spec['config']['pilot_wall_hours'] * 3600
    pilot_buffer = max(1800, pilot_seconds / 6)
    deadline = min(training_deadline(allocation), started + pilot_seconds - pilot_buffer,
                   started + remaining_budget(budget['limit_gpu_hours'], charged) - pilot_buffer)
    if deadline <= time.time():
        raise TimeoutError('No budget remains after the completion buffer')
    budget['jobs'].append(allocation['job_id'])
    budget.update(charged_prior_gpu_seconds=charged, active_job=allocation['job_id'], deadline=deadline,
                  completion_buffer_seconds=pilot_buffer)
    write_json(run / 'budget.json', budget)
    state = dict(status='running', allocation=allocation, teacher_input='native_text', followup_flow=False)
    write_json(run / 'status.json', state)
    try:
        seed_all(spec['config']['seed'])
        model = build_teacher(spec['config'], torch.device('cuda'), pretrained=False)
        state.update(train_pilot(model, spec['dataset'], run / 'teacher', deadline, resume=resume))
    except BaseException as exc:
        state.update(status='failed', error=str(exc))
        raise
    finally:
        state['finished'] = datetime.now().isoformat()
        write_json(run / 'status.json', state)
        budget.update(active_elapsed_gpu_seconds=time.time() - started,
                      remaining_gpu_seconds=remaining_budget(budget['limit_gpu_hours'], charged, time.time() - started))
        write_json(run / 'budget.json', budget)
        write_report(run, state)
    return state


def write_report(run, state):
    lines = ['# Native-text Teacher-only pilot', '', f'Status: **{state["status"]}**', '',
             '10 training scenes / 5 validation scenes by default; exact subsets are in run.json.',
             'The GLM is frozen. No Flow, SGM or online rollout training is launched by this entry point.', '',
             'Slot permutation should preserve predictions; zero/swap interventions must affect both centered logits and task quality.']
    path = run / 'teacher/selected_validation.json'
    if path.exists():
        report = read_json(path)
        lines += ['', '| Memory | Location accuracy | NDCG | Known history | Unknown history |', '|---|---:|---:|---:|---:|']
        for variant, metrics in report['summary'].items():
            values = [metrics.get(k) for k in ('location_accuracy', 'ndcg', 'macro_known', 'macro_unknown')]
            lines.append('| ' + variant + ' | ' + ' | '.join('N/A' if x is None else f'{x:.6f}' for x in values) + ' |')
    path = run / 'teacher/gate.json'
    if path.exists():
        lines += ['', 'Gate:', '```json', json.dumps(read_json(path), indent=2), '```']
    lines += ['', 'A successful pilot is not a full benchmark result or a causal attribution of gains to GLM semantics.',
              'Any later training requires an explicit decision; remaining budget is recorded in budget.json.']
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/teacher_native_pilot.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(ROOT / 'runs/flow_v3_20260927_162004_seed0'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'initialize':
        result = initialize(args.run, read_json(args.config), args.dataset, args.parent_run)
        print(json.dumps(result), flush=True)
        return
    result = run_job(args.run, args.resume)
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
