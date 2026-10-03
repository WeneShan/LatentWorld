"""Real SGM Reader Delta Ladder.

This diagnostic starts from the successful p4_layout pointer and restores the
archived Reader components one at a time.  It never constructs a bottleneck,
Flow Student, simulator-truth target, or test split.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from . import task_pipeline
from .common import DATA, ROOT, digest, read_json, write_json
from .flow_artifacts import asset_identity, source_manifest
from .reference_data import ReferenceCorpus, collate, mapping_audit
from .reference_metrics import (check_deadline, equivariance, evaluate,
                                intervention_comparison, summary)
from .reference_model import listwise_loss
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = tuple(f'{stage}_{kind}' for stage in ('r0', 'r1', 'r2', 'r3', 'r4', 'r5')
               for kind in ('tiny', 'full'))
FULL_STAGES = {stage for stage in STAGES if stage.endswith('_full')}


def stage_family(stage):
    return stage.split('_', 1)[0]


def validate_config(cfg):
    required = {'diagnostic', 'teacher_backend', 'train_scenes', 'validation_scenes',
                'test_access', 'bottleneck', 'flow', 'loss', 'reference_dim',
                'object_dim', 'semantic_dim', 'legacy_dim', 'comparison_dim',
                'tiny_queries', 'batch_size', 'learning_rate', 'grad_clip',
                'train_updates', 'tiny_updates', 'round_gpu_hours',
                'total_gpu_hours', 'allocation_minutes', 'completion_buffer_minutes',
                'stage_minutes', 'text_encoder_path', 'elf_path', 'backbone_config'}
    missing = required - set(cfg)
    if missing:
        raise ValueError('Delta config is missing: ' + ', '.join(sorted(missing)))
    if (cfg['diagnostic'] != 'reader_delta_ladder' or cfg['teacher_backend'] != 'reference_pointer_diagnostic'
            or cfg['train_scenes'] != 100 or cfg['validation_scenes'] != 20
            or cfg['test_access'] is not False or cfg['bottleneck'] is not False
            or cfg['flow'] is not False or cfg['loss'] != 'multi_positive_listwise'
            or cfg['round_gpu_hours'] != 8 or cfg['total_gpu_hours'] != 24
            or cfg['reference_dim'] != 64 or cfg['object_dim'] != 128
            or cfg['semantic_dim'] != 512 or cfg['legacy_dim'] != 512
            or cfg['comparison_dim'] != 96 or cfg['tiny_queries'] != 64
            or set(cfg['stage_minutes']) != set(STAGES)):
        raise ValueError('Delta ladder scope/configuration changed')
    if any(int(cfg[k]) <= 0 for k in ('tiny_updates', 'train_updates')):
        raise ValueError('Delta update budgets must be positive')
    minutes = sum(cfg['stage_minutes'].values())
    if cfg['completion_buffer_minutes'] < max(30, .2 * minutes):
        raise ValueError('Delta ladder needs its completion buffer')
    if minutes + cfg['completion_buffer_minutes'] > cfg['allocation_minutes']:
        raise ValueError('Delta stage caps exceed allocation')


def initialize(run, cfg, dataset, parent_run):
    validate_config(cfg)
    train = LoadedTrajectories(dataset, 'train')
    val = LoadedTrajectories(dataset, 'val')
    prior = fit_prior(train)
    result = task_pipeline.initialize(run, cfg, dataset, parent_run, stages=STAGES,
                                      backend='reference_pointer_diagnostic',
                                      config_validator=validate_config)
    run = Path(run)
    write_json(run / 'prior.json', prior)
    # P0 is deliberately CPU-only and is part of initialization, not a GPU
    # ladder stage.  Its full trace makes the candidate mapping auditable.
    p0 = mapping_audit([train, val], prior, run / 'p0_mapping')
    if p0['status'] != 'completed':
        raise ValueError('P0 mapping audit failed; no GPU ladder is authorized')
    spec = read_json(run / 'run.json')
    spec.update(scope='real_sgm_reader_delta_ladder', test_accessed=False,
                bottleneck_used=False, flow_started=False,
                architecture_note=(
                    'R0 is p4_layout ReferencePointer. R1-R5 restore the actual '
                    'legacy FeatureProjector-shaped adapter, ELF SetBackbone, '
                    'read/query interaction, candidate Transformer and comparison head. '
                    'The failed P4 path never called these modules together.'),
                p4_reference='p4_layout')
    write_json(run / 'run.json', spec)
    write_report(run, dict(status='initialized', stages=[]))
    return result


def _corpora(spec, cfg, device):
    from .model import TextEncoder
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    datasets = [LoadedTrajectories(spec['dataset'], split) for split in ('train', 'val')]
    prior = read_json(Path(spec['run']) / 'prior.json') if 'run' in spec else None
    if prior is None:
        raise ValueError('Missing frozen rule prior')
    return encoder, [ReferenceCorpus(d, prior, cfg, 'p4_layout', encoder) for d in datasets]


def _check_predecessor(run, stage):
    index = STAGES.index(stage)
    for previous in STAGES[:index]:
        status_path = run / previous / 'status.json'
        if not status_path.exists():
            raise ValueError(f'{previous} has not run; {stage} is forbidden')
        status = read_json(status_path)
        if status.get('status') != 'completed' or not status.get('gate', {}).get('passed'):
            raise ValueError(f'{previous} did not pass; stop before {stage}')


def _save_checkpoint(path, model, optimizer, step, best_state, best_key, stage, cfg):
    payload = dict(phase='reader_delta_ladder', stage=stage, config=cfg,
                   model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   optimizer=optimizer.state_dict(), step=step,
                   best_state=best_state, best_key=best_key,
                   authorizes_flow=False, test_accessed=False)
    tmp = Path(str(path) + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_checkpoint(path, model, optimizer, device):
    saved = torch.load(path, map_location=device)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    return saved['step'], saved.get('best_state'), tuple(saved.get('best_key', (-1.,)))


def _tiny_indices(corpus, cfg):
    return sorted(random.Random(cfg['seed'] + 701).sample(range(len(corpus)), cfg['tiny_queries']))


def _train(model, train, val, output, cfg, stage, deadline, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    tiny = stage.endswith('_tiny')
    indices = _tiny_indices(train, cfg) if tiny else list(range(len(train)))
    max_updates = cfg['tiny_updates'] if tiny else cfg['train_updates']
    # Same loss, batch, optimizer, sampler and update budget for every model
    # family.  Tiny/full is a scope gate, never a warm start.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg['learning_rate'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 1301)
    step, best_state, best_key = 0, None, (-1.,)
    checkpoint = output / 'checkpoint.pt'
    if resume and checkpoint.exists():
        step, best_state, best_key = _load_checkpoint(checkpoint, model, optimizer, device)
    started = time.time()
    last_metrics = {}
    log_path = output / 'training.jsonl'

    def save():
        _save_checkpoint(checkpoint, model, optimizer, step, best_state, best_key, stage, cfg)
        write_json(output / 'status.json', dict(status='running', stage=stage, updates=step,
                                                authorizes_flow=False, test_accessed=False))

    while step < max_updates:
        check_deadline(deadline)
        model.train()
        chosen = [indices[rng.randrange(len(indices))] for _ in range(cfg['batch_size'])]
        items = [train.item(i, rename=True, permutation=True, rng=rng) for i in chosen]
        batch, positive, _ = collate(items, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = listwise_loss(logits, positive, batch['candidate_mask'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Delta loss became non-finite')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                              cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        step += 1
        last_metrics = dict(step=step, loss=float(loss.detach()), grad_norm=float(norm),
                            elapsed_seconds=time.time() - started)
        if step == 1 or step % 25 == 0:
            with log_path.open('a') as stream:
                stream.write(json.dumps(last_metrics) + '\n')
            print('DELTA TRAIN', stage, last_metrics, flush=True)
        if step % cfg['validation_every'] == 0 or step == max_updates:
            # Tiny gates use the fixed 64-query set; full gates use a fixed
            # quick bank solely for checkpoint selection.
            quick_train = indices if tiny else sorted(random.Random(201).sample(range(len(train)), min(512, len(train))))
            quick_val = sorted(random.Random(307).sample(range(len(val)), min(400, len(val))))
            train_rows = evaluate(model, train, quick_train, deadline=deadline, seed=901)
            val_rows = [] if tiny else evaluate(model, val, quick_val, deadline=deadline, seed=902)
            key = (summary(train_rows)['rule_agreement'],) if tiny else (
                summary(val_rows)['rule_agreement'], summary(train_rows)['rule_agreement'])
            if key >= best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            write_json(output / 'quick_validation.json', dict(step=step, best_step=step,
                train=summary(train_rows), val=summary(val_rows)))
            save()
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return step, best_key, last_metrics


def _rms_logits(rows_a, rows_b):
    right = {r['index']: r for r in rows_b}
    values = []
    for row in rows_a:
        other = right[row['index']]
        left = dict(zip(row['candidates'], row['logits']))
        values.extend((left[c] - s) ** 2 for c, s in zip(other['candidates'], other['logits']))
    return float(sum(values) / max(1, len(values))) ** .5


def _augment(rows):
    for row in rows:
        values = sorted(row['logits'], reverse=True)
        row['top1_margin'] = float(values[0] - values[1]) if len(values) > 1 else 0.
    return rows


def final_eval(model, train, val, stage, output, deadline):
    tiny = stage.endswith('_tiny')
    train_indices = _tiny_indices(train, train.cfg) if tiny else list(range(len(train)))
    val_indices = [] if tiny else list(range(len(val)))
    normal_train = _augment(evaluate(model, train, train_indices, deadline=deadline, seed=901))
    normal_val = _augment(evaluate(model, val, val_indices, deadline=deadline, seed=902)) if val_indices else []
    eval_corpus, eval_indices = (train, train_indices) if tiny else (val, val_indices)
    normal = normal_train if tiny else normal_val
    candidate = evaluate(model, eval_corpus, eval_indices, permutation=True, seed=1931, deadline=deadline)
    renamed = evaluate(model, eval_corpus, eval_indices, rename=True, seed=1932, deadline=deadline)
    result = dict(stage=stage, train=summary(normal_train), val=summary(normal_val),
                  candidate_permutation=equivariance(normal, candidate),
                  id_renamed=summary(renamed), interventions=None, paired=None,
                  logits=dict(mean_logit_rms_normal_candidate=_rms_logits(normal, candidate),
                              mean_top1_margin=float(sum(r['top1_margin'] for r in normal) / max(1, len(normal))),
                              candidate_mean_std=summary(normal)['mean_logit_std']),
                  simulator_truth_used=False, authorizes_flow=False)
    rows = dict(train=normal_train, val=normal_val, candidate_permutation=candidate, id_renamed=renamed)
    if not tiny:
        interventions = {}
        for kind in ('zero', 'other_scene', 'shuffle'):
            changed = evaluate(model, val, val_indices, intervention=kind, seed=1933, deadline=deadline)
            interventions[kind] = summary(changed)
            rows[kind] = changed
            if kind == 'shuffle':
                interventions['shuffle_equivariance'] = equivariance(normal, changed)
            else:
                interventions[kind + '_comparison'] = intervention_comparison(normal, changed)
        paired_ids = [r['index'] for r in normal if r['source'] == 'last_observed']
        paired = evaluate(model, val, paired_ids, intervention='paired', seed=1934, deadline=deadline)
        before = {r['index']: r for r in normal}
        result['paired'] = dict(count=len(paired), both_correct=sum(
            r['rule_agreement'] and before[r['index']]['rule_agreement'] for r in paired) / max(1, len(paired)))
        rows['paired'] = paired
        result['interventions'] = interventions
    result['gate'] = delta_gate(result, tiny)
    write_json(output / 'evaluation.json', result)
    write_json(output / 'rows.json.gz', rows)
    return result


def delta_gate(result, tiny):
    train = result['train']['rule_agreement'] or 0.
    checks = {
        'tiny_rule' if tiny else 'train_rule': train >= (0.99 if tiny else .98),
        'candidate_scores': result['candidate_permutation']['aligned_max_abs_delta'] <= 1e-4,
        'candidate_top_set': result['candidate_permutation']['top_set_consistency'] >= .99,
        'id_renamed_rule': result['id_renamed']['rule_agreement'] >= (1. if tiny else .95),
    }
    if not tiny:
        val = result['val']['rule_agreement'] or 0.
        checks.update(
            val_rule=val >= .95,
            val_moved=(result['val']['groups']['moved']['rule_agreement'] or 0.) >= .95,
            renamed_moved=(result['id_renamed']['groups']['moved']['rule_agreement'] or 0.) >= .95,
            latest_fact_pair=result['paired'] is not None and result['paired']['both_correct'] >= .95,
            zero_dependence=(result['interventions']['zero_comparison']['observed']['agreement_gain'] or 0.) >= .20,
            other_dependence=(result['interventions']['other_scene_comparison']['observed']['agreement_gain'] or 0.) >= .20,
            shuffle_equivariance=result['interventions']['shuffle_equivariance']['aligned_max_abs_delta'] <= 1e-4,
        )
    return dict(passed=all(checks.values()), checks=checks,
                thresholds=dict(tiny=.99 if tiny else None, train=.98, val=None if tiny else .95,
                                moved=None if tiny else .95), authorizes_flow=False,
                first_failure='none' if all(checks.values()) else next(k for k, v in checks.items() if not v))


def worker(run, stage, deadline, resume=False):
    from .cli import require_allocation
    from .reader_delta_model import build_delta_model
    require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    validate_config(cfg)
    if source_manifest() != spec['sources'] or asset_identity(cfg) != spec['assets']:
        raise ValueError('Delta source/assets changed after initialization')
    if digest(read_json(Path(spec['dataset']) / 'manifest.json')) != spec['dataset_id']:
        raise ValueError('Delta dataset changed after initialization')
    _check_predecessor(run, stage)
    seed_all(cfg['seed'])
    device = torch.device('cuda')
    from .model import TextEncoder
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    datasets = [LoadedTrajectories(spec['dataset'], split) for split in ('train', 'val')]
    corpora = [ReferenceCorpus(d, prior, cfg, 'p4_layout', encoder) for d in datasets]
    model = build_delta_model(cfg, stage).to(device)
    out = run / stage
    step, best_key, metrics = _train(model, corpora[0], corpora[1], out, cfg, stage, deadline, resume)
    result = final_eval(model, corpora[0], corpora[1], stage, out, deadline)
    status = dict(status='completed' if result['gate']['passed'] else 'quality_gate_failed',
                  stage=stage, updates=step, best_key=list(best_key), gate=result['gate'],
                  authorizes_flow=False, bottleneck_used=False, flow_started=False,
                  test_accessed=False, metrics=metrics)
    write_json(out / 'status.json', status)
    return status


def write_report(run, state):
    lines = ['# Real SGM Reader Delta Ladder', '', f"状态：{state.get('status')}", '',
             '100 train / 20 val；rule imitation；无 test、simulator truth、Bottleneck 或 Flow。',
             '每个阶段独立初始化；R0–R4 使用同一 listwise pointer scoring，R5 才恢复 comparison head。', '',
             '| Stage | Train rule | Val rule | Val moved | ID renamed | Candidate top-set | First failure / gate |',
             '|---|---:|---:|---:|---:|---:|---|']
    for stage in STAGES:
        path = run / stage / 'evaluation.json'
        if not path.exists():
            lines.append(f'| {stage} | — | — | — | — | — | not run |')
            continue
        result = read_json(path)
        train = result['train']['rule_agreement']
        val = result['val']['rule_agreement']
        moved = result['val']['groups']['moved']['rule_agreement'] if result['val'].get('groups') else None
        renamed = result['id_renamed']['rule_agreement']
        top = result['candidate_permutation']['top_set_consistency']
        gate = result['gate']
        fail = gate.get('first_failure', 'none')
        lines.append(f'| {stage} | {train:.4f} | {"—" if val is None else f"{val:.4f}"} | '
                     f'{"—" if moved is None else f"{moved:.4f}"} | {renamed:.4f} | {top:.4f} | '
                     f'{"PASS" if gate["passed"] else "FAIL: " + fail} |')
    lines += ['', 'R1 is the old FeatureProjector-shaped adapter; R2 adds the archived ELF SetBackbone; '
              'R3 adds its read/query interaction; R4 adds candidate self-attention; R5 adds the comparison head.',
              'The actual failed P4 path used FeatureProjector + TemporalReader/FactReader and did not call ELF SetBackbone or Candidate Transformer.',
              'The first failing stage is the diagnostic boundary under the fixed budget; it is not a claim that later modules were tested.',
              'All artifacts set authorizes_flow=false and test_accessed=false.']
    if state.get('error'):
        lines += ['', state['error']]
    (run / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('initialize', 'run', 'worker'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/reader_delta.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    parser.add_argument('--parent-run', default=str(ROOT / 'runs/reference_pointer_resume_20261002_031551_seed0'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset, args.parent_run))
        return
    if args.mode == 'worker':
        if args.stage is None or args.deadline is None:
            parser.error('worker requires --stage and --deadline')
        result = worker(args.run, args.stage, args.deadline, args.resume)
    else:
        result = task_pipeline.run_pipeline(args.run, args.resume, stages=STAGES,
            worker_module='latentworld.reader_delta_pipeline', reporter=write_report,
            export=False, stage_namespace='reader_delta/')
    if result['status'] != 'completed':
        raise SystemExit(2 if result['status'] == 'quality_gate_failed' else 3)


if __name__ == '__main__':
    main()
