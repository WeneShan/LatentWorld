"""Training/evaluation for the hard-route P4 Direct causal check."""

import json
from pathlib import Path
import random
import time

import torch

from .common import write_json
from .flow_artifacts import atomic_save, model_state
from .reference_metrics import (check_deadline, direct_logits, evaluate,
                                equivariance, final_evaluation, summary)
from .reference_model import listwise_loss


def _fixed_subset(count, size, seed):
    return sorted(random.Random(seed).sample(range(count), min(count, size)))


def _save(path, model, optimizer, step, observed_updates, prior_samples,
          optimizer_steps, best_state, best_key, phase, cfg):
    atomic_save(path, dict(phase='hardroute_direct', stage=phase, config=cfg,
                           model=model_state(model), optimizer=optimizer.state_dict(),
                           step=step, observed_updates=observed_updates,
                           prior_samples=prior_samples, optimizer_steps=optimizer_steps,
                           best_state=best_state, best_key=best_key,
                           authorizes_flow=False, test_accessed=False,
                           bottleneck_used=False, flow_started=False))


def _tiny_evaluation(model, train, indices, deadline):
    rows = evaluate(model, train, indices, seed=901, deadline=deadline)
    renamed = evaluate(model, train, indices, rename=True, seed=1932, deadline=deadline)
    candidate = evaluate(model, train, indices, permutation=True, seed=1931, deadline=deadline)
    aligned = equivariance(rows, candidate)
    return dict(train=summary(rows), id_renamed=summary(renamed), candidate=aligned)


def _tiny_gate(result):
    train = result['train']
    checks = dict(rule=train['rule_agreement'] >= .99,
                  observed=train['sources']['last_observed']['rule_agreement'] >= .99,
                  prior=train['sources']['category_prior']['rule_agreement'] >= .99,
                  renamed=result['id_renamed']['rule_agreement'] >= .99,
                  candidate=result['candidate']['top_set_consistency'] >= 1.)
    return dict(passed=all(checks.values()), checks=checks, authorizes_flow=False)


def train_hard(model, train, val, output, cfg, phase, deadline, resume=False):
    """Train Direct, optionally counting only gradient-bearing observed queries.

    Fixed category-prior queries are useful for evaluation but have no trainable
    neural Reader path. In effective-budget mode they do not consume the
    Reader's update budget or optimizer state.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    tiny = phase == 'phase_a_tiny'
    indices = _fixed_subset(len(train), cfg['tiny_queries'], cfg['seed'] + 701) if tiny else list(range(len(train)))
    effective_budget = bool(cfg.get('effective_observed_budget', False))
    target_updates = (cfg.get('tiny_observed_update_target', cfg['tiny_updates'])
                      if tiny else cfg.get('observed_update_target',
                                           cfg['stage_updates']['p4_direct']))
    max_updates = cfg['tiny_updates'] if tiny else cfg['stage_updates']['p4_direct']
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg['direct_lr'], weight_decay=1e-4)
    step, observed_updates, prior_samples, optimizer_steps = 0, 0, 0, 0
    best_state, best_key = None, (-1.,)
    checkpoint = output / 'checkpoint.pt'
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device)
        if saved['config'] != cfg or saved['stage'] != phase:
            raise ValueError('Hard-route checkpoint/config mismatch')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step = saved['step']
        observed_updates = int(saved.get('observed_updates', step))
        prior_samples = int(saved.get('prior_samples', 0))
        optimizer_steps = int(saved.get('optimizer_steps', step))
        best_state = saved.get('best_state')
        best_key = tuple(saved.get('best_key', (-1.,)))
    sampler = random.Random(cfg['seed'] + 23)
    started = time.time()
    train_end = started + max(0., deadline - started) * cfg['training_fraction']
    log_path = output / 'training.jsonl'
    metrics = {}

    def target_reached():
        return (observed_updates >= target_updates
                if effective_budget else step >= max_updates)

    def save():
        _save(checkpoint, model, optimizer, step, observed_updates, prior_samples,
              optimizer_steps, best_state, best_key, phase, cfg)
        write_json(output / 'status.json', dict(status='running', phase=phase, updates=step,
                                                observed_updates=observed_updates,
                                                prior_samples=prior_samples,
                                                optimizer_steps=optimizer_steps,
                                                effective_observed_budget=effective_budget,
                                                authorizes_flow=False, test_accessed=False,
                                                bottleneck_used=False, flow_started=False))

    while not target_reached() and time.time() < train_end:
        check_deadline(deadline)
        model.train()
        index = indices[sampler.randrange(len(indices))] if tiny else indices[sampler.randrange(len(indices))]
        scored = direct_logits(model, train, [index], rename=True, permutation=True,
                                seed=sampler.randrange(2 ** 31), deadline=deadline)
        logits, meta = scored[0]
        positive = torch.tensor([[candidate in meta['positives'] for candidate in meta['candidates']]],
                                dtype=torch.bool, device=device)
        valid = torch.ones_like(positive)
        loss = listwise_loss(logits.view(1, -1), positive, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite hard-route Direct loss')
        route = getattr(model.reader, 'last_route', None)
        if effective_budget and route not in ('observed', 'prior'):
            raise RuntimeError(f'Hard-route model did not set a valid route: {route!r}')
        if route == 'prior':
            prior_samples += 1
            # Fixed category-prior queries have no trainable neural path.
            norm = 0.0
        else:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  cfg['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            optimizer_steps += 1
            if route == 'observed':
                observed_updates += 1
        step += 1
        metrics = dict(step=step, loss=float(loss.detach()), grad_norm=float(norm),
                       elapsed_seconds=time.time() - started,
                       route=route, observed_updates=observed_updates,
                       prior_samples=prior_samples, optimizer_steps=optimizer_steps)
        if step == 1 or step % 50 == 0:
            with log_path.open('a') as stream:
                stream.write(json.dumps(metrics) + '\n')
            print('HARD ROUTE TRAIN', phase, metrics, flush=True)
        if step % cfg['validation_every'] == 0 or target_reached():
            quick_train = indices if tiny else _fixed_subset(len(train), 512, 201)
            quick_val = [] if tiny else _fixed_subset(len(val), 400, 307)
            tr = summary(evaluate(model, train, quick_train, seed=901, deadline=deadline))
            va = summary(evaluate(model, val, quick_val, seed=902, deadline=deadline)) if quick_val else None
            key = (tr['rule_agreement'],) if tiny else (va['rule_agreement'], va['sources']['last_observed']['rule_agreement'], tr['rule_agreement'])
            if key >= best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            write_json(output / 'quick_validation.json', dict(step=step, train=tr, val=va))
            save()
            print('HARD ROUTE VALIDATE', phase, step, 'observed', observed_updates,
                  'prior', prior_samples, tr['rule_agreement'],
                  va['rule_agreement'] if va else None, flush=True)
    if step == 0:
        raise TimeoutError('Hard-route Direct preparation consumed its training window')
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    save()
    if tiny:
        evaluation = _tiny_evaluation(model, train, indices, deadline)
        evaluation['val'] = dict(count=0, rule_agreement=None, groups={}, sources={})
        gate = _tiny_gate(evaluation)
    else:
        # Reuse the original full P4 evaluator: same validation controls,
        # interventions, paired facts, and no simulator truth.
        evaluation = final_evaluation(model, train, val, 'p4_direct', output, deadline, None)
        gate = evaluation['gate']
    write_json(output / 'evaluation.json', evaluation)
    write_json(output / 'gate.json', gate)
    allow_full_after_tiny_failure = (tiny and cfg.get('allow_full_after_tiny_failure', False))
    stage_completed = bool(gate['passed'] or allow_full_after_tiny_failure)
    status = dict(status='completed' if stage_completed else 'quality_gate_failed', phase=phase,
                  updates=step, observed_updates=observed_updates,
                  prior_samples=prior_samples, optimizer_steps=optimizer_steps,
                  effective_observed_budget=effective_budget,
                  best_key=list(best_key), gate=gate, metrics=metrics,
                  authorizes_flow=False, test_accessed=False, bottleneck_used=False, flow_started=False)
    write_json(output / 'status.json', status)
    return status
