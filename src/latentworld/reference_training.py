"""Independent fresh fits, listwise rule targets, bounded training and strict gates."""
import json
from pathlib import Path
import random
import time

import torch

from .common import digest, write_json
from .flow_artifacts import atomic_save, model_state, restore_rng, rng_state
from .reference_data import collate
from .reference_metrics import check_deadline, direct_logits, evaluate, final_evaluation, summary
from .reference_model import listwise_loss


def fixed_subset(count, size, seed):
    return sorted(random.Random(seed).sample(range(count), min(count, size)))


def train_stage(model, train, val, output, cfg, stage, deadline, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    started = time.time()
    train_end = started + max(0., deadline - started) * cfg['training_fraction']
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['direct_lr'] if stage == 'p4_direct' else cfg['learning_rate'], weight_decay=1e-4)
    tiny = fixed_subset(len(train), cfg['tiny_queries'], cfg['seed'] + 701) if stage == 'p1_tiny' else None
    available = tiny if tiny is not None else list(range(len(train)))
    quick_train = tiny if tiny is not None else fixed_subset(len(train), 512, 201)
    quick_val = fixed_subset(len(val), 400, 307)
    generator = random.Random(cfg['seed'] + 23)
    order, cursor, step, best, best_step = [], 0, 0, (-1.,), 0
    fingerprint = digest(dict(config=cfg, stage=stage, data=train.dataset.manifest, prior=train.prior))
    if resume:
        saved = torch.load(output / 'checkpoint.pt', map_location=device)
        if saved['fingerprint'] != fingerprint or saved['phase'] != 'reference_pointer_diagnostic':
            raise ValueError('Checkpoint belongs to another diagnostic/data/config')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step, cursor, order, best, best_step = saved['step'], saved['cursor'], saved['order'], tuple(saved['best']), saved['best_step']
        generator.setstate(saved['sampler_rng'])
        restore_rng(saved['rng'])
        print('RESUME', stage, 'step', step, 'best_step', best_step,
              'optimizer_entries', len(optimizer.state), 'sampler_cursor', cursor, flush=True)
    def save():
        atomic_save(output / 'checkpoint.pt', dict(phase='reference_pointer_diagnostic', stage=stage, config=cfg,
            authorizes_flow=False, fingerprint=fingerprint, model=model_state(model), optimizer=optimizer.state_dict(),
            step=step, cursor=cursor, order=order, sampler_rng=generator.getstate(), rng=rng_state(device), best=best, best_step=best_step))
        write_json(output / 'status.json', dict(status='running', phase='training', stage=stage,
            updates=step, best_step=best_step, authorizes_flow=False))
    write_json(output / 'status.json', dict(status='running', stage=stage, updates=step, authorizes_flow=False))
    if not resume:
        # Document that normalized shared-reference equality can already work at init.
        initial = evaluate(model, train, tiny if tiny is not None else quick_train[:64], deadline=deadline)
        write_json(output / 'initial.json', dict(summary=summary(initial), trainable_parameters=sum(p.numel() for p in parameters),
                                               independently_initialized=True, predecessor_weights_loaded=False))
    interval = 25 if stage == 'p1_tiny' else cfg['validation_every']
    log_path = output / 'training.jsonl'
    batch_size = 1 if stage == 'p4_direct' else cfg['batch_size']
    max_steps = cfg['stage_updates'][stage]
    selected_for_evaluation = False
    training_stop_reason = None
    try:
        while step < max_steps and time.time() < train_end:
            check_deadline(deadline)
            model.train()
            chosen = []
            while len(chosen) < batch_size:
                if cursor >= len(order):
                    order = available.copy()
                    generator.shuffle(order)
                    cursor = 0
                size = min(batch_size - len(chosen), len(order) - cursor)
                chosen.extend(order[cursor:cursor + size])
                cursor += size
            optimizer.zero_grad(set_to_none=True)
            if stage == 'p4_direct':
                scored = direct_logits(model, train, chosen, rename=True, permutation=True, seed=generator.randrange(2**31), deadline=deadline)
                scores, meta = scored[0]
                logits = scores[None]
                positive = torch.tensor([[c in meta['positives'] for c in meta['candidates']]], dtype=torch.bool, device=device)
                valid = torch.ones_like(positive)
            else:
                items = [train.item(i, rename=True, permutation=True, rng=generator) for i in chosen]
                batch, positive, _ = collate(items, device)
                logits, valid = model(batch), batch['candidate_mask']
            loss = listwise_loss(logits, positive, valid)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['grad_clip'])
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                raise FloatingPointError('Non-finite gradient/loss')
            optimizer.step()
            step += 1
            if step == 1 or step % 50 == 0:
                record = dict(step=step, loss=float(loss), grad_norm=float(norm), elapsed_seconds=time.time() - started)
                with log_path.open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
            if step % interval == 0 or step == max_steps:
                train_summary = summary(evaluate(model, train, quick_train, deadline=deadline))
                val_summary = None if tiny is not None else summary(evaluate(model, val, quick_val, deadline=deadline))
                quality = (train_summary['rule_agreement'],) if tiny is not None else (
                    val_summary['rule_agreement'], val_summary['sources']['last_observed']['rule_agreement'] or 0.,
                    train_summary['rule_agreement'])
                if quality >= best:
                    best, best_step = quality, step
                    atomic_save(output / 'best.pt', dict(phase='reference_pointer_diagnostic', stage=stage, config=cfg,
                        fingerprint=fingerprint, model=model_state(model), step=step, authorizes_flow=False))
                write_json(output / 'quick_validation.json', dict(step=step, best_step=best_step, train=train_summary, val=val_summary))
                save()
                print('VALIDATE', step, 'train', train_summary['rule_agreement'], 'val', val_summary['rule_agreement'] if val_summary else None, flush=True)
                # Full final evaluation is the only gate; a quick score is only an
                # early stopping signal. No test/truth is used for model selection.
                if tiny is not None and quality[0] == 1.:
                    training_stop_reason = 'quick_validation_pass'
                    break
                if tiny is None and train_summary['rule_agreement'] >= .995 and val_summary['rule_agreement'] >= .99:
                    if stage == 'p2_reference' or (val_summary['groups']['moved']['rule_agreement'] or 0) >= .98:
                        training_stop_reason = 'quick_validation_pass'
                        break
            elif step % cfg['checkpoint_every'] == 0:
                save()
        training_stop_reason = training_stop_reason or ('max_updates' if step >= max_steps else 'training_window_elapsed')
        if best_step == 0:
            if step == 0:
                raise TimeoutError('Preparation consumed the training window')
            best_step = step
            atomic_save(output / 'best.pt', dict(phase='reference_pointer_diagnostic', stage=stage, config=cfg,
                fingerprint=fingerprint, model=model_state(model), step=step, authorizes_flow=False))
        save()  # Latest optimizer/model remain paired, independent of selected best.
        model.load_state_dict(torch.load(output / 'best.pt', map_location=device)['model'])
        selected_for_evaluation = True
        write_json(output / 'status.json', dict(status='running', phase='evaluation', stage=stage,
            updates=step, best_step=best_step, training_stop_reason=training_stop_reason, authorizes_flow=False))
        result = final_evaluation(model, train, val, stage, output, deadline, tiny)
        status = 'completed' if result['gate']['passed'] else 'quality_gate_failed'
        record = dict(status=status, stage=stage, updates=step, best_step=best_step, gate=result['gate'],
                      authorizes_flow=False, training_stop_reason=training_stop_reason)
        write_json(output / 'gate.json', result['gate'])
        write_json(output / 'status.json', record)
        return record
    except TimeoutError:
        if not selected_for_evaluation:
            save()
        # Do not overwrite the latest checkpoint with the selected best weights.
        record = dict(status='time_limit', stage=stage, updates=step, authorizes_flow=False,
                      gate=dict(passed=False, reason='Incomplete final gate; downstream stages forbidden'))
        write_json(output / 'status.json', record)
        return record
