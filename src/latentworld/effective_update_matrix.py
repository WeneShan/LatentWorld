"""Effective observed-update matching for the mixed Direct Reader recipe.

Prior-only examples currently have deterministic logits and zero parameter
gradient.  U0--U4 therefore keep the model unchanged and vary only whether a
prior sample consumes an optimizer step or an observed-update budget.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .observed_factorial import (FactorTeacher, ObservedCorpus, _stage_result,
                                 factor_logits, listwise_loss)
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = ('u0_observed_250', 'u1_mixed_250_total', 'u2_mixed_250_observed',
          'u3_mixed_skip_prior_steps', 'u4_observed_dummy_zero_steps')


def _mixed_sequence(corpus, indices, observed_target, seed):
    rng = random.Random(seed)
    sequence = []
    observed = 0
    while observed < observed_target:
        index = indices[rng.randrange(len(indices))]
        sequence.append(index)
        if corpus.examples[index]['rule']['source'] == 'last_observed':
            observed += 1
    return sequence


def _mixed_trace(corpus, indices, observed_target, seed):
    """Return a reproducible mixed schedule with per-sample augmentation seeds.

    Keeping the sampled index and seed together lets U0/U2/U3/U4 consume the
    same observed examples in the same order.  That removes a source of
    variation unrelated to the optimizer-step intervention.
    """
    rng = random.Random(seed)
    trace = []
    observed = 0
    while observed < observed_target:
        index = indices[rng.randrange(len(indices))]
        item = dict(index=index, seed=rng.randrange(2 ** 31))
        item['source'] = corpus.examples[index]['rule']['source']
        trace.append(item)
        if item['source'] == 'last_observed':
            observed += 1
    return trace


def _loss(model, corpus, index, seed):
    logits, meta, _ = factor_logits(model, corpus, index, rename=True,
                                    permutation=True, seed=seed)
    positives = torch.tensor([[c in meta['positives'] for c in meta['candidates']]],
                             dtype=torch.bool, device=logits.device)
    return listwise_loss(logits[None], positives, torch.ones_like(positives)), meta


def _train_stage(model, train, val, train_indices, val_indices, cfg, stage, output,
                 device, mode, schedule):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=1e-4)
    probe_every = cfg['probe_every']
    observed_count = prior_count = optimizer_steps = backward_steps = 0
    prior_optimizer_steps = scheduler_steps = 0
    history = []
    for step, sample in enumerate(schedule, 1):
        index, sample_seed = sample['index'], sample['seed']
        is_observed = sample['source'] == 'last_observed'
        if is_observed:
            observed_count += 1
        else:
            prior_count += 1
        model.train()
        loss, meta = _loss(model, train, index, sample_seed)
        optimizer.zero_grad(set_to_none=True)
        if is_observed or mode in ('u1', 'u2', 'u4'):
            loss.backward()
            backward_steps += 1
            torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            optimizer_steps += 1
            if not is_observed:
                prior_optimizer_steps += 1
        if step % probe_every == 0 or step == len(schedule):
            # Keep the step log lightweight; final evaluation is authoritative.
            row = dict(step=step, observed_updates=observed_count,
                       prior_samples=prior_count, optimizer_steps=optimizer_steps,
                       backward_steps=backward_steps,
                       scheduler_steps=scheduler_steps,
                       loss=float(loss.detach()), source=meta['source'])
            history.append(row)
            with (output / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print('UPDATE PROBE', stage, row, flush=True)
    result = _stage_result(model, train, val, train_indices, val_indices, output)
    result.update(stage=stage, mode=mode, history=history,
                  total_steps=len(schedule), observed_updates=observed_count,
                  prior_samples=prior_count, optimizer_steps=optimizer_steps,
                  backward_steps=backward_steps,
                  gradient_bearing_observed_updates=observed_count,
                  prior_optimizer_steps=prior_optimizer_steps,
                  scheduler_steps=scheduler_steps,
                  test_accessed=False, bottleneck_used=False, flow_started=False)
    torch.save(dict(stage=stage, config=cfg, model=model.state_dict(),
                    test_accessed=False, bottleneck_used=False, flow_started=False),
               output / 'checkpoint.pt')
    write_json(output / 'evaluation.json', result)
    return result


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing effective-update run: ' + str(run))
    run.mkdir(parents=True)
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    prior = fit_prior(train)
    write_json(run / 'config.json', cfg)
    write_json(run / 'prior.json', prior)
    write_json(run / 'run.json', dict(config=cfg, dataset=str(Path(dataset).resolve()),
        dataset_id=digest(train.manifest), prior_id=digest(prior), stages=STAGES,
        test_accessed=False, bottleneck_used=False, flow_started=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    (run / 'logs').mkdir()
    return dict(status='initialized', run=str(run), stages=STAGES)


def write_report(run, results):
    lines = ['# Effective Observed Update Matrix', '',
             'All stages use the same cold-start old asymmetric Reader and mixed '
             'prefix pool. Only the stopping rule and prior optimizer-step behavior differ. '
             'No test, truth, Bottleneck, or Flow is used.', '',
             '| Stage | Val all | Val observed | Total samples | Observed samples | Prior samples | Backward steps | Optimizer steps | Prior opt steps | Scheduler steps |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['stage']} | {100*r['val']['rule_agreement']:.2f}% | "
                     f"{100*(r['val']['sources']['last_observed'] or 0):.2f}% | "
                     f"{r['total_steps']} | {r['observed_updates']} | "
                     f"{r['prior_samples']} | {r['backward_steps']} | "
                     f"{r['optimizer_steps']} | {r['prior_optimizer_steps']} | "
                     f"{r['scheduler_steps']} |")
    lines += ['', 'U0 is the observed-only control. U1 reproduces a fixed total-step mixed recipe. '
              'U2 counts only gradient-bearing observed samples toward the target but still steps on prior samples. '
              'U3 skips backward/optimizer.step for prior samples. U4 inserts the same zero-gradient prior steps '
              'between observed-only updates.']
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder
    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    device = torch.device('cuda')
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), read_json(run / 'prior.json'))
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), read_json(run / 'prior.json'))
    fixed = read_json(cfg['indices_checkpoint'])
    observed_train = fixed['observed_train']
    mixed_train = fixed['mixed_train']
    observed_val = fixed['observed_val']
    mixed_val = fixed['mixed_val']
    # One mixed trace is shared by U0/U2/U3/U4.  U0 consumes its observed
    # subsequence, while U4 replaces only the observed entries with observed
    # samples and preserves every prior slot as a zero-gradient step.
    mixed_trace = _mixed_trace(train, mixed_train, cfg['observed_updates'], cfg['seed'] + 913)
    observed_trace = [s for s in mixed_trace if s['source'] == 'last_observed']
    # Keep the exact observed index and augmentation seed from U2; only the
    # prior slots are converted into no-op optimizer steps by _train_stage.
    u4_trace = [dict(sample) for sample in mixed_trace]
    schedules = dict(
        u0=observed_trace,
        u1=mixed_trace[:cfg['total_updates']],
        u2=mixed_trace,
        u3=mixed_trace,
        u4=u4_trace,
    )
    write_json(run / 'indices.json', dict(observed_train=observed_train, mixed_train=mixed_train,
        observed_val=observed_val, mixed_val=mixed_val,
        schedule_counts={name: dict(total=len(schedule),
                                    observed=sum(s['source'] == 'last_observed' for s in schedule),
                                    prior=sum(s['source'] == 'category_prior' for s in schedule))
                         for name, schedule in schedules.items()},
        test_accessed=False))
    write_json(run / 'schedules.json', schedules)
    results = []
    modes = dict(u0='u0', u1='u1', u2='u2', u3='u3', u4='u4')
    for stage, mode in zip(STAGES, modes.values()):
        seed_all(cfg['seed'])
        model = FactorTeacher(cfg, encoder, 'old', 'old', bridge=True).to(device)
        train_pool = observed_train if mode == 'u0' else mixed_train
        # Evaluate every stage on the same mixed validation pool.  The report
        # separately exposes the observed subset, so U0 remains an
        # observed-only training control without changing the evaluation set.
        val_pool = mixed_val
        result = _train_stage(model, train, val, train_pool, val_pool, cfg, stage,
                              run / stage, device, mode, schedules[mode])
        results.append(result)
        del model
        torch.cuda.empty_cache()
    write_json(run / 'summary.json', dict(status='completed', stages=results,
        allocation=allocation, test_accessed=False, bottleneck_used=False, flow_started=False))
    write_report(run, results)
    return dict(status='completed', stages=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/effective_update_matrix.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset))
    else:
        run_pipeline(args.run)


if __name__ == '__main__':
    main()
