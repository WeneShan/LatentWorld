"""Initialization-path matrix for the real-SGM Direct Reader.

This diagnostic keeps the old asymmetric Reader fixed and changes only the
initial state and training schedule.  I0--I4 use the fixed observed-only tiny
split used by the previous freeze matrix.  No bottleneck, Flow, simulator
truth, or test split is touched.  The optional mixed E4 audit is deliberately
separate because the historical E4 recipe sampled prior-only prefixes.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import DATA, ROOT, digest, read_json, write_json
from .observed_factorial import (FactorTeacher, ObservedCorpus, factor_logits,
                                 listwise_loss)
from .joint_optimization import _metrics
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = ('i0_aligned_joint', 'i1_cold_joint', 'i2_aligned_upstream',
          'i3_aligned_downstream', 'i4_staged')


def _groups(model):
    names = [n for n, _ in model.named_parameters()]
    upstream = [n for n in names if n.startswith('reader.projector.')]
    upstream += [n for n in names if n.startswith((
        'reader.selector_pointer.object.', 'reader.selector_pointer.object_extra.',
        'reader.selector_pointer.object_scale',
        'reader.selector_pointer.recency_scale'))]
    downstream = [n for n in names if n.startswith((
        'reader.memory_norm.', 'reader.value_bridge.', 'reader.query_projector.'))]
    downstream += [n for n in names if n == 'reader.pointer_scale']
    return {'upstream': sorted(set(upstream)), 'downstream': sorted(set(downstream))}


def configure_trainable(model, enabled):
    groups = _groups(model)
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for group in enabled:
        for name in groups[group]:
            dict(model.named_parameters())[name].requires_grad_(True)
            names.append(name)
    return dict(enabled=sorted(enabled), groups=groups,
                trainable_names=sorted(names),
                trainable_parameter_count=sum(dict(model.named_parameters())[n].numel()
                                              for n in names))


def _load(model, checkpoint, prefixes=None):
    payload = torch.load(checkpoint, map_location='cpu')
    source = payload['model']
    target = model.state_dict()
    chosen = {k: v for k, v in source.items() if k in target and target[k].shape == v.shape
              and (prefixes is None or any(k.startswith(p) for p in prefixes))}
    model.load_state_dict(chosen, strict=False)
    return dict(source_stage=payload.get('stage'), loaded=len(chosen),
                checkpoint=str(checkpoint), prefixes=prefixes)


def _new_model(cfg, encoder, seed, device):
    seed_all(seed)
    return FactorTeacher(cfg, encoder, 'old', 'old', bridge_kind='old_asymmetric').to(device)


def _prepare_model(cfg, encoder, stage, device):
    aligned = cfg['aligned_checkpoint']
    model = _new_model(cfg, encoder, cfg['seed'] + 1000 + STAGES.index(stage), device)
    if stage == 'i0_aligned_joint':
        info = _load(model, aligned)
    elif stage == 'i1_cold_joint':
        info = dict(source_stage='random', loaded=0)
    elif stage == 'i2_aligned_upstream':
        # Upstream alignment is the independently trained O3 pointer model;
        # loading these tensors from B4 would silently make I2 another I0.
        info = _load(model, cfg['upstream_checkpoint'],
                     ('reader.projector.', 'reader.selector_pointer.', 'reader.pointer_scale'))
    elif stage == 'i3_aligned_downstream':
        info = _load(model, aligned, ('reader.memory_norm.', 'reader.value_bridge.',
                                      'reader.query_projector.', 'reader.pointer_scale'))
    elif stage == 'i4_staged':
        info = dict(source_stage='random', loaded=0)
    else:
        raise ValueError(stage)
    return model, info


def _train(model, train, val, train_indices, val_indices, cfg, output, device,
           stage, enabled, updates, lr, anchors=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mask = configure_trainable(model, enabled)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('No trainable parameters for ' + stage)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 2300 + hash(stage) % 1000)
    every = cfg['probe_every']
    model.eval()
    train0, train_anchor = _metrics(model, train, train_indices)
    val0, val_anchor = _metrics(model, val, val_indices)
    history = [dict(step=0, train=train0, val=val0)]
    with (output / 'training.jsonl').open('w') as f:
        f.write(json.dumps(history[-1], allow_nan=False) + '\n')
    for step in range(1, updates + 1):
        model.train()
        idx = train_indices[rng.randrange(len(train_indices))]
        seed = rng.randrange(2 ** 31)
        logits, meta, _ = factor_logits(model, train, idx, rename=True,
                                        permutation=True, seed=seed)
        positives = torch.tensor([[c in meta['positives'] for c in meta['candidates']]],
                                 dtype=torch.bool, device=device)
        loss = listwise_loss(logits[None], positives, torch.ones_like(positives))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % every == 0 or step == updates:
            model.eval()
            tm, _ = _metrics(model, train, train_indices, train_anchor)
            vm, _ = _metrics(model, val, val_indices, val_anchor)
            row = dict(step=step, loss=float(loss.detach()), grad_norm=float(grad),
                       train=tm, val=vm)
            history.append(row)
            with (output / 'training.jsonl').open('a') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            print('INIT PROBE', stage, step, row, flush=True)
    model.eval()
    final_train, _ = _metrics(model, train, train_indices, train_anchor)
    final_val, _ = _metrics(model, val, val_indices, val_anchor)
    torch.save(dict(stage=stage, config=cfg, model=model.state_dict(), trainable=mask,
                    test_accessed=False, bottleneck_used=False, flow_started=False),
               output / 'checkpoint.pt')
    result = dict(stage=stage, train=final_train, val=final_val, history=history,
                  trainable=mask, updates=updates, learning_rate=lr,
                  test_accessed=False, bottleneck_used=False, flow_started=False)
    write_json(output / 'evaluation.json', result)
    return result


def _run_i4(model, train, val, train_indices, val_indices, cfg, output, device):
    """Cold-start curriculum: raw pointer upstream, bridge, then joint.

    Stage A intentionally uses a bridge-free model.  Optimizing upstream
    representations against a random asymmetric bridge would make the first
    curriculum stage another moving-target experiment rather than the pointer
    warm-up described in the protocol.
    """
    output = Path(output)
    raw = FactorTeacher(cfg, model.encoder, 'old', 'old', bridge_kind='none').to(device)
    seed_all(cfg['seed'] + 411)
    a = _train(raw, train, val, train_indices, val_indices, cfg,
               output / 'a_upstream', device, 'i4_a_upstream', ('upstream',),
               cfg['stage_a_updates'], cfg['learning_rate'])
    bridge = _new_model(cfg, model.encoder, cfg['seed'] + 412, device)
    raw_state, bridge_state = raw.state_dict(), bridge.state_dict()
    selected = {k: v for k, v in raw_state.items() if k in bridge_state
                and bridge_state[k].shape == v.shape
                and (k.startswith('reader.projector.')
                     or k.startswith('reader.selector_pointer.')
                     or k == 'reader.pointer_scale')}
    bridge.load_state_dict(selected, strict=False)
    del raw, model
    stages = [('a_upstream', ('upstream',), cfg['stage_a_updates'], cfg['learning_rate']),
              ('b_bridge', ('downstream',), cfg['stage_b_updates'], cfg['learning_rate']),
              ('c_joint', ('upstream', 'downstream'), cfg['stage_c_updates'],
               cfg['learning_rate'] / cfg['joint_lr_factor'])]
    result = a
    for name, enabled, updates, lr in stages[1:]:
        result = _train(bridge, train, val, train_indices, val_indices, cfg,
                        output / name, device, 'i4_' + name, enabled, updates, lr)
    result['stage'] = 'i4_staged'
    result['curriculum'] = ['a_upstream', 'b_bridge', 'c_joint']
    result['phase_results'] = {'a_upstream': a}
    for name in ('b_bridge', 'c_joint'):
        payload = read_json(output / name / 'evaluation.json')
        result['phase_results'][name] = payload
    write_json(output / 'evaluation.json', result)
    del bridge
    torch.cuda.empty_cache()
    return result


def _run_legacy_e4_audit(cfg, encoder, train, val, observed_train, observed_val,
                         run, device):
    """Replay E4's mixed-prefix recipe as a separate, explicitly labelled audit."""
    legacy = read_json(cfg['legacy_indices_checkpoint'])
    model = _new_model(cfg, encoder, cfg['seed'] + 777, device)
    mixed_train, mixed_val = legacy.get('mixed_train', []), legacy.get('mixed_val', [])
    if len(mixed_train) != cfg.get('tiny_queries', 64) or len(mixed_val) != cfg.get('tiny_queries', 64):
        raise ValueError('legacy index artifact does not contain 64 mixed prefixes')
    result = _train(model, train, val, mixed_train, mixed_val, cfg,
                    run / 'i1_e4_mixed_audit', device, 'i1_e4_mixed_audit',
                    ('upstream', 'downstream'), cfg.get('legacy_updates', 200),
                    cfg['learning_rate'])
    result['protocol'] = 'legacy mixed prefixes (not a matrix cell)'
    result['observed_only_audit'] = {
        'train': _metrics(model, train, observed_train)[0],
        'val': _metrics(model, val, observed_val)[0],
    }
    write_json(run / 'i1_e4_mixed_audit' / 'evaluation.json', result)
    del model
    torch.cuda.empty_cache()
    return result


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing initialization matrix run: ' + str(run))
    run.mkdir(parents=True)
    train, val = LoadedTrajectories(dataset, 'train'), LoadedTrajectories(dataset, 'val')
    if len(train) != cfg['train_scenes'] or len(val) != cfg['validation_scenes']:
        raise ValueError('Unexpected train/validation scene count')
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
    lines = ['# Initialization Path Matrix', '',
             'I0--I4 use the same fixed 64 observed train/validation queries. '
             'Only initialization and freeze/schedule differ. No test, truth labels, '
             'Bottleneck, or Flow is used.', '',
             '| Stage | Initialization/schedule | Val rule | Event | Pre bridge | Post bridge | Pre margin | Post margin |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    descriptions = {
        'i0_aligned_joint': 'aligned B4; joint',
        'i1_cold_joint': 'random; joint',
        'i2_aligned_upstream': 'aligned upstream + random downstream; joint',
        'i3_aligned_downstream': 'random upstream + aligned downstream; joint',
        'i4_staged': 'random; upstream → downstream → low-LR joint',
    }
    for r in results:
        v = r['val']
        lines.append(f"| {r['stage']} | {descriptions[r['stage']]} | {100*v['rule']:.2f}% | "
                     f"{100*v['event']:.2f}% | {100*(v['pre_bridge'] or 0):.2f}% | "
                     f"{100*(v['post_bridge'] or 0):.2f}% | "
                     f"{v.get('pre_margin') if v.get('pre_margin') is not None else '—'} | "
                     f"{v.get('post_margin') if v.get('post_margin') is not None else '—'} |")
    lines += ['', 'I1 is observed-only and therefore is not, by itself, an exact replay of the historical mixed E4 recipe. '
              'The historical mixed audit remains a separate follow-up if cold observed training does not reproduce the old 73% path.',
              'Jitter in pre/post identity and margin is reported in each stage training.jsonl.']
    for r in results:
        lines += ['', '## ' + r['stage'], '', '| Step | Val rule | Event | Pre bridge | Post bridge | Value drift | Candidate drift | Relative alignment |',
                   '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in r.get('history', []):
            v, d = row['val'], row['val']['drift']
            lines.append(f"| {row['step']} | {100*v['rule']:.2f}% | {100*v['event']:.2f}% | "
                         f"{100*(v['pre_bridge'] or 0):.2f}% | {100*(v['post_bridge'] or 0):.2f}% | "
                         f"{d.get('value')} | {d.get('candidate')} | {d.get('relative_alignment')} |")
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder
    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if spec['test_accessed'] or spec['bottleneck_used'] or spec['flow_started']:
        raise ValueError('Initialization matrix scope was changed')
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), prior)
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), prior)
    fixed = read_json(cfg['indices_checkpoint'])
    train_indices, val_indices = fixed['train'], fixed['val']
    if len(train_indices) != cfg['tiny_queries'] or len(val_indices) != cfg['tiny_queries']:
        raise ValueError('Initialization matrix must use fixed tiny indices')
    write_json(run / 'indices.json', dict(train=train_indices, val=val_indices,
                                           source=cfg['indices_checkpoint'], test_accessed=False))
    results = []
    for stage in STAGES:
        model, init_info = _prepare_model(cfg, encoder, stage, device)
        if stage == 'i4_staged':
            result = _run_i4(model, train, val, train_indices, val_indices, cfg,
                             run / stage, device)
        else:
            result = _train(model, train, val, train_indices, val_indices, cfg,
                            run / stage, device, stage, ('upstream', 'downstream'),
                            cfg['updates'], cfg['learning_rate'])
        result['initialization'] = init_info
        results.append(result)
        del model
        torch.cuda.empty_cache()
    if cfg.get('run_legacy_e4_audit', False):
        results.append(_run_legacy_e4_audit(cfg, encoder, train, val,
                                            train_indices, val_indices, run, device))
    write_json(run / 'summary.json', dict(status='completed', stages=results,
                                          allocation=allocation, test_accessed=False,
                                          bottleneck_used=False, flow_started=False))
    write_report(run, results)
    return dict(status='completed', stages=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/initialization_path_matrix.json'))
    parser.add_argument('--dataset', default=str(DATA / 'trajectories/pilot_v1'))
    args = parser.parse_args()
    if args.mode == 'initialize':
        print(initialize(args.run, read_json(args.config), args.dataset))
    else:
        result = run_pipeline(args.run)
        if result['status'] != 'completed':
            raise SystemExit(2)


if __name__ == '__main__':
    main()
