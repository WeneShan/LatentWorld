"""Freeze/unfreeze matrix for coordinate drift in the Direct Reader.

J0--J4 all start from the same aligned B4 checkpoint.  The O3 fact projector,
old observed selector, and legacy value/candidate bridge are thereby in one
known coordinate system before a single parameter group is opened.  The run
only uses observed rule imitation on the fixed tiny split; it never starts a
bottleneck or Flow model and never reads test data.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import DATA, ROOT, digest, read_json, write_json
from .observed_factorial import (
    FactorTeacher, ObservedCorpus, _balanced_observed, _probe_summary,
    _location_records, _summary, evaluate_factor, factor_logits, listwise_loss,
)
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = (
    'j0_bridge',
    'j1_selector_bridge',
    'j2_representation_bridge',
    'j3_upstream',
    'j4_joint',
)


def _groups(model):
    """Parameter groups used by the freeze matrix.

    ``bridge`` includes the value projection, query-side candidate projector,
    and pointer temperature because those are the learned candidate scorer.
    ``selector`` is exactly the trainable subset of the old selector.  The
    selector's unused prior/location parameters and the encoder are always
    frozen in this diagnostic.
    """
    names = [name for name, _ in model.named_parameters()]
    return {
        'representation': [n for n in names if n.startswith('reader.projector.')],
        'selector': [n for n in names if n.startswith((
            'reader.selector_pointer.object.', 'reader.selector_pointer.object_extra.',
            'reader.selector_pointer.object_scale',
            'reader.selector_pointer.recency_scale'))],
        # Keep pointer_scale frozen: the aligned B4 checkpoint was trained
        # with the scorer temperature fixed, so opening it would add a second
        # moving target to every matrix cell.
        'bridge': [n for n in names if n.startswith((
            'reader.value_bridge.', 'reader.query_projector.'))],
    }


def configure_trainable(model, stage):
    """Apply one J-stage mask and return the exact names opened."""
    if stage not in STAGES:
        raise ValueError(f'Unknown joint stage: {stage}')
    groups = _groups(model)
    enabled = {
        'j0_bridge': {'bridge'},
        'j1_selector_bridge': {'selector', 'bridge'},
        'j2_representation_bridge': {'representation', 'bridge'},
        'j3_upstream': {'representation', 'selector'},
        'j4_joint': {'representation', 'selector', 'bridge'},
    }[stage]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for group_name in enabled:
        for name in groups[group_name]:
            parameter = dict(model.named_parameters())[name]
            parameter.requires_grad_(True)
            trainable.append(name)
    return dict(stage=stage, enabled=sorted(enabled), groups=groups,
                trainable_names=sorted(trainable),
                trainable_parameter_count=sum(
                    dict(model.named_parameters())[n].numel() for n in trainable))


def _load_aligned(model, checkpoint):
    payload = torch.load(checkpoint, map_location='cpu')
    if payload.get('stage') != 'b4_old_asymmetric':
        raise ValueError(f'Expected b4_old_asymmetric checkpoint, got {payload.get("stage")}')
    model.load_state_dict(payload['model'], strict=True)
    return dict(source_stage=payload['stage'], loaded=len(payload['model']),
                stage=payload['stage'], checkpoint=str(checkpoint),
                best_train_rule=payload.get('best_train_rule'),
                test_accessed=payload.get('test_accessed', True),
                bottleneck_used=payload.get('bottleneck_used', True),
                flow_started=payload.get('flow_started', True))


def _target_coordinates(model, corpus, indices):
    """Capture the current value/candidate coordinates for latest facts."""
    coordinates = {}
    for index in indices:
        logits, meta, memory = factor_logits(model, corpus, index)
        query = model.reader.reader_query
        latest = max(f['event_time'] for f in model.reader.facts
                     if f['description'] == query.subject)
        target = {f['location'] for f in model.reader.facts
                  if f['description'] == query.subject and f['event_time'] == latest}
        event_ids = [j for j, f in enumerate(model.reader.facts)
                     if f['description'] == query.subject and f['event_time'] == latest]
        candidate_ids = [j for j, location in enumerate(query.candidates)
                         if location in target]
        if not event_ids or not candidate_ids:
            continue
        by_id = {r['location']: r for r in _location_records(model.reader.context)}
        raw_candidates = model.reader.projector([by_id[c] for c in query.candidates])
        values = model.reader.bridge_values(memory)
        candidates = model.reader.candidate_values(query)
        raw_value = memory[:, event_ids].mean(dim=1).squeeze(0).detach().cpu()
        raw_candidate = raw_candidates[:, candidate_ids].mean(dim=1).squeeze(0).detach().cpu()
        value = values[:, event_ids].mean(dim=1).squeeze(0).detach().cpu()
        candidate = candidates[:, candidate_ids].mean(dim=1).squeeze(0).detach().cpu()
        coordinates[index] = dict(
            raw_value=raw_value, raw_candidate=raw_candidate,
            value=value, candidate=candidate,
            alignment=float(F.cosine_similarity(value, candidate, dim=0)),
            location=sorted(target), subject=query.subject,
            logits=logits.detach().cpu(), candidates=list(meta['candidates']))
    return coordinates


def _drift(coordinates, anchors):
    value, candidate, alignment = [], [], []
    for index, current in coordinates.items():
        anchor = anchors.get(index)
        if anchor is None:
            continue
        value.append(cosine_distance(current['value'], anchor['value']))
        candidate.append(cosine_distance(current['candidate'], anchor['candidate']))
        alignment.append(float(1. - current['alignment']))
    mean = lambda values: sum(values) / len(values) if values else None
    return dict(count=len(value), value=mean(value), candidate=mean(candidate),
                relative_alignment=mean(alignment))


def cosine_distance(current, anchor):
    """Mean cosine distance over matching representation rows."""
    current, anchor = current.float(), anchor.float()
    if current.shape != anchor.shape:
        raise ValueError(f'Coordinate shape mismatch: {current.shape} vs {anchor.shape}')
    current = current.reshape(-1, current.shape[-1])
    anchor = anchor.reshape(-1, anchor.shape[-1])
    return float((1. - F.cosine_similarity(current, anchor, dim=-1)).mean())


def build_model(cfg, encoder, stage, checkpoint, device):
    """Construct an independently-owned matrix cell from one B4 anchor."""
    if stage not in STAGES:
        raise ValueError(f'Unknown joint stage: {stage}')
    model = FactorTeacher(cfg, encoder, 'old', 'old', bridge_kind='old_asymmetric').to(device)
    info = _load_aligned(model, checkpoint)
    configure_trainable(model, stage)
    return model, info


@torch.no_grad()
def snapshot(model, corpus, indices, anchors=None):
    """Read-only public probe used for step-zero and drift diagnostics."""
    metrics, coordinates = _metrics(model, corpus, indices, anchors)
    rows, _, _, _ = evaluate_factor(model, corpus, indices)
    return dict(metrics=dict(event=metrics['event'], pre_bridge=metrics['pre_bridge'],
                             post_bridge=metrics['post_bridge'],
                             rule=metrics['rule'],
                             drift_value=metrics['drift']['value'],
                             drift_candidate=metrics['drift']['candidate']),
                rows=rows), coordinates


@torch.no_grad()
def _metrics(model, corpus, indices, anchors=None):
    rows, pa, pb, pc = evaluate_factor(model, corpus, indices, probes=True)
    probe = _probe_summary(pa, pb, pc)
    coords = _target_coordinates(model, corpus, indices)
    drift = _drift(coords, anchors) if anchors is not None else dict(count=0,
        value=0., candidate=0., relative_alignment=0.)
    bridge = probe.get('bridge_reference') or {}
    return dict(rule=_summary(rows)['rule_agreement'],
                event=probe['event_selection']['accuracy'],
                pre_bridge=bridge.get('pre_bridge_accuracy'),
                post_bridge=bridge.get('post_bridge_accuracy'),
                post_selector=bridge.get('post_selector_accuracy'),
                pre_margin=bridge.get('pre_bridge_margin'),
                post_margin=bridge.get('post_bridge_margin'),
                attention_max=bridge.get('attention_max'),
                drift=drift), coords


def _update_summary(model, corpus, indices, anchors):
    metrics, coords = _metrics(model, corpus, indices, anchors)
    return metrics, coords


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing joint optimization run: ' + str(run))
    run.mkdir(parents=True)
    train = LoadedTrajectories(dataset, 'train')
    val = LoadedTrajectories(dataset, 'val')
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
    return dict(status='initialized', run=str(run), stages=STAGES,
                train_scenes=len(train), val_scenes=len(val))


def _train_stage(model, train, val, train_indices, val_indices, cfg, stage, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mask = configure_trainable(model, stage)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=1e-4)
    rng = random.Random(cfg['seed'] + 913)
    probe_every = cfg['probe_every']
    # Step 0 is the common B4-aligned initialization for this independent stage.
    model.eval()
    val0, val_anchors = _metrics(model, val, val_indices)
    train0, train_anchors = _metrics(model, train, train_indices)
    history = [dict(step=0, train=train0, val=val0)]
    with (output / 'training.jsonl').open('w') as stream:
        stream.write(json.dumps(history[-1], allow_nan=False) + '\n')
    for step in range(1, cfg['updates'] + 1):
        model.train()
        index = train_indices[rng.randrange(len(train_indices))]
        seed = rng.randrange(2 ** 31)
        logits, meta, _ = factor_logits(model, train, index, rename=True,
                                        permutation=True, seed=seed)
        positives = torch.tensor([[c in meta['positives'] for c in meta['candidates']],
                                  ], dtype=torch.bool, device=device)
        loss = listwise_loss(logits[None], positives, torch.ones_like(positives))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % probe_every == 0 or step == cfg['updates']:
            model.eval()
            train_m, _ = _metrics(model, train, train_indices, train_anchors)
            val_m, _ = _metrics(model, val, val_indices, val_anchors)
            row = dict(step=step, loss=float(loss.detach()), grad_norm=float(grad),
                       train=train_m, val=val_m)
            history.append(row)
            with (output / 'training.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            print('JOINT PROBE', stage, step, row, flush=True)
    model.eval()
    final_train, _ = _metrics(model, train, train_indices, train_anchors)
    final_val, _ = _metrics(model, val, val_indices, val_anchors)
    torch.save(dict(stage=stage, config=cfg, model=model.state_dict(),
                    trainable=mask, initial_checkpoint=cfg['aligned_checkpoint'],
                    test_accessed=False, bottleneck_used=False, flow_started=False),
               output / 'checkpoint.pt')
    result = dict(stage=stage, train=final_train, val=final_val, history=history,
                  trainable=mask, updates=cfg['updates'],
                  test_accessed=False, bottleneck_used=False, flow_started=False)
    write_json(output / 'evaluation.json', result)
    write_json(output / 'status.json', dict(status='completed', stage=stage,
        updates=cfg['updates'], test_accessed=False, bottleneck_used=False,
        flow_started=False, trainable=mask))
    return result


def write_report(run, results):
    lines = [
        '# Joint Optimization Freeze Matrix', '',
        'Every stage starts from the same aligned B4 checkpoint and uses the '
        'same 64 observed train/validation queries, seed, optimizer, learning '
        'rate, and update count. Probes are recorded during training. No test, '
        'simulator truth, bottleneck, or Flow is used.', '',
        '| Stage | Enabled groups | Val rule | Event | Pre bridge | Post bridge | Value drift | Candidate drift | Relative alignment drift |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for result in results:
        v = result['val']
        d = v['drift']
        lines.append(f"| {result['stage']} | {', '.join(result['trainable']['enabled'])} | "
                     f"{100 * v['rule']:.2f}% | {100 * v['event']:.2f}% | "
                     f"{100 * (v['pre_bridge'] or 0):.2f}% | "
                     f"{100 * (v['post_bridge'] or 0):.2f}% | "
                     f"{d['value']:.4f} | {d['candidate']:.4f} | {d['relative_alignment']:.4f} |")
    lines += ['', 'The per-update JSONL contains step-0 anchors and all configured probe steps. '
              'A rising value/candidate drift with falling post-bridge identity indicates '
              'coordinate drift; a falling rule score while probes stay high indicates '
              'the final objective or routing rather than identity preservation.', '']
    for result in results:
        lines.append(f"## {result['stage']}")
        lines.append('')
        lines.append('| Step | Train rule | Val rule | Event | Pre bridge | Post bridge | Value drift | Candidate drift | Relative alignment |')
        lines.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for row in result['history']:
            v = row['val']; d = v['drift']
            lines.append(f"| {row['step']} | {100 * row['train']['rule']:.2f}% | {100 * v['rule']:.2f}% | "
                         f"{100 * v['event']:.2f}% | {100 * (v['pre_bridge'] or 0):.2f}% | "
                         f"{100 * (v['post_bridge'] or 0):.2f}% | {d['value']:.4f} | "
                         f"{d['candidate']:.4f} | {d['relative_alignment']:.4f} |")
        lines.append('')
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder

    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if spec['test_accessed'] or spec['bottleneck_used'] or spec['flow_started']:
        raise ValueError('Joint optimization scope was changed')
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), prior)
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), prior)
    fixed = read_json(cfg['indices_checkpoint'])
    train_indices, val_indices = fixed['train'], fixed['val']
    if len(train_indices) != cfg['tiny_queries'] or len(val_indices) != cfg['tiny_queries']:
        raise ValueError('Joint matrix must use the saved fixed tiny indices')
    write_json(run / 'indices.json', dict(train=train_indices, val=val_indices,
                                           source=cfg['indices_checkpoint'], test_accessed=False))
    results = []
    for stage in STAGES:
        seed_all(cfg['seed'])
        model = FactorTeacher(cfg, encoder, 'old', 'old', bridge=True).to(device)
        payload = _load_aligned(model, cfg['aligned_checkpoint'])
        result = _train_stage(model, train, val, train_indices, val_indices, cfg,
                              stage, run / stage, device)
        result['checkpoint'] = payload
        results.append(result)
        del model
        torch.cuda.empty_cache()
    write_json(run / 'summary.json', dict(status='completed', stages=results,
        allocation=allocation, aligned_checkpoint=cfg['aligned_checkpoint'],
        test_accessed=False, bottleneck_used=False, flow_started=False))
    write_report(run, results)
    return dict(status='completed', stages=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/joint_optimization.json'))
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
