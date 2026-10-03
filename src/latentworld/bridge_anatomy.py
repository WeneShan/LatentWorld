"""Bridge Anatomy Ladder for the real-SGM observed pointer path.

The experiment starts from the trained O3 old/old pointer representation and
keeps its fact projector and observed-event selector frozen.  Each stage then
changes only the value/candidate bridge, so a loss of location identity cannot
be explained by a new encoder learning a different solution. B4 refits the
legacy bridge architecture; the original E4 checkpoint is audited separately.
No simulator truth, test split,
FactReader, TemporalReader, bottleneck, or Flow is touched.
"""

import argparse
import time
from pathlib import Path

import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .observed_factorial import (FactorTeacher, ObservedCorpus,
                                 _balanced_observed, _stage_result, train_stage)
from .training import seed_all
from .v3_metrics import fit_prior
from .v3_training import LoadedTrajectories


STAGES = (
    'b0_raw',
    'b1_value_ln',
    'b2_shared_projection',
    'b3_shared_ln_projection',
    'b4_old_asymmetric',
    'b5_shared_semantic',
)

BRIDGE_KINDS = {
    'b0_raw': 'none',
    'b1_value_ln': 'value_ln',
    'b2_shared_projection': 'shared_projection',
    'b3_shared_ln_projection': 'shared_ln_projection',
    'b4_old_asymmetric': 'old_asymmetric',
    'b5_shared_semantic': 'shared_semantic',
}


def initialize(run, cfg, dataset):
    run = Path(run).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError('Existing bridge anatomy run: ' + str(run))
    run.mkdir(parents=True)
    train = LoadedTrajectories(dataset, 'train')
    val = LoadedTrajectories(dataset, 'val')
    if len(train) != cfg['train_scenes'] or len(val) != cfg['validation_scenes']:
        raise ValueError('Unexpected train/validation scene count')
    prior = fit_prior(train)
    write_json(run / 'config.json', cfg)
    write_json(run / 'prior.json', prior)
    write_json(run / 'run.json', dict(
        config=cfg, dataset=str(Path(dataset).resolve()), dataset_id=digest(train.manifest),
        prior_id=digest(prior), stages=STAGES, test_accessed=False,
        bottleneck_used=False, flow_started=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    (run / 'logs').mkdir()
    return dict(status='initialized', run=str(run), train_scenes=len(train),
                val_scenes=len(val), stages=STAGES)


def _load_matching(model, checkpoint, expected_stage=None, prefixes=None):
    """Load only tensors present with the same shape in ``model``."""
    payload = torch.load(checkpoint, map_location='cpu')
    if expected_stage is not None and payload.get('stage') != expected_stage:
        raise ValueError(f'Checkpoint {checkpoint} has stage {payload.get("stage")}, '
                         f'expected {expected_stage}')
    source = payload['model']
    target = model.state_dict()
    matching = {k: v for k, v in source.items()
                if k in target and target[k].shape == v.shape
                and (prefixes is None or any(k.startswith(prefix) for prefix in prefixes))}
    missing, unexpected = model.load_state_dict(matching, strict=False)
    return dict(loaded=len(matching), missing=missing, unexpected=unexpected,
                source=str(checkpoint), source_stage=payload.get('stage'))


def _freeze_base(model, bridge_kind):
    """Freeze O3 representation/selector; expose only the bridge for training."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if bridge_kind in ('shared_projection', 'shared_ln_projection', 'shared_semantic',
                       'old_asymmetric'):
        for parameter in model.reader.value_bridge.parameters():
            parameter.requires_grad_(True)
    if bridge_kind == 'old_asymmetric':
        for parameter in model.reader.query_projector.parameters():
            parameter.requires_grad_(True)
    if bridge_kind == 'shared_semantic':
        for parameter in model.reader.identity_bridge.parameters():
            parameter.requires_grad_(True)
        # Keep the identity residual explicit for the rescue test.  A trainable
        # gate could simply turn this channel off and hide the failure.
        model.reader.identity_scale.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def _stage_model(cfg, encoder, stage, device, base_checkpoint):
    kind = BRIDGE_KINDS[stage]
    model = FactorTeacher(cfg, encoder, 'old', 'old', bridge_kind=kind).to(device)
    # Every stage shares exactly the trained O3 fact projector and selector.
    # All trainable bridges initialize independently and get the same budget.
    # Transplanting a trained E4 bridge into O3 coordinates would be confounded.
    base_info = _load_matching(model, base_checkpoint, expected_stage='o3_old_old')
    load_info = dict(base=base_info)
    trainable = _freeze_base(model, kind)
    return model, load_info, trainable


def _run_stage(model, train, val, train_indices, val_indices, cfg, stage, output,
               device, trainable):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # This is the fixed-representation identity audit before optimization.
    initial_dir = output / 'initial'
    initial = _stage_result(model, train, val, train_indices, val_indices, initial_dir)
    write_json(output / 'initial_evaluation.json', initial)
    if trainable:
        result = train_stage(model, train, val, train_indices, val_indices, cfg, stage,
                             output, device, recipe='factor', updates=cfg['updates'])
    else:
        # B0 and B1 are evaluated without fitting any new
        # representation.  Their checkpoint remains auditable and deterministic.
        torch.save(dict(stage=stage, config=cfg, model=model.state_dict(),
                        test_accessed=False, bottleneck_used=False, flow_started=False),
                   output / 'checkpoint.pt')
        result = dict(initial)
        result.update(stage=stage, best_train_rule=result['train']['rule_agreement'],
                      updates=0, recipe='frozen_bridge')
        write_json(output / 'evaluation.json', result)
        write_json(output / 'status.json', dict(status='completed', stage=stage, updates=0,
                                                test_accessed=False, bottleneck_used=False,
                                                flow_started=False))
    bridge = result['probes']['val'].get('bridge_reference')
    ref = (result['probes']['val']['location_reference']['after_accuracy']
           if bridge is None else bridge['post_bridge_accuracy'])
    checks = dict(
        reference=ref >= cfg['probe_gate'],
        rule=(result['val']['rule_agreement'] or 0.) >= cfg['val_gate'],
        moved=(result['val']['groups'].get('moved') or 0.) >= cfg['moved_gate'],
        id_renamed=(result['id_renamed']['rule_agreement'] or 0.) >= cfg['id_gate'],
        candidate_permutation=result['candidate_permutation']['top_set_consistency'] == 1.,
        memory_dependence=result['zero_memory']['agreement_gain'] > .2)
    result['bridge_gate'] = dict(checks, passed=all(checks.values()))
    write_json(output / 'evaluation.json', result)
    write_json(output / 'status.json', dict(status='completed', stage=stage,
        gate=result['bridge_gate'], updates=result['updates'], test_accessed=False,
        bottleneck_used=False, flow_started=False))
    return result, initial


def _pct(value):
    return '—' if value is None else f'{100 * value:.2f}%'


def write_report(run, results):
    lines = [
        '# Bridge Anatomy Ladder', '',
        'Fixed 64 observed train/validation queries.  O3 old/old fact projector and '
        'observed selector are frozen; B2/B3/B4/B5 bridge parameters are fitted '
        'independently with the same 250-update recipe. The exact legacy E4 '
        'checkpoint is audited separately. No test, truth labels, FactReader, '
        'TemporalReader, bottleneck, or Flow is used.', '',
        '| Stage | Bridge | Val rule | Moved | ID rename | Pre-bridge ref | Post-bridge ref | Signed margin | Post selector | Attn max | Event | Gate |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for result in results:
        val = result['val']
        probe = result['probes']['val']
        bridge = probe.get('bridge_reference')
        post = (probe['location_reference']['after_accuracy'] if bridge is None
                else bridge['post_bridge_accuracy'])
        margin = (probe['location_reference']['after_margin'] if bridge is None
                  else bridge['post_bridge_margin'])
        selector = None if bridge is None else bridge['post_selector_accuracy']
        attention = None if bridge is None else bridge['attention_max']
        pre = (probe['location_reference']['after_accuracy'] if bridge is None
               else bridge['pre_bridge_accuracy'])
        lines.append(
            f"| {result['stage']} | {BRIDGE_KINDS[result['stage']]} | "
            f"{_pct(val['rule_agreement'])} | {_pct(val['groups'].get('moved'))} | "
            f"{_pct(result['id_renamed']['rule_agreement'])} | "
            f"{_pct(pre)} | {_pct(post)} | "
            f"{('—' if margin is None else f'{margin:.4f}')} | "
            f"{_pct(selector)} | {('—' if attention is None else f'{attention:.3f}')} | "
            f"{_pct(probe['event_selection']['accuracy'])} | "
            f"{'PASS' if result.get('bridge_gate', {}).get('passed') else 'FAIL'} |")
    lines += [
        '',
        'The bridge reference probe uses the oracle latest event and therefore '
        'measures the value/candidate interface separately from soft event attention.',
        'Pre-bridge ref uses the frozen O3 representations; post-bridge ref uses the same '
        'oracle latest event with the configured value/candidate transform.',
        'B4 refits the legacy asymmetric bridge: value LayerNorm + 512→256 projection '
        'against query-side binding-record FeatureProjector candidates.',
        'A B4-only drop localizes the combined legacy bridge and candidate serialization; '
        'it does not isolate matrix asymmetry alone.',
        'B5 is a diagnostic identity-residual rescue on direct event evidence, '
        'not an implementation of a latent-memory Reader. Zero intervention '
        'removes both projected values and event identity residuals.',
        'Signed margin = best positive cosine minus best negative cosine. '
        'Margins are null when no negative candidate exists.']
    lines += ['', 'Candidate consistency and memory dependence:', '',
              '| Stage | Candidate top-set | Normal minus zero |',
              '|---|---:|---:|']
    for result in results:
        lines.append(f"| {result['stage']} | {_pct(result['candidate_permutation']['top_set_consistency'])} | "
                     f"{100 * result['zero_memory']['agreement_gain']:.2f} pp |")
    (Path(run) / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def run_pipeline(run):
    from .cli import require_allocation
    from .model import TextEncoder

    allocation = require_allocation()
    run = Path(run)
    spec = read_json(run / 'run.json')
    cfg = spec['config']
    if spec['test_accessed'] or spec['bottleneck_used'] or spec['flow_started']:
        raise ValueError('Bridge anatomy scope was changed')
    device = torch.device('cuda')
    seed_all(cfg['seed'])
    encoder = TextEncoder(device, cfg['text_encoder_path'], pool_max_length=128)
    prior = read_json(run / 'prior.json')
    train = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'train'), prior)
    val = ObservedCorpus(LoadedTrajectories(spec['dataset'], 'val'), prior)
    train_indices = _balanced_observed(train, cfg['tiny_queries'], cfg['seed'] + 701)
    val_indices = _balanced_observed(val, cfg['tiny_queries'], cfg['seed'] + 1701)
    write_json(run / 'indices.json', dict(train=train_indices, val=val_indices,
                                           train_observed=len(train.observed),
                                           val_observed=len(val.observed),
                                           test_accessed=False))
    base = Path(cfg['base_checkpoint'])
    legacy = Path(cfg['legacy_checkpoint'])
    # Replay the original E4 model on its saved mixed tiny artifacts. This is
    # an audit of existing weights, not a trained B-stage in O3 coordinates.
    legacy_indices = read_json(legacy.parent.parent / 'indices.json')
    legacy_model = FactorTeacher(cfg, encoder, 'old', 'old', bridge=True).to(device)
    payload = torch.load(legacy, map_location='cpu')
    if payload.get('stage') != 'e4_exact_d1':
        raise ValueError('Unexpected legacy checkpoint stage')
    legacy_model.load_state_dict(payload['model'], strict=True)
    legacy_result = _stage_result(legacy_model, train, val,
        legacy_indices['mixed_train'], legacy_indices['mixed_val'], run / 'legacy_e4_audit')
    write_json(run / 'legacy_e4_audit' / 'provenance.json', dict(
        checkpoint=str(legacy), indices=str(legacy.parent.parent / 'indices.json'),
        stage='e4_exact_d1', updates=0))
    del legacy_model
    results, initial_results = [], []
    for stage in STAGES:
        seed_all(cfg['seed'])
        model, load_info, trainable = _stage_model(cfg, encoder, stage, device, base)
        output = run / stage
        result, initial = _run_stage(model, train, val, train_indices, val_indices,
                                     cfg, stage, output, device, trainable)
        result['load_info'] = load_info
        result['trainable_parameter_count'] = sum(p.numel() for p in trainable)
        initial['stage'] = stage
        initial['load_info'] = load_info
        initial_results.append(initial)
        results.append(result)
        write_json(output / 'evaluation.json', result)
        del model
        torch.cuda.empty_cache()
        write_report(run, results)
        if stage == 'b0_raw' and not result['bridge_gate']['passed']:
            write_json(run / 'summary.json', dict(status='control_failed', stages=results,
                allocation=allocation, test_accessed=False, bottleneck_used=False, flow_started=False))
            return dict(status='control_failed')
    write_json(run / 'initial_summary.json', dict(stages=initial_results,
                                                  test_accessed=False, bottleneck_used=False,
                                                  flow_started=False))
    first_drop = next((r['stage'] for r in results if not r['bridge_gate']['reference']), None)
    write_json(run / 'summary.json', dict(status='completed', stages=results,
                                          first_reference_gate_failure=first_drop,
                                          legacy_audit='legacy_e4_audit/evaluation.json',
                                          allocation=allocation, test_accessed=False,
                                          bottleneck_used=False, flow_started=False))
    write_report(run, results)
    return dict(status='completed', stages=len(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('initialize', 'run'))
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/bridge_anatomy.json'))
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
