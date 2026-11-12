"""Immutable v4 target identities, validated checkpoints, and deployment export."""
from pathlib import Path
import hashlib

import torch
from torch import nn

from .belief_data import SCHEMA_ID
from .common import digest
from .flow_artifacts import atomic_save, model_state, state_id, rng_state, restore_rng

FORMAT = 4


class LatentNormalizer(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        mean, scale = torch.as_tensor(mean).float().reshape(1, 1, -1), torch.as_tensor(scale).float().reshape(1, 1, -1)
        if mean.shape != scale.shape or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Invalid frozen latent normalization')
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale.clamp_min(1e-4))

    def normalize(self, value):
        return (value - self.mean.to(value)) / self.scale.to(value)

    def denormalize(self, value):
        return value * self.scale.to(value) + self.mean.to(value)

    def state(self):
        return dict(mean=self.mean.flatten().tolist(), scale=self.scale.flatten().tolist())

    @classmethod
    def from_state(cls, state):
        return cls(state['mean'], state['scale'])


def validate_config(cfg, *, production=False):
    if cfg.get('format_version') != 4 or cfg.get('method') != 'privileged_state_flow_belief':
        raise ValueError('Expected belief v4 configuration')
    if cfg.get('particles') != 4 or (production and (cfg['slots'], cfg['dimension']) != (128, 512)):
        raise ValueError('Production memory is four 128 x 512 particles')
    for name in ('slots', 'dimension', 'hidden', 'heads', 'depth', 'ode_steps',
                 'teacher_updates', 'flow_updates', 'rollout_updates', 'checkpoint_every', 'validation_every'):
        if not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError('Invalid positive configuration: ' + name)
    if (not isinstance(cfg.get('queries_per_state'), int) or
            cfg['queries_per_state'] < 0 or
            cfg['queries_per_state'] == 0 and not cfg.get('all_state_queries', False)):
        raise ValueError('queries_per_state must be positive unless all_state_queries is enabled')
    if cfg['hidden'] % cfg['heads'] or cfg['dimension'] % cfg['bottleneck_heads'] or cfg['decoder_width'] % cfg['decoder_heads']:
        raise ValueError('Invalid attention dimensions')
    if cfg['noise_sigma'] <= 0 or not 0 <= cfg['self_condition_probability'] <= 1:
        raise ValueError('Invalid flow path configuration')
    if not 0 < cfg['training_fraction'] <= .75 or cfg['rollout_unroll'] < 1:
        raise ValueError('Reserve time for evaluation and checkpointing')


def target_identity(state, cfg, dataset_id, assets):
    return state_id(state, dict(config=cfg, schema_id=SCHEMA_ID, dataset_id=dataset_id, assets=assets))


def target_space_id(state, metadata):
    return state_id(state, metadata)


def read_checkpoint(path, phase=None):
    saved = torch.load(path, map_location='cpu')
    if saved.get('format_version') != FORMAT or saved.get('schema_id') != SCHEMA_ID or saved['config'].get('format_version') != FORMAT:
        raise ValueError('Expected a compatible v4 artifact; legacy targets cannot be reused')
    if phase is not None and saved.get('phase') != phase:
        raise ValueError('Expected %s, got %s' % (phase, saved.get('phase')))
    if saved.get('test_used_for_training'):
        raise ValueError('Artifact trained on test data is invalid')
    return saved


def require_gate(saved, phase):
    gate = saved.get('quality_gate', {})
    allowed = {'privileged_teacher': 'authorizes_flow', 'flow': 'authorizes_rollout', 'rollout': 'authorizes_test'}[phase]
    if (saved.get('phase') != phase or not gate.get('passed') or not gate.get(allowed)
            or gate.get('scope') != 'full_validation' or not gate.get('checks')
            or not all(gate['checks'].values())):
        raise ValueError('Complete %s validation gate required' % phase)
    if not saved.get('target_space_id'):
        raise ValueError('Missing frozen target identity')
    if phase == 'privileged_teacher':
        expected = target_identity(saved['model'], saved['config'], saved['dataset_id'], saved['assets'])
        if saved['target_space_id'] != expected:
            raise ValueError('Teacher target content hash mismatch')
    else:
        if digest(saved['normalization']) != saved.get('normalization_id'):
            raise ValueError('Latent normalization checksum mismatch')
        expected = state_id(saved['model'], dict(config=saved['config'], target=saved['target_space_id'],
                                                normalization_id=saved['normalization_id']))
        if saved.get('model_id') != expected:
            raise ValueError('Gated model weights were modified after validation')


def export_student(checkpoint, output):
    saved = read_checkpoint(checkpoint, 'rollout')
    require_gate(saved, 'rollout')
    if Path(output).exists():
        raise FileExistsError(output)
    if any(k.startswith(('teacher.', 'bottleneck.', 'llm.')) for k in saved['model']):
        raise ValueError('Privileged encoder cannot be exported')
    keys = ('format_version', 'schema_id', 'config', 'model', 'model_id', 'normalization',
            'normalization_id', 'target_space_id', 'dataset_id', 'assets', 'quality_gate', 'baseline_prior')
    payload = {key: saved[key] for key in keys}
    payload.update(phase='deployment', validation_phase='rollout', privileged_encoder_included=False)
    atomic_save(output, payload)
    return dict(status='completed', output=str(output), target_space_id=saved['target_space_id'])


def source_identity():
    from .common import ROOT
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'src/latentworld').glob('*.py'))}


def student_payload(model, phase, teacher_saved, dataset_id, validation, gate, prior):
    """The hash binds validation to the weights AND frozen target space."""
    state, normalization = model_state(model), model.normalizer.state()
    normalization_id = digest(normalization)
    target_id = teacher_saved['target_space_id']
    return dict(format_version=FORMAT, schema_id=SCHEMA_ID, phase=phase,
                config=model.cfg, model=state, target_space_id=target_id,
                normalization=normalization, normalization_id=normalization_id,
                model_id=state_id(state, dict(config=model.cfg, target=target_id,
                                            normalization_id=normalization_id)),
                dataset_id=dataset_id, assets=teacher_saved['assets'],
                baseline_prior=prior, validation=validation, quality_gate=gate,
                privileged_encoder_included=False, test_used_for_training=False)


def asset_identity(cfg):
    from .common import DATA
    # Hash actual local model files once per CLI launch; no remote download.
    result = {}
    root = Path(cfg.get('text_encoder_path') or DATA / 'models/t5_small')
    paths = [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.json', '.model', '.bin', '.safetensors')]
    if cfg.get('load_elf_pretrained'):
        paths.append(Path(cfg.get('elf_checkpoint') or DATA / 'models/elf_xsum/checkpoint_39800'))
    for p in sorted(paths):
        h = hashlib.sha256()
        with p.open('rb') as stream:
            for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(part)
        result[str(p)] = h.hexdigest()
    if not result:
        raise FileNotFoundError('Missing local frozen text encoder assets')
    return result
