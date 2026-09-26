"""Versioned artifacts and provenance. No GLM weights in task checkpoints."""
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .flow_model import FlowStudent, FullHistoryTeacher, StructuredReader
from .glm_teacher import FrozenGLM, GLM_REVISION
from .model import TextEncoder


FORMAT = 2


def validate_config(cfg):
    if cfg.get('format_version') != FORMAT or cfg.get('method') != 'latentworld_flow':
        raise ValueError('Expected v2 latentworld_flow config; use legacy_cli for v1')
    if cfg.get('glm_revision', GLM_REVISION) != GLM_REVISION:
        raise ValueError('The GLM source and weights must use the pinned revision')
    for key in ('slots', 'dimension', 'hidden', 'heads', 'depth', 'ode_steps', 'unroll'):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError('Invalid configuration: ' + key)
    if cfg['hidden'] % cfg['heads'] or cfg['dimension'] % cfg.get('bottleneck_heads', 8):
        raise ValueError('Attention dimensions must be divisible by heads')
    if not 0 < cfg['flow_delta'] <= 1 or cfg['noise_sigma'] <= 0 or not 0 <= cfg['self_condition_probability'] <= 1:
        raise ValueError('Invalid flow configuration')


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def state_id(state, metadata):
    result = hashlib.sha256(digest(metadata).encode())
    for key, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        result.update((key + str(t.shape) + str(t.dtype)).encode())
        result.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def source_manifest():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('src/latentworld', 'vendor/chatglm3', 'vendor/elf/src/modules',
                           'vendor/sgm/memsearch', 'configs', 'scripts')
            for p in sorted((ROOT / folder).rglob('*')) if p.is_file() and p.suffix in ('.py', '.json', '.slurm')}


def asset_identity():
    paths = {'dataset': DATA / 'models/manifest.json', 'model': ROOT.parent / 'model/manifest.json'}
    manifests = {name: read_json(path) for name, path in paths.items() if path.exists()}
    return digest(manifests) if manifests else 'not-recorded'


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith('llm.')}


def load_teacher_state(model, state):
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(not key.startswith('llm.') for key in result.missing_keys):
        raise ValueError('Teacher checkpoint does not match the model: %s' % result)


def read_checkpoint(path, phase=None):
    saved = torch.load(path, map_location='cpu')
    if saved.get('format_version') != FORMAT:
        raise ValueError('Not a v2 checkpoint; v1 remains available through legacy_cli')
    if phase is not None and saved['phase'] != phase:
        raise ValueError('Expected %s checkpoint, got %s' % (phase, saved['phase']))
    return saved


def build_teacher(cfg, device, pretrained=True):
    validate_config(cfg)
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    llm = FrozenGLM.from_local(cfg.get('glm_path', ROOT.parent / 'model/chatglm3-6b-32k'), device,
                              dtype=getattr(torch, cfg.get('glm_dtype', 'bfloat16')),
                              gradient_checkpointing=cfg.get('glm_gradient_checkpointing', True))
    teacher = FullHistoryTeacher(cfg, encoder, llm).to(device)
    if pretrained:
        teacher.reader.backbone.load_pretrained(cfg.get('elf_path'))
    return teacher


def student_from_teacher(saved, device, encoder=None, pretrained=True):
    if saved.get('phase') != 'teacher' or 'target_space_id' not in saved:
        raise ValueError('Student requires a completed Teacher checkpoint')
    cfg = saved['config']
    encoder = encoder or TextEncoder(device, cfg.get('text_encoder_path'))
    reader = StructuredReader(cfg, encoder)
    reader.load_state_dict({k[len('reader.'):]: v for k, v in saved['model'].items() if k.startswith('reader.')})
    student = FlowStudent(cfg, encoder, reader, saved['model']['bottleneck.queries']).to(device)
    if pretrained:
        student.writer.backbone.load_pretrained(cfg.get('elf_path'))
    return student


def load_student(path, device, encoder=None):
    saved = read_checkpoint(path)
    if saved['phase'] not in ('student', 'rollout', 'deployment'):
        raise ValueError('Expected a Student or deployment checkpoint')
    cfg = saved['config']
    encoder = encoder or TextEncoder(device, cfg.get('text_encoder_path'))
    coordinates = saved['model']['writer.coordinates']
    student = FlowStudent(cfg, encoder, StructuredReader(cfg, encoder), coordinates).to(device)
    student.load_state_dict(saved['model'])
    return student.eval(), saved


def export_student(source, output):
    output = Path(output)
    if output.suffix not in ('.pt', '.pth'):
        raise ValueError('Deployment output must end in .pt or .pth')
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError(output)
    saved = read_checkpoint(source)
    if saved['phase'] not in ('student', 'rollout'):
        raise ValueError('Only Student checkpoints can be exported')
    keys = ('format_version', 'method', 'seed', 'slots', 'dimension', 'hidden', 'depth', 'heads',
            'reference_dimension', 'candidate_dropout', 'gradient_checkpointing', 'noise_sigma',
            'flow_delta', 'self_condition_probability', 'ode_steps', 'bf16', 'text_encoder_path', 'search_limit')
    cfg = {k: saved['config'][k] for k in keys if k in saved['config']}
    payload = {'format_version': FORMAT, 'phase': 'deployment', 'config': cfg, 'model': saved['model'],
               'target_space_id': saved['target_space_id'], 'source_checkpoint': str(source),
               'dependencies': ['frozen_t5_text_encoder'], 'asset_identity': saved.get('asset_identity')}
    atomic_save(output, payload)
    write_json(output.with_suffix('.json'), {k: v for k, v in payload.items() if k != 'model'})
