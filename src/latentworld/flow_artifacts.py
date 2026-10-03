"""Versioned artifacts and provenance. No GLM weights in task checkpoints."""
import hashlib
from pathlib import Path
import random

import numpy as np
import torch

from .common import DATA, ROOT, digest, read_json, write_json
from .flow_model import FlowStudent, FullHistoryTeacher, make_reader
from .glm_teacher import FrozenGLM, GLM_REVISION
from .model import TextEncoder


FORMAT = 2


def validate_config(cfg):
    if cfg.get('format_version') not in (2, 3) or cfg.get('method') != 'latentworld_flow':
        raise ValueError('Expected v2/v3 latentworld_flow config; use legacy_cli for v1')
    if cfg['format_version'] == 3 and cfg.get('reader_type') not in ('memory_cross_attention', 'fact_time_attention'):
        raise ValueError('v3 requires a memory-only Reader')
    backend = cfg.get('teacher_backend', 'glm')
    if backend not in ('glm', 'task_history', 'state_history'):
        raise ValueError('Unsupported Teacher backend: ' + str(backend))
    if backend == 'task_history' and (cfg['format_version'] != 3 or
            cfg.get('history_depth', 2) < 1 or cfg['dimension'] % cfg.get('history_heads', 8)
            or cfg.get('max_history_records', 2048) < 1):
        raise ValueError('Invalid task-history Teacher configuration')
    if backend == 'state_history' and (cfg['format_version'] != 3 or cfg.get('reader_type') != 'fact_time_attention'
            or cfg.get('time_features', 0) < 4 or cfg['time_features'] % 2 or cfg.get('max_history_records', 0) < 1):
        raise ValueError('Invalid current/latest-state Teacher configuration')
    if backend == 'glm' and cfg.get('glm_revision', GLM_REVISION) != GLM_REVISION:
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


def asset_identity(cfg=None):
    paths = {'dataset': DATA / 'models/manifest.json', 'model': ROOT.parent / 'model/manifest.json'}
    if cfg and cfg.get('teacher_backend') in ('task_history', 'state_history', 'reference_pointer_diagnostic'):
        paths.pop('model')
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
    if saved.get('format_version') not in (2, 3):
        raise ValueError('Not a v2/v3 checkpoint; v1 remains available through legacy_cli')
    if saved['config']['format_version'] != saved['format_version']:
        raise ValueError('Checkpoint/config version mismatch')
    if phase is not None and saved['phase'] != phase:
        raise ValueError('Expected %s checkpoint, got %s' % (phase, saved['phase']))
    return saved


def build_teacher(cfg, device, pretrained=True):
    validate_config(cfg)
    encoder = TextEncoder(device, cfg.get('text_encoder_path'))
    if cfg.get('teacher_backend') == 'state_history':
        from .state_teacher import StateHistoryTeacher
        return StateHistoryTeacher(cfg, encoder).to(device)
    if cfg.get('teacher_backend') == 'task_history':
        from .task_teacher import TaskHistoryTeacher
        return TaskHistoryTeacher(cfg, encoder).to(device)
    llm = FrozenGLM.from_local(cfg.get('glm_path', ROOT.parent / 'model/chatglm3-6b-32k'), device,
                              dtype=getattr(torch, cfg.get('glm_dtype', 'bfloat16')),
                              gradient_checkpointing=cfg.get('glm_gradient_checkpointing', True))
    if cfg.get('teacher_input', 'soft_projector') == 'native_text':
        from .native_teacher import NativeTextTeacher
        from .glm_teacher import local_tokenizer
        tokenizer = local_tokenizer(cfg.get('glm_path', ROOT.parent / 'model/chatglm3-6b-32k'))
        teacher = NativeTextTeacher(cfg, encoder, llm, tokenizer).to(device)
    elif cfg.get('teacher_input', 'soft_projector') == 'soft_projector':
        teacher = FullHistoryTeacher(cfg, encoder, llm).to(device)
    else:
        raise ValueError('Unsupported Teacher input: ' + str(cfg.get('teacher_input')))
    if pretrained and hasattr(teacher.reader, 'backbone'):
        teacher.reader.backbone.load_pretrained(cfg.get('elf_path'))
    return teacher


def require_flow_target(saved):
    if saved.get('phase') != 'teacher' or 'target_space_id' not in saved:
        raise ValueError('Student requires a completed Teacher checkpoint')
    cfg = saved['config']
    if cfg['format_version'] == 3 and not saved.get('quality_gate', {}).get('passed'):
        raise ValueError('v3 Teacher has not passed its quality gate')
    if saved.get('quality_gate', {}).get('authorizes_flow') is False:
        raise ValueError('Teacher-only pilot results do not authorize Flow training')
    if cfg.get('teacher_backend') in ('task_history', 'state_history'):
        gate = saved.get('quality_gate', {})
        if gate.get('scope') != 'full_validation' or gate.get('authorizes_flow') is not True:
            raise ValueError('Task-history Teacher requires complete validation before Flow')
        if cfg['teacher_backend'] == 'state_history' and gate.get('capability_profile') != 'current_latest':
            raise ValueError('Current/latest Teacher requires its own full-validation capability gate')


def student_from_teacher(saved, device, encoder=None, pretrained=True):
    require_flow_target(saved)
    cfg = saved['config']
    encoder = encoder or TextEncoder(device, cfg.get('text_encoder_path'))
    reader = make_reader(cfg, encoder)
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
    student = FlowStudent(cfg, encoder, make_reader(cfg, encoder), coordinates).to(device)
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
            'flow_delta', 'self_condition_probability', 'ode_steps', 'bf16', 'text_encoder_path', 'search_limit',
            'reader_type', 'reader_hidden', 'reader_heads', 'reader_depth', 'rank_weight', 'time_features')
    cfg = {k: saved['config'][k] for k in keys if k in saved['config']}
    payload = {'format_version': saved['format_version'], 'phase': 'deployment', 'config': cfg, 'model': saved['model'],
               'target_space_id': saved['target_space_id'], 'source_checkpoint': str(source),
               'dependencies': ['frozen_t5_text_encoder'], 'asset_identity': saved.get('asset_identity')}
    atomic_save(output, payload)
    write_json(output.with_suffix('.json'), {k: v for k, v in payload.items() if k != 'model'})
