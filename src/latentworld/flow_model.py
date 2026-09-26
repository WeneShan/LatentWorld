"""v2: full-history GLM Teacher, fixed Reader and independent ELF Flow Writer."""
import hashlib
import re

import torch
from torch import nn
from torch.nn import functional as F

from .common import DATA
from .flow_data import layout_records, observation_records, prefix_records, query_records
from .model import SharedELF


class FeatureProjector(nn.Module):
    def __init__(self, cfg, encoder, output_dimension):
        super().__init__()
        self.encoder = encoder
        self.references = cfg.get('reference_dimension', 64)
        self.project = nn.Sequential(nn.Linear(encoder.dimension + 8 + self.references, cfg['dimension']),
                                     nn.GELU(), nn.Linear(cfg['dimension'], output_dimension), nn.LayerNorm(output_dimension))

    def forward(self, records):
        device = self.project[0].weight.device
        text = self.encoder.pool([r['text'] for r in records]).to(device).float()
        features = torch.tensor([r['features'] for r in records], device=device, dtype=torch.float32)
        refs = []
        for record in records:
            names = sorted(set(re.findall(r'\blocation\s+(\d+)\b', record['text'].lower())))
            code = torch.zeros(self.references)
            for name in names:
                raw = hashlib.shake_256(('location:%d' % int(name)).encode()).digest(self.references)
                code += torch.tensor([2. * (b & 1) - 1 for b in raw])
            refs.append(code / max(1, len(names)) ** .5)
        inputs = torch.cat([text, features, torch.stack(refs).to(device)], -1)
        with torch.autocast('cuda', enabled=False):
            return self.project(inputs).unsqueeze(0)


class SetBackbone(SharedELF):
    """Official ELF trunk without a language output head or lexical ordering."""
    def __init__(self, cfg):
        super().__init__(cfg, vocab_size=1)
        for name in ('proj_kernel', 'proj_bias', 'unembed_kernel', 'unembed_bias', 'final_layer', 'self_cond_proj'):
            delattr(self, name)

    def load_pretrained(self, path=None):
        payload = torch.load(path or DATA / 'models/elf_xsum/checkpoint_39800', map_location='cpu')
        weights = payload.get('ema_params1') or payload.get('params') or payload
        own = self.state_dict()
        weights = {k.removeprefix('module.'): v for k, v in weights.items()}
        selected = {k: v for k, v in weights.items() if k in own and v.shape == own[k].shape}
        result = self.load_state_dict(selected, strict=False)
        allowed = {'task_embedding.weight', 'role_embedding.weight'}
        if set(result.missing_keys) != allowed or result.unexpected_keys:
            raise ValueError('ELF backbone configuration does not match the pretrained checkpoint: %s' % result)
        return {'source': str(path or DATA / 'models/elf_xsum/checkpoint_39800'), 'new_keys': sorted(allowed)}


class StructuredReader(nn.Module):
    def __init__(self, cfg, encoder):
        super().__init__()
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])
        self.backbone = SetBackbone(cfg)
        self.read_projection = nn.Linear(cfg['hidden'], 96)
        self.query_projection = nn.Linear(cfg['dimension'], 96)
        self.read_norm, self.query_norm = nn.LayerNorm(96), nn.LayerNorm(96)
        layer = nn.TransformerEncoderLayer(96, 2, 96, dropout=cfg.get('candidate_dropout', .25), batch_first=True)
        self.comparison = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        self.frozen = False

    def freeze(self):
        self.frozen = True
        self.requires_grad_(False)
        self.eval()
        return self

    def train(self, mode=True):
        return super().train(False if self.frozen else mode)

    def forward(self, memory, query):
        encoded = self.adapter(query_records(query))
        values = torch.cat([memory, encoded], 1)
        roles = torch.cat([torch.full(memory.shape[:2], 4, device=memory.device),
                           torch.full(encoded.shape[:2], 5, device=memory.device)], 1).long()
        task = 1 if query.kind == 'current_location' else 2
        hidden = self.backbone.hidden(values, task, roles)[:, memory.shape[1]:]
        with torch.autocast('cuda', enabled=False):
            read = self.read_norm(self.read_projection(hidden.float()))
            reference = self.query_norm(self.query_projection(encoded.float()))
            return self.head(self.comparison(reference + reference * read)).squeeze(-1)


class LatentBottleneck(nn.Module):
    def __init__(self, cfg, teacher_dimension):
        super().__init__()
        d = cfg['dimension']
        self.queries = nn.Parameter(torch.randn(1, cfg['slots'], d) * .02)
        self.input_projection = nn.Linear(teacher_dimension, d)
        layer = nn.TransformerDecoderLayer(d, cfg.get('bottleneck_heads', 8), 4 * d,
                                            dropout=0., batch_first=True, norm_first=True)
        self.blocks = nn.TransformerDecoder(layer, cfg.get('bottleneck_depth', 2))
        self.output = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, hidden, mask=None):
        values = self.input_projection(hidden)
        memory = self.blocks(self.queries.expand(hidden.shape[0], -1, -1), values,
                             memory_key_padding_mask=None if mask is None else ~mask.bool())
        return self.output(memory).float()


class FullHistoryTeacher(nn.Module):
    def __init__(self, cfg, encoder, llm):
        super().__init__()
        self.cfg = cfg
        self.llm = llm
        self.adapter = FeatureProjector(cfg, encoder, llm.dimension)
        self.bottleneck = LatentBottleneck(cfg, llm.dimension)
        self.reader = StructuredReader(cfg, encoder)

    def forward(self, context, events, time):
        records = prefix_records(context, events, time)
        if len(records) > self.llm.max_length:
            raise ValueError('Full observation prefix exceeds GLM context; truncation is forbidden')
        encoded = self.adapter(records)
        return self.bottleneck(self.llm(encoded))

    def freeze(self):
        self.requires_grad_(False)
        self.reader.freeze()
        self.eval()
        return self


class FlowWriter(nn.Module):
    def __init__(self, cfg, coordinates):
        super().__init__()
        self.cfg = cfg
        self.backbone = SetBackbone(cfg)
        self.register_buffer('coordinates', coordinates.detach().clone())
        self.memory_head = nn.Sequential(nn.Linear(cfg['hidden'], cfg['dimension']), nn.LayerNorm(cfg['dimension']))

    def predict_clean(self, old, evidence, noisy, tau, previous=None, coordinates=None, initialize=False):
        if old.shape != noisy.shape or old.shape[1:] != self.coordinates.shape[1:]:
            raise ValueError('Memory/noise shape does not match the fixed latent space')
        if previous is None:
            previous = torch.zeros_like(noisy)
        slots = self.coordinates if coordinates is None else coordinates
        parts = (old + slots, evidence, noisy + slots, previous + slots)
        values = torch.cat(parts, 1)
        roles = torch.cat([torch.full(x.shape[:2], i, device=values.device, dtype=torch.long)
                           for i, x in enumerate(parts)], 1)
        offset = old.shape[1] + evidence.shape[1]
        hidden = self.backbone.hidden(values, 3 if initialize else 0, roles, t=tau)[:, offset:offset + old.shape[1]]
        with torch.autocast('cuda', enabled=False):
            return self.memory_head(hidden.float())

    def flow_loss(self, old, evidence, target, initialize=False, tau=None, noise=None):
        target = target.detach()
        tau = torch.rand(old.shape[0], device=old.device) if tau is None else tau
        noise = torch.randn_like(target) if noise is None else noise
        mixing = tau[:, None, None]
        noisy = mixing * target + (1 - mixing) * self.cfg.get('noise_sigma', 1.) * noise
        previous = None
        if torch.rand((), device=old.device) < self.cfg.get('self_condition_probability', .5):
            with torch.no_grad():
                previous = self.predict_clean(old, evidence, noisy, tau, initialize=initialize).detach()
        predicted = self.predict_clean(old, evidence, noisy, tau, previous, initialize=initialize)
        denominator = (1 - mixing).clamp_min(self.cfg.get('flow_delta', .05))
        loss = ((predicted - noisy) / denominator - (target - noisy) / denominator).square().mean()
        return loss, predicted

    def sample(self, old, evidence, generator=None, steps=None, initialize=False, noise=None, coordinates=None):
        steps = self.cfg.get('ode_steps', 16) if steps is None else steps
        if steps < 1:
            raise ValueError('Flow sampling requires positive steps')
        z = (torch.randn(old.shape, generator=generator, device=old.device, dtype=old.dtype)
             if noise is None else noise) * self.cfg.get('noise_sigma', 1.)
        previous = None
        for j in range(steps):
            tau = z.new_full((z.shape[0],), j / steps)
            predicted = self.predict_clean(old, evidence, z, tau, previous, coordinates, initialize)
            velocity = (predicted - z) / max(1 - j / steps, self.cfg.get('flow_delta', .05))
            z = z + velocity / steps
            previous = predicted.detach()
        return z.float()


class FlowStudent(nn.Module):
    def __init__(self, cfg, encoder, reader, coordinates):
        super().__init__()
        self.cfg = cfg
        self.adapter = FeatureProjector(cfg, encoder, cfg['dimension'])
        self.writer = FlowWriter(cfg, coordinates)
        self.reader = reader.freeze()

    @property
    def device(self):
        return self.writer.coordinates.device

    def reset(self, layout, generator=None):
        evidence = self.adapter(layout_records(layout))
        old = torch.zeros_like(self.writer.coordinates)
        return self.writer.sample(old, evidence, generator=generator, initialize=True)

    def write(self, memory, observation, generator=None):
        return self.writer.sample(memory, self.adapter(observation_records(observation)), generator=generator)

    def read(self, memory, query):
        return self.reader(memory, query)


def target_labels(query, positives, device):
    if not set(positives).issubset(query.candidates):
        raise ValueError('Supervision contains a non-candidate answer')
    return torch.tensor([[float(c in positives) for c in query.candidates]], device=device)


def task_losses(reader, memory, examples, teacher_memory=None):
    state, history, kd = [], [], []
    for query, positives in examples:
        logits = reader(memory, query).float()
        target = target_labels(query, positives, memory.device)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        (state if query.kind == 'current_location' else history).append(loss)
        if teacher_memory is not None:
            with torch.no_grad():
                p = reader(teacher_memory, query).float().sigmoid().clamp(1e-6, 1 - 1e-6)
            # KL(Bernoulli(p_teacher) || Bernoulli(p_student)), per candidate.
            kd.append((p * (p.log() - F.logsigmoid(logits)) +
                       (1 - p) * ((1 - p).log() - F.logsigmoid(-logits))).mean())
    zero = memory.sum() * 0
    return {name: torch.stack(values).mean() if values else zero
            for name, values in [('state', state), ('history', history), ('kd', kd)]}
