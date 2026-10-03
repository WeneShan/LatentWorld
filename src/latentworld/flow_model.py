"""v2: full-history GLM Teacher, fixed Reader and independent ELF Flow Writer."""
import hashlib
import re

import torch
from torch import nn
from torch.nn import functional as F

from .common import DATA
from .flow_data import layout_records, observation_records, prefix_records, query_records
from .model import SharedELF


def location_reference_code(text, dimension):
    names = sorted(set(re.findall(r'\blocation\s+(\d+)\b', text.lower())))
    code = torch.zeros(dimension)
    for name in names:
        raw = hashlib.shake_256(('location:%d' % int(name)).encode()).digest(dimension)
        code += torch.tensor([2. * (b & 1) - 1 for b in raw])
    return code / max(1, len(names)) ** .5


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
        refs = [location_reference_code(record['text'], self.references) for record in records]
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


class MemoryReader(nn.Module):
    """Candidate queries only control attention; values always come from memory.

    No candidate/slot positions, query residual to the classifier, or K/V biases.
    In particular, zero memory produces identical logits for every candidate.
    """
    def __init__(self, cfg, encoder):
        super().__init__()
        width = cfg.get('reader_hidden', 256)
        self.adapter = FeatureProjector(cfg, encoder, width)
        self.memory_norm = nn.LayerNorm(cfg['dimension'], elementwise_affine=False)
        self.keys = nn.Linear(cfg['dimension'], width, bias=False)
        self.values = nn.Linear(cfg['dimension'], width, bias=False)
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(width, cfg.get('reader_heads', 4), dropout=0.,
                                  bias=False, batch_first=True)
            for _ in range(cfg.get('reader_depth', 2))])
        self.query_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.GELU(), nn.Linear(width, 1))
        self.rank_weight = cfg.get('rank_weight', 1.)
        self.frozen = False

    freeze = StructuredReader.freeze

    def train(self, mode=True):
        return super().train(False if self.frozen else mode)

    def forward(self, memory, query):
        with torch.autocast(memory.device.type, enabled=False):
            query_values = self.adapter(query_records(query)).float()
            normalized = self.memory_norm(memory.float())
            keys, values = self.keys(normalized), self.values(normalized)
            read = torch.zeros_like(query_values)
            for attention in self.attention:
                read, _ = attention(self.query_norm(query_values + read), keys, values,
                                    need_weights=False)
            return self.head(read).squeeze(-1)


def make_reader(cfg, encoder):
    kind = cfg.get('reader_type', 'elf_legacy')
    if kind == 'memory_cross_attention':
        return MemoryReader(cfg, encoder)
    if kind == 'fact_time_attention':
        from .temporal_model import TemporalReader
        return TemporalReader(cfg, encoder)
    if kind == 'elf_legacy':
        return StructuredReader(cfg, encoder)
    raise ValueError('Unknown Reader: ' + kind)


class AlignedProjector(FeatureProjector):
    """Unit-normalized soft tokens start at the native GLM embedding RMS."""
    def __init__(self, cfg, encoder, llm):
        super().__init__(cfg, encoder, llm.dimension)
        weight = llm.core.get_input_embeddings().weight
        with torch.no_grad():
            squares = sum(chunk.float().square().sum() for chunk in weight.split(1024))
            rms = (squares / weight.numel()).sqrt().float()
        self.register_buffer('native_rms', rms.detach().clone())
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, records):
        return super().forward(records) * self.native_rms * self.log_scale.exp()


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
        self.adapter = (AlignedProjector(cfg, encoder, llm) if cfg.get('format_version') == 3
                        else FeatureProjector(cfg, encoder, llm.dimension))
        self.bottleneck = LatentBottleneck(cfg, llm.dimension)
        self.reader = make_reader(cfg, encoder)

    def forward(self, context, events, time):
        records = prefix_records(context, events, time)
        if len(records) > self.llm.max_length:
            raise ValueError('Full observation prefix exceeds GLM context; truncation is forbidden')
        encoded = self.adapter(records)
        if self.cfg.get('format_version') == 3:
            prefix = self.cfg.get('glm_prefix_ids', [64790, 64792])
            native = self.llm.embed(torch.tensor([prefix], device=encoded.device)).float()
            encoded = torch.cat([native, encoded], 1)
        hidden = self.llm(encoded)
        if self.cfg.get('format_version') != 3:
            return self.bottleneck(hidden)
        with torch.autocast(hidden.device.type, enabled=False):
            return self.bottleneck(hidden.float())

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


def ranking_loss(logits, target):
    """Mean all positive/negative pairs, including multi-location positives."""
    positives, negatives = logits[target.bool()], logits[~target.bool()]
    if positives.numel() == 0 or negatives.numel() == 0:
        return logits.sum() * 0
    return F.softplus(negatives[:, None] - positives[None, :]).mean()


def task_losses(reader, memory, examples, teacher_memory=None):
    state, history, kd = [], [], []
    for query, positives in examples:
        logits = reader(memory, query).float()
        target = target_labels(query, positives, memory.device)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss = loss + getattr(reader, 'rank_weight', 0.) * ranking_loss(logits, target)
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
