"""Four persistent latent hypotheses with explicit prior/posterior timestamps."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .belief_artifacts import LatentNormalizer
from .flow_model import SetBackbone
from .privileged_state import StructuredRecordAdapter, WorldStateDecoder, public_evidence_records

INIT, PREDICT, UPDATE = 0, 1, 2


@dataclass(frozen=True)
class BeliefState:
    tensor: torch.Tensor  # [particles, slots, dimension], frozen target normalization
    time: int
    phase: str

    def detach(self):
        return BeliefState(self.tensor.detach(), self.time, self.phase)


class ConditionalWorldFlow(nn.Module):
    def __init__(self, cfg, encoder, coordinates):
        super().__init__()
        self.cfg = cfg
        self.adapter = StructuredRecordAdapter(cfg, encoder)
        self.backbone = SetBackbone(cfg)
        # These are learned addressing coordinates, NOT entity slots or target statistics.
        self.register_buffer('coordinates', coordinates.detach().clone())
        self.head = nn.Linear(cfg['hidden'], cfg['dimension'])
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def evidence(self, context, observation=None, *, time=1, dt=0):
        records = public_evidence_records(context, observation, time=time, dt=dt)
        if len(records) > self.cfg.get('set_max_length', 512):
            raise ValueError('Public evidence exceeds declared capacity')
        return self.adapter(records)

    def velocity(self, old, evidence, noisy, tau, mode, previous=None):
        if old.shape != noisy.shape or tuple(old.shape[1:]) != tuple(self.coordinates.shape[1:]):
            raise ValueError('Incompatible latent coordinate shape')
        if mode not in (INIT, PREDICT, UPDATE) or evidence.ndim != 3:
            raise ValueError('Invalid flow mode/evidence')
        previous = torch.zeros_like(noisy) if previous is None else previous
        coords = self.coordinates.expand(old.shape[0], -1, -1)
        parts = (old + coords, evidence.expand(old.shape[0], -1, -1), noisy + coords, previous + coords)
        values = torch.cat(parts, 1)
        roles = torch.cat([torch.full(x.shape[:2], i, device=values.device, dtype=torch.long)
                           for i, x in enumerate(parts)], 1)
        offset = old.shape[1] + evidence.shape[1]
        hidden = self.backbone.hidden(values, mode, roles, t=tau)[:, offset:offset + old.shape[1]]
        with torch.autocast(values.device.type, enabled=False):
            return self.head(hidden.float())  # Velocity must not have unit-norm constraints.

    def flow_objective(self, old, evidence, target, mode, tau=None, noise=None):
        target = target.detach().expand_as(old)
        tau = torch.rand(old.shape[0], device=old.device) if tau is None else tau
        if (tau < 0).any() or (tau > 1).any():
            raise ValueError('Flow time outside [0,1]')
        epsilon = (torch.randn_like(old) if noise is None else noise) * self.cfg.get('noise_sigma', 1.)
        mixing = tau[:, None, None]
        z = mixing * target + (1 - mixing) * epsilon
        previous = None
        if torch.rand((), device=old.device) < self.cfg.get('self_condition_probability', .5):
            with torch.no_grad():
                previous = (z + (1 - mixing) * self.velocity(old, evidence, z, tau, mode)).detach()
        velocity = self.velocity(old, evidence, z, tau, mode, previous)
        return (velocity - (target - epsilon)).square().mean(), z + (1 - mixing) * velocity

    def sample(self, old, evidence, mode, *, generator=None, steps=None, noise=None, differentiable=False):
        steps = self.cfg['ode_steps'] if steps is None else steps
        if steps < 1:
            raise ValueError('Positive ODE steps required')
        context = torch.enable_grad() if differentiable else torch.no_grad()
        with context:
            noise = (torch.randn(old.shape, device=old.device, generator=generator) if noise is None else noise)
            z, previous = noise * self.cfg.get('noise_sigma', 1.), None
            for i in range(steps):
                tau = z.new_full((old.shape[0],), i / steps)
                velocity = self.velocity(old, evidence, z, tau, mode, previous)
                clean = z + (1 - i / steps) * velocity
                z = z + velocity / steps
                previous = clean.detach()  # Within this ODE solve only.
            return z.float()


class BeliefWorld(nn.Module):
    def __init__(self, cfg, encoder, coordinates=None, normalizer=None,
                 coordinates_normalized=None, pretrained=False):
        super().__init__()
        if cfg.get('particles', 4) != 4:
            raise ValueError('v4 uses four persistent samples')
        self.cfg, self.encoder = cfg, encoder
        if coordinates is None:
            coordinates = torch.randn(1, cfg['slots'], cfg['dimension']) * .02
        self.normalizer = normalizer or LatentNormalizer(torch.zeros(cfg['dimension']), torch.ones(cfg['dimension']))
        # Addressing queries are not world latents. Do not standardize them
        # with the statistics fitted to encoder outputs.
        self.flow = ConditionalWorldFlow(cfg, encoder, coordinates)
        self.decoder = WorldStateDecoder(cfg, encoder)
        self.decoder.requires_grad_(False)
        self.decoder.eval()
        if pretrained:
            self.flow.backbone.load_pretrained(cfg.get('elf_checkpoint'))

    def train(self, mode=True):
        super().train(mode)
        self.decoder.eval()
        return self

    @property
    def device(self):
        return self.flow.coordinates.device

    @property
    def particles(self):
        return self.cfg.get('particles', 4)

    normalize = lambda self, value: self.normalizer.normalize(value)
    denormalize = lambda self, value: self.normalizer.denormalize(value)

    def validate_state(self, state, phase=None):
        if not isinstance(state, BeliefState) or tuple(state.tensor.shape) != (self.particles, self.cfg['slots'], self.cfg['dimension']):
            raise ValueError('Expected a four-particle BeliefState')
        if state.phase not in ('prior', 'posterior') or state.time < 1 or (phase and state.phase != phase):
            raise ValueError('Incorrect belief time/phase for transition')
        if not torch.isfinite(state.tensor).all():
            raise FloatingPointError('Non-finite belief state')

    def initialize(self, context, **sampling):
        old = self.flow.coordinates.new_zeros(self.particles, self.cfg['slots'], self.cfg['dimension'])
        evidence = self.flow.evidence(context, time=1, dt=0)
        return BeliefState(self.flow.sample(old, evidence, INIT, **sampling), 1, 'prior')

    def predict(self, bank, context, **sampling):
        self.validate_state(bank, 'posterior')
        time = bank.time + 1
        evidence = self.flow.evidence(context, time=time, dt=1)
        return BeliefState(self.flow.sample(bank.tensor, evidence, PREDICT, **sampling), time, 'prior')

    def update(self, bank, context, observation, **sampling):
        self.validate_state(bank, 'prior')
        evidence = self.flow.evidence(context, observation, time=bank.time, dt=0)
        return BeliefState(self.flow.sample(bank.tensor, evidence, UPDATE, **sampling), bank.time, 'posterior')

    def read(self, bank, query):
        self.validate_state(bank)
        if query.time != bank.time:
            raise ValueError('Query time must match the belief time')
        return self.decoder.probabilities(self.denormalize(bank.tensor), query)


def answer_kd_loss(model, bank_tensor, teacher_memory, examples):
    """Behavioral loss on genuine samples: mean probabilities, never mean latents."""
    terms, kds = [], []
    for query, positive in examples:
        probability, _ = model.decoder.probabilities(model.denormalize(bank_tensor), query)
        p = probability.mean(1).clamp(1e-6, 1 - 1e-6)
        y = p.new_tensor([[float(c in positive) for c in query.candidates]])
        with torch.no_grad():
            t = model.decoder(teacher_memory, query).sigmoid().clamp(1e-6, 1 - 1e-6)
        terms.append(F.binary_cross_entropy(p, y))
        kds.append((t * (t.log() - p.log()) + (1 - t) * ((1 - t).log() - (1 - p).log())).mean())
    return torch.stack(terms).mean(), torch.stack(kds).mean()
