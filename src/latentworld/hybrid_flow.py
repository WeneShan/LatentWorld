"""Conditional vector Flow Matching for the hybrid belief state."""
from __future__ import annotations

import torch
from torch import nn

from .flow_data import Query
from .hybrid_world import HybridBeliefState, HistoryState


class HybridConditionalFlow(nn.Module):
    def __init__(self, cfg, history, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.z_dim = cfg['z_dim']
        self.h_dim = cfg['h_dim']
        self.condition_dim = cfg.get('observation_dim', 512)
        self.history = history
        self.context = nn.Sequential(nn.Linear(self.h_dim + self.condition_dim + self.z_dim,
                                               cfg.get('flow_hidden', 2048)),
                                     nn.GELU(), nn.LayerNorm(cfg.get('flow_hidden', 2048)))
        hidden = cfg.get('flow_hidden', 2048)
        self.net = nn.Sequential(nn.Linear(self.z_dim + hidden + 1, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, self.z_dim))

    def condition(self, h, context, old_z):
        if old_z.ndim == 3:
            old = old_z.mean(1)
        else:
            old = old_z
        return self.context(torch.cat([h, context, old], dim=-1))

    def velocity(self, noisy, tau, h, context, old_z):
        cond = self.condition(h, context, old_z)
        if noisy.ndim == 3:
            batch, particles, _ = noisy.shape
            noisy_flat = noisy.reshape(batch * particles, -1)
            cond = cond[:, None, :].expand(batch, particles, -1).reshape(batch * particles, -1)
            t = tau[:, None].expand(batch, particles).reshape(batch * particles, 1)
        else:
            noisy_flat, t = noisy, tau[:, None]
        return self.net(torch.cat([noisy_flat, cond, t], dim=-1)).reshape_as(noisy)

    def flow_objective(self, old_z, h, context, target_z, tau=None, noise=None):
        if target_z.ndim != 2:
            raise ValueError('target_z must have shape [batch,z_dim]')
        batch = old_z.shape[0]
        tau = torch.rand(batch, device=old_z.device) if tau is None else tau
        target = target_z[:, None, :].expand_as(old_z)
        noise = torch.randn_like(target) if noise is None else noise
        mix = tau[:, None, None]
        noisy = mix * target + (1 - mix) * noise
        predicted = self.velocity(noisy, tau, h, context, old_z)
        return (predicted - (target - noise)).square().mean(), predicted

    @torch.no_grad()
    def sample(self, old_z, h, context, *, steps=None, generator=None, noise=None):
        steps = int(steps or self.cfg.get('flow_ode_steps', 8))
        if steps < 1:
            raise ValueError('Flow sampler requires at least one step')
        if noise is None:
            noise = torch.randn(old_z.shape, device=old_z.device, generator=generator)
        z = noise * self.cfg.get('noise_sigma', 1.)
        for i in range(steps):
            tau = z.new_full((z.shape[0],), i / steps)
            z = z + self.velocity(z, tau, h, context, old_z) / steps
        return z.float()


class HybridWorldModel(nn.Module):
    """Deployable hybrid state API; labels are never accepted here."""

    def __init__(self, cfg, text_encoder, history=None, flow=None, decoder=None):
        super().__init__()
        self.cfg = cfg
        self.history = history or HistoryState(cfg, text_encoder)
        self.flow = flow or HybridConditionalFlow(cfg, self.history, text_encoder)
        self.decoder = decoder
        if decoder is None:
            raise ValueError('HybridWorldModel requires a trained structured decoder')
        self.particles = int(cfg.get('particles', 4))

    @property
    def device(self):
        return next(self.parameters()).device

    def initialize(self, context, *, generator=None, time=1):
        h = self.history.initial_state(context, time)
        evidence = self.history.context_embedding(context, time)
        old = h.new_zeros(h.shape[0], self.particles, self.cfg['z_dim'])
        z = self.flow.sample(old, h, evidence, generator=generator)
        return HybridBeliefState(h, z, time, 'prior')

    def predict(self, state, context, *, generator=None):
        if state.phase != 'posterior':
            raise ValueError('predict expects a posterior state')
        time = state.time + 1
        evidence = self.history.context_embedding(context, time)
        z = self.flow.sample(state.z, state.h, evidence, generator=generator)
        return HybridBeliefState(state.h, z, time, 'prior')

    def update(self, state, context, observation):
        if state.phase != 'prior':
            raise ValueError('update expects a prior state')
        h = self.history.observe(state.h, context, observation)
        return HybridBeliefState(h, state.z, state.time, 'posterior')

    def read(self, state, query):
        if not isinstance(query, Query):
            raise TypeError('HybridWorldModel.read requires a typed Query')
        if query.time != state.time:
            raise ValueError('Query time must match hybrid belief time')
        return self.decoder.probabilities(state.h, state.z, query)
