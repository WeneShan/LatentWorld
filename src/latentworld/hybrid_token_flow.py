"""Permutation-equivariant Flow Matching over the tokenized world state."""
from __future__ import annotations

import torch
from torch import nn

from .flow_data import Query
from .hybrid_tokens import HistoryTokenState, TokenBeliefState, TokenQueryDecoder


class TokenConditionalFlow(nn.Module):
    def __init__(self, cfg, history, text_encoder=None):
        super().__init__()
        self.cfg = cfg
        self.z_tokens = int(cfg.get('z_tokens', 64))
        self.z_dim = int(cfg.get('z_dim', 512))
        self.h_dim = int(cfg.get('h_dim', 256))
        heads = int(cfg.get('flow_heads', 8))
        hidden = int(cfg.get('flow_hidden', 1024))
        self.history = history
        self.h_projection = nn.Linear(self.h_dim, self.z_dim)
        self.context_projection = nn.Linear(self.h_dim, self.z_dim)
        self.time_projection = nn.Sequential(nn.Linear(1, self.z_dim), nn.SiLU(),
                                             nn.Linear(self.z_dim, self.z_dim))
        self.condition_attention = nn.MultiheadAttention(self.z_dim, heads, dropout=0.,
                                                         batch_first=True)
        self.norm = nn.LayerNorm(self.z_dim)
        self.velocity = nn.Sequential(nn.Linear(self.z_dim, hidden), nn.GELU(),
                                      nn.LayerNorm(hidden), nn.Linear(hidden, self.z_dim))

    def _condition(self, h, context, old_z, tau):
        old = old_z.mean(1) if old_z.ndim == 4 else old_z
        if old.ndim == 3:
            old = old[:, :, :]
        keys = torch.cat([self.h_projection(h), self.context_projection(context), old], dim=1)
        tau_token = self.time_projection(tau[:, None, None].to(keys)).expand(-1, keys.shape[1], -1)
        return keys + tau_token

    def field(self, noisy, tau, h, context, old_z):
        if noisy.ndim == 3:
            noisy = noisy.unsqueeze(1)
        if noisy.ndim != 4:
            raise ValueError('Expected noisy [batch,particles,z_tokens,z_dim]')
        batch, particles, tokens, width = noisy.shape
        noisy_flat = noisy.reshape(batch * particles, tokens, width)
        h_flat = h[:, None].expand(batch, particles, *h.shape[1:]).reshape(
            batch * particles, h.shape[1], h.shape[2])
        context_flat = context[:, None].expand(batch, particles, *context.shape[1:]).reshape(
            batch * particles, context.shape[1], context.shape[2])
        old_flat = old_z.reshape(batch * particles, old_z.shape[-2], old_z.shape[-1])
        tau_flat = tau[:, None].expand(batch, particles).reshape(batch * particles)
        keys = self._condition(h_flat, context_flat, old_flat, tau_flat)
        attended, _ = self.condition_attention(noisy_flat, keys, keys, need_weights=False)
        return self.velocity(self.norm(noisy_flat + attended)).reshape_as(noisy)

    def flow_objective(self, old_z, h, context, target_z, tau=None, noise=None):
        if old_z.ndim != 4 or target_z.ndim != 3:
            raise ValueError('Expected old_z [batch,particles,tokens,dim] and target_z [batch,tokens,dim]')
        batch = old_z.shape[0]
        tau = torch.rand(batch, device=old_z.device) if tau is None else tau
        target = target_z[:, None].expand_as(old_z)
        noise = torch.randn_like(target) if noise is None else noise
        mix = tau[:, None, None, None]
        noisy = mix * target + (1 - mix) * noise
        predicted = self.field(noisy, tau, h, context, old_z)
        return (predicted - (target - noise)).square().mean(), predicted

    @torch.no_grad()
    def sample(self, old_z, h, context, *, steps=None, generator=None, noise=None):
        steps = int(steps or self.cfg.get('flow_ode_steps', 8))
        if steps < 1:
            raise ValueError('Flow sampler requires at least one step')
        if noise is None:
            noise = torch.randn(old_z.shape, device=old_z.device, generator=generator)
        z = noise * self.cfg.get('noise_sigma', 1.)
        for step in range(steps):
            tau = z.new_full((z.shape[0],), step / steps)
            z = z + self.field(z, tau, h, context, old_z) / steps
        return z.float()


class TokenWorldModel(nn.Module):
    """Deployment API; only public context/observations enter this model."""

    def __init__(self, cfg, text_encoder, history=None, flow=None, decoder=None):
        super().__init__()
        if decoder is None:
            raise ValueError('TokenWorldModel requires a trained decoder')
        self.cfg = cfg
        self.history = history or HistoryTokenState(cfg, decoder.adapter)
        self.flow = flow or TokenConditionalFlow(cfg, self.history, text_encoder)
        self.decoder = decoder
        self.particles = int(cfg.get('particles', 4))

    def initialize(self, context, *, generator=None, time=1):
        h = self.history.initial_state(context, time)
        evidence = self.history.context_tokens(context, time)
        old = h.new_zeros(h.shape[0], self.particles,
                          self.cfg.get('z_tokens', 64), self.cfg.get('z_dim', 512))
        z = self.flow.sample(old, h, evidence, generator=generator)
        return TokenBeliefState(h, z, time, 'prior')

    def update(self, state, context, observation):
        if state.phase != 'prior':
            raise ValueError('update expects a prior state')
        return TokenBeliefState(self.history.observe(state.h, context, observation),
                                state.z, state.time, 'posterior')

    def predict(self, state, context, *, generator=None):
        if state.phase != 'posterior':
            raise ValueError('predict expects a posterior state')
        time = state.time + 1
        evidence = self.history.context_tokens(context, time)
        z = self.flow.sample(state.z, state.h, evidence, generator=generator)
        return TokenBeliefState(state.h, z, time, 'prior')

    def read(self, state, query):
        if not isinstance(query, Query):
            raise TypeError('TokenWorldModel.read requires a typed Query')
        if query.time != state.time:
            raise ValueError('Query time must match token belief time')
        return self.decoder.probabilities(state.h, state.z, query)
