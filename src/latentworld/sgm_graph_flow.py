"""Conditional Flow Matching transition for SGM graph-memory latents."""
from __future__ import annotations

import torch
from torch import nn

from .sgm_graph_memory import event_feature, stable_code


class GraphObservationEncoder(nn.Module):
    def __init__(self, latent_dim=256, input_code_dim=32, width=256, heads=8):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.input_code_dim = input_code_dim
        self.width = width
        self.projection = nn.Sequential(nn.Linear(input_code_dim * 6, width), nn.GELU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.output = nn.Linear(width, latent_dim)

    def forward(self, observation: dict, device=None):
        device = device or next(self.parameters()).device
        events = [{"kind": "observation", "location": observation["location"],
                   "time": float(observation.get("time", 0)),
                   "exhaustive": float(observation.get("exhaustive", False)),
                   "reliability": float(observation.get("detection_probability", 1.0))}]
        for item in observation.get("records", []):
            events.append({"kind": "event", "subject": item["description"],
                           "category": item.get("category", ""),
                           "location": observation["location"],
                           "relation": item.get("relation", ""),
                           "time": float(observation.get("time", 0)),
                           "reliability": float(observation.get("detection_probability", 1.0))})
        from .sgm_graph_memory import event_feature
        tokens = torch.stack([event_feature(event, self.input_code_dim) for event in events]).to(device)
        tokens = self.projection(tokens).unsqueeze(0)
        pooled, _ = self.attention(tokens[:, :1], tokens, tokens, need_weights=False)
        return self.output(pooled)


class SGMGraphFlow(nn.Module):
    """Flow-matched writer with the same fixed latent shape as the Teacher."""

    def __init__(self, slots=32, latent_dim=256, width=256, heads=8,
                 depth=4, noise_sigma=1.0):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.slots, self.latent_dim, self.width = slots, latent_dim, width
        self.noise_sigma = noise_sigma
        self.evidence = GraphObservationEncoder(latent_dim, 32, width, heads)
        self.role = nn.Embedding(4, width)
        self.time = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.backbone = nn.TransformerEncoder(layer, depth)
        self.input_projection = nn.Linear(latent_dim, width)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def encode_observation(self, observation, device=None):
        return self.evidence(observation, device=device)

    def _time(self, tau):
        tau = tau.float().view(-1, 1)
        values = torch.cat([tau, tau.square(), torch.sin(2 * torch.pi * tau),
                            torch.cos(2 * torch.pi * tau)], dim=-1)
        return self.time(values)

    def velocity(self, old, evidence, noisy, tau, previous=None):
        if old.shape != noisy.shape or old.shape[1:] != (self.slots, self.latent_dim):
            raise ValueError("old/noisy latent shapes do not match Flow configuration")
        if evidence.ndim != 3:
            raise ValueError("evidence must have shape [batch, events, latent_dim]")
        previous = torch.zeros_like(noisy) if previous is None else previous
        parts = [old, evidence, noisy, previous]
        values = torch.cat([self.input_projection(part) for part in parts], dim=1)
        roles = torch.cat([torch.full((part.shape[0], part.shape[1]), i,
                                      device=part.device, dtype=torch.long)
                           for i, part in enumerate(parts)], dim=1)
        values = values + self.role(roles) + self._time(tau)[:, None, :]
        hidden = self.backbone(values)
        offset = old.shape[1] + evidence.shape[1]
        return self.output(hidden[:, offset:offset + old.shape[1]])

    def flow_loss(self, old, evidence, target, tau=None, noise=None):
        target = target.detach()
        tau = torch.rand(old.shape[0], device=old.device) if tau is None else tau
        noise = torch.randn_like(target) * self.noise_sigma if noise is None else noise
        mix = tau[:, None, None]
        noisy = mix * target + (1.0 - mix) * noise
        velocity = self.velocity(old, evidence, noisy, tau)
        return (velocity - (target - noise)).square().mean(), noisy + (1.0 - mix) * velocity

    @torch.no_grad()
    def sample(self, old, evidence, steps=16, noise=None):
        if steps < 1:
            raise ValueError("steps must be positive")
        z = torch.randn_like(old) * self.noise_sigma if noise is None else noise.clone()
        previous = None
        for index in range(steps):
            tau = z.new_full((z.shape[0],), index / steps)
            velocity = self.velocity(old, evidence, z, tau, previous)
            z = z + velocity / steps
            previous = (z + (1.0 - tau[:, None, None]) * velocity).detach()
        return z
