"""Query-addressable token world state for the SGM simulator.

This is the v2 replacement for the global ``h+z`` vectors.  Tokens have no
preassigned entity meaning.  They are an exchangeable working set which a
query can address through cross-attention.  The stochastic token set is the
target of the Flow Matching stage.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .belief_data import PrivilegedState, state_queries
from .flow_data import Query
from .privileged_state import (StructuredRecordAdapter, privileged_state_records,
                               public_evidence_records)


@dataclass(frozen=True)
class TokenBeliefState:
    h: torch.Tensor
    z: torch.Tensor
    time: int
    phase: str

    def detach(self):
        return TokenBeliefState(self.h.detach(), self.z.detach(), self.time, self.phase)


class SetTokenEncoder(nn.Module):
    """Encode records into an exchangeable learned set of latent tokens."""

    def __init__(self, cfg, adapter, token_count, token_dim):
        super().__init__()
        self.adapter = adapter
        self.input_dim = cfg['dimension']
        self.token_count = token_count
        self.token_dim = token_dim
        heads = cfg.get('record_heads', 8)
        if self.input_dim % heads:
            raise ValueError('record dimension must be divisible by record_heads')
        self.read_queries = nn.Parameter(torch.randn(1, token_count, self.input_dim) * .02)
        self.cross_attention = nn.MultiheadAttention(self.input_dim, heads, dropout=0.,
                                                      batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(self.input_dim),
                                    nn.Linear(self.input_dim, token_dim), nn.GELU(),
                                    nn.LayerNorm(token_dim))

    def forward(self, records):
        if not records:
            raise ValueError('SetTokenEncoder received an empty record set')
        values = self.adapter(records)
        queries = self.read_queries.to(values).expand(values.shape[0], -1, -1)
        tokens, _ = self.cross_attention(queries, values, values, need_weights=False)
        return self.output(tokens)


class HistoryTokenState(nn.Module):
    """Deterministic exchangeable token state built from public evidence."""

    def __init__(self, cfg, adapter):
        super().__init__()
        self.cfg = cfg
        self.adapter = adapter
        self.h_tokens = int(cfg.get('h_tokens', 16))
        self.h_dim = int(cfg.get('h_dim', 256))
        self.encoder = SetTokenEncoder(cfg, adapter, self.h_tokens, self.h_dim)
        self.update_attention = nn.MultiheadAttention(self.h_dim,
                                                       cfg.get('token_heads', 8),
                                                       dropout=0., batch_first=True)
        self.update_norm = nn.LayerNorm(self.h_dim)

    def context_tokens(self, context, time=1):
        return self.encoder(public_evidence_records(context, None, time=time, dt=0))

    def evidence_tokens(self, context, observation):
        return self.encoder(public_evidence_records(context, observation,
                                                     time=observation['time'], dt=0))

    def initial_state(self, context, time=1):
        return self.context_tokens(context, time)

    def observe(self, h, context, observation):
        evidence = self.evidence_tokens(context, observation)
        updated, _ = self.update_attention(h, torch.cat([h, evidence], dim=1),
                                            torch.cat([h, evidence], dim=1),
                                            need_weights=False)
        return self.update_norm(h + updated)

    def prefix_state(self, public, index):
        if not 0 <= index <= len(public['steps']):
            raise ValueError('Invalid prefix index')
        h = self.initial_state(public['context'], index + 1)
        for step in public['steps'][:index]:
            h = self.observe(h, public['context'], step['observation'])
        return h


class PrivilegedTokenEncoder(nn.Module):
    """Encode the full simulator state into query-addressable target tokens."""

    def __init__(self, cfg, adapter):
        super().__init__()
        self.z_tokens = int(cfg.get('z_tokens', 64))
        self.z_dim = int(cfg.get('z_dim', 512))
        self.encoder = SetTokenEncoder(cfg, adapter, self.z_tokens, self.z_dim)

    def forward(self, context, world, time):
        records = privileged_state_records(context, world, time, include_layout=False)
        return self.encoder(records)


class TokenQueryDecoder(nn.Module):
    """Read H/Z token sets; no raw records or privileged labels are accepted."""

    def __init__(self, cfg, adapter):
        super().__init__()
        self.cfg = cfg
        self.adapter = adapter
        self.width = int(cfg.get('decoder_width', 256))
        self.h_dim = int(cfg.get('h_dim', 256))
        self.z_dim = int(cfg.get('z_dim', 512))
        self.h_projection = nn.Linear(self.h_dim, self.width)
        self.z_projection = nn.Linear(self.z_dim, self.width)
        self.subject = adapter.subject
        self.locations = adapter.locations
        self.query_projection = nn.Linear(self.width, self.width)
        self.attention = nn.MultiheadAttention(self.width, cfg.get('decoder_heads', 4),
                                               dropout=0., batch_first=True)
        self.read_projection = nn.Sequential(nn.LayerNorm(self.width),
                                             nn.Linear(self.width, self.width), nn.GELU())
        self.offset = nn.Linear(self.width, 1, bias=False)
        self.relation_head = nn.Linear(self.width, cfg.get('relation_count', 2))
        self.presence_head = nn.Linear(self.width, 1)
        self.binding_weight = cfg.get('binding_weight', .1)

    def _validate(self, query):
        if not isinstance(query, Query) or query.kind != 'current_location':
            raise TypeError('TokenQueryDecoder requires a typed current_location Query')

    def read(self, h, z, query):
        self._validate(query)
        if h.ndim != 3 or z.ndim != 3:
            raise ValueError('Expected h [batch,h_tokens,h_dim] and z [batch,z_tokens,z_dim]')
        values = torch.cat([self.h_projection(h), self.z_projection(z)], dim=1)
        subject = self.subject([query.subject]).to(values)
        subject = self.query_projection(subject).unsqueeze(0).expand(values.shape[0], -1, -1)
        result, _ = self.attention(subject, values, values, need_weights=False)
        return self.read_projection(result[:, 0])

    def logits(self, h, z, query):
        read = self.read(h, z, query)
        candidates = self.locations(query.candidates).to(read)
        return read @ candidates.T + self.offset(read)

    def particle_logits(self, h, z, query):
        if z.ndim == 3:
            return self.logits(h, z, query).unsqueeze(1)
        if z.ndim != 4:
            raise ValueError('Expected z [batch,z_tokens,z_dim] or [batch,particles,z_tokens,z_dim]')
        batch, particles, tokens, width = z.shape
        h_expanded = h[:, None].expand(batch, particles, *h.shape[1:]).reshape(
            batch * particles, h.shape[1], h.shape[2])
        logits = self.logits(h_expanded, z.reshape(batch * particles, tokens, width), query)
        return logits.reshape(batch, particles, -1)

    def probabilities(self, h, z, query):
        return self.particle_logits(h, z, query).sigmoid()


def token_location_loss(decoder, h, z, examples):
    terms, binding = [], []
    for query, positives in examples:
        logits = decoder.logits(h, z, query)
        target = logits.new_tensor([[float(c in positives) for c in query.candidates]])
        positive = logits[target.bool()]
        negative = logits[~target.bool()]
        if not positive.numel():
            raise ValueError('Every query needs at least one positive candidate')
        terms.append(torch.logsumexp(logits, dim=-1).mean() - positive.mean())
        if negative.numel():
            binding.append(F.softplus(negative[:, None] - positive[None, :]).mean())
    location = torch.stack(terms).mean()
    margin = torch.stack(binding).mean() if binding else location * 0.
    return location + decoder.binding_weight * margin, {
        'listwise': float(location.detach()), 'binding': float(margin.detach())}


class TokenPrivilegedTeacher(nn.Module):
    """Teacher target and decoder for the tokenized representation."""

    def __init__(self, cfg, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.adapter = StructuredRecordAdapter(cfg, text_encoder)
        self.history = HistoryTokenState(cfg, self.adapter)
        self.target = PrivilegedTokenEncoder(cfg, self.adapter)
        self.decoder = TokenQueryDecoder(cfg, self.adapter)

    def target_for(self, public, labels, index):
        h = self.history.prefix_state(public, index)
        step = labels['steps'][index]
        z = self.target(public['context'], step['world'], step['time'])
        return h, z

    def freeze(self):
        self.eval()
        self.requires_grad_(False)
        return self


def build_token_query_examples(public, labels, index):
    step = labels['steps'][index]
    state = PrivilegedState(step['time'], step['world'])
    primary = public['steps'][index]['query']['description']
    return state_queries(public['context'], state, primary, count=None)
