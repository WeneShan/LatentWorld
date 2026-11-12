"""Hybrid continuous belief state for the SGM world model.

The representation is a pair ``(h_t, z_t)`` rather than a fixed collection of
entity slots.  ``h_t`` is a deterministic history state and ``z_t`` is a
continuous stochastic world hypothesis produced by the conditional Flow
Matching module.  The structured decoder is the only component that accepts a
query; it never sees raw records or simulator labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .belief_data import PrivilegedState, state_queries
from .flow_data import Query
from .privileged_state import (LocationEncoder, StructuredRecordAdapter,
                               SubjectEncoder, privileged_state_records,
                               public_evidence_records)


@dataclass(frozen=True)
class HybridBeliefState:
    """Persistent deployable state.

    ``h`` has shape ``[batch, h_dim]`` and ``z`` has shape
    ``[batch, particles, z_dim]``.  Particles are samples of the same latent
    coordinate system, not entity slots.
    """

    h: torch.Tensor
    z: torch.Tensor
    time: int
    phase: str

    def detach(self):
        return HybridBeliefState(self.h.detach(), self.z.detach(), self.time, self.phase)


class RecordSetEncoder(nn.Module):
    """Encode a variable-length SGM record set into one continuous vector."""

    def __init__(self, cfg, text_encoder, output_dim):
        super().__init__()
        self.cfg = cfg
        self.record_dim = cfg.get('dimension', 512)
        self.adapter = StructuredRecordAdapter(cfg, text_encoder)
        heads = cfg.get('record_heads', 8)
        if self.record_dim % heads:
            raise ValueError('record dimension must be divisible by record_heads')
        self.pool_query = nn.Parameter(torch.randn(1, 1, self.record_dim) * .02)
        self.pool = nn.MultiheadAttention(self.record_dim, heads, dropout=0., batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(self.record_dim),
                                    nn.Linear(self.record_dim, output_dim), nn.GELU(),
                                    nn.LayerNorm(output_dim))

    def forward(self, records):
        if not records:
            raise ValueError('RecordSetEncoder received an empty record set')
        values = self.adapter(records)
        query = self.pool_query.to(values).expand(values.shape[0], -1, -1)
        pooled, _ = self.pool(query, values, values, need_weights=False)
        return self.output(pooled[:, 0])


class HistoryState(nn.Module):
    """Deterministic public-observation state updater."""

    def __init__(self, cfg, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.h_dim = cfg['h_dim']
        self.e_dim = cfg.get('observation_dim', 512)
        self.encoder = RecordSetEncoder(cfg, text_encoder, self.e_dim)
        self.initial = nn.Sequential(nn.Linear(self.e_dim, self.h_dim), nn.Tanh())
        self.update = nn.GRUCell(self.e_dim, self.h_dim)

    def context_embedding(self, context, time=1):
        records = public_evidence_records(context, None, time=time, dt=0)
        return self.encoder(records)

    def evidence_embedding(self, context, observation):
        """Encode one newly arrived public observation for Flow conditioning."""
        records = public_evidence_records(context, observation,
                                           time=observation['time'], dt=0)
        return self.encoder(records)

    def initial_state(self, context, time=1):
        return self.initial(self.context_embedding(context, time))

    def observe(self, h, context, observation):
        evidence = self.evidence_embedding(context, observation)
        return self.update(evidence, h)

    def prefix_state(self, public, index):
        """State before step ``index``; current observation is excluded."""
        if not 0 <= index <= len(public['steps']):
            raise ValueError('Invalid prefix index')
        h = self.initial_state(public['context'], index + 1)
        for step in public['steps'][:index]:
            h = self.observe(h, public['context'], step['observation'])
        return h


class PrivilegedTargetEncoder(nn.Module):
    """Create a query-independent target from the full SGM state.

    The target is task-supervised jointly with the decoder.  It is not a
    manually assigned object table and it is never used by deployment code.
    """

    def __init__(self, cfg, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.z_dim = cfg['z_dim']
        self.h_dim = cfg['h_dim']
        self.records = RecordSetEncoder(cfg, text_encoder, cfg.get('target_record_dim', 1024))
        target_dim = cfg.get('target_record_dim', 1024)
        self.output = nn.Sequential(nn.Linear(target_dim + self.h_dim, 2 * self.z_dim),
                                    nn.GELU(), nn.LayerNorm(2 * self.z_dim),
                                    nn.Linear(2 * self.z_dim, self.z_dim))

    def forward(self, context, world, time, h):
        records = privileged_state_records(context, world, time, include_layout=False)
        encoded = self.records(records)
        return self.output(torch.cat([encoded, h], dim=-1))


class HybridQueryDecoder(nn.Module):
    """Query-dependent readout for the query-independent hybrid state."""

    def __init__(self, cfg, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.width = cfg.get('decoder_width', 256)
        self.h_projection = nn.Linear(cfg['h_dim'], self.width)
        self.z_projection = nn.Linear(cfg['z_dim'], self.width)
        self.subject = SubjectEncoder(cfg, text_encoder, self.width)
        self.locations = LocationEncoder(cfg, self.width)
        self.attention = nn.MultiheadAttention(self.width, cfg.get('decoder_heads', 4),
                                               dropout=0., batch_first=True)
        self.read = nn.Sequential(nn.LayerNorm(self.width, elementwise_affine=False),
                                  nn.Linear(self.width, self.width), nn.GELU())
        self.offset = nn.Linear(self.width, 1, bias=False)
        self.relation_head = nn.Linear(self.width, cfg.get('relation_count', 2))
        self.presence_head = nn.Linear(self.width, 1)
        self.binding_weight = cfg.get('binding_weight', .1)

    def _validate(self, query):
        if not isinstance(query, Query) or query.kind != 'current_location':
            raise TypeError('HybridQueryDecoder currently requires current_location Query')

    def _read(self, h, z, query):
        self._validate(query)
        if h.ndim != 2 or z.ndim != 2:
            raise ValueError('Expected h [batch,h_dim] and z [batch,z_dim]')
        key_values = torch.stack([self.h_projection(h), self.z_projection(z)], dim=1)
        q = self.subject([query.subject]).to(key_values).expand(h.shape[0], -1, -1)
        read, _ = self.attention(q, key_values, key_values, need_weights=False)
        return self.read(read[:, 0])

    def logits(self, h, z, query):
        read = self._read(h, z, query)
        candidates = self.locations(query.candidates).to(read)
        return read @ candidates.T + self.offset(read)

    def particle_logits(self, h, z, query):
        if z.ndim == 2:
            return self.logits(h, z, query).unsqueeze(1)
        if z.ndim != 3:
            raise ValueError('Expected z [batch,particles,z_dim]')
        batch, particles, _ = z.shape
        expanded_h = h[:, None, :].expand(batch, particles, -1).reshape(batch * particles, -1)
        logits = self.logits(expanded_h, z.reshape(batch * particles, -1), query)
        return logits.reshape(batch, particles, -1)

    def probabilities(self, h, z, query):
        return self.particle_logits(h, z, query).sigmoid()


def hybrid_location_loss(decoder, h, z, examples):
    """Listwise location loss plus positive/negative binding margin."""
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
    loss = torch.stack(terms).mean()
    margin = torch.stack(binding).mean() if binding else loss * 0.
    return loss + decoder.binding_weight * margin, {
        'listwise': float(loss.detach()), 'binding': float(margin.detach())}


class HybridPrivilegedTeacher(nn.Module):
    """Full-state target teacher and decoder; no Flow is created here."""

    def __init__(self, cfg, text_encoder):
        super().__init__()
        self.cfg = cfg
        self.history = HistoryState(cfg, text_encoder)
        self.target = PrivilegedTargetEncoder(cfg, text_encoder)
        self.decoder = HybridQueryDecoder(cfg, text_encoder)

    def target_for(self, public, labels, index):
        h = self.history.prefix_state(public, index)
        step = labels['steps'][index]
        z = self.target(public['context'], step['world'], step['time'], h)
        return h, z

    def freeze_target(self):
        self.eval()
        self.requires_grad_(False)
        return self


def build_query_examples(public, labels, index):
    step = labels['steps'][index]
    state = PrivilegedState(step['time'], step['world'])
    primary = public['steps'][index]['query']['description']
    return state_queries(public['context'], state, primary, count=None)
