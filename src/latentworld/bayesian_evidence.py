"""Relation-bound Bayesian evidence aggregation for LG-VAE reconstruction.

The Gaussian precision-addition equations follow Volpp et al. (ICLR 2021).
Binding both endpoints and receiver roles is inspired by TGN messages. This is
an adaptation to graph-memory snapshots, not either paper's complete model.

Each relation yields support, contradiction, and latest-check factors. Counts
weight the first two factors; the latest factor carries age and last status.
These are learned pseudo-observations, not calibrated independent measurements.
Every snapshot is encoded from scratch: cumulative counts are NEVER repeatedly
added to an old posterior. The decoder cannot access these factors or counts.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .lg_evidence import EvidenceCodec


def aggregate_factors(values, precision, multiplicity, receiver, node_count):
    """Diagonal Gaussian posterior with fixed N(0, I) prior, no mean pooling."""
    weighted = precision * multiplicity[:, None]
    total_precision = values.new_ones(node_count, values.shape[-1]).index_add(0, receiver, weighted)
    information = values.new_zeros(node_count, values.shape[-1]).index_add(0, receiver, weighted * values)
    return information / total_precision, total_precision.log()


class RelationBayesianEncoder(nn.Module):
    def __init__(self, topology_dim, relation_count, width=128):
        super().__init__()
        if topology_dim % 2:
            raise ValueError('Capacity-matched evidence dimension must be even')
        self.dim = topology_dim // 2
        self.relation = nn.Embedding(relation_count, 8)
        self.receiver_role = nn.Embedding(2, 4)
        self.factor_kind = nn.Embedding(3, 4)
        self.register_buffer('time_frequencies', torch.tensor([.125, .25, .5, 1.]))
        # topology endpoints + relation + receiver role + factor kind + age basis
        self.network = nn.Sequential(nn.Linear(2*topology_dim+8+4+4+10, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2*self.dim))

    def forward(self, topology, data):
        keep = data.history_valid
        source, target = data.edge_index[:, keep]
        relation_features = self.relation(data.edge_labels[keep])
        history = data.history[keep]
        if hasattr(data, 'absence_index'):
            # A complete inspection can exclude a location without establishing
            # a physical relation type. Keep these factors out of graph topology.
            absent_source, absent_target = data.absence_index
            source = torch.cat((source, absent_source))
            target = torch.cat((target, absent_target))
            neutral = relation_features.new_zeros(len(absent_source), relation_features.shape[1])
            relation_features = torch.cat((relation_features, neutral))
            history = torch.cat((history, data.absence_history))
        if not len(source):
            # Zero-evidence nodes retain the fixed prior; no fabricated evidence.
            return topology.new_zeros(len(topology), self.dim), topology.new_zeros(len(topology), self.dim)
        counts = torch.expm1(history[:, :2]).clamp_min(0.)
        age = torch.expm1(history[:, 2]).clamp_min(0.)
        phase = age[:, None] * self.time_frequencies
        # The latest-check factor preserves temporal information that unordered
        # support/contradiction aggregation cannot reconstruct by itself.
        temporal = torch.cat([history[:, 2:4], phase.sin(), phase.cos()], -1)
        temporal_by_kind = torch.stack([torch.zeros_like(temporal),
                                        torch.zeros_like(temporal), temporal], 1)
        pair = torch.cat([topology[source], topology[target], relation_features], -1)
        e = len(source)
        pair = pair[:, None, None, :].expand(e, 2, 3, -1)
        role = self.receiver_role.weight[None, :, None, :].expand(e, 2, 3, -1)
        kind = self.factor_kind.weight[None, None, :, :].expand(e, 2, 3, -1)
        times = temporal_by_kind[:, None, :, :].expand(e, 2, 3, -1)
        encoded = self.network(torch.cat([pair, role, kind, times], -1)).reshape(-1, 2*self.dim)
        values, raw_precision = encoded.chunk(2, -1)
        precision = F.softplus(raw_precision) + 1e-4
        weights = torch.cat([counts, torch.ones_like(counts[:, :1])], -1)
        weights = weights[:, None, :].expand(e, 2, 3).reshape(-1)
        receivers = torch.stack([source, target], 1)[:, :, None].expand(e, 2, 3).reshape(-1)
        return aggregate_factors(values, precision, weights, receivers, len(topology))


class BayesianEvidenceCodec(EvidenceCodec):
    def __init__(self, cfg, relations, base_state=None, width=128):
        super().__init__(cfg, relations, base_state)
        # Preserve the original topology encoder/decoder AND attribute decoder
        # architecture. Only the evidence representation/encoder is replaced.
        self.evidence_encoder = RelationBayesianEncoder(self.struct_dim, len(relations), width)

    def encode(self, data):
        topology = data.base_z if hasattr(data, 'base_z') else self.topology_code(data)
        mean, log_precision = self.evidence_encoder(topology, data)
        return torch.cat([topology, mean, log_precision], -1), -log_precision

    def loss(self, data):
        z, logvar = self.encode(data)
        attribute = self.attribute_loss(z, data)
        mean = z[:, self.struct_dim:self.struct_dim+self.struct_dim//2]
        kl = .5 * (mean.square() + logvar.exp() - logvar - 1).mean()
        return attribute + 1e-6*kl, {'attribute': float(attribute.detach()), 'kl': float(kl.detach())}
