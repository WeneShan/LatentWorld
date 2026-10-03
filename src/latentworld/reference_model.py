"""Small shared reference pointer; no positional candidate parameters or latent slots."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def listwise_loss(logits, positives, valid):
    if logits.shape != positives.shape or logits.shape != valid.shape:
        raise ValueError('Listwise masks must have the logit shape')
    if (positives & ~valid).any() or not positives.any(-1).all() or not valid.any(-1).all():
        raise ValueError('Every query needs at least one valid positive')
    if not torch.isfinite(logits[valid]).all():
        raise ValueError('Non-finite valid candidate logits')
    all_scores = logits.masked_fill(~valid, -torch.inf)
    positive_scores = logits.masked_fill(~positives, -torch.inf)
    return (torch.logsumexp(all_scores, -1) - torch.logsumexp(positive_scores, -1)).mean()


class SharedIdentity(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.linear = nn.Linear(dimension, dimension, bias=False)
        nn.init.orthogonal_(self.linear.weight)

    def forward(self, value):
        return F.normalize(self.linear(value), dim=-1)


class ReferencePointer(nn.Module):
    """P1/2 copy a supplied reference; P3+ select observations by object and recency.

    A null observation supplies the SAME fixed train-fitted prior used by the
    reference rule. Its attention weight is learned, never an oracle 'seen' flag.
    Reporting separates the observed and prior-only subsets. No target index or
    rule-selected event is passed to P3/P4 forward().
    """
    def __init__(self, cfg, stage, semantic_dim=512):
        super().__init__()
        self.cfg, self.stage = cfg, stage
        self.location = SharedIdentity(cfg['reference_dim'])
        self.scale = nn.Parameter(torch.tensor(math.log(math.sqrt(cfg['reference_dim']))))
        self.pointer_only = stage in ('p1_tiny', 'p2_reference')
        if self.pointer_only:
            return
        self.object = SharedIdentity(cfg['object_dim'])
        self.object_scale = nn.Parameter(torch.tensor(math.log(64.)))
        self.recency_scale = nn.Parameter(torch.tensor(math.log(16.)))
        self.null_bias = nn.Parameter(torch.tensor(0.))
        self.prior_scale = nn.Parameter(torch.tensor(math.log(8.)))
        self.tie_prior_scale = nn.Parameter(torch.tensor(math.log(.02)))
        self.object_extra, self.location_extra = nn.ModuleDict(), nn.ModuleDict()
        extras = {}
        if stage in ('p4_category', 'p4_t5', 'p4_layout'):
            extras['category'] = cfg['category_dim']
        if stage in ('p4_t5', 'p4_layout'):
            extras['semantic'] = semantic_dim
        for name, dim in extras.items():
            self.object_extra[name] = nn.Linear(dim, cfg['object_dim'], bias=False)
            self.location_extra[name] = nn.Linear(dim, cfg['reference_dim'], bias=False)
        if stage == 'p4_layout':
            self.location_extra['layout'] = nn.Linear(semantic_dim, cfg['reference_dim'], bias=False)

    def encode_location(self, identity, batch, prefix):
        value = self.location(identity)
        if not self.pointer_only:
            for key, layer in self.location_extra.items():
                value = value + .05 * layer(F.normalize(batch[prefix + key], dim=-1))
        return F.normalize(value, dim=-1)

    def encode_object(self, identity, batch, prefix):
        value = self.object(identity)
        for key, layer in self.object_extra.items():
            value = value + .05 * layer(F.normalize(batch[prefix + key], dim=-1))
        return F.normalize(value, dim=-1)

    def forward(self, batch, details=False):
        c = self.encode_location(batch['candidates'], batch, 'candidate_')
        if self.pointer_only:
            e = self.location(batch['oracle'])
            logits = torch.einsum('bd,bcd->bc', e, c) * self.scale.exp().clamp(max=100)
            result = {}
        else:
            if 'oracle' in batch:
                raise ValueError('Rule-selected reference is forbidden after P2')
            q = self.encode_object(batch['query'], batch, 'query_')
            objects = self.encode_object(batch['event_objects'], batch, 'event_')
            event_logits = (torch.einsum('bd,bed->be', q, objects) - .5) * self.object_scale.exp().clamp(max=4096)
            event_logits = event_logits + batch['age'] * self.recency_scale.exp().clamp(max=2048)
            event_logits = event_logits.masked_fill(~batch['event_mask'], -torch.inf)
            null = self.null_bias.expand(len(q), 1)
            attention = torch.cat([event_logits, null], -1).softmax(-1)
            locations = self.encode_location(batch['event_locations'], batch, 'event_location_')
            read = torch.einsum('be,bed->bd', attention[:, :-1], locations)
            logits = torch.einsum('bd,bcd->bc', read, c) * self.scale.exp().clamp(max=100)
            prior = batch['prior'] / batch['prior'].amax(-1, keepdim=True).clamp_min(1e-8)
            logits = logits + prior * (attention[:, -1:] * self.prior_scale.exp().clamp(max=100)
                                     + self.tie_prior_scale.exp().clamp(max=1))
            result = dict(null_weight=attention[:, -1], attention=attention)
        logits = logits.masked_fill(~batch['candidate_mask'], -torch.inf)
        return (logits, result) if details else logits
