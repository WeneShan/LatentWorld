"""One-component-at-a-time Reader Delta Ladder.

The completed P4 direct run uses ``RealDirectTeacher`` (FeatureProjector ->
TemporalReader -> FactReader).  It does not call the archived ELF
``StructuredReader``.  This module therefore keeps the successful p4_layout
pointer data interface and adds the archived Reader pieces explicitly, one
at a time.  Every stage still emits candidate logits through the same
listwise pointer interface until R5.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .flow_model import SetBackbone
from .reference_model import ReferencePointer


def _zeros_like(value, width):
    if value is None:
        return None
    return value.new_zeros(*value.shape[:-1], width)


def _normal(value):
    return F.normalize(value.float(), dim=-1)


class LegacyFeatureAdapter(nn.Module):
    """FeatureProjector-shaped adapter with precomputed p4_layout inputs.

    The frozen T5 vectors in ReferenceCorpus are exactly the vectors produced
    by the old FeatureProjector's text encoder.  Passing them here avoids
    re-tokenising the same records for every training step while retaining
    its ``T5 + 8 numeric features + public reference`` interface.
    """

    def __init__(self, semantic_dim, identity_dim, output_dim):
        super().__init__()
        self.identity_dim = identity_dim
        self.project = nn.Sequential(
            nn.Linear(semantic_dim + 8 + identity_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, semantic, identity, numeric=None):
        if semantic is None:
            raise ValueError("Legacy adapter needs a semantic feature tensor")
        if identity.shape[-1] != self.identity_dim:
            raise ValueError("Legacy adapter identity dimension mismatch")
        if numeric is None:
            numeric = semantic.new_zeros(*semantic.shape[:-1], 8)
        if numeric.shape[-1] != 8:
            raise ValueError("Legacy adapter expects eight numeric features")
        return self.project(torch.cat((semantic.float(), numeric.float(), identity.float()), -1))


class DeltaPointerBase(nn.Module):
    """Pointer readout shared by R1--R4.

    The event-selection and fixed prior are the p4_layout reference rule's
    learned counterpart.  ``location_values`` and ``object_values`` are the
    only representations varied by the ladder.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg['reference_dim']
        od = cfg['object_dim']
        self.location = nn.Linear(cfg['legacy_dim'], d, bias=False)
        self.object = nn.Linear(cfg['legacy_dim'], od, bias=False)
        nn.init.orthogonal_(self.location.weight)
        nn.init.orthogonal_(self.object.weight)
        self.scale = nn.Parameter(torch.tensor(math.log(math.sqrt(d))))
        self.object_scale = nn.Parameter(torch.tensor(math.log(64.)))
        self.recency_scale = nn.Parameter(torch.tensor(math.log(16.)))
        self.null_bias = nn.Parameter(torch.zeros(()))
        self.prior_scale = nn.Parameter(torch.tensor(math.log(8.)))
        self.tie_prior_scale = nn.Parameter(torch.tensor(math.log(.02)))

    def _pointer(self, query_object, event_objects, event_locations, candidates,
                 age, event_mask, prior, candidate_mask, details=False):
        q = _normal(query_object)
        objects = _normal(event_objects)
        events = _normal(event_locations)
        candidates = _normal(candidates)
        event_logits = (torch.einsum('bd,bed->be', q, objects) - .5)
        event_logits = event_logits * self.object_scale.exp().clamp(max=4096)
        event_logits = event_logits + age * self.recency_scale.exp().clamp(max=2048)
        event_logits = event_logits.masked_fill(~event_mask, -torch.inf)
        null = self.null_bias.expand(q.shape[0], 1)
        attention = torch.cat((event_logits, null), -1).softmax(-1)
        read = torch.einsum('be,bed->bd', attention[:, :-1], events)
        logits = torch.einsum('bd,bcd->bc', read, candidates)
        logits = logits * self.scale.exp().clamp(max=100)
        normalized_prior = prior / prior.amax(-1, keepdim=True).clamp_min(1e-8)
        logits = logits + normalized_prior * (
            attention[:, -1:] * self.prior_scale.exp().clamp(max=100)
            + self.tie_prior_scale.exp().clamp(max=1))
        logits = logits.masked_fill(~candidate_mask, -torch.inf)
        extra = dict(attention=attention, null_weight=attention[:, -1], read=read)
        return (logits, extra) if details else logits


class LegacyAdapterPointer(DeltaPointerBase):
    """R1: restore only the old FeatureProjector-shaped adapter."""

    def __init__(self, cfg):
        super().__init__(cfg)
        s, d, od = cfg['semantic_dim'], cfg['reference_dim'], cfg['object_dim']
        self.location_adapter = LegacyFeatureAdapter(s, d, cfg['legacy_dim'])
        self.object_adapter = LegacyFeatureAdapter(s, od, cfg['legacy_dim'])

    def _representations(self, batch):
        loc_candidates = self.location_adapter(batch['candidate_semantic'], batch['candidates'])
        loc_events = self.location_adapter(batch['event_location_semantic'], batch['event_locations'])
        obj_query = self.object_adapter(batch['query_semantic'], batch['query'])
        obj_events = self.object_adapter(batch['event_semantic'], batch['event_objects'])
        return obj_query, obj_events, loc_events, loc_candidates

    def forward(self, batch, details=False):
        return self._pointer(*self._representations(batch), batch['age'], batch['event_mask'],
                             batch['prior'], batch['candidate_mask'], details=details)


class BackboneAdapterPointer(LegacyAdapterPointer):
    """R2: run the old ELF SetBackbone, retaining pointer scoring."""

    def __init__(self, cfg):
        super().__init__(cfg)
        backbone_cfg = dict(cfg['backbone_config'])
        self.backbone = SetBackbone(backbone_cfg)
        self.backbone.load_pretrained(cfg['elf_path'])
        self.location_backbone = nn.Linear(backbone_cfg['hidden'], cfg['legacy_dim'])
        self.object_backbone = nn.Linear(backbone_cfg['hidden'], cfg['legacy_dim'])

    def _run(self, values, role, projection):
        if values.shape[1] == 0:
            return values.new_zeros(values.shape[0], 0, projection.out_features)
        roles = torch.full(values.shape[:2], role, device=values.device, dtype=torch.long)
        hidden = self.backbone.hidden(values, 1, roles)
        return projection(hidden.float())

    def _representations(self, batch):
        obj_query, obj_events, loc_events, loc_candidates = super()._representations(batch)
        # Keep event and candidate axes separate.  This tests the ELF trunk
        # without exceeding its fixed 128-token interface on long episodes.
        obj_query = self._run(obj_query[:, None], 0, self.object_backbone)[:, 0]
        obj_events = self._run(obj_events, 1, self.object_backbone)
        loc_events = self._run(loc_events, 2, self.location_backbone)
        loc_candidates = self._run(loc_candidates, 3, self.location_backbone)
        return obj_query, obj_events, loc_events, loc_candidates


class InteractionPointer(BackboneAdapterPointer):
    """R3: add the archived read/query multiplicative interaction."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.interaction = nn.Sequential(
            nn.Linear(cfg['reference_dim'], cfg['reference_dim']),
            nn.GELU(),
            nn.Linear(cfg['reference_dim'], cfg['reference_dim']),
        )

    def _pointer(self, query_object, event_objects, event_locations, candidates,
                 age, event_mask, prior, candidate_mask, details=False):
        q = _normal(query_object)
        objects = _normal(event_objects)
        events = _normal(event_locations)
        raw_candidates = _normal(candidates)
        event_logits = (torch.einsum('bd,bed->be', q, objects) - .5) * self.object_scale.exp().clamp(max=4096)
        event_logits = (event_logits + age * self.recency_scale.exp().clamp(max=2048)).masked_fill(~event_mask, -torch.inf)
        attention = torch.cat((event_logits, self.null_bias.expand(q.shape[0], 1)), -1).softmax(-1)
        read = torch.einsum('be,bed->bd', attention[:, :-1], events)
        # This is a feature interaction only; no pointer-logit residual is
        # added, so R3 still uses the same similarity-style output contract.
        fused = raw_candidates + raw_candidates * read[:, None, :]
        fused = _normal(fused + self.interaction(fused))
        logits = torch.einsum('bd,bcd->bc', read, fused) * self.scale.exp().clamp(max=100)
        normalized_prior = prior / prior.amax(-1, keepdim=True).clamp_min(1e-8)
        logits = logits + normalized_prior * (attention[:, -1:] * self.prior_scale.exp().clamp(max=100)
                                              + self.tie_prior_scale.exp().clamp(max=1))
        logits = logits.masked_fill(~candidate_mask, -torch.inf)
        extra = dict(attention=attention, null_weight=attention[:, -1], read=read)
        return (logits, extra) if details else logits


class CandidateTransformerPointer(InteractionPointer):
    """R4: restore candidate-set self-attention before similarity scoring."""

    def __init__(self, cfg):
        super().__init__(cfg)
        layer = nn.TransformerEncoderLayer(
            cfg['comparison_dim'], 2, cfg['comparison_dim'], dropout=cfg['candidate_dropout'],
            batch_first=True)
        self.candidate_projection = nn.Linear(cfg['reference_dim'], cfg['comparison_dim'])
        self.candidate_comparison = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.candidate_back = nn.Linear(cfg['comparison_dim'], cfg['reference_dim'])

    def _pointer(self, query_object, event_objects, event_locations, candidates,
                 age, event_mask, prior, candidate_mask, details=False):
        # Reproduce R3's event read, but insert the old candidate Transformer.
        q, objects, events = _normal(query_object), _normal(event_objects), _normal(event_locations)
        raw = _normal(candidates)
        event_logits = (torch.einsum('bd,bed->be', q, objects) - .5) * self.object_scale.exp().clamp(max=4096)
        event_logits = (event_logits + age * self.recency_scale.exp().clamp(max=2048)).masked_fill(~event_mask, -torch.inf)
        attention = torch.cat((event_logits, self.null_bias.expand(q.shape[0], 1)), -1).softmax(-1)
        read = torch.einsum('be,bed->bd', attention[:, :-1], events)
        fused = _normal(raw + raw * read[:, None, :])
        projected = self.candidate_projection(fused)
        projected = self.candidate_comparison(projected, src_key_padding_mask=~candidate_mask)
        fused = _normal(self.candidate_back(projected))
        logits = torch.einsum('bd,bcd->bc', read, fused) * self.scale.exp().clamp(max=100)
        normalized_prior = prior / prior.amax(-1, keepdim=True).clamp_min(1e-8)
        logits = logits + normalized_prior * (attention[:, -1:] * self.prior_scale.exp().clamp(max=100)
                                              + self.tie_prior_scale.exp().clamp(max=1))
        logits = logits.masked_fill(~candidate_mask, -torch.inf)
        extra = dict(attention=attention, null_weight=attention[:, -1], read=read)
        return (logits, extra) if details else logits


class ComparisonHeadPointer(CandidateTransformerPointer):
    """R5: replace similarity with the archived comparison MLP/head."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.read_projection = nn.Linear(cfg['reference_dim'], cfg['comparison_dim'])
        self.query_projection = nn.Linear(cfg['reference_dim'], cfg['comparison_dim'])
        layer = nn.TransformerEncoderLayer(cfg['comparison_dim'], 2, cfg['comparison_dim'],
                                           dropout=cfg['candidate_dropout'], batch_first=True)
        self.comparison = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(cfg['comparison_dim'], 32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def _pointer(self, query_object, event_objects, event_locations, candidates,
                 age, event_mask, prior, candidate_mask, details=False):
        q, objects, events = _normal(query_object), _normal(event_objects), _normal(event_locations)
        raw = _normal(candidates)
        event_logits = (torch.einsum('bd,bed->be', q, objects) - .5) * self.object_scale.exp().clamp(max=4096)
        event_logits = (event_logits + age * self.recency_scale.exp().clamp(max=2048)).masked_fill(~event_mask, -torch.inf)
        attention = torch.cat((event_logits, self.null_bias.expand(q.shape[0], 1)), -1).softmax(-1)
        read = torch.einsum('be,bed->bd', attention[:, :-1], events)
        reference = self.query_projection(raw)
        contextual = self.read_projection(read)[:, None, :].expand_as(reference)
        fused = self.comparison(reference + reference * contextual)
        logits = self.head(fused).squeeze(-1)
        normalized_prior = prior / prior.amax(-1, keepdim=True).clamp_min(1e-8)
        logits = logits + normalized_prior * (attention[:, -1:] * self.prior_scale.exp().clamp(max=100)
                                              + self.tie_prior_scale.exp().clamp(max=1))
        logits = logits.masked_fill(~candidate_mask, -torch.inf)
        extra = dict(attention=attention, null_weight=attention[:, -1], read=read)
        return (logits, extra) if details else logits


def build_delta_model(cfg, stage):
    if stage.startswith('r0'):
        return ReferencePointer(cfg, 'p4_layout', cfg['semantic_dim'])
    if stage.startswith('r1'):
        return LegacyAdapterPointer(cfg)
    if stage.startswith('r2'):
        return BackboneAdapterPointer(cfg)
    if stage.startswith('r3'):
        return InteractionPointer(cfg)
    if stage.startswith('r4'):
        return CandidateTransformerPointer(cfg)
    if stage.startswith('r5'):
        return ComparisonHeadPointer(cfg)
    raise ValueError('Unknown Delta Ladder stage: ' + stage)
