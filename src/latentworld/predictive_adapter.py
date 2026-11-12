"""Predictive hierarchical compression for privileged SGM world states.

The v2 adapter is deliberately separate from ``sgm_teacher.py``.  The v1
adapter pooled untyped HEAT records once and asked a decoder to recover public
locations.  v2 keeps the record binding explicit, updates a fast and a slow
memory recursively, and trains the memory with task and predictive losses.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .sgm_teacher import location_code, stable_code, subject_code


SCHEMA = "sgm_heat_recursive_predictive_v2"
MEMORY_SCHEMA = "hierarchical_predictive_memory_v2"


def _relation_code(value: str, dimension: int) -> torch.Tensor:
    return stable_code(value, dimension, salt="relation")


def _type_code(value: str, dimension: int) -> torch.Tensor:
    return stable_code(value, dimension, salt="node-type")


def _codes(values: Sequence[str], dimension: int, fn, device: torch.device) -> torch.Tensor:
    if not values:
        return torch.empty(0, dimension, device=device)
    return torch.stack([fn(str(value), dimension) for value in values]).to(device)


def validate_recursive_sample(sample: Mapping) -> None:
    if sample.get("schema") != SCHEMA:
        raise ValueError("unsupported recursive SGM artifact schema")
    if sample.get("test_accessed", True):
        raise ValueError("test data cannot be used for predictive adapter training")
    required = {"event_embeddings", "event_meta", "static_embeddings", "static_meta", "queries"}
    missing = required.difference(sample)
    if missing:
        raise ValueError("recursive sample is missing " + ", ".join(sorted(missing)))
    events = torch.as_tensor(sample["event_embeddings"])
    static = torch.as_tensor(sample["static_embeddings"])
    if events.ndim != 2 or static.ndim != 2:
        raise ValueError("event/static embeddings must be rank-2")
    if events.shape[0] != len(sample["event_meta"]):
        raise ValueError("event metadata does not match event embeddings")
    if static.shape[0] != len(sample["static_meta"]):
        raise ValueError("static metadata does not match static embeddings")
    for record in list(sample["event_meta"]) + list(sample["static_meta"]):
        if any(str(key).lower() in {"object_id", "objectid", "uuid", "unique_id"} for key in record):
            raise ValueError("private simulator identity leaked into recursive artifact")
    for query in sample["queries"]:
        if any(str(key).lower() in {"object_id", "objectid", "uuid", "unique_id"} for key in query):
            raise ValueError("private simulator identity leaked into query")
        required_query = {"subject", "category", "candidate_refs", "labels"}
        if not required_query.issubset(query):
            raise ValueError("query missing required fields")
        if not (len(query["candidate_refs"]) == len(query["labels"]) and query["candidate_refs"]):
            raise ValueError("candidate references and labels must have equal non-zero length")
        if not any(int(x) for x in query["labels"]):
            raise ValueError("every query must have a positive candidate")


def recursive_listwise_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    positives = labels.bool()
    if not positives.any():
        raise ValueError("listwise loss needs at least one positive")
    return -torch.logsumexp(logits[positives], dim=0) + torch.logsumexp(logits, dim=0)


class HierarchicalPredictiveAdapter(nn.Module):
    """Recursive two-bank compressor with a variational predictive prior."""

    def __init__(self, node_dim: int, event_dim: int, *, slots: int = 64,
                 fast_slots: int = 32, latent_dim: int = 512, width: int = 256,
                 reference_dim: int = 64, heads: int = 8):
        super().__init__()
        if fast_slots <= 0 or fast_slots >= slots:
            raise ValueError("fast_slots must be between 1 and slots-1")
        if width % heads:
            raise ValueError("adapter width must be divisible by heads")
        self.node_dim, self.event_dim = node_dim, event_dim
        self.slots, self.fast_slots = slots, fast_slots
        self.slow_slots = slots - fast_slots
        self.latent_dim, self.width = latent_dim, width
        self.reference_dim = reference_dim
        event_codes = reference_dim * 4
        static_codes = reference_dim * 3
        self.event_projection = nn.Sequential(
            nn.Linear(event_dim + event_codes, width), nn.GELU(), nn.LayerNorm(width))
        self.static_projection = nn.Sequential(
            nn.Linear(node_dim + static_codes, width), nn.GELU(), nn.LayerNorm(width))
        self.fast_queries = nn.Parameter(torch.randn(fast_slots, latent_dim) * 0.02)
        self.slow_queries = nn.Parameter(torch.randn(self.slow_slots, latent_dim) * 0.02)
        self.fast_query = nn.Linear(latent_dim, width)
        self.slow_query = nn.Linear(latent_dim, width)
        self.fast_attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.slow_attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.fast_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim), nn.GELU())
        self.slow_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim), nn.GELU())
        self.fast_gate = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.Sigmoid())
        self.slow_gate = nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.Sigmoid())
        self.logvar = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))

    def initial_memory(self, batch: int, device: torch.device) -> torch.Tensor:
        fast = self.fast_queries.unsqueeze(0).expand(batch, -1, -1)
        slow = self.slow_queries.unsqueeze(0).expand(batch, -1, -1)
        return torch.cat([fast, slow], dim=1).to(device)

    def _event_tokens(self, embeddings: torch.Tensor, meta: Sequence[Mapping]) -> torch.Tensor:
        device = embeddings.device
        subjects = _codes([x.get("subject", "") for x in meta], self.reference_dim,
                          subject_code, device)
        categories = _codes([x.get("category", "") for x in meta], self.reference_dim,
                            subject_code, device)
        locations = _codes([x.get("location_ref", "") for x in meta], self.reference_dim,
                           location_code, device)
        relations = _codes([x.get("relation", "") for x in meta], self.reference_dim,
                           _relation_code, device)
        return self.event_projection(torch.cat([embeddings.float(), subjects, categories,
                                                locations, relations], dim=-1))

    def _static_tokens(self, embeddings: torch.Tensor, meta: Sequence[Mapping]) -> torch.Tensor:
        device = embeddings.device
        types = _codes([x.get("type", "") for x in meta], self.reference_dim,
                       _type_code, device)
        categories = _codes([x.get("category", "") for x in meta], self.reference_dim,
                            subject_code, device)
        refs = _codes([x.get("reference", x.get("description", "")) for x in meta],
                      self.reference_dim, location_code, device)
        return self.static_projection(torch.cat([embeddings.float(), types, categories, refs], dim=-1))

    def forward(self, previous: torch.Tensor | None, event_embeddings: torch.Tensor,
                event_meta: Sequence[Mapping], static_embeddings: torch.Tensor,
                static_meta: Sequence[Mapping], *, sample: bool = False) -> dict:
        if event_embeddings.ndim == 3:
            event_embeddings = event_embeddings[0]
        if static_embeddings.ndim == 3:
            static_embeddings = static_embeddings[0]
        device = event_embeddings.device
        if previous is None:
            previous = self.initial_memory(1, device)[0]
        if previous.ndim == 3:
            previous = previous[0]
        if previous.shape != (self.slots, self.latent_dim):
            raise ValueError("previous memory has incompatible shape")
        events = self._event_tokens(event_embeddings, event_meta).unsqueeze(0)
        static = self._static_tokens(static_embeddings, static_meta).unsqueeze(0)
        fast_prev = previous[:self.fast_slots].unsqueeze(0)
        slow_prev = previous[self.fast_slots:].unsqueeze(0)
        fast_q = self.fast_query(fast_prev)
        fast_update, _ = self.fast_attention(fast_q, events, events, need_weights=False)
        fast_candidate = self.fast_output(fast_update)
        fast_gate = self.fast_gate(torch.cat([fast_prev, fast_candidate], dim=-1))
        fast = fast_prev + fast_gate * (fast_candidate - fast_prev)
        slow_records = torch.cat([static, events], dim=1)
        slow_q = self.slow_query(slow_prev)
        slow_update, _ = self.slow_attention(slow_q, slow_records, slow_records, need_weights=False)
        slow_candidate = self.slow_output(slow_update)
        slow_gate = self.slow_gate(torch.cat([slow_prev, slow_candidate], dim=-1))
        slow = slow_prev + slow_gate * (slow_candidate - slow_prev)
        mean = torch.cat([fast, slow], dim=1)[0]
        logvar = self.logvar(mean).clamp(-6.0, 2.0)
        if sample:
            memory = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        else:
            memory = mean
        return {"memory": memory, "mean": mean, "logvar": logvar,
                "fast_gate": fast_gate[0], "slow_gate": slow_gate[0]}


class HierarchicalMemoryDecoder(nn.Module):
    """Memory-only description-level structured decoder."""

    def __init__(self, latent_dim: int = 512, width: int = 256,
                 reference_dim: int = 64, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("decoder width must be divisible by heads")
        self.reference_dim, self.width = reference_dim, width
        self.query = nn.Sequential(nn.Linear(reference_dim * 2, width), nn.GELU(), nn.LayerNorm(width))
        self.memory = nn.Sequential(nn.Linear(latent_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.location = nn.Sequential(nn.Linear(reference_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.relation_head = nn.Linear(width, 4)
        self.presence_head = nn.Linear(width, 1)

    def read(self, memory: torch.Tensor, subject: str, category: str) -> torch.Tensor:
        if memory.ndim == 2:
            memory = memory.unsqueeze(0)
        device = memory.device
        q_code = torch.cat([subject_code(subject, self.reference_dim),
                            subject_code(category, self.reference_dim)]).to(device)
        q = self.query(q_code).view(1, 1, -1).expand(memory.shape[0], -1, -1)
        values = self.memory(memory)
        read, _ = self.attention(q, values, values, need_weights=False)
        return read[:, 0]

    def logits(self, memory: torch.Tensor, subject: str, category: str,
               candidates: Sequence[str]) -> torch.Tensor:
        read = self.read(memory, subject, category)
        codes = torch.stack([location_code(x, self.reference_dim) for x in candidates]).to(memory.device)
        keys = self.location(codes).unsqueeze(0).expand(read.shape[0], -1, -1)
        return self.scale.exp() * F.normalize(read, dim=-1).unsqueeze(1).mul(
            F.normalize(keys, dim=-1)).sum(-1)


def kl_normal(mean: torch.Tensor, logvar: torch.Tensor,
              prior_mean: torch.Tensor | None = None,
              prior_logvar: torch.Tensor | None = None) -> torch.Tensor:
    if prior_mean is None:
        prior_mean = torch.zeros_like(mean)
    if prior_logvar is None:
        prior_logvar = torch.zeros_like(logvar)
    value = 0.5 * (prior_logvar - logvar +
                   (logvar.exp() + (mean - prior_mean).square()) / prior_logvar.exp() - 1.0)
    return value.mean()


def memory_query_loss(decoder: HierarchicalMemoryDecoder, memory: torch.Tensor,
                      query: Mapping, *, heat_weight: float = 0.05) -> tuple[torch.Tensor, dict]:
    logits = decoder.logits(memory, query["subject"], query["category"], query["candidate_refs"])[0]
    labels = torch.as_tensor(query["labels"], dtype=logits.dtype, device=logits.device)
    loss = recursive_listwise_loss(logits, labels)
    heat = torch.zeros_like(loss)
    if heat_weight and "sgm_scores" in query:
        target = torch.as_tensor(query["sgm_scores"], dtype=logits.dtype, device=logits.device)
        target = target.clamp(1e-4, 1.0 - 1e-4)
        heat = F.binary_cross_entropy_with_logits(logits, target)
        loss = loss + heat_weight * heat
    return loss, {"location": float(loss.detach()), "heat": float(heat.detach())}


def identity_hash(payload: Mapping) -> str:
    return hashlib.sha256(repr(sorted(payload.items())).encode()).hexdigest()
