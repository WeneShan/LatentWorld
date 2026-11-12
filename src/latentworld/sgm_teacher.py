"""SGM-HEAT teacher artifacts and the latent target adapter.

The SGM simulator is used as the data source, while the upstream HEAT model
is run in the pinned SGM environment.  This module deliberately contains no
``torch_geometric`` imports: LatentWorld consumes the serialized hidden
states produced by :mod:`scripts.sgm_full_state_teacher`.

The contract is intentionally small and explicit:

``node_embeddings``
    ``[N, d_node]`` frozen HEAT node states.
``edge_embeddings``
    ``[E, d_edge]`` frozen HEAT candidate-edge states.
``queries``
    Candidate lists and simulator labels.  ``object_id`` is forbidden.

The adapter is permutation invariant over the record set.  Its output is a
fixed ``[slots, latent_dim]`` target, but slots are a set of coordinates and
carry no entity assignment.  The decoder is the only reader used by the
teacher gate; it receives ``Z`` plus a query and candidates, never the raw
HEAT embeddings or simulator graph.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


ARTIFACT_SCHEMA = "sgm_heat_full_state_v1"
ADAPTER_SCHEMA = "sgm_heat_latent_adapter_v1"


def stable_code(value: str, dimension: int, *, salt: str) -> torch.Tensor:
    """Return a deterministic, model-independent reference code.

    This code is an interface identity, not a simulator object identifier.  A
    candidate location and the same candidate location in another scene get
    comparable coordinates, while the artifact never serializes private
    simulator IDs.
    """
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    raw = hashlib.shake_256((salt + ":" + str(value)).encode("utf-8")).digest(dimension)
    return torch.tensor([2.0 * (byte & 1) - 1.0 for byte in raw], dtype=torch.float32)


def location_code(value: str, dimension: int) -> torch.Tensor:
    return stable_code(value, dimension, salt="location")


def subject_code(value: str, dimension: int) -> torch.Tensor:
    return stable_code(value, dimension, salt="subject")


def _forbidden_object_id(value) -> bool:
    if isinstance(value, Mapping):
        return any(str(k).lower() in {"object_id", "objectid", "uuid", "unique_id"}
                   for k in value)
    return False


def validate_query(query: Mapping) -> None:
    """Validate the public serialized query and reject privileged IDs."""
    if _forbidden_object_id(query):
        raise ValueError("SGM teacher artifacts must not contain object_id/unique_id")
    required = {"subject", "category", "candidate_refs", "labels", "sgm_scores"}
    missing = required.difference(query)
    if missing:
        raise ValueError("query is missing fields: " + ", ".join(sorted(missing)))
    candidates = list(query["candidate_refs"])
    labels = list(query["labels"])
    scores = list(query["sgm_scores"])
    if not candidates or len(candidates) != len(labels) or len(labels) != len(scores):
        raise ValueError("candidate_refs, labels and sgm_scores must have equal non-zero length")
    if any(not isinstance(x, str) for x in candidates):
        raise TypeError("candidate references must be strings")
    if not any(int(x) == 1 for x in labels):
        raise ValueError("every full-state query must have a positive candidate")
    if _forbidden_object_id(query):
        raise ValueError("object_id leaked into SGM query artifact")


def validate_sample(sample: Mapping) -> None:
    if sample.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError("unsupported SGM hidden-state artifact schema")
    if sample.get("test_accessed", True):
        raise ValueError("test data cannot be used for teacher training")
    for key in ("node_embeddings", "edge_embeddings", "node_meta", "queries"):
        if key not in sample:
            raise ValueError("hidden-state sample missing " + key)
    node = torch.as_tensor(sample["node_embeddings"])
    edge = torch.as_tensor(sample["edge_embeddings"])
    if node.ndim != 2 or edge.ndim != 2:
        raise ValueError("HEAT hidden states must be rank-2 tensors")
    if node.shape[0] != len(sample["node_meta"]):
        raise ValueError("node metadata does not match node embeddings")
    for meta in sample["node_meta"]:
        if _forbidden_object_id(meta):
            raise ValueError("object_id/unique_id leaked into node metadata")
    for query in sample["queries"]:
        validate_query(query)


def load_samples(path: str | Path, split: str | None = None) -> list[dict]:
    """Load a scene-sharded artifact directory with integrity checks."""
    root = Path(path)
    files = sorted(root.glob("scene_*.pt")) if root.is_dir() else [root]
    samples: list[dict] = []
    for file in files:
        payload = torch.load(file, map_location="cpu")
        rows = payload if isinstance(payload, list) else payload.get("samples", [])
        for sample in rows:
            if split is not None and sample.get("split") != split:
                continue
            validate_sample(sample)
            samples.append(sample)
    if not samples:
        raise ValueError("no SGM hidden-state samples found in " + str(root))
    return samples


class SGMHiddenStateAdapter(nn.Module):
    """Convert frozen HEAT records into a fixed-capacity latent target."""

    def __init__(self, node_dim: int, edge_dim: int, slots: int = 64,
                 latent_dim: int = 512, width: int = 256, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("adapter width must be divisible by attention heads")
        self.node_dim, self.edge_dim = node_dim, edge_dim
        self.slots, self.latent_dim, self.width = slots, latent_dim, width
        self.node_projection = nn.Sequential(nn.Linear(node_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.edge_projection = nn.Sequential(nn.Linear(edge_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.slot_queries = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim), nn.LayerNorm(latent_dim))

    def forward(self, node_embeddings: torch.Tensor, edge_embeddings: torch.Tensor) -> torch.Tensor:
        if node_embeddings.ndim == 2:
            node_embeddings = node_embeddings.unsqueeze(0)
        if edge_embeddings.ndim == 2:
            edge_embeddings = edge_embeddings.unsqueeze(0)
        if node_embeddings.ndim != 3 or edge_embeddings.ndim != 3:
            raise ValueError("expected node/edge embeddings with shape [batch, records, dim]")
        if node_embeddings.shape[0] != edge_embeddings.shape[0]:
            raise ValueError("node and edge batches must agree")
        nodes = self.node_projection(node_embeddings)
        edges = self.edge_projection(edge_embeddings)
        records = torch.cat([nodes, edges], dim=1)
        queries = self.slot_queries.unsqueeze(0).expand(records.shape[0], -1, -1)
        values, _ = self.attention(queries, records, records, need_weights=False)
        return self.output(values)


class SGMZOnlyDecoder(nn.Module):
    """Structured current-location reader that can only access ``Z``."""

    def __init__(self, latent_dim: int = 512, reference_dim: int = 64,
                 width: int = 256, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("decoder width must be divisible by attention heads")
        self.reference_dim, self.width = reference_dim, width
        self.query = nn.Sequential(nn.Linear(reference_dim * 2, width), nn.GELU(), nn.LayerNorm(width))
        self.candidate = nn.Sequential(nn.Linear(reference_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.memory = nn.Sequential(nn.Linear(latent_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def logits(self, latent: torch.Tensor, subject: str, category: str,
               candidates: Sequence[str]) -> torch.Tensor:
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        if latent.ndim != 3:
            raise ValueError("latent must have shape [batch, slots, dimension]")
        device = latent.device
        q_code = torch.cat([subject_code(subject, self.reference_dim),
                            subject_code(category, self.reference_dim)]).to(device)
        q = self.query(q_code).view(1, 1, -1).expand(latent.shape[0], -1, -1)
        memory = self.memory(latent)
        read, _ = self.attention(q, memory, memory, need_weights=False)
        candidate_codes = torch.stack([location_code(x, self.reference_dim)
                                       for x in candidates]).to(device)
        keys = self.candidate(candidate_codes).unsqueeze(0).expand(latent.shape[0], -1, -1)
        return self.scale.exp() * F.normalize(read, dim=-1).mul(F.normalize(keys, dim=-1)).sum(-1)


def query_loss(decoder: SGMZOnlyDecoder, latent: torch.Tensor, query: Mapping,
               kd_weight: float = 0.25) -> tuple[torch.Tensor, dict]:
    validate_query(query)
    logits = decoder.logits(latent, query["subject"], query["category"], query["candidate_refs"])[0]
    labels = torch.as_tensor(query["labels"], dtype=logits.dtype, device=logits.device)
    # Listwise objective matches the SGM candidate-ranking task and does not
    # reward predicting all candidates as negative.
    positive = labels.bool()
    list_loss = -torch.logsumexp(logits[positive], 0) + torch.logsumexp(logits, 0)
    kd = torch.zeros_like(list_loss)
    if kd_weight:
        # HEAT.classify_edges applies sigmoid, so serialized ``sgm_scores``
        # are probabilities.  BCEWithLogits expects probabilities as targets;
        # converting them to logits here would create targets outside [0, 1],
        # produce negative "losses", and let the KD term overwhelm ranking.
        teacher = torch.as_tensor(query["sgm_scores"], dtype=logits.dtype, device=logits.device)
        teacher = teacher.clamp(1e-4, 1.0 - 1e-4)
        kd = F.binary_cross_entropy_with_logits(logits, teacher)
    return list_loss + kd_weight * kd, {"list_loss": float(list_loss.detach()), "kd": float(kd.detach())}


def cache_metadata(dataset_hash: str, heat_hash: str, adapter: SGMHiddenStateAdapter,
                   *, test_accessed: bool = False) -> dict:
    return {"schema": ADAPTER_SCHEMA, "dataset_hash": dataset_hash,
            "heat_checkpoint_hash": heat_hash, "slots": adapter.slots,
            "latent_dim": adapter.latent_dim, "node_dim": adapter.node_dim,
            "edge_dim": adapter.edge_dim, "test_accessed": bool(test_accessed)}
