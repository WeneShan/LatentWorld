"""Fixed-capacity memory for the graph maintained by the SGM Agent.

The upstream SGM agent is an explicit graph updater.  This module treats its
serialized graph snapshots as the information-preservation target and learns
an independent fixed-capacity representation.  It deliberately has no NEP
location head and no HEAT-score target: a decoder can only reconstruct graph
records from the latent memory.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "sgm_agent_graph_memory_teacher_v1"
GRAPH_NODE_TYPES = ("house", "floor", "room", "furniture", "object")
GRAPH_RELATIONS = ("ontop", "in", "contains", "under", "connected")


def stable_code(value: str | None, dimension: int, salt: str) -> torch.Tensor:
    """Deterministic public-string code shared by writer and decoder."""
    if not value:
        return torch.zeros(dimension)
    raw = hashlib.shake_256((salt + ":" + str(value)).encode()).digest(dimension)
    return torch.tensor([2.0 * (byte & 1) - 1.0 for byte in raw], dtype=torch.float32)


def _code(value, dimension, salt):
    return stable_code(str(value or ""), dimension, salt)


def _numeric(values: Sequence[float], dimension: int) -> torch.Tensor:
    result = torch.zeros(dimension, dtype=torch.float32)
    if values:
        result[: min(len(values), dimension)] = torch.tensor(
            list(values)[:dimension], dtype=torch.float32)
    return result


def _pad(value: torch.Tensor, size: int) -> torch.Tensor:
    if value.numel() > size:
        raise ValueError(f"feature has {value.numel()} values; expected <= {size}")
    if value.numel() == size:
        return value
    return torch.cat([value, value.new_zeros(size - value.numel())])


def context_records(context: Mapping) -> list[dict]:
    records = []
    for node in context.get("nodes", []):
        records.append({"kind": "node", "key": node["id"],
                        "type": node.get("type", ""),
                        "category": node.get("category", ""),
                        "description": node.get("description", ""),
                        "time": 0.0})
    for edge in context.get("edges", []):
        records.append({"kind": "edge", "source": edge["source"],
                        "target": edge["target"], "relation": edge["relation"],
                        "time": 0.0})
    return records


def observation_records(sample: Mapping) -> list[dict]:
    observation = sample["observation"]
    time = float(observation.get("time", sample.get("step", 0)))
    result = [{"kind": "observation", "location": observation["location"],
               "time": time, "exhaustive": float(observation.get("exhaustive", False)),
               "reliability": float(observation.get("detection_probability", 1.0))}]
    for item in observation.get("records", []):
        result.append({"kind": "event", "subject": item["description"],
                       "category": item.get("category", ""),
                       "location": observation["location"],
                       "relation": item.get("relation", ""), "time": time,
                       "reliability": float(observation.get("detection_probability", 1.0))})
    return result


def _node_query(node: Mapping, label: int | None = None) -> dict:
    return {"kind": "node", "key": node["key"], "type": node.get("type", ""),
            "category": node.get("category", ""), "description": node.get("description", ""),
            "label": int(label if label is not None else 1),
            "value": float(node.get("time_since_observed", -1))}


def _edge_query(edge: Mapping, label: int | None = None) -> dict:
    return {"kind": "edge", "source": edge["source"], "target": edge["target"],
            "relation": edge.get("relation", ""),
            "label": int(label if label is not None else 1),
            "value": float(edge.get("prob") or 0.0)}


def graph_query_batch(sample: Mapping, node_universe: Sequence[Mapping], *,
                      negative_edges: int = 128, seed: int = 0) -> list[dict]:
    """Build positive and deterministic negative reconstruction queries."""
    graph = sample["graph"]
    nodes = {node["key"]: node for node in graph["nodes"]}
    queries = [_node_query(node, 1) for node in graph["nodes"]]
    for candidate in node_universe:
        if candidate["key"] not in nodes:
            queries.append(_node_query(candidate, 0))
    positives = [_edge_query(edge, 1) for edge in graph["edges"]]
    queries.extend(positives)
    existing = {(edge["source"], edge["target"], edge["relation"])
                for edge in graph["edges"]}
    all_keys = [node["key"] for node in node_universe]
    rng = random.Random(seed + int(sample.get("step", 0)) * 7919)
    if all_keys:
        attempts = 0
        while len(queries) < len(graph["nodes"]) + len(graph["edges"]) + negative_edges \
                and attempts < negative_edges * 20:
            attempts += 1
            source, target = rng.choice(all_keys), rng.choice(all_keys)
            relation = rng.choice(GRAPH_RELATIONS)
            key = (source, target, relation)
            if source == target or key in existing:
                continue
            existing.add(key)
            queries.append({"kind": "edge", "source": source, "target": target,
                            "relation": relation, "label": 0, "value": 0.0})
    return queries


def query_feature(query: Mapping, dimension: int) -> torch.Tensor:
    if query["kind"] == "node":
        value = torch.cat([
            _code(query.get("key"), dimension, "graph-node-key"),
            _code(query.get("type"), dimension, "graph-node-type"),
            _code(query.get("category"), dimension, "graph-node-category"),
            _code(query.get("description"), dimension, "graph-node-description"),
            _numeric([float(query.get("value", 0.0)) / 100.0, 1.0], dimension),
        ])
        return _pad(value, dimension * 5)
    value = torch.cat([
        _code(query.get("source"), dimension, "graph-edge-source"),
        _code(query.get("target"), dimension, "graph-edge-target"),
        _code(query.get("relation"), dimension, "graph-edge-relation"),
        _numeric([float(query.get("value", 0.0)), 1.0], dimension),
    ])
    return _pad(value, dimension * 5)


def event_feature(event: Mapping, dimension: int) -> torch.Tensor:
    return torch.cat([
        _code(event.get("kind"), dimension, "event-kind"),
        _code(event.get("subject"), dimension, "event-subject"),
        _code(event.get("category"), dimension, "event-category"),
        _code(event.get("location"), dimension, "event-location"),
        _code(event.get("relation"), dimension, "event-relation"),
        _numeric([float(event.get("time", 0.0)) / 100.0,
                  float(event.get("exhaustive", 0.0)),
                  float(event.get("reliability", 1.0)), 1.0], dimension),
    ])


def _project_features(values: Iterable[torch.Tensor], projection: nn.Module, device):
    values = list(values)
    if not values:
        # All projections in this module are small Sequential stacks, so their
        # input size is not exposed as ``in_features``.  The writer always
        # supplies at least one explicit control/event token for empty input.
        raise ValueError("cannot project an empty record set")
    return projection(torch.stack(values).to(device).float()).unsqueeze(0)


class GraphMemoryTeacher(nn.Module):
    """Recursive fixed-capacity graph-memory writer.

    The memory has no entity-assigned slots.  It is updated only from the
    public observation delta and the initial public layout.  Its decoder is
    kept separate so graph reconstruction is the training contract.
    """

    def __init__(self, slots: int = 32, latent_dim: int = 256,
                 input_code_dim: int = 32, width: int = 256, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.slots, self.latent_dim, self.input_code_dim = slots, latent_dim, input_code_dim
        self.width = width
        record_input_dim = input_code_dim * 5
        event_input_dim = input_code_dim * 6
        self.record_projection = nn.Sequential(nn.Linear(record_input_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.event_projection = nn.Sequential(nn.Linear(event_input_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.memory_init = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.gate = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, latent_dim)
        self.input_back = nn.Linear(latent_dim, width)

    def _records(self, records, projection, device):
        features = [query_feature(x, self.input_code_dim) if x.get("kind") in ("node", "edge")
                    else event_feature(x, self.input_code_dim) for x in records]
        expected = self.input_code_dim * (5 if projection is self.record_projection else 6)
        features = [_pad(value, expected) for value in features]
        return _project_features(features, projection, device)

    def initialize(self, context: Mapping, device=None):
        device = device or self.memory_init.device
        records = context_records(context)
        values = self._records(records, self.record_projection, device)
        memory = self.memory_init.unsqueeze(0).expand(1, -1, -1)
        read, _ = self.read(memory, values, values, need_weights=False)
        return self.norm(memory + read)

    def update(self, memory: torch.Tensor, observation: Mapping | Sequence[Mapping], *, time=None):
        if memory.ndim != 3 or memory.shape[1:] != (self.slots, self.width):
            raise ValueError("GraphMemoryTeacher.update expects writer memory [B, slots, width]")
        if isinstance(observation, Mapping):
            records = observation_records(observation if "observation" in observation
                                          else {"observation": observation})
        else:
            records = list(observation)
        if not records:
            records = [{"kind": "control", "time": float(time or 0.0)}]
        device = memory.device
        values = self._records(list(records), self.event_projection, device)
        queries, _ = self.read(memory, values, values, need_weights=False)
        candidate, _ = self.self_attention(queries, queries, queries, need_weights=False)
        update = torch.sigmoid(self.gate(torch.cat([memory, candidate], dim=-1)))
        return self.norm((1.0 - update) * memory + update * candidate)

    def latent(self, writer_memory: torch.Tensor) -> torch.Tensor:
        return self.output(self.norm(writer_memory))

    def forward(self, context: Mapping, observations: Sequence[Mapping]):
        memory = self.initialize(context)
        latents = []
        for observation in observations:
            memory = self.update(memory, observation)
            latents.append(self.latent(memory))
        return torch.cat(latents, dim=0), memory


class GraphMemoryDecoder(nn.Module):
    """Memory-only graph record decoder."""

    def __init__(self, latent_dim: int = 256, input_code_dim: int = 32,
                 width: int = 256, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.input_code_dim, self.width = input_code_dim, width
        self.memory = nn.Linear(latent_dim, width)
        self.query = nn.Sequential(nn.Linear(input_code_dim * 5, width), nn.GELU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))

    def logits(self, latent: torch.Tensor, queries: Sequence[Mapping]):
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        device = latent.device
        features = torch.stack([query_feature(query, self.input_code_dim) for query in queries]).to(device)
        q = self.query(features).unsqueeze(0).expand(latent.shape[0], -1, -1)
        values = self.memory(latent)
        read, _ = self.attention(q, values, values, need_weights=False)
        return self.head(read)


def reconstruction_loss(decoder: GraphMemoryDecoder, latent: torch.Tensor,
                        queries: Sequence[Mapping], value_weight: float = 0.05):
    if not queries:
        raise ValueError("graph reconstruction query set is empty")
    logits = decoder.logits(latent, queries)[0]
    labels = torch.tensor([float(query["label"]) for query in queries], device=logits.device)
    positive = labels.sum().clamp_min(1.0)
    negative = (labels.numel() - labels.sum()).clamp_min(1.0)
    pos_weight = (negative / positive).clamp(1.0, 20.0)
    presence = F.binary_cross_entropy_with_logits(logits[:, 0], labels, pos_weight=pos_weight)
    targets = torch.tensor([float(query.get("value", 0.0)) for query in queries], device=logits.device)
    value = F.smooth_l1_loss(torch.sigmoid(logits[:, 1]), targets.clamp(0.0, 1.0), reduction="none")
    value = (value * labels).sum() / labels.sum().clamp_min(1.0)
    return presence + value_weight * value, {"presence": float(presence.detach()),
                                             "value": float(value.detach())}


@torch.no_grad()
def reconstruction_metrics(decoder: GraphMemoryDecoder, latent: torch.Tensor,
                            queries: Sequence[Mapping]):
    logits = decoder.logits(latent, queries)[0]
    labels = torch.tensor([int(query["label"]) for query in queries], device=logits.device)
    predictions = (logits[:, 0].sigmoid() >= 0.5).long()
    tp = ((predictions == 1) & (labels == 1)).sum().item()
    fp = ((predictions == 1) & (labels == 0)).sum().item()
    fn = ((predictions == 0) & (labels == 1)).sum().item()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"f1": float(f1), "precision": float(precision), "recall": float(recall),
            "rows": int(labels.numel())}
