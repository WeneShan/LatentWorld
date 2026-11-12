"""Snapshot compressor for the graph memory maintained by the SGM Agent.

This module is deliberately separate from the first recursive graph-memory
prototype.  A snapshot compressor answers one question first:

    Can a fixed-capacity latent preserve an SGM Agent graph snapshot?

The online transition is a later Flow Matching problem.  Keeping the two
contracts separate prevents a failed recurrent update from being mistaken for
an information-capacity or decoder failure.
"""
from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "sgm_agent_graph_snapshot_teacher_v2"
ATTR_DIM = 8


def stable_code(value: object, dimension: int, salt: str) -> torch.Tensor:
    """Return a deterministic, public-identity feature.

    The code is not a label and does not contain simulator object ids.  It is
    shared by the record encoder and the fact decoder so that the latter can
    ask for an arbitrary graph fact without receiving its answer.
    """
    text = "" if value is None else str(value)
    raw = hashlib.shake_256((salt + ":" + text).encode()).digest(dimension)
    return torch.tensor([2.0 * (byte & 1) - 1.0 for byte in raw], dtype=torch.float32)


def _numeric(values: Sequence[float], size: int) -> torch.Tensor:
    out = torch.zeros(size, dtype=torch.float32)
    if values:
        out[: min(size, len(values))] = torch.tensor(list(values)[:size], dtype=torch.float32)
    return out


def _safe(value, default=0.0):
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


def _norm_stat(value, scale: float):
    value = _safe(value, -1.0)
    if value < 0:
        return 0.0, 0.0
    return min(value / scale, 1.0), 1.0


def node_attributes(node: Mapping) -> tuple[list[float], list[float]]:
    """Normalized node statistics and a mask for fields present in the graph."""
    values, mask = [], []
    for field, scale in (
        ("time_since_observed", 100.0),
        ("times_observed", 10.0),
        ("time_since_state_change", 100.0),
        ("times_state_changed", 10.0),
    ):
        value, present = _norm_stat(node.get(field, -1), scale)
        values.append(value); mask.append(present)
    return values + [0.0] * 4, mask + [0.0] * 4


def edge_attributes(edge: Mapping) -> tuple[list[float], list[float]]:
    values, mask = [], []
    probability = edge.get("prob")
    if probability is None:
        values.append(0.0); mask.append(0.0)
    else:
        values.append(max(0.0, min(1.0, _safe(probability))))
        mask.append(1.0)
    for field, scale in (
        ("time_since_observed", 100.0),
        ("times_observed", 10.0),
        ("times_state_true", 10.0),
        ("times_state_changed", 10.0),
    ):
        value, present = _norm_stat(edge.get(field, -1), scale)
        values.append(value); mask.append(present)
    for field in ("currently_true", "last_observed_state"):
        values.append(float(bool(edge.get(field, False))))
        mask.append(1.0 if field in edge else 0.0)
    value, present = _norm_stat(edge.get("time_since_state_change", -1), 100.0)
    values.append(value); mask.append(present)
    return values[:ATTR_DIM], mask[:ATTR_DIM]


def graph_records(snapshot: Mapping) -> list[dict]:
    """Return graph records without exposing answers through query fields."""
    graph = snapshot.get("graph", snapshot)
    records = []
    for node in graph.get("nodes", []):
        values, mask = node_attributes(node)
        records.append({
            "kind": "node",
            "key": node.get("key", ""),
            "type": node.get("type", ""),
            "category": node.get("category", ""),
            "description": node.get("description", ""),
            "attributes": values,
            "attribute_mask": mask,
            "label": 1,
        })
    for edge in graph.get("edges", []):
        values, mask = edge_attributes(edge)
        records.append({
            "kind": "edge",
            "source": edge.get("source", ""),
            "target": edge.get("target", ""),
            "relation": edge.get("relation", ""),
            "attributes": values,
            "attribute_mask": mask,
            "label": 1,
        })
    return records


def fact_key(fact: Mapping) -> tuple:
    if fact["kind"] == "node":
        return ("node", fact.get("key", ""))
    return ("edge", fact.get("source", ""), fact.get("target", ""), fact.get("relation", ""))


def fact_query(fact: Mapping, *, label: int = 1, attributes=None, attribute_mask=None) -> dict:
    """Create a query containing identity only; targets stay in separate fields."""
    query = {"kind": fact["kind"], "label": int(label)}
    if fact["kind"] == "node":
        for field in ("key", "type", "category", "description"):
            query[field] = fact.get(field, "")
    else:
        for field in ("source", "target", "relation"):
            query[field] = fact.get(field, "")
    query["attributes"] = list(attributes or [0.0] * ATTR_DIM)
    query["attribute_mask"] = list(attribute_mask or [0.0] * ATTR_DIM)
    return query


def _query_feature(query: Mapping, code_dim: int) -> torch.Tensor:
    if query["kind"] == "node":
        codes = [
            stable_code("node", code_dim, "fact-kind"),
            stable_code(query.get("key"), code_dim, "fact-node-key"),
            stable_code(query.get("type"), code_dim, "fact-node-type"),
            stable_code(query.get("category"), code_dim, "fact-node-category"),
            stable_code(query.get("description"), code_dim, "fact-node-description"),
        ]
    else:
        codes = [
            stable_code("edge", code_dim, "fact-kind"),
            stable_code(query.get("source"), code_dim, "fact-edge-source"),
            stable_code(query.get("target"), code_dim, "fact-edge-target"),
            stable_code(query.get("relation"), code_dim, "fact-edge-relation"),
            stable_code("edge", code_dim, "fact-edge-type"),
        ]
    return torch.cat(codes + [_numeric([0.0] * 8, 8)])


def _record_feature(record: Mapping, code_dim: int) -> torch.Tensor:
    if record["kind"] == "node":
        codes = [
            stable_code("node", code_dim, "record-kind"),
            stable_code(record.get("key"), code_dim, "record-node-key"),
            stable_code(record.get("type"), code_dim, "record-node-type"),
            stable_code(record.get("category"), code_dim, "record-node-category"),
            stable_code(record.get("description"), code_dim, "record-node-description"),
        ]
    else:
        codes = [
            stable_code("edge", code_dim, "record-kind"),
            stable_code(record.get("source"), code_dim, "record-edge-source"),
            stable_code(record.get("target"), code_dim, "record-edge-target"),
            stable_code(record.get("relation"), code_dim, "record-edge-relation"),
            stable_code("edge", code_dim, "record-edge-type"),
        ]
    values = list(record.get("attributes", [0.0] * ATTR_DIM))
    mask = list(record.get("attribute_mask", [0.0] * ATTR_DIM))
    return torch.cat(codes + [_numeric(values, ATTR_DIM), _numeric(mask, ATTR_DIM)])


def snapshot_query_batch(snapshot: Mapping, node_universe: Sequence[Mapping], *,
                         negative_edges: int = 64, negative_nodes: int = 64,
                         seed: int = 0) -> list[dict]:
    """Build a balanced graph fact set with deterministic hard negatives."""
    graph = snapshot.get("graph", snapshot)
    records = graph_records(snapshot)
    positives = {fact_key(record): record for record in records}
    queries = [fact_query(record, attributes=record["attributes"],
                          attribute_mask=record["attribute_mask"])
               for record in records]
    rng = random.Random(seed)

    absent_nodes = [node for node in node_universe
                    if ("node", node.get("key", "")) not in positives]
    rng.shuffle(absent_nodes)
    for node in absent_nodes[: min(negative_nodes, len(records) or negative_nodes)]:
        queries.append(fact_query({
            "kind": "node", "key": node.get("key", ""),
            "type": node.get("type", ""), "category": node.get("category", ""),
            "description": node.get("description", ""),
        }, label=0))

    universe = [node.get("key", "") for node in node_universe]
    relations = sorted({edge.get("relation", "") for edge in graph.get("edges", [])} | {
        "under", "ontop", "contains", "in", "connected"
    })
    existing_edges = {(edge.get("source", ""), edge.get("target", ""), edge.get("relation", ""))
                      for edge in graph.get("edges", [])}
    candidates = []
    for edge in graph.get("edges", []):
        # Same endpoints with a wrong relation is a useful hard negative.
        for relation in relations:
            key = (edge.get("source", ""), edge.get("target", ""), relation)
            if key not in existing_edges:
                candidates.append({"kind": "edge", "source": key[0],
                                   "target": key[1], "relation": key[2]})
                break
    attempts = 0
    while len(candidates) < negative_edges and universe and attempts < negative_edges * 30:
        attempts += 1
        key = (rng.choice(universe), rng.choice(universe), rng.choice(relations))
        if key[0] == key[1] or key in existing_edges:
            continue
        existing_edges.add(key)
        candidates.append({"kind": "edge", "source": key[0],
                           "target": key[1], "relation": key[2]})
    queries.extend(fact_query(candidate, label=0) for candidate in candidates[:negative_edges])
    return queries


class GraphSnapshotEncoder(nn.Module):
    """Permutation-invariant graph-to-fixed-slot encoder."""

    def __init__(self, slots: int = 32, latent_dim: int = 512,
                 input_code_dim: int = 64, width: int = 512, heads: int = 8,
                 depth: int = 2):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.slots, self.latent_dim, self.input_code_dim, self.width = slots, latent_dim, input_code_dim, width
        record_dim = input_code_dim * 5 + ATTR_DIM * 2
        self.record_projection = nn.Sequential(
            nn.Linear(record_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.slot_queries = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.slot_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width,
                                           dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.slot_backbone = nn.TransformerEncoder(layer, depth)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))

    def forward(self, snapshot: Mapping, *, device=None, record_dropout: float = 0.0):
        device = device or next(self.parameters()).device
        records = graph_records(snapshot)
        if not records:
            records = [{"kind": "node", "key": "__empty__", "attributes": [0.0] * ATTR_DIM,
                        "attribute_mask": [0.0] * ATTR_DIM}]
        if self.training and record_dropout > 0 and len(records) > 1:
            keep = torch.rand(len(records), device=device) >= record_dropout
            if not keep.any():
                keep[0] = True
            records = [record for record, selected in zip(records, keep.tolist()) if selected]
        values = torch.stack([_record_feature(record, self.input_code_dim) for record in records]).to(device)
        values = self.record_projection(values).unsqueeze(0)
        slots = self.slot_queries.unsqueeze(0).expand(1, -1, -1)
        slots = self.slot_norm(slots + self.cross(slots, values, values, need_weights=False)[0])
        slots = self.slot_backbone(slots)
        return self.output(slots)

    def slot_diversity_loss(self, latent: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(latent, dim=-1)
        gram = normalized @ normalized.transpose(-1, -2)
        eye = torch.eye(self.slots, device=latent.device).unsqueeze(0)
        return (gram - eye).pow(2).mean()


class GraphFactDecoder(nn.Module):
    """Latent-dependent graph fact decoder with no independent query head."""

    def __init__(self, latent_dim: int = 512, input_code_dim: int = 64,
                 width: int = 512, heads: int = 8):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.input_code_dim, self.width = input_code_dim, width
        query_dim = input_code_dim * 5 + 8
        self.query_projection = nn.Sequential(nn.Linear(query_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.latent_projection = nn.Linear(latent_dim, width, bias=False)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        nn.init.zeros_(self.cross.out_proj.bias)
        self.read_norm = nn.LayerNorm(width)
        self.read_projection = nn.Linear(width, width, bias=False)
        self.candidate_projection = nn.Linear(query_dim, width, bias=False)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.attribute_head = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, ATTR_DIM))

    def forward(self, latent: torch.Tensor, queries: Sequence[Mapping]):
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        device = latent.device
        features = torch.stack([_query_feature(query, self.input_code_dim)
                                for query in queries]).to(device)
        query = self.query_projection(features).unsqueeze(0).expand(latent.shape[0], -1, -1)
        values = self.latent_projection(latent)
        read = self.read_norm(self.cross(query, values, values, need_weights=False)[0])
        read_space = F.normalize(self.read_projection(read), dim=-1)
        candidate_space = F.normalize(self.candidate_projection(features).unsqueeze(0), dim=-1)
        scale = self.temperature.clamp(0.05, 20.0)
        logits = (read_space * candidate_space).sum(dim=-1) * scale
        attributes = self.attribute_head(torch.cat([read, candidate_space.expand_as(read)], dim=-1))
        return logits, attributes

    def logits(self, latent: torch.Tensor, queries: Sequence[Mapping]) -> torch.Tensor:
        return self.forward(latent, queries)[0]


def _query_feature(query: Mapping, code_dim: int) -> torch.Tensor:
    return _query_feature_cached(query, code_dim)


def _query_feature_cached(query: Mapping, code_dim: int) -> torch.Tensor:
    if query["kind"] == "node":
        codes = [
            stable_code("node", code_dim, "fact-kind"),
            stable_code(query.get("key"), code_dim, "fact-node-key"),
            stable_code(query.get("type"), code_dim, "fact-node-type"),
            stable_code(query.get("category"), code_dim, "fact-node-category"),
            stable_code(query.get("description"), code_dim, "fact-node-description"),
        ]
    else:
        codes = [
            stable_code("edge", code_dim, "fact-kind"),
            stable_code(query.get("source"), code_dim, "fact-edge-source"),
            stable_code(query.get("target"), code_dim, "fact-edge-target"),
            stable_code(query.get("relation"), code_dim, "fact-edge-relation"),
            stable_code("edge", code_dim, "fact-edge-type"),
        ]
    return torch.cat(codes + [_numeric([0.0] * 8, 8)])


def balanced_fact_loss(decoder: GraphFactDecoder, latent: torch.Tensor,
                       queries: Sequence[Mapping], *, rank_weight: float = 0.5,
                       attribute_weight: float = 0.1):
    if not queries:
        raise ValueError("empty graph fact query set")
    logits, attributes = decoder(latent, queries)
    logits = logits[0]
    labels = torch.tensor([float(query.get("label", 0)) for query in queries], device=logits.device)
    positives = [i for i, label in enumerate(labels.tolist()) if label > 0.5]
    negatives = [i for i, label in enumerate(labels.tolist()) if label <= 0.5]
    if positives and negatives:
        count = min(len(positives), len(negatives))
        selected = positives[:count] + negatives[:count]
        selected_index = torch.tensor(selected, device=logits.device)
        presence = F.binary_cross_entropy_with_logits(logits[selected_index], labels[selected_index])
        positive_scores = logits[torch.tensor(positives[:count], device=logits.device)]
        negative_scores = logits[torch.tensor(negatives[:count], device=logits.device)]
        ranking = F.softplus(negative_scores - positive_scores).mean()
    else:
        presence = F.binary_cross_entropy_with_logits(logits, labels)
        ranking = logits.new_zeros(())
    targets = torch.tensor([query.get("attributes", [0.0] * ATTR_DIM)
                            for query in queries], device=logits.device).unsqueeze(0)
    masks = torch.tensor([query.get("attribute_mask", [0.0] * ATTR_DIM)
                          for query in queries], device=logits.device).unsqueeze(0)
    attr_error = F.smooth_l1_loss(attributes.sigmoid(), targets, reduction="none")
    attr_error = (attr_error * masks * labels[:, None]).sum() / (masks * labels[:, None]).sum().clamp_min(1.0)
    total = presence + rank_weight * ranking + attribute_weight * attr_error
    return total, {"presence": float(presence.detach()), "ranking": float(ranking.detach()),
                   "attributes": float(attr_error.detach())}


def fact_metrics(decoder: GraphFactDecoder, latent: torch.Tensor,
                 queries: Sequence[Mapping], threshold: float = 0.0):
    with torch.no_grad():
        logits = decoder.logits(latent, queries)[0]
        labels = torch.tensor([int(query.get("label", 0)) for query in queries], device=logits.device)
        predictions = (logits >= threshold).long()
        tp = int(((predictions == 1) & (labels == 1)).sum())
        fp = int(((predictions == 1) & (labels == 0)).sum())
        fn = int(((predictions == 0) & (labels == 1)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-8, precision + recall)
        return {"f1": float(f1), "precision": float(precision),
                "recall": float(recall), "positive_rate": float(predictions.float().mean()),
                "logit_std": float(logits.std()), "rows": int(labels.numel())}


def paired_fact_loss(decoder: GraphFactDecoder, latent_a: torch.Tensor,
                     latent_b: torch.Tensor, queries_a: Sequence[Mapping],
                     queries_b: Sequence[Mapping], margin: float = 0.2,
                     limit: int = 64) -> torch.Tensor:
    facts_a = {fact_key(query) for query in queries_a if query.get("label", 0) == 1}
    facts_b = {fact_key(query) for query in queries_b if query.get("label", 0) == 1}
    only_a = [query for query in queries_a if query.get("label", 0) == 1 and fact_key(query) not in facts_b]
    only_b = [query for query in queries_b if query.get("label", 0) == 1 and fact_key(query) not in facts_a]
    pairs = [(latent_a, latent_b, query) for query in only_a[:limit]]
    pairs += [(latent_b, latent_a, query) for query in only_b[:limit]]
    if not pairs:
        return latent_a.new_zeros(())
    losses = []
    for preferred, other, query in pairs:
        preferred_score = decoder.logits(preferred, [query])[0, 0]
        other_score = decoder.logits(other, [query])[0, 0]
        losses.append(F.softplus(margin - preferred_score + other_score))
    return torch.stack(losses).mean()


def snapshot_fact_sets(snapshot: Mapping):
    return {fact_key(record) for record in graph_records(snapshot)}
