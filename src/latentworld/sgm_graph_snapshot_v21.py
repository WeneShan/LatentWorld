"""Binding-preserving supervision for the SGM graph snapshot compressor.

v2 remains importable for historical checkpoints. v2.1 keeps its network shapes
but shares identity codes, separates queries from targets, and supervises every
positive fact. A retained historical edge is a positive even if its last
observed state is false: our target is Agent memory, not simulator truth.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F

from .sgm_graph_snapshot import (
    ATTR_DIM, GraphSnapshotEncoder as LegacyEncoder,
    GraphFactDecoder as LegacyDecoder, node_attributes, edge_attributes,
)

SCHEMA = "sgm_agent_graph_snapshot_teacher_v2_1"
PROTOCOL = "typed-binding-exhaustive-v1"
GROUPS = ("node", "static_edge", "dynamic_edge")
NODE_FIELDS = ("time_since_observed", "times_observed", "time_since_state_change", "times_state_changed")
EDGE_FIELDS = ("prob", "time_since_observed", "times_observed", "times_state_true",
               "times_state_changed", "currently_true", "last_observed_state", "time_since_state_change")
FIELD_SCALES = {"time_since_observed": 100., "time_since_state_change": 100.,
                "times_observed": 10., "times_state_true": 10., "times_state_changed": 10.}


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fact_key(fact: Mapping) -> tuple:
    if fact["kind"] == "node":
        return ("node", fact["key"])
    return ("edge", fact["source"], fact["target"], fact["relation"])


def identity_query(record: Mapping) -> dict:
    fields = ("key", "type", "category", "description") if record["kind"] == "node" else ("source", "target", "relation")
    return {"kind": record["kind"], **{name: record.get(name, "") for name in fields}}


@lru_cache(maxsize=32768)
def _identity_cached(fields: tuple, dimension: int) -> torch.Tensor:
    kind = fields[0]
    namespaces = ("kind", "reference", "node-type", "category", "description") if kind == "node" else ("kind", "reference", "reference", "relation", "edge-type")
    blocks = []
    for namespace, value in zip(namespaces, fields):
        raw = hashlib.shake_256((namespace + ":" + str(value or "")).encode()).digest(dimension)
        blocks.extend(2.0 * (byte & 1) - 1.0 for byte in raw)
    return torch.tensor(blocks, dtype=torch.float32)


def identity_feature(query: Mapping, dimension: int) -> torch.Tensor:
    if query["kind"] == "node":
        fields = ("node", query.get("key", ""), query.get("type", ""), query.get("category", ""), query.get("description", ""))
    else:
        fields = ("edge", query.get("source", ""), query.get("target", ""), query.get("relation", ""), "edge")
    return _identity_cached(fields, dimension)


def query_feature(query: Mapping, dimension: int) -> torch.Tensor:
    return torch.cat((identity_feature(query, dimension), torch.zeros(8)))


def record_feature(record: Mapping, dimension: int) -> torch.Tensor:
    values, mask = node_attributes(record) if record["kind"] == "node" else edge_attributes(record)
    return torch.cat((identity_feature(record, dimension), torch.tensor(values), torch.tensor(mask)))


def graph_records(snapshot: Mapping) -> list[dict]:
    graph = snapshot.get("graph", snapshot)
    return [{**node, "kind": "node"} for node in graph["nodes"]] + [{**edge, "kind": "edge"} for edge in graph["edges"]]


def graph_index(snapshot: Mapping) -> dict:
    records = graph_records(snapshot)
    result = {fact_key(record): record for record in records}
    if len(result) != len(records):
        raise ValueError("duplicate node/edge identities in SGM snapshot")
    nodes = {record["key"] for record in records if record["kind"] == "node"}
    if any(record["source"] not in nodes or record["target"] not in nodes for record in records if record["kind"] == "edge"):
        raise ValueError("edge endpoint missing from snapshot")
    return result


def fact_group(query: Mapping, nodes: Mapping[str, Mapping]) -> str:
    if query["kind"] == "node":
        return "node"
    return "dynamic_edge" if any(nodes[key]["type"] == "object" for key in (query["source"], query["target"])) else "static_edge"


@dataclass
class FactBatch:
    queries: list[dict]
    labels: torch.Tensor
    attributes: torch.Tensor
    attribute_mask: torch.Tensor
    clipped: torch.Tensor
    groups: list[str]
    rank_pairs: list[tuple[int, int]] = field(default_factory=list)
    audit: dict = field(default_factory=dict)


def label_queries(snapshot: Mapping, queries: Sequence[Mapping], node_catalog: Mapping[str, Mapping], *, index=None) -> FactBatch:
    index = graph_index(snapshot) if index is None else index
    identities, labels, values, masks, clipped, groups = [], [], [], [], [], []
    for query in queries:
        query = identity_query(query)
        record = index.get(fact_key(query))
        identities.append(query)
        labels.append(float(record is not None))
        groups.append(fact_group(query, node_catalog))
        if record is None:
            values.append([0.] * ATTR_DIM); masks.append([0.] * ATTR_DIM); clipped.append([0.] * ATTR_DIM)
            continue
        attr, mask = node_attributes(record) if query["kind"] == "node" else edge_attributes(record)
        fields = NODE_FIELDS if query["kind"] == "node" else EDGE_FIELDS
        saturation = [float(record.get(name) is not None and float(record[name]) > FIELD_SCALES.get(name, 1.)) for name in fields]
        values.append(attr); masks.append(mask); clipped.append(saturation + [0.] * (ATTR_DIM - len(saturation)))
    return FactBatch(identities, torch.tensor(labels), torch.tensor(values).reshape(-1, ATTR_DIM),
                     torch.tensor(masks).reshape(-1, ATTR_DIM), torch.tensor(clipped).reshape(-1, ATTR_DIM), groups)


def training_batch(snapshot: Mapping, node_catalog: Mapping[str, Mapping], *,
                   seed: int, negative_nodes: int = 64, negatives_per_edge: int = 2) -> FactBatch:
    """All positives, type-compatible same-relation binding negatives only."""
    rng = random.Random(seed)
    index = graph_index(snapshot)
    nodes = {node["key"]: node for node in snapshot["graph"]["nodes"]}
    combined = {**node_catalog, **nodes}
    by_type = defaultdict(list)
    for key in sorted(nodes):
        by_type[nodes[key]["type"]].append(key)
    positives = [identity_query(index[key]) for key in sorted(index)]
    queries = list(positives)
    query_indices = {fact_key(query): i for i, query in enumerate(queries)}
    rank_pairs = []
    audit = {"edge_anchors": 0, "anchors_without_negative": 0, "requested_edge_negatives": 0,
             "missing_edge_negatives": 0, "negative_relation_counts": {}, "positive_relation_counts": {}}
    # Node negatives have a type actually present in the positive group.
    present_types = set(by_type)
    absent = [key for key, node in sorted(combined.items()) if key not in nodes and node["type"] in present_types]
    rng.shuffle(absent)
    for key in absent[:negative_nodes]:
        query = identity_query({**combined[key], "kind": "node"})
        query_indices[fact_key(query)] = len(queries)
        queries.append(query)
    negative_relations, positive_relations = Counter(), Counter()
    for anchor_i, anchor in enumerate(positives):
        if anchor["kind"] != "edge":
            continue
        audit["edge_anchors"] += 1
        positive_relations[anchor["relation"]] += 1
        pools = []
        for role in ("source", "target"):
            alternatives = []
            for key in by_type[nodes[anchor[role]]["type"]]:
                if key == anchor[role]:
                    continue
                query = {**anchor, role: key}
                if query["source"] != query["target"] and fact_key(query) not in index:
                    alternatives.append(query)
            rng.shuffle(alternatives)
            pools.append(alternatives)
        # Alternate endpoint corruption; do not prefer sorted relation names.
        if rng.random() < .5:
            pools.reverse()
        chosen = []
        while len(chosen) < negatives_per_edge and any(pools):
            for pool in pools:
                if pool and len(chosen) < negatives_per_edge:
                    chosen.append(pool.pop())
        audit["requested_edge_negatives"] += negatives_per_edge
        audit["missing_edge_negatives"] += negatives_per_edge - len(chosen)
        audit["anchors_without_negative"] += int(not chosen)
        for query in chosen:
            key = fact_key(query)
            if key not in query_indices:
                query_indices[key] = len(queries)
                queries.append(query)
                negative_relations[query["relation"]] += 1
            rank_pairs.append((anchor_i, query_indices[key]))
    batch = label_queries(snapshot, queries, combined, index=index)
    batch.rank_pairs = rank_pairs
    audit["positive_relation_counts"] = dict(positive_relations)
    audit["negative_relation_counts"] = dict(negative_relations)
    audit["groups"] = {g: {"positive": sum(v == g and bool(y) for v, y in zip(batch.groups, batch.labels)),
                            "negative": sum(v == g and not bool(y) for v, y in zip(batch.groups, batch.labels))} for g in GROUPS}
    batch.audit = audit
    return batch


def make_swap(snapshot: Mapping, *, seed: int) -> dict | None:
    """Swap two dynamic bindings without altering node/edge/degree counts."""
    index = graph_index(snapshot)
    nodes = {node["key"]: node for node in snapshot["graph"]["nodes"]}
    edges = snapshot["graph"]["edges"]
    candidates = [i for i, edge in enumerate(edges) if fact_group({**edge, "kind": "edge"}, nodes) == "dynamic_edge"]
    rng = random.Random(seed); rng.shuffle(candidates)
    for offset, i in enumerate(candidates):
        a = edges[i]
        for j in candidates[offset + 1:]:
            b = edges[j]
            if a["relation"] != b["relation"] or a["source"] == b["source"] or a["target"] == b["target"]:
                continue
            if any(nodes[a[role]]["type"] != nodes[b[role]]["type"] for role in ("source", "target")):
                continue
            new_a, new_b = {**a, "target": b["target"]}, {**b, "target": a["target"]}
            if any(e["source"] == e["target"] or fact_key({**e, "kind": "edge"}) in index for e in (new_a, new_b)):
                continue
            graph = copy.deepcopy(snapshot["graph"])
            graph["edges"][i], graph["edges"][j] = new_a, new_b
            changed = sorted(fact_key({**edge, "kind": "edge"}) for edge in (a, b, new_a, new_b))
            return {**snapshot, "graph": graph, "augmentation": {"kind": "binding_swap", "seed": seed,
                    "changed_keys": changed, "eligible_for_flow_target": False}}
    return None


@dataclass
class FactPair:
    queries: list[dict]
    labels: torch.Tensor  # [2, Q], each query has opposite labels
    kind: str


def pair_queries(a: Mapping, b: Mapping, *, seed=0, limit=64, kind="real") -> FactPair:
    ia, ib = graph_index(a), graph_index(b)
    changed = sorted(set(ia) ^ set(ib))
    rng = random.Random(seed); rng.shuffle(changed)
    if kind == "binding_swap":
        # All four changed bindings must be checked, never truncate to one side.
        selected = changed
    else:
        selected = changed[:limit]
    queries = [identity_query(ia[key] if key in ia else ib[key]) for key in selected]
    labels = torch.tensor([[float(key in ia) for key in selected], [float(key in ib) for key in selected]])
    return FactPair(queries, labels, kind)


class GraphSnapshotEncoder(LegacyEncoder):
    """Same v2 parameters/shape, with shared identity encoding and full input."""

    def forward(self, snapshot: Mapping, *, device=None, record_dropout=0.):
        if record_dropout != 0.:
            raise ValueError("v2.1 reconstructs complete snapshots; record dropout must be zero")
        device = device or self.slot_queries.device
        records = graph_records(snapshot)
        if not records:
            records = [{"kind": "node", "key": "__empty__"}]
        features = torch.stack([record_feature(record, self.input_code_dim) for record in records]).to(device)
        values = self.record_projection(features).unsqueeze(0)
        slots = self.slot_queries.unsqueeze(0)
        slots = self.slot_norm(slots + self.cross(slots, values, values, need_weights=False)[0])
        return self.output(self.slot_backbone(slots))


class GraphFactDecoder(LegacyDecoder):
    def forward(self, latent: torch.Tensor, queries: Sequence[Mapping]):
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        if not queries:
            return latent.new_empty((latent.shape[0], 0)), latent.new_empty((latent.shape[0], 0, ATTR_DIM))
        features = torch.stack([query_feature(query, self.input_code_dim) for query in queries]).to(latent.device)
        query = self.query_projection(features).unsqueeze(0).expand(latent.shape[0], -1, -1)
        values = self.latent_projection(latent)
        read = self.read_norm(self.cross(query, values, values, need_weights=False)[0])
        read_space = F.normalize(self.read_projection(read), dim=-1)
        candidate_space = F.normalize(self.candidate_projection(features).unsqueeze(0), dim=-1)
        logits = (read_space * candidate_space).sum(-1) * self.temperature.clamp(.05, 20.)
        attributes = self.attribute_head(torch.cat((read, candidate_space.expand_as(read)), dim=-1))
        return logits, attributes


def grouped_fact_loss(logits: torch.Tensor, attribute_logits: torch.Tensor, batch: FactBatch, *, rank_weight=.5, attribute_weight=.1):
    """Class balanced within each group, group balanced, no positive truncation."""
    if logits.ndim != 1 or len(logits) != len(batch.queries):
        raise ValueError("expected one logit for every query")
    labels = batch.labels.to(logits.device)
    details, presence_losses, rank_losses = {}, [], []
    for group in GROUPS:
        members = torch.tensor([g == group for g in batch.groups], device=logits.device, dtype=torch.bool)
        p, n = members & (labels == 1), members & (labels == 0)
        losses = []
        if p.any(): losses.append(F.softplus(-logits[p]).mean())
        if n.any(): losses.append(F.softplus(logits[n]).mean())
        if losses:
            group_loss = torch.stack(losses).mean()
            presence_losses.append(group_loss)
            details[group + "_presence"] = float(group_loss.detach())
        pairs = [(i, j) for i, j in batch.rank_pairs if batch.groups[i] == group]
        if pairs:
            pair_idx = torch.tensor(pairs, device=logits.device)
            rank_losses.append(F.softplus(logits[pair_idx[:, 1]] - logits[pair_idx[:, 0]]).mean())
        details[group + "_positive"] = int(p.sum())
        details[group + "_negative"] = int(n.sum())
    zero = logits.sum() * 0.
    presence = torch.stack(presence_losses).mean() if presence_losses else zero
    ranking = torch.stack(rank_losses).mean() if rank_losses else zero
    targets = batch.attributes.to(logits.device)
    mask = batch.attribute_mask.to(logits.device) * labels[:, None]
    errors = F.smooth_l1_loss(attribute_logits.sigmoid(), targets, reduction="none")
    attribute_losses = []
    for kind in ("node", "edge"):
        kind_mask = torch.tensor([q["kind"] == kind for q in batch.queries], device=logits.device, dtype=torch.bool)
        for column in range(ATTR_DIM):
            active = kind_mask & mask[:, column].bool()
            if active.any(): attribute_losses.append(errors[active, column].mean())
    attributes = torch.stack(attribute_losses).mean() if attribute_losses else zero
    details.update(presence=float(presence.detach()), ranking=float(ranking.detach()), attributes=float(attributes.detach()))
    return presence + rank_weight * ranking + attribute_weight * attributes, details


def paired_loss(logits: torch.Tensor, pair: FactPair, *, margin=.2):
    if not pair.queries:
        return logits.sum() * 0.
    labels = pair.labels.to(logits.device)
    classification = F.binary_cross_entropy_with_logits(logits, labels)
    signed_difference = (labels[0] * 2 - 1) * (logits[0] - logits[1])
    return classification + F.softplus(margin - signed_difference).mean()


def paired_metrics(logits: torch.Tensor, pair: FactPair) -> dict:
    if not pair.queries:
        return {"queries": 0, "both_correct": None, "all_correct": None, "direction_correct": None, "margin": None}
    labels = pair.labels.to(logits.device).bool()
    # At exactly zero neither class has positive evidence; do not count a tie.
    correct = torch.where(labels, logits > 0, logits < 0)
    both = correct.all(dim=0)
    margin = (pair.labels[0].to(logits.device) * 2 - 1) * (logits[0] - logits[1])
    return {"queries": len(pair.queries), "both_correct": float(both.float().mean()),
            "all_correct": bool(both.all()), "direction_correct": float((margin > 0).float().mean()),
            "margin": float(margin.mean())}
