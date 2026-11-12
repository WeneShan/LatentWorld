#!/usr/bin/env python
"""Train/extract an SGM HEAT teacher on privileged full-state graphs.

This file is intentionally executed with ``$SGM_PYTHON`` (the pinned SGM
environment).  The simulator data itself is the same LatentWorld/SGM
trajectory dataset; only the graph construction differs from deployment:
training graphs contain the complete labelled object placement.  Object IDs
are used only as in-process graph keys and are never written to artifacts.

Examples
--------
``python scripts/sgm_full_state_teacher.py train --dataset ... --output ...``
``python scripts/sgm_full_state_teacher.py extract --dataset ... --output ... --checkpoint ...``
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

# Importing the SGM package before latentworld is important when this script is
# launched with the SGM virtual environment.
ROOT = Path(__file__).resolve().parents[1]
SGM = ROOT / "vendor" / "sgm"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SGM))
os.chdir(SGM)

import torch
from torch import nn

from latentworld.common import digest, read_json, write_json
from latentworld.sgm_teacher import ARTIFACT_SCHEMA
from latentworld.predictive_adapter import SCHEMA as RECURSIVE_ARTIFACT_SCHEMA
from memsearch.dataset import graph_to_pyg, make_featurizers
from memsearch.graphs import EdgeType, Graph, NodeType, SGMEdge, SGMNode
from memsearch.models import HEAT, make_model
from torch_geometric.utils import add_self_loops


def _sgm_cfg():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(SGM / "configs"), version_base=None):
        return compose(config_name="config", overrides=["experiment=example", "model=heat",
                                                         "task.eps_per_scene=100"])


def _iter_scenes(dataset: Path, split: str, limit: int | None):
    manifest = read_json(dataset / "manifest.json")
    entries = manifest["splits"][split]
    if limit is not None:
        entries = entries[:limit]
    for entry in entries:
        prefix = dataset / entry["prefix"]
        yield entry, read_json(str(prefix) + ".public.json.gz"), read_json(str(prefix) + ".labels.json.gz")


def _node_from_public(record, *, uid):
    node = SGMNode(record["label"], NodeType(record["type"]), record.get("category"),
                   unique_id=uid, description=record.get("description", record["label"]))
    node.time_since_observed = 0
    node.time_since_state_change = 0
    node.times_observed = 1
    return node


def full_state_graph(context: dict, world: dict) -> tuple[Graph, list[dict]]:
    """Build an HEAT-compatible full-state graph and query metadata.

    The graph has all public hierarchy edges and, for each object, one
    candidate edge to every furniture location.  Candidate edges are marked
    ``is_query_edge`` and have ``currently_true`` set from the simulator
    labels.  The simulator's object_id is an internal key only.
    """
    nodes: dict[str, SGMNode] = {}
    graph = Graph([])
    for record in context["nodes"]:
        uid = str(record["id"])
        node = _node_from_public(record, uid=uid)
        nodes[uid] = node
        graph.add_node(node)

    # Public context edges are already canonical and contain no object IDs.
    for record in context["edges"]:
        source, target = nodes[record["source"]], nodes[record["target"]]
        edge = SGMEdge(source, target, EdgeType(record["relation"]), prob=1.0)
        edge.currently_true = True
        edge.last_observed_state = True
        edge.times_observed = 1
        edge.times_state_true = 1

    furniture = [node for node in nodes.values() if node.type == NodeType.FURNITURE]
    objects = []
    seen_uids = set()
    for location, values in sorted(world.items()):
        if location not in nodes or nodes[location].type != NodeType.FURNITURE:
            raise ValueError("full-state world references unknown furniture: " + str(location))
        for occurrence, value in enumerate(values):
            private_uid = str(value["object_id"])
            if private_uid in seen_uids:
                raise ValueError("duplicate object_id in full state")
            seen_uids.add(private_uid)
            # The private key is deliberately not stored in the exported
            # metadata.  It only lets us attach all candidate edges locally.
            obj = _node_from_public({"label": value["label"], "type": "object",
                                     "category": value["category"],
                                     "description": value["description"]}, uid=private_uid)
            graph.add_node(obj)
            objects.append((obj, location, value))

    query_specs = []
    for obj, true_location, value in objects:
        relation = EdgeType(value["relation"])
        spec = {"subject": value["description"], "category": value["category"],
                "candidate_refs": [node.unique_id for node in furniture],
                "labels": [], "object_node_index": graph.nodes.index(obj)}
        for target in furniture:
            edge = SGMEdge(target, obj, relation, prob=0.5)
            edge.is_query_edge = True
            edge.currently_true = target.unique_id == true_location
            edge.last_observed_state = edge.currently_true
            edge.times_observed = 1
            edge.times_state_true = int(edge.currently_true)
            spec["labels"].append(int(edge.currently_true))
        query_specs.append(spec)
    return graph, query_specs


def _to_pyg(graph, node_features, edge_features):
    return graph_to_pyg(graph, node_features, edge_features, using_networkx=True,
                        heterogenous=False, include_labels=True, reverse_edges=True,
                        add_mapping=False)


def _query_edges(data):
    indices = torch.nonzero(data.should_sample_for_loss > 0.5, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError("full-state graph has no query edges")
    return indices


def _model_inputs(data, device):
    """Return padded candidate lists grouped by object, as SGM's trainer does."""
    indices = _query_edges(data)
    source = data.edge_index[0, indices].tolist()
    groups = {}
    for position, node_index in enumerate(source):
        groups.setdefault(int(node_index), []).append(position)
    ordered = [position for node in sorted(groups) for position in groups[node]]
    ordered_indices = indices[torch.as_tensor(ordered, dtype=torch.long)]
    grouped_positions = [groups[node] for node in sorted(groups)]
    max_len = max(len(group) for group in grouped_positions)
    batch = len(grouped_positions)
    edges = torch.zeros(batch, max_len, 2, dtype=torch.long, device=device)
    features = torch.zeros(batch, max_len, data.edge_attr.shape[-1], dtype=torch.float32, device=device)
    labels = torch.zeros(batch, max_len, dtype=torch.float32, device=device)
    mask = torch.zeros(batch, max_len, dtype=torch.bool, device=device)
    for row, positions in enumerate(grouped_positions):
        local = torch.as_tensor(positions, dtype=torch.long)
        graph_indices = indices[local]
        length = len(positions)
        edges[row, :length] = data.edge_index[:, graph_indices].t().to(device)
        features[row, :length] = data.edge_attr[graph_indices].to(device)
        labels[row, :length] = data.y[graph_indices].float().to(device)
        mask[row, :length] = True
    return ordered_indices, edges, features, labels, mask


def _fresh_data(data, device):
    # HEAT.extract_type_lists strips type features and mutates the Data object.
    return data.clone().to(device)


def _state_graph(public, labels, step):
    return full_state_graph(public["context"], labels["steps"][step]["world"])


def _state_data(public, labels, step, node_features, edge_features):
    graph, specs = _state_graph(public, labels, step)
    return _to_pyg(graph, node_features, edge_features), graph, specs


def _build_model(cfg, node_features, edge_features, device):
    model = make_model(cfg.model, node_features, edge_features, load_model=False)
    return model.to(device)


def _rows(dataset, split, limit_scenes, limit_steps, node_features, edge_features):
    for entry, public, labels in _iter_scenes(dataset, split, limit_scenes):
        steps = len(public["steps"])
        for step in range(min(steps, limit_steps or steps)):
            yield entry, public, labels, step, *_state_data(public, labels, step, node_features, edge_features)


def train(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = _sgm_cfg()
    cfg.model.embed_text_with_transformer = bool(args.transformer_text)
    cfg.model.add_self_loops = True
    node_features, edge_features = make_featurizers(cfg.model, True, 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("HEAT training must run in the pinned SGM GPU environment")
    model = _build_model(cfg, node_features, edge_features, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCELoss()
    records = []
    for epoch in range(args.epochs):
        total, correct, count = 0.0, 0, 0
        for entry, public, labels, step, data, _graph, _specs in _rows(
                Path(args.dataset), "train", args.limit_scenes, args.limit_steps,
                node_features, edge_features):
            _, edges, features, targets, mask = _model_inputs(data, device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(_fresh_data(data, device), edges, features).reshape(-1)
            target_flat, mask_flat = targets.reshape(-1), mask.reshape(-1)
            loss = criterion(predictions[mask_flat].clamp(1e-5, 1 - 1e-5), target_flat[mask_flat])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += float(loss.detach())
            # Report per-object candidate ranking, matching SGM's decision
            # interface rather than treating padded candidates as negatives.
            row_hits = []
            for row in range(mask.shape[0]):
                length = int(mask[row].sum())
                row_hits.append(int(predictions.reshape(mask.shape)[row, :length].argmax().item() ==
                                    targets[row, :length].argmax().item()))
            correct += int(sum(row_hits) == len(row_hits))
            count += 1
        row = {"epoch": epoch + 1, "loss": total / max(count, 1),
               "top1": correct / max(count, 1), "graphs": count}
        records.append(row)
        print(json.dumps(row), flush=True)
        # Keep an epoch checkpoint so a later extraction or scheduler failure
        # cannot discard hours of completed HEAT training.
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config": dict(model_type="heat", node_features=cfg.model.node_features,
                                    edge_features=cfg.model.edge_features, node_dim=cfg.model.node_embedding_dim,
                                    edge_dim=cfg.model.edge_embedding_dim, hidden=cfg.model.node_mlp_hidden_layers,
                                    heat_text_transformer=bool(args.transformer_text)),
                    "dataset_hash": digest(read_json(Path(args.dataset) / "manifest.json")),
                    "epoch": epoch + 1, "test_accessed": False},
                   output_dir / ("heat_epoch_%03d.pt" % (epoch + 1)))
    checkpoint = output_dir / "heat.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": dict(model_type="heat", node_features=cfg.model.node_features,
                                edge_features=cfg.model.edge_features, node_dim=cfg.model.node_embedding_dim,
                                edge_dim=cfg.model.edge_embedding_dim, hidden=cfg.model.node_mlp_hidden_layers,
                                heat_text_transformer=bool(args.transformer_text)),
                "dataset_hash": digest(read_json(Path(args.dataset) / "manifest.json")),
                "test_accessed": False}, checkpoint)
    write_json(output_dir / "training.json", {"epochs": records, "checkpoint": str(checkpoint),
                                          "test_accessed": False})


def _extract_hidden(model, data, device):
    indices, edges, features, _labels, _mask = _model_inputs(data, device)
    work = _fresh_data(data, device)
    # Match HEAT.forward exactly.  The upstream forward path adds loops before
    # extracting type lists; omitting them here would make the exported target
    # come from a different graph than the frozen teacher scores.
    if getattr(model, "add_self_loops", False):
        work.edge_index, work.edge_attr = add_self_loops(work.edge_index, work.edge_attr)
    query_features = features
    node_types, edge_types, stripped = HEAT.extract_type_lists(work, query_features)
    node_hidden = model.embed_nodes(work, node_types, edge_types)
    edge_hidden = model.embed_edges(stripped)
    fused = model.fuse_features(node_hidden, edge_hidden, edges)
    scores = model.classify_edges(fused)
    mask = _mask
    return (node_hidden.detach().cpu().half(), edge_hidden[mask].detach().cpu().half(),
            edges[mask].detach().cpu(), scores[mask].detach().cpu())


def _meta(graph):
    # Keep graph ordering identical to graph_to_pyg/networkx conversion.
    result = []
    for index, node in enumerate(graph.nodes):
        record = {"index": index, "type": node.type.value, "label": node.label,
                  "category": node.category, "description": node.description}
        if node.type == NodeType.FURNITURE:
            record["reference"] = node.unique_id
        result.append(record)
    return result


def _queries_from_hidden(graph, specs, query_edges, scores):
    # With reverse_edges=True, every query edge is object -> furniture.
    grouped = {}
    for pair, score in zip(query_edges.tolist(), scores.tolist()):
        source, target = pair
        obj = graph.nodes[source]
        location = graph.nodes[target]
        if obj.type != NodeType.OBJECT or location.type != NodeType.FURNITURE:
            continue
        key = obj.unique_id
        grouped.setdefault(key, {"subject": obj.description, "category": obj.category,
                                 "candidate_refs": [], "labels": [], "sgm_scores": []})
        grouped[key]["candidate_refs"].append(location.unique_id)
        edge = next(edge for edge in obj.edges if edge.node1 == location and edge.node2 == obj)
        grouped[key]["labels"].append(int(edge.currently_true))
        grouped[key]["sgm_scores"].append(float(score))
    return list(grouped.values())


def _recursive_queries_from_hidden(graph, query_edges, scores):
    """Aggregate duplicate simulator instances into deployable queries.

    The public query contains a description/category, not a private simulator
    object id.  All matching instances therefore contribute a positive
    candidate location.  HEAT scores are aggregated by maximum candidate
    score, preserving a useful soft teacher target without making the private
    instance identity part of the artifact.
    """
    grouped = {}
    furniture = [node for node in graph.nodes if node.type == NodeType.FURNITURE]
    furniture_refs = [node.unique_id for node in furniture]
    for pair, score in zip(query_edges.tolist(), scores.tolist()):
        source, target = pair
        obj = graph.nodes[source]
        location = graph.nodes[target]
        if obj.type != NodeType.OBJECT or location.type != NodeType.FURNITURE:
            continue
        key = (obj.description, obj.category)
        row = grouped.setdefault(key, {
            "subject": obj.description, "category": obj.category,
            "candidate_refs": list(furniture_refs),
            "labels": [0 for _ in furniture_refs],
            "sgm_scores": [0.0 for _ in furniture_refs],
        })
        index = furniture_refs.index(location.unique_id)
        row["labels"][index] = int(row["labels"][index] or
                                   next(edge for edge in obj.edges
                                        if edge.node1 == location and edge.node2 == obj).currently_true)
        row["sgm_scores"][index] = max(float(row["sgm_scores"][index]), float(score))
    return list(grouped.values())


def _event_meta(graph, query_edges):
    result = []
    for source, target in query_edges.tolist():
        obj = graph.nodes[source]
        location = graph.nodes[target]
        relation = next((edge.type.value for edge in obj.edges
                         if edge.node1 == location and edge.node2 == obj), "unknown")
        result.append({"subject": obj.description, "category": obj.category,
                       "location_ref": location.unique_id, "relation": relation})
    return result


def extract(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = _sgm_cfg()
    cfg.model.embed_text_with_transformer = bool(checkpoint.get("config", {}).get("heat_text_transformer", False))
    node_features, edge_features = make_featurizers(cfg.model, True, 100)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("HEAT extraction must run in the pinned SGM GPU environment")
    model = _build_model(cfg, node_features, edge_features, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    manifest = read_json(Path(args.dataset) / "manifest.json")
    for split in args.splits:
        scene_out = output / split
        scene_out.mkdir(parents=True, exist_ok=True)
        for entry, public, labels in _iter_scenes(Path(args.dataset), split, args.limit_scenes):
            samples = []
            for step in range(min(len(public["steps"]), args.limit_steps or len(public["steps"]))):
                data, graph, specs = _state_data(public, labels, step, node_features, edge_features)
                with torch.no_grad():
                    node_hidden, edge_hidden, query_edges, scores = _extract_hidden(model, data, device)
                if args.schema == "v2":
                    sample = {"schema": RECURSIVE_ARTIFACT_SCHEMA, "split": split,
                              "scene": int(public["seed"]), "step": step + 1,
                              "event_embeddings": edge_hidden,
                              "event_meta": _event_meta(graph, query_edges),
                              "static_embeddings": node_hidden,
                              "static_meta": _meta(graph),
                              "queries": _recursive_queries_from_hidden(graph, query_edges, scores),
                              "dataset_hash": digest(manifest),
                              "heat_checkpoint_hash": _file_hash(args.checkpoint),
                              "test_accessed": False}
                else:
                    sample = {"schema": ARTIFACT_SCHEMA, "split": split, "scene": int(public["seed"]),
                              "step": step + 1, "node_embeddings": node_hidden, "edge_embeddings": edge_hidden,
                              "node_meta": _meta(graph),
                              "queries": _queries_from_hidden(graph, specs, query_edges, scores),
                              "dataset_hash": digest(manifest), "heat_checkpoint_hash": _file_hash(args.checkpoint),
                              "test_accessed": False}
                samples.append(sample)
            torch.save(samples, scene_out / (Path(entry["prefix"]).name + ".pt"))
            print("EXTRACT", split, entry["prefix"], len(samples), flush=True)
    schema = RECURSIVE_ARTIFACT_SCHEMA if args.schema == "v2" else ARTIFACT_SCHEMA
    write_json(output / "manifest.json", {"schema": schema, "dataset_hash": digest(manifest),
                                           "heat_checkpoint_hash": _file_hash(args.checkpoint),
                                           "splits": list(args.splits), "test_accessed": False})


def _file_hash(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", required=True)
    common.add_argument("--limit-scenes", type=int)
    common.add_argument("--limit-steps", type=int)
    common.add_argument("--transformer-text", action="store_true")
    train_parser = sub.add_parser("train", parents=[common])
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--epochs", type=int, default=2)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--grad-clip", type=float, default=1.0)
    extract_parser = sub.add_parser("extract", parents=[common])
    extract_parser.add_argument("--output", required=True)
    extract_parser.add_argument("--checkpoint", required=True)
    extract_parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    extract_parser.add_argument("--schema", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    {"train": train, "extract": extract}[args.command](args)


if __name__ == "__main__":
    main()
