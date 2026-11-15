#!/usr/bin/env python
"""Extract the memory actually maintained by the SGM Agent.

This extractor deliberately does not load HEAT or NEP.  It replays the public
observation tape through the upstream ``SGMAgent`` graph update and serializes
the resulting graph after every observation.  The resulting artifact is the
privileged target for a fixed-capacity graph-memory teacher; it is not a
location-prediction dataset.

The script is run with the SGM virtual environment because it imports the
upstream graph and agent classes.  Private simulator object ids are replaced by
the same description/category key that SGMAgent uses when merging observed
objects.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path


SCHEMA = "sgm_agent_graph_memory_v1"


def _load_json(path: Path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _import_sgm(sgm_root: Path):
    sys.path.insert(0, str(sgm_root))
    from memsearch.agents import SGMAgent
    from memsearch.graphs import Edge, EdgeType, Graph, Node, NodeType, PriorsGraph
    from memsearch.scene import Scene
    from memsearch.tasks import TaskType
    return SGMAgent, Edge, EdgeType, Graph, Node, NodeType, PriorsGraph, Scene, TaskType


def _node_type(NodeType, value):
    return NodeType(value)


def _edge_type(EdgeType, value):
    return EdgeType(value)


def _context_graph(context, Graph, Node, NodeType, Edge, EdgeType):
    nodes = {}
    for item in context["nodes"]:
        node = Node(label=item["label"], node_type=NodeType(item["type"]),
                    category=item.get("category"), description=item.get("description"),
                    unique_id=item["id"])
        nodes[item["id"]] = node
    graph = Graph(list(nodes.values()))
    for edge in context["edges"]:
        Edge(nodes[edge["source"]], nodes[edge["target"]],
             EdgeType(edge["relation"]))
    return graph, nodes


def _observation_node(step, nodes, Node, NodeType, Edge, EdgeType):
    location_ref = step["observation"]["location"]
    location = nodes[location_ref]
    # Use a separate observation view.  SGMAgent resolves the location by
    # reference and merges children by public description/category.
    view = Node(label=location.label, node_type=NodeType.FURNITURE,
                category=location.category, description=location.description,
                unique_id=location.unique_id)
    for index, record in enumerate(step["observation"].get("records", [])):
        object_key = f"obs::{record['category']}::{record['description']}::{index}"
        child = Node(label=record.get("label", record["description"]),
                     node_type=NodeType.OBJECT, category=record["category"],
                     description=record["description"], unique_id=object_key)
        Edge(view, child, EdgeType(record["relation"]))
    return view


def _node_key(node):
    # The upstream SGMAgent merges observed objects by description.  Preserve
    # that public identity rather than leaking the observation-local id.
    if node.type.value == "object":
        return f"object::{node.category}::{node.description}"
    return node.unique_id


def _serialize_graph(agent):
    graph = agent.sgm_graph
    nodes = []
    for node in sorted(graph.nodes, key=lambda x: _node_key(x)):
        nodes.append({
            "key": _node_key(node),
            "type": node.type.value,
            "label": node.label,
            "category": node.category,
            "description": node.description,
            "from_observation": bool(getattr(node, "from_observation", False)),
            "time_since_observed": int(getattr(node, "time_since_observed", -1)),
            "times_observed": int(getattr(node, "times_observed", 0)),
            "time_since_state_change": int(getattr(node, "time_since_state_change", -1)),
            "times_state_changed": int(getattr(node, "times_state_changed", 0)),
        })
    edges = []
    for edge in sorted(graph.get_edges(), key=lambda x: (
            _node_key(x.node1), _node_key(x.node2), x.type.value)):
        edges.append({
            "source": _node_key(edge.node1),
            "target": _node_key(edge.node2),
            "relation": edge.type.value,
            "prob": None if edge.prob is None else float(edge.prob),
            "from_priors": bool(getattr(edge, "from_priors", False)),
            "time_since_observed": int(getattr(edge, "time_since_observed", -1)),
            "times_observed": int(getattr(edge, "times_observed", 0)),
            "times_state_true": int(getattr(edge, "times_state_true", 0)),
            "times_state_changed": int(getattr(edge, "times_state_changed", 0)),
            "currently_true": bool(getattr(edge, "currently_true", False)),
            "last_observed_state": bool(getattr(edge, "last_observed_state", False)),
            "time_since_state_change": int(getattr(edge, "time_since_state_change", -1)),
        })
    return {"nodes": nodes, "edges": edges}


def _edge_signature(edge):
    return (edge["source"], edge["target"], edge["relation"])


def _delta(previous, current, observation):
    old = {_edge_signature(x): x for x in previous["edges"]}
    new = {_edge_signature(x): x for x in current["edges"]}
    added = [new[key] for key in sorted(set(new) - set(old))]
    removed = [old[key] for key in sorted(set(old) - set(new))]
    changed = []
    for key in sorted(set(old) & set(new)):
        if old[key] != new[key]:
            changed.append({"before": old[key], "after": new[key]})
    return {"observation": observation, "added_edges": added,
            "removed_edges": removed, "changed_edges": changed}


def _queries(state):
    # Graph reconstruction candidates.  Positives are the edges retained by
    # SGM; negatives are generated by the trainer, not supplied as answers.
    return [{"source": edge["source"], "target": edge["target"],
             "relation": edge["relation"], "label": 1,
             "prob": edge["prob"]} for edge in state["edges"]]


def extract_scene(public, sgm_symbols):
    (SGMAgent, Edge, EdgeType, Graph, Node, NodeType, PriorsGraph, Scene,
     TaskType) = sgm_symbols
    graph, nodes = _context_graph(public["context"], Graph, Node, NodeType, Edge, EdgeType)
    scene = Scene(graph)
    agent = SGMAgent(PriorsGraph([]), TaskType.PREDICT_LOC,
                     constant_prior_probs=True, observation_prob=1.0,
                     memorization_baseline=False, use_priors=False,
                     use_model=False, reverse_edges=True)
    agent.transition_to_new_scene(scene)
    previous = _serialize_graph(agent)
    samples = []
    for step in public["steps"]:
        view = _observation_node(step, nodes, Node, NodeType, Edge, EdgeType)
        agent.receive_observation(view)
        current = _serialize_graph(agent)
        samples.append({
            "schema": SCHEMA,
            "scene": int(public["seed"]),
            "step": int(step["observation"]["time"]),
            "static_context": public["context"],
            "observation": step["observation"],
            "delta": _delta(previous, current, step["observation"]),
            "graph": current,
            "edge_queries": _queries(current),
            "test_accessed": False,
        })
        previous = current
        agent.step()
    return samples


def extract(args):
    sgm_symbols = _import_sgm(Path(args.sgm_root))
    dataset = Path(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((dataset / "manifest.json").read_text())
    splits = [args.split] if args.split else ["train", "val"]
    for split in splits:
        split_out = output / split
        split_out.mkdir(parents=True, exist_ok=True)
        entries = manifest["splits"][split][:args.limit_scenes or None]
        for entry in entries:
            public = _load_json(dataset / f"{entry['prefix']}.public.json.gz")
            samples = extract_scene(public, sgm_symbols)
            for sample in samples:
                sample["dataset_hash"] = _hash(manifest)
            target = split_out / (Path(entry["prefix"]).name + ".pt")
            import torch
            torch.save(samples, target)
            print("SGM_GRAPH", split, entry["prefix"], len(samples), flush=True)
    (output / "manifest.json").write_text(json.dumps({
        "schema": SCHEMA, "dataset_hash": _hash(manifest),
        "splits": splits, "test_accessed": False,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sgm-root", required=True)
    parser.add_argument("--split", choices=["train", "val"])
    parser.add_argument("--limit-scenes", type=int, default=0)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
