#!/usr/bin/env python
"""Train the v2 SGM Agent graph-snapshot compressor.

This job validates the fixed-capacity representation before any Flow Matching
job is allowed to use it as a target.  It never reads the simulator test split
and never uses HEAT/NEP scores.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from latentworld.sgm_graph_snapshot import (
    SCHEMA,
    GraphFactDecoder,
    GraphSnapshotEncoder,
    balanced_fact_loss,
    fact_key,
    fact_metrics,
    graph_records,
    paired_fact_loss,
    snapshot_query_batch,
)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_traces(root: Path, split: str):
    traces = []
    for path in sorted((root / split).glob("scene_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"empty graph trace: {path}")
        if any(row.get("schema") != "sgm_agent_graph_memory_v1" for row in payload):
            raise ValueError(f"wrong graph trace schema: {path}")
        if any(row.get("test_accessed", True) for row in payload):
            raise ValueError(f"test data leaked into graph trace: {path}")
        traces.append(payload)
    if not traces:
        raise ValueError(f"no graph traces in {root / split}")
    return traces


def node_universe(trace):
    nodes = {}
    for row in trace:
        for node in row["graph"].get("nodes", []):
            nodes[node.get("key", "")] = node
    return [nodes[key] for key in sorted(nodes)]


def _mean(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def _group(queries, kind):
    return [query for query in queries if query["kind"] == kind]


def _dynamic(queries):
    return [query for query in queries
            if query["kind"] == "edge"
            and (str(query.get("source", "")).startswith("object::")
                 or str(query.get("target", "")).startswith("object::"))]


def pair_accuracy(decoder, z_a, z_b, queries_a, queries_b, limit=128):
    facts_a = {fact_key(query) for query in queries_a if query.get("label", 0) == 1}
    facts_b = {fact_key(query) for query in queries_b if query.get("label", 0) == 1}
    only_a = [query for query in queries_a if query.get("label", 0) == 1 and fact_key(query) not in facts_b]
    only_b = [query for query in queries_b if query.get("label", 0) == 1 and fact_key(query) not in facts_a]
    correct = total = 0
    with torch.no_grad():
        for preferred, other, query in [(z_a, z_b, q) for q in only_a[:limit]] + \
                                        [(z_b, z_a, q) for q in only_b[:limit]]:
            s_preferred = float(decoder.logits(preferred, [query])[0, 0])
            s_other = float(decoder.logits(other, [query])[0, 0])
            correct += int(s_preferred > s_other)
            total += 1
    return correct / max(1, total)


@torch.no_grad()
def evaluate(encoder, decoder, traces, device, *, stride=5,
             negative_edges=64, negative_nodes=64):
    encoder.eval(); decoder.eval()
    cache = []
    for trace in traces:
        universe = node_universe(trace)
        rows = []
        for index, snapshot in enumerate(trace):
            latent = encoder(snapshot, device=device)
            queries = snapshot_query_batch(
                snapshot, universe, negative_edges=negative_edges,
                negative_nodes=negative_nodes, seed=index * 7919)
            rows.append((snapshot, latent, queries))
        cache.append(rows)

    normal, zero, foreign = [], [], []
    pair_scores = []
    slot_stds = []
    for scene_index, rows in enumerate(cache):
        foreign_rows = cache[(scene_index + 1) % len(cache)]
        for index in range(0, len(rows), max(1, stride)):
            snapshot, latent, queries = rows[index]
            _, foreign_latent, foreign_queries = foreign_rows[min(index, len(foreign_rows) - 1)]
            node_queries = _group(queries, "node")
            edge_queries = _group(queries, "edge")
            dynamic_queries = _dynamic(queries)
            normal.append({
                "all": fact_metrics(decoder, latent, queries),
                "node": fact_metrics(decoder, latent, node_queries),
                "edge": fact_metrics(decoder, latent, edge_queries),
                "dynamic_edge": fact_metrics(decoder, latent, dynamic_queries),
            })
            zero.append({
                "all": fact_metrics(decoder, torch.zeros_like(latent), queries),
                "node": fact_metrics(decoder, torch.zeros_like(latent), node_queries),
                "edge": fact_metrics(decoder, torch.zeros_like(latent), edge_queries),
                "dynamic_edge": fact_metrics(decoder, torch.zeros_like(latent), dynamic_queries),
            })
            foreign.append({
                "all": fact_metrics(decoder, foreign_latent, queries),
                "node": fact_metrics(decoder, foreign_latent, node_queries),
                "edge": fact_metrics(decoder, foreign_latent, edge_queries),
                "dynamic_edge": fact_metrics(decoder, foreign_latent, dynamic_queries),
            })
            pair_scores.append(pair_accuracy(decoder, latent, foreign_latent,
                                             queries, foreign_queries))
            slot_stds.append(float(latent.std(dim=1).mean()))

    def grouped(rows, group):
        return {key: _mean([row[group] for row in rows], key)
                for key in ("f1", "precision", "recall", "positive_rate", "logit_std")}

    return {
        "samples": len(normal),
        "normal": {group: grouped(normal, group)
                   for group in ("all", "node", "edge", "dynamic_edge")},
        "zero": {group: grouped(zero, group)
                 for group in ("all", "node", "edge", "dynamic_edge")},
        "foreign": {group: grouped(foreign, group)
                    for group in ("all", "node", "edge", "dynamic_edge")},
        "paired_fact_accuracy": _mean([{"value": value} for value in pair_scores], "value"),
        "slot_std": _mean([{"value": value} for value in slot_stds], "value"),
    }


def train(args):
    seed_all(args.seed)
    artifact_root = Path(args.artifacts)
    output = Path(args.output)
    resume_path = Path(args.resume) if args.resume else output / "checkpoint.pt"
    resume = bool(args.auto_resume and resume_path.exists())
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"refusing to overwrite snapshot Teacher run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train_traces = load_traces(artifact_root, "train")[:args.max_train_scenes or None]
    val_traces = load_traces(artifact_root, "val")[:args.max_val_scenes or None]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder = GraphSnapshotEncoder(args.slots, args.latent_dim, args.input_code_dim,
                                   args.width, args.heads, args.depth).to(device)
    decoder = GraphFactDecoder(args.latent_dim, args.input_code_dim,
                               args.width, args.heads).to(device)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    start_update = 0
    if resume:
        payload = torch.load(resume_path, map_location=device, weights_only=False)
        if payload.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema does not match snapshot Teacher")
        encoder.load_state_dict(payload["encoder"])
        decoder.load_state_dict(payload["decoder"])
        if payload.get("optimizer"):
            optimizer.load_state_dict(payload["optimizer"])
        start_update = int(payload.get("updates", 0))
        print(json.dumps({"resume": str(resume_path), "start_update": start_update}), flush=True)

    pool = [(scene, index) for scene, trace in enumerate(train_traces)
            for index in range(len(trace))]
    log_path = output / "training.jsonl"
    log = log_path.open("a" if resume else "w")
    for update in range(start_update, args.updates):
        scene_index, index = pool[(update * 7919 + args.seed) % len(pool)]
        trace = train_traces[scene_index]
        universe = node_universe(trace)
        snapshot = trace[index]
        latent = encoder(snapshot, device=device, record_dropout=args.record_dropout)
        queries = snapshot_query_batch(
            snapshot, universe, negative_edges=args.negative_edges,
            negative_nodes=args.negative_nodes, seed=scene_index * 100003 + index)
        loss, details = balanced_fact_loss(decoder, latent, queries,
                                           rank_weight=args.rank_weight,
                                           attribute_weight=args.attribute_weight)

        # A second snapshot supplies a direct world-dependent contrastive signal.
        pair_index = (index + 1 + (update % max(1, len(trace) - 1))) % len(trace)
        pair_snapshot = trace[pair_index]
        pair_latent = encoder(pair_snapshot, device=device, record_dropout=args.record_dropout)
        pair_queries = snapshot_query_batch(
            pair_snapshot, universe, negative_edges=args.negative_edges,
            negative_nodes=args.negative_nodes, seed=scene_index * 100003 + pair_index)
        contrast = paired_fact_loss(decoder, latent, pair_latent, queries, pair_queries,
                                    margin=args.pair_margin, limit=args.pair_limit)
        diversity = encoder.slot_diversity_loss(latent)
        total = loss + args.contrast_weight * contrast + args.diversity_weight * diversity
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite snapshot Teacher loss")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), args.grad_clip)
        optimizer.step()
        if update == start_update or (update + 1) % args.log_every == 0:
            row = {"update": update + 1, "loss": float(total.detach()),
                   "fact_loss": float(loss.detach()), "contrast": float(contrast.detach()),
                   "diversity": float(diversity.detach()), **details}
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps(row), flush=True)
        if (update + 1) % args.checkpoint_every == 0:
            torch.save({"schema": SCHEMA, "encoder": encoder.state_dict(),
                        "decoder": decoder.state_dict(), "config": vars(args),
                        "optimizer": optimizer.state_dict(), "updates": update + 1,
                        "test_accessed": False}, output / "checkpoint.pt")
    log.close()

    report = evaluate(encoder, decoder, val_traces, device,
                      stride=args.eval_stride, negative_edges=args.negative_edges,
                      negative_nodes=args.negative_nodes)
    normal = report["normal"]
    zero = report["zero"]
    foreign = report["foreign"]
    checks = {
        "node_f1": normal["node"]["f1"] >= args.min_node_f1,
        "edge_f1": normal["edge"]["f1"] >= args.min_edge_f1,
        "dynamic_edge_f1": normal["dynamic_edge"]["f1"] >= args.min_dynamic_edge_f1,
        "paired_fact": report["paired_fact_accuracy"] >= args.min_pair_accuracy,
        "normal_beats_zero": normal["edge"]["f1"] >= zero["edge"]["f1"] + args.min_intervention_gap,
        "normal_beats_foreign": normal["edge"]["f1"] >= foreign["edge"]["f1"] + args.min_foreign_gap,
        "not_all_positive": normal["edge"]["positive_rate"] < args.max_positive_rate,
        "slot_diversity": report["slot_std"] >= args.min_slot_std,
    }
    gate = {"schema": SCHEMA, "passed": bool(all(checks.values())),
            "flow_authorized": False, "checks": checks, "report": report,
            "test_accessed": False}
    torch.save({"schema": SCHEMA, "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(), "config": vars(args),
                "optimizer": optimizer.state_dict(), "validation": report,
                "gate": gate, "test_accessed": False}, output / "teacher.pt")
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate), flush=True)
    if args.require_gate and not gate["passed"]:
        raise SystemExit("snapshot Teacher gate failed; Flow remains disabled")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=10000)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--input-code-dim", type=int, default=64)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--negative-edges", type=int, default=64)
    parser.add_argument("--negative-nodes", type=int, default=64)
    parser.add_argument("--record-dropout", type=float, default=0.05)
    parser.add_argument("--rank-weight", type=float, default=0.5)
    parser.add_argument("--attribute-weight", type=float, default=0.1)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--diversity-weight", type=float, default=0.01)
    parser.add_argument("--pair-margin", type=float, default=0.2)
    parser.add_argument("--pair-limit", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-stride", type=int, default=5)
    parser.add_argument("--min-node-f1", type=float, default=0.90)
    parser.add_argument("--min-edge-f1", type=float, default=0.80)
    parser.add_argument("--min-dynamic-edge-f1", type=float, default=0.75)
    parser.add_argument("--min-pair-accuracy", type=float, default=0.90)
    parser.add_argument("--min-intervention-gap", type=float, default=0.10)
    parser.add_argument("--min-foreign-gap", type=float, default=0.05)
    parser.add_argument("--max-positive-rate", type=float, default=0.98)
    parser.add_argument("--min-slot-std", type=float, default=0.01)
    parser.add_argument("--max-train-scenes", type=int, default=0)
    parser.add_argument("--max-val-scenes", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--require-gate", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
