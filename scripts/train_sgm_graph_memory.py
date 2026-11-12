#!/usr/bin/env python
"""Train and validate a fixed-capacity compressor for SGM Agent memory.

The input is the graph trace produced by ``extract_sgm_agent_memory.py``.
The primary objective is graph reconstruction from the latent memory.  NEP
location accuracy is intentionally absent from this script.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from latentworld.sgm_graph_memory import (SCHEMA, GraphMemoryDecoder,
                                          GraphMemoryTeacher, graph_query_batch,
                                          reconstruction_loss,
                                          reconstruction_metrics)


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
    result = {}
    for row in trace:
        for node in row["graph"]["nodes"]:
            result[node["key"]] = node
    return [result[key] for key in sorted(result)]


def query_groups(queries):
    return ([query for query in queries if query["kind"] == "node"],
            [query for query in queries if query["kind"] == "edge"])


def _metric(decoder, latent, queries):
    if not queries:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "rows": 0}
    return reconstruction_metrics(decoder, latent, queries)


@torch.no_grad()
def evaluate(teacher, decoder, traces, device, *, stride=5, negatives=128):
    teacher.eval(); decoder.eval()
    normal, zero, foreign, delta = [], [], [], []
    latent_cache = []
    for trace in traces:
        memory = teacher.initialize(trace[0]["static_context"], device=device)
        universe = node_universe(trace)
        rows = []
        for row in trace:
            memory = teacher.update(memory, row)
            rows.append(teacher.latent(memory))
        latent_cache.append((trace, rows, universe))
    for scene_index, (trace, latents, universe) in enumerate(latent_cache):
        foreign_trace, foreign_latents, foreign_universe = latent_cache[(scene_index + 1) % len(latent_cache)]
        for index in range(0, len(trace), max(1, stride)):
            queries = graph_query_batch(trace[index], universe, negative_edges=negatives,
                                        seed=scene_index * 100003 + index)
            node_queries = [q for q in queries if q["kind"] == "node"]
            edge_queries = [q for q in queries if q["kind"] == "edge"]
            dynamic_queries = [q for q in edge_queries if
                               str(q.get("source", "")).startswith("object::") or
                               str(q.get("target", "")).startswith("object::")]
            z = latents[index]
            z0 = torch.zeros_like(z)
            zf = foreign_latents[min(index, len(foreign_latents) - 1)]
            normal.append({"all": _metric(decoder, z, queries),
                           "node": _metric(decoder, z, node_queries),
                           "edge": _metric(decoder, z, edge_queries),
                           "dynamic_edge": _metric(decoder, z, dynamic_queries)})
            zero.append({"all": _metric(decoder, z0, queries),
                         "node": _metric(decoder, z0, node_queries),
                         "edge": _metric(decoder, z0, edge_queries),
                         "dynamic_edge": _metric(decoder, z0, dynamic_queries)})
            foreign.append({"all": _metric(decoder, zf, queries),
                            "node": _metric(decoder, zf, node_queries),
                            "edge": _metric(decoder, zf, edge_queries),
                            "dynamic_edge": _metric(decoder, zf, dynamic_queries)})
            delta.append(_metric(decoder, z, dynamic_queries))

    def mean(rows, key):
        return float(np.mean([row[key] for row in rows])) if rows else 0.0

    def grouped(rows, group):
        return {key: mean([row[group] for row in rows], key)
                for key in ("f1", "precision", "recall")}

    return {
        "samples": len(normal),
        "normal": {group: grouped(normal, group) for group in ("all", "node", "edge", "dynamic_edge")},
        "zero": {group: grouped(zero, group) for group in ("all", "node", "edge", "dynamic_edge")},
        "foreign": {group: grouped(foreign, group) for group in ("all", "node", "edge", "dynamic_edge")},
        "dynamic_edge_probe": {key: mean(delta, key) for key in ("f1", "precision", "recall")},
    }


def train(args):
    seed_all(args.seed)
    artifact_root = Path(args.artifacts)
    output = Path(args.output)
    resume_path = Path(args.resume) if args.resume else output / "checkpoint.pt"
    resume = args.auto_resume and resume_path.exists()
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"refusing to overwrite graph-memory run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train_traces = load_traces(artifact_root, "train")[:args.max_train_scenes or None]
    val_traces = load_traces(artifact_root, "val")[:args.max_val_scenes or None]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    teacher = GraphMemoryTeacher(args.slots, args.latent_dim, args.input_code_dim,
                                 args.width, args.heads).to(device)
    decoder = GraphMemoryDecoder(args.latent_dim, args.input_code_dim,
                                 args.width, args.heads).to(device)
    optimizer = torch.optim.AdamW(list(teacher.parameters()) + list(decoder.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    start_update = 0
    if resume:
        payload = torch.load(resume_path, map_location=device, weights_only=False)
        if payload.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema does not match graph-memory Teacher")
        teacher.load_state_dict(payload["teacher"])
        decoder.load_state_dict(payload["decoder"])
        if payload.get("optimizer"):
            optimizer.load_state_dict(payload["optimizer"])
        start_update = int(payload.get("updates", 0))
        print(json.dumps({"resume": str(resume_path), "start_update": start_update}), flush=True)
    log = (output / "training.jsonl").open("w")
    pool = [(scene, start) for scene in range(len(train_traces))
            for start in range(max(1, len(train_traces[scene]) - args.unroll + 1))]
    for update in range(start_update, args.updates):
        scene_index, start = pool[(update * 7919 + args.seed) % len(pool)]
        trace = train_traces[scene_index]
        universe = node_universe(trace)
        memory = teacher.initialize(trace[0]["static_context"], device=device)
        # Burn in before the loss window.  It is detached so the update budget
        # remains local to the sampled window while preserving the SGM Agent
        # trajectory semantics.
        for row in trace[:start]:
            with torch.no_grad():
                memory = teacher.update(memory, row)
        memory = memory.detach()
        losses, details = [], []
        for index in range(start, min(len(trace), start + args.unroll)):
            memory = teacher.update(memory, trace[index])
            latent = teacher.latent(memory)
            queries = graph_query_batch(trace[index], universe,
                                        negative_edges=args.negative_edges,
                                        seed=scene_index * 100003 + index)
            loss, info = reconstruction_loss(decoder, latent, queries,
                                              value_weight=args.value_weight)
            losses.append(loss); details.append(info)
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite graph-memory loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(teacher.parameters()) + list(decoder.parameters()), args.grad_clip)
        optimizer.step()
        if update == 0 or (update + 1) % args.log_every == 0:
            row = {"update": update + 1, "loss": float(loss.detach()),
                   "presence": float(np.mean([x["presence"] for x in details])),
                   "value": float(np.mean([x["value"] for x in details]))}
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps(row), flush=True)
        if (update + 1) % args.checkpoint_every == 0:
            torch.save({"schema": SCHEMA, "teacher": teacher.state_dict(),
                        "decoder": decoder.state_dict(), "config": vars(args),
                        "optimizer": optimizer.state_dict(), "updates": update + 1,
                        "test_accessed": False},
                       output / "checkpoint.pt")
    log.close()
    report = evaluate(teacher, decoder, val_traces, device,
                      stride=args.eval_stride, negatives=args.negative_edges)
    normal_f1 = report["normal"]["edge"]["f1"]
    checks = {
        "graph_f1": normal_f1 >= args.min_f1,
        "graph_recall": report["normal"]["edge"]["recall"] >= args.min_recall,
        "normal_beats_zero": normal_f1 >= report["zero"]["edge"]["f1"] + args.min_intervention_gap,
        "normal_beats_foreign": normal_f1 >= report["foreign"]["edge"]["f1"] + args.min_foreign_gap,
    }
    gate = {"schema": SCHEMA, "passed": bool(all(checks.values())),
            "flow_authorized": bool(all(checks.values())), "checks": checks,
            "report": report, "test_accessed": False}
    torch.save({"schema": SCHEMA, "teacher": teacher.state_dict(),
                "decoder": decoder.state_dict(), "config": vars(args),
                "optimizer": optimizer.state_dict(),
                "validation": report, "gate": gate, "test_accessed": False},
               output / "teacher.pt")
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate), flush=True)
    if args.require_gate and not gate["passed"]:
        raise SystemExit("graph-memory Teacher gate failed; Flow is not authorized")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--unroll", type=int, default=8)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--input-code-dim", type=int, default=32)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--negative-edges", type=int, default=128)
    parser.add_argument("--value-weight", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-stride", type=int, default=5)
    parser.add_argument("--min-f1", type=float, default=.70)
    parser.add_argument("--min-recall", type=float, default=.80)
    parser.add_argument("--min-intervention-gap", type=float, default=.10)
    parser.add_argument("--min-foreign-gap", type=float, default=.05)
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
