#!/usr/bin/env python
"""Train Flow Matching against a gated SGM graph-memory Teacher."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from latentworld.sgm_graph_flow import SGMGraphFlow
from latentworld.sgm_graph_memory import GraphMemoryDecoder, GraphMemoryTeacher, graph_query_batch, reconstruction_metrics


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_traces(root, split):
    traces = []
    for path in sorted((Path(root) / split).glob("scene_*.pt")):
        rows = torch.load(path, map_location="cpu", weights_only=False)
        if not rows or any(row.get("test_accessed", True) for row in rows):
            raise ValueError(f"invalid graph trace {path}")
        traces.append(rows)
    if not traces: raise ValueError(f"no traces in {root}/{split}")
    return traces


def node_universe(trace):
    result = {}
    for row in trace:
        for node in row["graph"]["nodes"]: result[node["key"]] = node
    return [result[key] for key in sorted(result)]


def load_teacher(path, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != "sgm_agent_graph_memory_teacher_v1":
        raise ValueError("Flow target is not an SGM graph-memory Teacher")
    config = payload["config"]
    teacher = GraphMemoryTeacher(config["slots"], config["latent_dim"],
                                 config["input_code_dim"], config["width"], config["heads"]).to(device)
    decoder = GraphMemoryDecoder(config["latent_dim"], config["input_code_dim"],
                                 config["width"], config["heads"]).to(device)
    teacher.load_state_dict(payload["teacher"]); decoder.load_state_dict(payload["decoder"])
    teacher.eval(); decoder.eval(); teacher.requires_grad_(False); decoder.requires_grad_(False)
    return teacher, decoder, config


def train(args):
    seed_all(args.seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite Flow run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    gate_path = Path(args.teacher) .parent / "gate.json"
    gate = json.loads(gate_path.read_text())
    if not gate.get("passed") or not gate.get("flow_authorized"):
        raise SystemExit("Teacher graph-memory gate failed; Flow is not authorized")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_traces = load_traces(args.artifacts, "train")[:args.max_train_scenes or None]
    val_traces = load_traces(args.artifacts, "val")[:args.max_val_scenes or None]
    teacher, decoder, teacher_cfg = load_teacher(args.teacher, device)
    flow = SGMGraphFlow(teacher_cfg["slots"], teacher_cfg["latent_dim"], args.flow_width,
                        args.flow_heads, args.flow_depth, args.noise_sigma).to(device)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pool = [(scene, start) for scene in range(len(train_traces))
            for start in range(max(1, len(train_traces[scene]) - args.unroll + 1))]
    with (output / "training.jsonl").open("w") as log:
        for update in range(args.updates):
            scene_index, start = pool[(update * 7919 + args.seed) % len(pool)]
            trace = train_traces[scene_index]
            memory = teacher.initialize(trace[0]["static_context"], device=device)
            for row in trace[:start]:
                with torch.no_grad(): memory = teacher.update(memory, row)
            old = teacher.latent(memory).detach()
            losses = []
            for row in trace[start:min(len(trace), start + args.unroll)]:
                with torch.no_grad():
                    memory = teacher.update(memory, row)
                    target = teacher.latent(memory).detach()
                evidence = flow.encode_observation(row["observation"], device=device)
                loss, _ = flow.flow_loss(old, evidence, target)
                losses.append(loss); old = target
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), args.grad_clip); optimizer.step()
            if update == 0 or (update + 1) % args.log_every == 0:
                row = {"update": update + 1, "loss": float(loss.detach())}
                log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
            if (update + 1) % args.checkpoint_every == 0:
                torch.save({"schema": "sgm_agent_graph_flow_v1", "flow": flow.state_dict(),
                            "teacher": str(args.teacher), "updates": update + 1,
                            "test_accessed": False}, output / "checkpoint.pt")
    torch.save({"schema": "sgm_agent_graph_flow_v1", "flow": flow.state_dict(),
                "teacher": str(args.teacher), "config": vars(args),
                "test_accessed": False}, output / "flow.pt")
    print(json.dumps({"status": "completed", "flow_started": True,
                      "teacher_gate": gate_path.as_posix(), "test_accessed": False}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True); parser.add_argument("--teacher", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--unroll", type=int, default=8); parser.add_argument("--flow-width", type=int, default=256)
    parser.add_argument("--flow-heads", type=int, default=8); parser.add_argument("--flow-depth", type=int, default=4)
    parser.add_argument("--noise-sigma", type=float, default=1.0); parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4); parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50); parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--max-train-scenes", type=int, default=0); parser.add_argument("--max-val-scenes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0); parser.add_argument("--device")
    train(parser.parse_args())


if __name__ == "__main__": main()
