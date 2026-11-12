#!/usr/bin/env python
"""Train and gate the recursive predictive SGM adapter (artifact schema v2)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from latentworld.predictive_adapter import (MEMORY_SCHEMA, SCHEMA,
    HierarchicalMemoryDecoder, HierarchicalPredictiveAdapter, kl_normal,
    memory_query_loss, validate_recursive_sample)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sequences(root: Path) -> list[list[dict]]:
    groups = {}
    for path in sorted(root.glob("scene_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        rows = payload if isinstance(payload, list) else payload.get("samples", [])
        for row in rows:
            validate_recursive_sample(row)
            groups.setdefault(int(row["scene"]), []).append(row)
    sequences = [sorted(rows, key=lambda x: int(x["step"])) for rows in groups.values()]
    if not sequences:
        raise ValueError("no recursive sequences in " + str(root))
    for sequence in sequences:
        steps = [int(x["step"]) for x in sequence]
        if steps != list(range(steps[0], steps[-1] + 1)):
            raise ValueError("sequence has missing steps")
    return sequences


def build_models(first: dict, args, device):
    node_dim = int(torch.as_tensor(first["static_embeddings"]).shape[-1])
    event_dim = int(torch.as_tensor(first["event_embeddings"]).shape[-1])
    adapter = HierarchicalPredictiveAdapter(
        node_dim, event_dim, slots=args.slots, fast_slots=args.fast_slots,
        latent_dim=args.latent_dim, width=args.adapter_width,
        reference_dim=args.reference_dim, heads=args.heads).to(device)
    decoder = HierarchicalMemoryDecoder(
        latent_dim=args.latent_dim, width=args.decoder_width,
        reference_dim=args.reference_dim, heads=args.heads).to(device)
    return adapter, decoder


def query_rows(decoder, memory, queries, device, heat_weight):
    values = []
    for query in queries:
        loss, details = memory_query_loss(decoder, memory, query, heat_weight=heat_weight)
        values.append((loss, details))
    if not values:
        return memory.sum() * 0.0, []
    return torch.stack([x[0] for x in values]).mean(), [x[1] for x in values]


def sequence_loss(adapter, decoder, sequence, start, unroll, args, device):
    stop = min(len(sequence), start + unroll)
    previous = None
    total_terms, details = [], []
    for index in range(start, stop):
        sample = sequence[index]
        events = torch.as_tensor(sample["event_embeddings"], device=device, dtype=torch.float32)
        static = torch.as_tensor(sample["static_embeddings"], device=device, dtype=torch.float32)
        state = adapter(previous, events, sample["event_meta"], static,
                        sample["static_meta"], sample=False)
        current, current_details = query_rows(
            decoder, state["memory"], sample["queries"], device, args.heat_weight)
        prior_mean = previous if previous is not None else torch.zeros_like(state["mean"])
        rate = kl_normal(state["mean"], state["logvar"], prior_mean)
        term = current + args.rate_weight * rate
        if index + 1 < len(sequence):
            future, _ = query_rows(decoder, state["memory"],
                                   sequence[index + 1]["queries"], device, args.heat_weight)
            term = term + args.future_weight * future
        term = term + args.slow_gate_weight * state["slow_gate"].mean()
        total_terms.append(term)
        details.extend(current_details)
        previous = state["mean"]
    return torch.stack(total_terms).mean(), details


@torch.no_grad()
def evaluate(adapter, decoder, sequences, device, intervention=None):
    adapter.eval(); decoder.eval()
    hits, ndcgs = [], []
    memories = []
    for sequence in sequences:
        previous = None
        rows = []
        for sample in sequence:
            events = torch.as_tensor(sample["event_embeddings"], device=device, dtype=torch.float32)
            static = torch.as_tensor(sample["static_embeddings"], device=device, dtype=torch.float32)
            state = adapter(previous, events, sample["event_meta"], static,
                            sample["static_meta"], sample=False)
            previous = state["mean"]
            rows.append((state["mean"], sample["queries"]))
        memories.extend(rows)
    if intervention == "zero":
        memories = [(torch.zeros_like(memory), queries) for memory, queries in memories]
    elif intervention == "foreign":
        memories = [(memories[(i + 1) % len(memories)][0], queries)
                    for i, (_memory, queries) in enumerate(memories)]
    for memory, queries in memories:
        for query in queries:
            logits = decoder.logits(memory, query["subject"], query["category"],
                                    query["candidate_refs"])[0]
            order = logits.argsort(descending=True).tolist()
            positives = {ref for ref, label in zip(query["candidate_refs"], query["labels"])
                         if int(label)}
            hits.append(float(query["candidate_refs"][order[0]] in positives))
            relevance = [float(ref in positives) for ref in query["candidate_refs"]]
            discount = [1.0 / np.log2(i + 2) for i in range(len(order))]
            gain = sum(relevance[index] * discount[rank] for rank, index in enumerate(order))
            ideal = sum(sorted(relevance, reverse=True)[i] * discount[i]
                        for i in range(len(relevance)))
            ndcgs.append(gain / ideal if ideal else 0.0)
    return {"rows": len(hits), "accuracy": float(np.mean(hits)),
            "ndcg": float(np.mean(ndcgs))}


@torch.no_grad()
def cache_targets(adapter, sequences, output, split, device):
    root = output / "targets" / split
    root.mkdir(parents=True, exist_ok=True)
    adapter.eval()
    for sequence in sequences:
        previous = None
        for sample in sequence:
            events = torch.as_tensor(sample["event_embeddings"], device=device, dtype=torch.float32)
            static = torch.as_tensor(sample["static_embeddings"], device=device, dtype=torch.float32)
            state = adapter(previous, events, sample["event_meta"], static,
                            sample["static_meta"], sample=False)
            previous = state["mean"]
            payload = {"schema": MEMORY_SCHEMA, "split": split,
                       "scene": sample["scene"], "step": sample["step"],
                       "memory_mean": state["mean"].cpu().half(),
                       "memory_logvar": state["logvar"].cpu().half(),
                       "queries": sample["queries"], "test_accessed": False}
            torch.save(payload, root / f"scene_{int(sample['scene']):06d}_step_{int(sample['step']):04d}.pt")


def train(args):
    seed_all(args.seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite predictive adapter output")
    output.mkdir(parents=True, exist_ok=True)
    train_sequences = load_sequences(Path(args.artifacts) / "train")
    val_sequences = load_sequences(Path(args.artifacts) / "val")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    adapter, decoder = build_models(train_sequences[0][0], args, device)
    optimizer = torch.optim.AdamW(list(adapter.parameters()) + list(decoder.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    pool = [(seq, start) for seq in train_sequences
            for start in range(0, max(1, len(seq) - args.unroll + 1))]
    log_path = output / "training.jsonl"
    with log_path.open("w") as log:
        adapter.train(); decoder.train()
        for update in range(args.updates):
            sequence, start = pool[(update * 7919 + args.seed) % len(pool)]
            optimizer.zero_grad(set_to_none=True)
            loss, details = sequence_loss(adapter, decoder, sequence, start,
                                          args.unroll, args, device)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite predictive adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(decoder.parameters()),
                                           args.grad_clip)
            optimizer.step()
            if update == 0 or (update + 1) % args.log_every == 0:
                row = {"update": update + 1, "loss": float(loss.detach()),
                       "location": float(np.mean([x["location"] for x in details])) if details else 0.0,
                       "heat": float(np.mean([x["heat"] for x in details])) if details else 0.0}
                log.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
    checkpoint = output / "teacher.pt"
    torch.save({"schema": MEMORY_SCHEMA, "adapter": adapter.state_dict(),
                "decoder": decoder.state_dict(), "config": vars(args),
                "test_accessed": False}, checkpoint)
    normal = evaluate(adapter, decoder, val_sequences, device)
    zero = evaluate(adapter, decoder, val_sequences, device, "zero")
    foreign = evaluate(adapter, decoder, val_sequences, device, "foreign")
    checks = {
        "normal_accuracy": normal["accuracy"] >= args.min_accuracy,
        "normal_ndcg": normal["ndcg"] >= args.min_ndcg,
        "normal_beats_zero": normal["accuracy"] >= zero["accuracy"] + args.min_intervention_gap,
        "normal_beats_foreign": normal["accuracy"] >= foreign["accuracy"] + args.min_intervention_gap,
    }
    gate = {"schema": MEMORY_SCHEMA, "passed": bool(all(checks.values())),
            "flow_authorized": bool(all(checks.values())), "checks": checks,
            "normal": normal, "zero": zero, "foreign": foreign,
            "test_accessed": False}
    (output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    if args.cache:
        cache_targets(adapter, train_sequences, output, "train", device)
        cache_targets(adapter, val_sequences, output, "val", device)
    print(json.dumps(gate), flush=True)
    if args.require_gate and not gate["passed"]:
        raise SystemExit("predictive adapter gate failed; Flow is not authorized")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--unroll", type=int, default=8)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--fast-slots", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--adapter-width", type=int, default=256)
    parser.add_argument("--decoder-width", type=int, default=256)
    parser.add_argument("--reference-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--future-weight", type=float, default=.5)
    parser.add_argument("--rate-weight", type=float, default=1e-3)
    parser.add_argument("--slow-gate-weight", type=float, default=1e-2)
    parser.add_argument("--heat-weight", type=float, default=.05)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--min-accuracy", type=float, default=.80)
    parser.add_argument("--min-ndcg", type=float, default=.90)
    parser.add_argument("--min-intervention-gap", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--require-gate", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
