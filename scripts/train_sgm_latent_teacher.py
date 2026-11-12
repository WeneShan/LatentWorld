#!/usr/bin/env python
"""Train the LatentWorld adapter on frozen SGM-HEAT hidden states.

The script is deliberately a separate stage from ``sgm_full_state_teacher``:
the latter requires the SGM virtual environment, while this file only needs
the ordinary LatentWorld PyTorch environment.  It trains the fixed-capacity
target ``Z*`` and a Z-only structured decoder, evaluates the mandatory
normal/zero/foreign interventions, and writes a gate consumed by Flow
training.  A failed gate never authorizes a Flow job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from latentworld.sgm_teacher import (ADAPTER_SCHEMA, SGMHiddenStateAdapter,
                                     SGMZOnlyDecoder, cache_metadata, load_samples,
                                     query_loss, validate_sample)


def _seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rows(samples, max_queries):
    for sample in samples:
        queries = sample["queries"]
        if max_queries and len(queries) > max_queries:
            # Deterministic truncation keeps the cache and training reproducible.
            queries = queries[:max_queries]
        yield sample, queries


def _build(samples, args, device):
    node = torch.as_tensor(samples[0]["node_embeddings"])
    edge = torch.as_tensor(samples[0]["edge_embeddings"])
    adapter = SGMHiddenStateAdapter(node.shape[-1], edge.shape[-1], args.slots,
                                    args.latent_dim, args.adapter_width, args.heads).to(device)
    decoder = SGMZOnlyDecoder(args.latent_dim, args.reference_dim,
                              args.decoder_width, args.heads).to(device)
    return adapter, decoder


def _sample_loss(adapter, decoder, sample, queries, device, kd_weight):
    node = torch.as_tensor(sample["node_embeddings"], device=device, dtype=torch.float32)
    edge = torch.as_tensor(sample["edge_embeddings"], device=device, dtype=torch.float32)
    latent = adapter(node, edge)
    losses, details = [], []
    for query in queries:
        loss, detail = query_loss(decoder, latent, query, kd_weight=kd_weight)
        losses.append(loss)
        details.append(detail)
    if not losses:
        raise ValueError("hidden-state sample has no queries")
    return torch.stack(losses).mean(), latent, details


def _score(logits, query):
    order = logits.detach().float().argsort(descending=True).tolist()
    positives = {c for c, label in zip(query["candidate_refs"], query["labels"]) if int(label)}
    hit = float(query["candidate_refs"][order[0]] in positives)
    relevance = [float(c in positives) for c in query["candidate_refs"]]
    discount = [1.0 / np.log2(i + 2) for i in range(len(order))]
    gain = sum(relevance[i] * discount[r] for r, i in enumerate(order))
    ideal = sum(sorted(relevance, reverse=True)[i] * discount[i] for i in range(len(relevance)))
    return hit, gain / ideal if ideal else 0.0


@torch.no_grad()
def evaluate(adapter, decoder, samples, device, max_queries, intervention=None):
    adapter.eval(); decoder.eval()
    hits, ndcgs, rows = [], [], []
    for index, (sample, queries) in enumerate(_rows(samples, max_queries)):
        node = torch.as_tensor(sample["node_embeddings"], device=device, dtype=torch.float32)
        edge = torch.as_tensor(sample["edge_embeddings"], device=device, dtype=torch.float32)
        latent = adapter(node, edge)
        if intervention == "zero":
            latent = torch.zeros_like(latent)
        elif intervention == "foreign":
            foreign = samples[(index + 1) % len(samples)]
            fnode = torch.as_tensor(foreign["node_embeddings"], device=device, dtype=torch.float32)
            fedge = torch.as_tensor(foreign["edge_embeddings"], device=device, dtype=torch.float32)
            latent = adapter(fnode, fedge)
        for query in queries:
            logits = decoder.logits(latent, query["subject"], query["category"],
                                    query["candidate_refs"])[0]
            hit, ndcg = _score(logits, query)
            hits.append(hit); ndcgs.append(ndcg)
    if not hits:
        raise ValueError("empty evaluation split")
    return {"rows": len(hits), "accuracy": float(np.mean(hits)),
            "ndcg": float(np.mean(ndcgs))}


def _file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train(args):
    _seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    train_samples = load_samples(Path(args.artifacts) / "train")
    val_samples = load_samples(Path(args.artifacts) / "val")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    adapter, decoder = _build(train_samples, args, device)
    optimizer = torch.optim.AdamW(list(adapter.parameters()) + list(decoder.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    rows = []
    for update in range(args.updates):
        sample, queries = train_samples[update % len(train_samples)], None
        queries = sample["queries"][:args.max_queries] if args.max_queries else sample["queries"]
        optimizer.zero_grad(set_to_none=True)
        loss, _latent, details = _sample_loss(adapter, decoder, sample, queries, device, args.kd_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite SGM latent teacher loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(decoder.parameters()), args.grad_clip)
        optimizer.step()
        if update == 0 or (update + 1) % args.log_every == 0:
            row = {"update": update + 1, "loss": float(loss.detach()),
                   "queries": len(queries), "list_loss": float(np.mean([d["list_loss"] for d in details])),
                   "kd": float(np.mean([d["kd"] for d in details]))}
            rows.append(row); print(json.dumps(row), flush=True)
    checkpoint = output / "teacher.pt"
    torch.save({"schema": ADAPTER_SCHEMA, "adapter": adapter.state_dict(),
                "decoder": decoder.state_dict(), "config": vars(args),
                "test_accessed": False}, checkpoint)
    normal = evaluate(adapter, decoder, val_samples, device, args.max_queries)
    zero = evaluate(adapter, decoder, val_samples, device, args.max_queries, "zero")
    foreign = evaluate(adapter, decoder, val_samples, device, args.max_queries, "foreign")
    checks = {
        "normal_accuracy": normal["accuracy"] >= args.min_accuracy,
        "normal_beats_zero": normal["accuracy"] >= zero["accuracy"] + args.min_intervention_gap,
        "normal_beats_foreign": normal["accuracy"] >= foreign["accuracy"] + args.min_intervention_gap,
        "normal_ndcg": normal["ndcg"] >= args.min_ndcg,
    }
    gate = {"schema": ADAPTER_SCHEMA, "passed": bool(all(checks.values())),
            "flow_authorized": bool(all(checks.values())), "checks": checks,
            "normal": normal, "zero": zero, "foreign": foreign,
            "test_accessed": False}
    (output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    (output / "training.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    print(json.dumps(gate), flush=True)
    if args.cache:
        cache_targets(adapter, train_samples, val_samples, output, device, args.max_queries,
                      dataset_hash=train_samples[0].get("dataset_hash", "unknown"),
                      heat_hash=train_samples[0].get("heat_checkpoint_hash", "unknown"),
                      checkpoint_hash=_file_hash(checkpoint))
    if not gate["passed"] and args.require_gate:
        raise SystemExit("SGM latent Teacher gate failed; Flow is not authorized")


@torch.no_grad()
def cache_targets(adapter, train_samples, val_samples, output, device, max_queries,
                  dataset_hash, heat_hash, checkpoint_hash):
    adapter.eval()
    cache_root = output / "targets"
    for split, samples in (("train", train_samples), ("val", val_samples)):
        split_root = cache_root / split
        split_root.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            node = torch.as_tensor(sample["node_embeddings"], device=device, dtype=torch.float32)
            edge = torch.as_tensor(sample["edge_embeddings"], device=device, dtype=torch.float32)
            latent = adapter(node, edge).squeeze(0).cpu().half()
            payload = {"schema": ADAPTER_SCHEMA, "split": split, "scene": sample["scene"],
                       "step": sample["step"], "latent": latent,
                       "queries": sample["queries"] if not max_queries else sample["queries"][:max_queries],
                       "dataset_hash": dataset_hash, "heat_checkpoint_hash": heat_hash,
                       "adapter_checkpoint_hash": checkpoint_hash, "test_accessed": False}
            torch.save(payload, split_root / (f"scene_{sample['scene']:06d}_step_{sample['step']:04d}.pt"))
    metadata = cache_metadata(dataset_hash, heat_hash, adapter, test_accessed=False)
    metadata.update({"adapter_checkpoint_hash": checkpoint_hash, "test_accessed": False})
    (cache_root / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--adapter-width", type=int, default=256)
    parser.add_argument("--decoder-width", type=int, default=256)
    parser.add_argument("--reference-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--kd-weight", type=float, default=.25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--min-accuracy", type=float, default=.50)
    parser.add_argument("--min-ndcg", type=float, default=.65)
    parser.add_argument("--min-intervention-gap", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--require-gate", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
