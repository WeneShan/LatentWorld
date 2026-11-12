#!/usr/bin/env python3
"""Teacher-only pipeline: binding preflight -> fresh full training -> gate.

This program never imports or launches Flow. A failed gate exits nonzero, with
diagnostics preserved. Resume is explicit and validates the entire protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

from latentworld.sgm_graph_snapshot_v21 import (
    SCHEMA, PROTOCOL, GraphSnapshotEncoder, GraphFactDecoder, fingerprint,
    graph_index, training_batch, make_swap, pair_queries, paired_loss, grouped_fact_loss,
)
from latentworld.sgm_graph_snapshot_v21_eval import (
    node_catalog, relation_templates, candidate_dictionary, evaluate, preflight_checks, full_checks,
)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_split(root, split, expected):
    if split not in ("train", "val"):
        raise ValueError("Teacher v2.1 does not access test")
    paths = sorted((root / split).glob("scene_*.pt"))
    if len(paths) != expected:
        raise ValueError(f"{split}: expected {expected} scenes, found {len(paths)}")
    traces, manifest = [], []
    for path in paths:
        trace = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(trace, list) or not trace:
            raise ValueError(f"empty/invalid graph trace: {path}")
        for row in trace:
            if row.get("schema") != "sgm_agent_graph_memory_v1" or row.get("test_accessed") is not False or row.get("augmentation"):
                raise ValueError(f"non-original or unverified Agent-memory snapshot: {path}")
            graph_index(row)
        traces.append(trace)
        manifest.append({"path": str(path.resolve()), "sha256": file_digest(path), "snapshots": len(trace)})
    return traces, manifest


def build_models(config, seed, device):
    random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(seed)
    encoder = GraphSnapshotEncoder(**{key: config[key] for key in ("slots", "latent_dim", "input_code_dim", "width", "heads", "depth")}).to(device)
    decoder = GraphFactDecoder(**{key: config[key] for key in ("latent_dim", "input_code_dim", "width", "heads")}).to(device)
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    return encoder, decoder, optimizer


def verify_checkpoint(payload, protocol_hash):
    if payload.get("schema") != SCHEMA or payload.get("protocol_hash") != protocol_hash:
        raise ValueError("checkpoint/config/data/code protocol mismatch; legacy v2 cannot resume into v2.1")
    if payload.get("stage") not in ("preflight", "full"):
        raise ValueError("checkpoint stage is not resumable")
    if payload["stage"] == "full" and payload.get("preflight_passed") is not True:
        raise ValueError("full checkpoint lacks a passed preflight")


def checkpoint(path, encoder, decoder, optimizer, *, protocol_hash, stage, update, seed, preflight_passed):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": SCHEMA, "protocol_hash": protocol_hash, "stage": stage, "update": update,
                "seed": seed, "preflight_passed": preflight_passed, "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(), "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "python_rng": random.getstate(), "flow_authorized": False}, temporary)
    temporary.replace(path)


def audit_split(traces, catalog, templates, seed):
    groups = {g: Counter() for g in ("node", "static_edge", "dynamic_edge")}
    positive_relations, negative_relations = Counter(), Counter()
    totals, catalogs, swaps = Counter(), [], 0
    for scene_i, trace in enumerate(traces):
        queries, _ = candidate_dictionary(trace, catalog, templates)
        catalogs.append({"scene_index": scene_i, "queries": len(queries), "sha256": fingerprint(queries)})
        for step in sorted({0, len(trace) // 2, len(trace) - 1}):
            batch = training_batch(trace[step], catalog, seed=seed + scene_i * 10000 + step)
            for group, count in batch.audit["groups"].items(): groups[group].update(count)
            positive_relations.update(batch.audit["positive_relation_counts"])
            negative_relations.update(batch.audit["negative_relation_counts"])
            for field in ("edge_anchors", "anchors_without_negative", "requested_edge_negatives", "missing_edge_negatives"):
                totals[field] += batch.audit[field]
            swaps += int(make_swap(trace[step], seed=seed + scene_i * 10000 + step) is not None)
            totals["audited_sampling_snapshots"] += 1
    return {"scenes": len(traces), "snapshots": sum(map(len, traces)),
            "all_snapshot_mapping_checked": True, "sampling_audit_scope": "first/middle/last per scene; each training update also logs coverage",
            "groups": groups, "positive_relations": positive_relations, "negative_relations": negative_relations,
            "negative_coverage": totals, "audited_swappable_snapshots": swaps, "candidate_catalogs": catalogs}


def choose_preflight(traces, config):
    # One snapshot per scene avoids eight nearly identical prefixes.
    rng = random.Random(config["seed"])
    scene_order = list(range(len(traces))); rng.shuffle(scene_order)
    examples, records = [], []
    for scene_i in scene_order:
        steps = list(range(len(traces[scene_i]))); rng.shuffle(steps)
        for step in steps:
            seed = config["seed"] + scene_i * 10000 + step
            original = traces[scene_i][step]
            swap = make_swap(original, seed=seed)
            if swap is not None:
                examples.append((original, swap))
                records.append({"scene_index": scene_i, "step_index": step, "swap_seed": seed,
                                "original_graph_hash": fingerprint(original["graph"]),
                                "augmentation": swap["augmentation"]})
                break
        if len(examples) == config["preflight_pairs"]:
            return examples, records
    raise ValueError("not enough distinct scenes with valid binding swaps for preflight")


def full_sample(traces, update, seed):
    # Replayable shuffled epochs, rather than stride/modulo collisions.
    size = sum(map(len, traces))
    epoch, position = divmod(update, size)
    if full_sample.cache_key != (size, epoch, seed):
        full_sample.order = [(i, j) for i, trace in enumerate(traces) for j in range(len(trace))]
        random.Random(seed + epoch).shuffle(full_sample.order)
        full_sample.cache_key = (size, epoch, seed)
    scene_i, step = full_sample.order[position]
    return scene_i, step


full_sample.cache_key, full_sample.order = None, None


def train_step(encoder, decoder, optimizer, original, other, pair_kind, catalog, config, seed):
    encoder.train(); decoder.train()
    optimizer.zero_grad(set_to_none=True)
    batch = training_batch(original, catalog, seed=seed, negative_nodes=config["negative_nodes"], negatives_per_edge=config["negatives_per_edge"])
    latent = encoder(original)
    logits, attr = decoder(latent, batch.queries)
    reconstruction, details = grouped_fact_loss(logits[0], attr[0], batch, rank_weight=config["rank_weight"], attribute_weight=config["attribute_weight"])
    contrast = reconstruction * 0.
    pair_count = 0
    if other is not None:
        pair = pair_queries(original, other, seed=seed, kind=pair_kind)
        if pair.queries:
            pair_logits = decoder.logits(torch.cat((latent, encoder(other))), pair.queries)
            contrast = paired_loss(pair_logits, pair, margin=config["pair_margin"])
            pair_count = len(pair.queries)
    diversity = encoder.slot_diversity_loss(latent)
    loss = reconstruction + config["contrast_weight"] * contrast + config["diversity_weight"] * diversity
    if not torch.isfinite(loss): raise FloatingPointError("nonfinite Teacher loss")
    loss.backward()
    parameters = list(encoder.parameters()) + list(decoder.parameters())
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(loss.detach()), "contrast": float(contrast.detach()), "diversity": float(diversity.detach()),
            "grad_norm": float(grad_norm), "slot_std": float(latent.detach().std(dim=1, unbiased=False).mean()),
            "paired_queries": pair_count, "pair_kind": pair_kind, "loss_details": details, "sampling": batch.audit,
            "positive_facts_supervised": int(batch.labels.sum()), "gradient_bearing_updates": 1}


def run_stage(stage, config, traces, catalog, templates, examples, output, protocol_hash, device, resume=None):
    seed = config["seed"] + (1 if stage == "full" else 0)
    encoder, decoder, optimizer = build_models(config, seed, device)
    start = 0
    if resume is not None:
        verify_checkpoint(resume, protocol_hash)
        if resume["stage"] != stage: raise ValueError("resume stage mismatch")
        encoder.load_state_dict(resume["encoder"]); decoder.load_state_dict(resume["decoder"])
        optimizer.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["torch_rng"])
        if resume["cuda_rng"] is not None: torch.cuda.set_rng_state_all(resume["cuda_rng"])
        random.setstate(resume["python_rng"])
        start = resume["update"]
    else:
        write_json(output / (stage + "_initialization.json"), {"seed": seed, "fresh_model": True,
                   "preflight_weights_reused": False, "slot_query_hash": hashlib.sha256(encoder.slot_queries.detach().cpu().numpy().tobytes()).hexdigest()})
    updates = config["preflight_updates"] if stage == "preflight" else config["full_updates"]
    wall_start = time.monotonic()
    print(json.dumps({"event": "stage_start", "stage": stage, "start_update": start, "target_updates": updates, "seed": seed}), flush=True)
    report, checks = None, None
    with (output / (stage + "_training.jsonl")).open("a") as log:
        for update in range(start, updates):
            step_seed = seed + update * 1009
            if stage == "preflight":
                original, other = examples[update % len(examples)]
                pair_kind = "binding_swap"
            else:
                scene_i, step = full_sample(traces, update, seed)
                original = traces[scene_i][step]
                # Real temporal graph changes retain the original SGM fields.
                # Synthetic swaps train topology only, never fabricated stats.
                other, pair_kind = None, "binding_swap"
                if update % 4 == 3 and len(traces[scene_i]) > 1:
                    offset = 1 + random.Random(step_seed).randrange(len(traces[scene_i]) - 1)
                    other = traces[scene_i][(step + offset) % len(traces[scene_i])]
                    if pair_queries(original, other).queries: pair_kind = "real_temporal"
                    else: other = None
                if other is None: other = make_swap(original, seed=step_seed)
            result = train_step(encoder, decoder, optimizer, original, other, pair_kind, catalog, config, step_seed)
            result.update(stage=stage, update=update + 1, cumulative_gradient_bearing_updates=update + 1, elapsed_seconds=time.monotonic() - wall_start)
            log.write(json.dumps(result, allow_nan=False) + "\n")
            if (update + 1) % config["log_every"] == 0:
                log.flush()
                print(json.dumps({k: result[k] for k in ("stage", "update", "loss", "grad_norm", "slot_std", "positive_facts_supervised", "elapsed_seconds")}), flush=True)
            if (update + 1) % config["checkpoint_every"] == 0 or update + 1 == updates:
                checkpoint(output / "checkpoint.pt", encoder, decoder, optimizer, protocol_hash=protocol_hash, stage=stage,
                           update=update + 1, seed=seed, preflight_passed=stage == "full")
                if stage == "preflight":
                    report = evaluate(encoder, decoder, [[a] for a, _ in examples], catalog, templates,
                                      stride=1, chunk_size=config["eval_chunk"], include_interventions=False, fixed_swaps=[b for _, b in examples])
                    checks = preflight_checks(report, config)
                    write_json(output / "preflight_validation.json", report)
                    print(json.dumps({"event": "preflight_check", "update": update + 1, "checks": checks,
                                      "dynamic_f1": report["normal"]["dynamic_edge"]["f1"], "paired": report["paired_binding"]}), flush=True)
                    if all(checks.values()): break
    if stage == "preflight" and report is None:
        report = evaluate(encoder, decoder, [[a] for a, _ in examples], catalog, templates, stride=1,
                          chunk_size=config["eval_chunk"], include_interventions=False, fixed_swaps=[b for _, b in examples])
        checks = preflight_checks(report, config)
    return encoder, decoder, optimizer, report, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["schema"] != SCHEMA or config["record_dropout"] != 0 or not config["flow_manual_start"]:
        raise ValueError("invalid Teacher-only v2.1 configuration")
    if not torch.cuda.is_available(): raise RuntimeError("GPU training requires a Slurm CUDA allocation")
    torch.set_num_threads(config["cpu_threads"])
    device = torch.device("cuda")
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError("refusing to overwrite existing run; use a new output or explicit --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "loading", "device": torch.cuda.get_device_name(), "config": config}), flush=True)
    train, train_manifest = load_split(args.artifacts, "train", config["train_scenes"])
    val, val_manifest = load_split(args.artifacts, "val", config["val_scenes"])
    train_catalog, val_catalog = node_catalog(train), node_catalog(val)
    templates = relation_templates(train)
    project = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), project / "src/latentworld/sgm_graph_snapshot_v21.py",
               project / "src/latentworld/sgm_graph_snapshot_v21_eval.py", project / "src/latentworld/sgm_graph_snapshot.py"]
    protocol = {"schema": SCHEMA, "protocol": PROTOCOL, "config": config,
                "train_manifest": train_manifest, "val_manifest": val_manifest,
                "templates_from_train_only": templates,
                "train_identity_dictionary_hash": fingerprint(train_catalog), "val_identity_dictionary_hash": fingerprint(val_catalog),
                "source_sha256": {str(p.relative_to(project)): file_digest(p) for p in sources},
                "test_accessed": False, "flow_authorized": False}
    protocol_hash = fingerprint(protocol)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None: verify_checkpoint(resume, protocol_hash)
    write_json(args.output / "protocol.json", {**protocol, "protocol_hash": protocol_hash})
    write_json(args.output / "config.json", config)
    print(json.dumps({"event": "audit_start", "train_snapshots": sum(map(len, train)), "val_snapshots": sum(map(len, val))}), flush=True)
    audit = {"train": audit_split(train, train_catalog, templates, config["seed"]),
             "val": audit_split(val, val_catalog, templates, config["seed"])}
    write_json(args.output / "dataset_audit.json", audit)
    examples, provenance = choose_preflight(train, config)
    write_json(args.output / "preflight_pairs.json", provenance)
    if resume is None or resume["stage"] == "preflight":
        _, _, _, report, checks = run_stage("preflight", config, train, train_catalog, templates, examples,
                                         args.output, protocol_hash, device, resume)
        passed = all(checks.values())
        write_json(args.output / "preflight_validation.json", report)
        write_json(args.output / "preflight_gate.json", {"passed": passed, "checks": checks, "flow_authorized": False})
        if not passed:
            write_json(args.output / "gate.json", {"schema": SCHEMA, "stage": "preflight", "passed": False,
                       "checks": checks, "full_training_started": False, "flow_authorized": False})
            print("Preflight failed; full training and Flow were not started.", flush=True)
            return 2
        resume = None
    encoder, decoder, optimizer, _, _ = run_stage("full", config, train, train_catalog, templates, examples,
                                                 args.output, protocol_hash, device, resume)
    report = evaluate(encoder, decoder, val, val_catalog, templates, stride=config["eval_stride"],
                      chunk_size=config["eval_chunk"], seed=config["seed"] + 900000)
    checks = full_checks(report, config)
    write_json(args.output / "validation.json", report)
    gate = {"schema": SCHEMA, "stage": "full", "passed": all(checks.values()), "checks": checks,
            "full_training_started": True, "flow_authorized": False, "test_accessed": False,
            "scope": "topology/binding gate only; clipped attribute diagnostics do not certify lossless graph history"}
    write_json(args.output / "gate.json", gate)
    checkpoint(args.output / "teacher.pt", encoder, decoder, optimizer, protocol_hash=protocol_hash, stage="full",
               update=config["full_updates"], seed=config["seed"] + 1, preflight_passed=True)
    print(json.dumps(gate), flush=True)
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
